"""Load a repo, split it, embed it, and store it IN MEMORY — using LangChain.

Built-ins used: Document, RecursiveCharacterTextSplitter, HuggingFaceEmbeddings,
InMemoryVectorStore. Nothing is written to disk: the index lives in RAM and
disappears when the program stops.

Public surface (used by agent.py / app.py):
  build_index(source) -> manifest dict
  get_retriever()     -> a LangChain retriever over the in-memory store
  load_manifest()     -> the last manifest
  plus the MODEL / *_TOKENS config constants
"""
import os
import shutil
import stat
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()  # read keys/settings from a local .env if present


# ---------------------------------------------------------------------------
# Config (was config.py)
# ---------------------------------------------------------------------------

MODEL = os.getenv("CBG_MODEL", "google_genai:gemini-2.5-flash")
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
TOP_K = 6
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_FILE_BYTES = 1000000
SUMMARIZE_TOKENS = 6000
KEEP_RECENT = 20

# ---------------------------------------------------------------------------
# Which files we index (skip the restricted ones)
# ---------------------------------------------------------------------------

IGNORE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", ".idea", ".vscode",
    ".pytest_cache", ".mypy_cache", "dist", "build", "target", ".next", "out", ".cbg_index",
    "site-packages", ".cache", ".gradle", ".tox", "coverage", ".ruff_cache",
}
CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rb", ".rs", ".c", ".h",
    ".cpp", ".cc", ".hpp", ".cs", ".php", ".kt", ".swift", ".scala", ".md", ".json",
    ".yaml", ".yml", ".toml", ".sh", ".sql", ".html", ".css",
}
LANG_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".java": "java", ".go": "go", ".rb": "ruby", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".php": "php", ".kt": "kotlin", ".swift": "swift", ".scala": "scala", ".md": "markdown",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".sh": "shell",
    ".sql": "sql", ".html": "html", ".css": "css",
}


# ---------------------------------------------------------------------------
# The embedding model + the in-memory store (built once, refilled on each index)
# ---------------------------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)
vector_store = InMemoryVectorStore(embeddings)
manifest = {}


# ---------------------------------------------------------------------------
# Step 1: get a local folder (download GitHub URLs)
# ---------------------------------------------------------------------------

# GitHub repos are cloned here. Use clear_clones() (the "Clear cache" button) to
# delete them when you are done; they are NOT auto-deleted on exit.
CLONES_DIR = Path(tempfile.gettempdir()) / "codebase-guide-clones"


def _force_rmtree(path):
    """Delete a folder even if it has read-only files (git's .git folder on Windows)."""
    def make_writable(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)   # clear the read-only bit, then retry
        func(target)
    try:
        shutil.rmtree(path, onexc=make_writable)        # Python 3.12+
    except TypeError:
        shutil.rmtree(path, onerror=make_writable)      # older Python


def clear_clones():
    """Delete all downloaded GitHub clones from the temp folder. Returns a status message."""
    if not CLONES_DIR.exists():
        return "No cached clones to clear."
    names = [p.name for p in CLONES_DIR.iterdir() if p.is_dir()]
    _force_rmtree(CLONES_DIR)
    if names:
        return f"Cleared {len(names)} cached repo(s): {', '.join(names)}"
    return "Cache folder was already empty."


def resolve_source(source):
    """Return a local folder. If `source` is a GitHub URL, shallow-clone it into a temp folder."""
    source = source.strip()
    is_url = (
        source.startswith(("http://", "https://", "git@"))
        or source.endswith(".git")
        or "github.com" in source
    )
    if not is_url:
        return Path(source).expanduser().resolve()

    repo_name = source.rstrip("/").split("/")[-1].removesuffix(".git") or "repo"
    dest = CLONES_DIR / repo_name
    if dest.exists():
        _force_rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", source, str(dest)],
        check=True, capture_output=True, text=True,
    )
    return dest


# ---------------------------------------------------------------------------
# Step 2: read every allowed file into a Document
# ---------------------------------------------------------------------------

def load_documents(root):
    """One Document per source file (page_content = the whole file)."""
    root = Path(root)
    docs = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(folder in IGNORE_DIRS for folder in path.parts):
            continue
        if path.suffix.lower() not in CODE_EXTS:
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text.strip():
            continue
        source = str(path.relative_to(root)).replace("\\", "/")
        language = LANG_BY_EXT.get(path.suffix.lower(), "text")
        docs.append(Document(page_content=text, metadata={"source": source, "language": language}))
    return docs


def add_line_numbers(chunks, file_text_by_source):
    """Turn each chunk's start-character offset into start_line / end_line (for citations)."""
    for chunk in chunks:
        full_text = file_text_by_source.get(chunk.metadata["source"], "")
        start_index = chunk.metadata.get("start_index", 0)
        start_line = full_text.count("\n", 0, start_index) + 1
        chunk.metadata["start_line"] = start_line
        chunk.metadata["end_line"] = start_line + chunk.page_content.count("\n")


# ---------------------------------------------------------------------------
# Step 3: build the in-memory index (the one function app.py calls)
# ---------------------------------------------------------------------------

def build_index(source):
    """resolve -> load -> split -> embed + store in memory. Returns a summary (manifest)."""
    global vector_store, manifest

    root = resolve_source(source)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    docs = load_documents(root)
    file_text_by_source = {d.metadata["source"]: d.page_content for d in docs}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    add_line_numbers(chunks, file_text_by_source)

    # One built-in call: embed every chunk and store it in a fresh in-memory store.
    vector_store = (
        InMemoryVectorStore.from_documents(chunks, embeddings)
        if chunks else InMemoryVectorStore(embeddings)
    )

    languages = Counter(c.metadata["language"] for c in chunks)
    files = {c.metadata["source"] for c in chunks}
    manifest = {
        "repo_root": str(root),
        "num_files": len(files),
        "num_chunks": len(chunks),
        "languages": dict(languages),
        "top_dirs": sorted({p.split("/")[0] for p in files if "/" in p})[:20],
    }
    return manifest


def get_retriever():
    """A LangChain retriever over the current in-memory store (used as the agent's search tool)."""
    return vector_store.as_retriever(search_kwargs={"k": TOP_K})


def load_manifest():
    return manifest
