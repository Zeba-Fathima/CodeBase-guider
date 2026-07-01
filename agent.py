"""Agentic RAG over the indexed repo, with short-term memory — built on LangChain.

Two tools:
  - search_codebase : find code by meaning (create_retriever_tool -> similarity_search).
  - read_file       : open the exact, complete code from a file / line range.

The agent (Gemini) decides when to call them and can chain them:
  search to locate  ->  offer to show the code  ->  on "yes", read_file for the full function.

Short-term memory: SummarizationMiddleware (compresses old turns) + an InMemorySaver
checkpointer (remembers the conversation per thread_id) — this is what makes the
"yes, show me" follow-up work across turns.
"""
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest, SummarizationMiddleware
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import create_retriever_tool
from langgraph.checkpoint.memory import InMemorySaver

from index import get_retriever, load_manifest, MODEL, SUMMARIZE_TOKENS, KEEP_RECENT


# ---------- tools ----------

# Each search hit is shown to the model as "file:start-end" + the code, so it
# learns the location and can cite file:line.
DOC_PROMPT = PromptTemplate.from_template("{source}:{start_line}-{end_line}\n{page_content}")


@tool
def read_file(path: str, start_line: int = 1, end_line: int = 400) -> str:
    """Read a file (or a line range) from the indexed repo to show the full, exact code.
    Use this AFTER search_codebase when the user wants to see a complete function.
    Lines are 1-indexed."""
    repo_root = load_manifest().get("repo_root")
    if not repo_root:
        return "No repository is indexed yet."
    root = Path(repo_root).resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):          # safety: stay inside the repo
        return "Access denied (path is outside the repo)."
    if not target.exists():
        return f"File not found: {path}"
    lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    chosen = lines[max(start_line - 1, 0):end_line]
    if not chosen:
        return f"No lines in that range for {path}."
    return "\n".join(f"{start_line + i}: {line}" for i, line in enumerate(chosen))


def _build_search_tool():
    return create_retriever_tool(
        get_retriever(),
        name="search_codebase",
        description=(
            "Search the indexed repository by meaning. Returns matching code chunks with "
            "their file and line range. Use for any 'how/where/what does X do' question."
        ),
        document_prompt=DOC_PROMPT,
    )


# ---------- system prompt (the explain -> ask -> read flow) ----------

RULES = (
    "You are CodebaseGuide, an expert assistant for ONE specific code repository.\n"
    "Follow this flow:\n"
    "1. When the user asks about a function or feature, call search_codebase to find it.\n"
    "2. Briefly explain what it does and state its location (file and line range).\n"
    "3. Then ASK: 'Want me to show the full code?' — do NOT paste the whole function yet.\n"
    "4. If the user says yes, call read_file on that file and line range, then show the\n"
    "   complete code.\n"
    "RULES: Always use the tools to find REAL code before answering. Never invent code or\n"
    "files. Cite as `path/to/file.py:line`. If the repo does not contain the answer, say so.\n"
)


@dynamic_prompt
def system_prompt(request: ModelRequest) -> str:
    """Build the system prompt, adding the indexed repo's stats when available."""
    m = load_manifest()
    if not m:
        return RULES + "\n(No repository has been indexed yet.)"
    languages = ", ".join(f"{name} ({count})" for name, count in m.get("languages", {}).items())
    dirs = ", ".join(m.get("top_dirs", [])) or "(root)"
    return (
        RULES
        + "\nREPOSITORY CONTEXT:\n"
        + f"- Location: {m.get('repo_root')}\n"
        + f"- Files: {m.get('num_files')} | Chunks: {m.get('num_chunks')}\n"
        + f"- Languages: {languages}\n"
        + f"- Top-level dirs: {dirs}\n"
    )


# ---------- assembly ----------

def build_agent():
    """Create the agentic-RAG agent: search + read tools, summarizing memory, checkpointer."""
    return create_agent(
        model=MODEL,                       # Gemini — needed for tool calling
        tools=[_build_search_tool(), read_file],
        middleware=[
            system_prompt,
            SummarizationMiddleware(
                model=MODEL,
                trigger=("tokens", SUMMARIZE_TOKENS),
                keep=("messages", KEEP_RECENT),
            ),
        ],
        checkpointer=InMemorySaver(),      # short-term memory, keyed by thread_id
    )


def message_text(message) -> str:
    """Plain text from a message whose .content may be a string or a list of blocks (Gemini)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b["text"] for b in content
                 if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
        return "\n".join(parts).strip() or str(content)
    return str(content)
