"""Simple Gradio UI.  Run with:  python app.py

One page: paste a local folder path OR a GitHub URL, click Index, then chat.
"""
import gradio as gr

from index import build_index, load_manifest, clear_clones
from agent import build_agent, message_text

_state = {"agent": None}


def do_index(source: str):
    if not source or not source.strip():
        return "Enter a folder path or a GitHub URL first."
    try:
        m = build_index(source.strip())
    except Exception as e:
        return f"Indexing failed: {e}"
    _state["agent"] = build_agent()  # fresh agent + fresh memory for the new repo
    return (f"Indexed **{m['num_files']}** files, **{m['num_chunks']}** chunks "
            f"from `{m['repo_root']}`.\nLanguages: {m['languages']}")


def chat(message: str, history):
    if _state["agent"] is None:
        if load_manifest():
            _state["agent"] = build_agent()  # reuse an index from a previous run
        else:
            return "Please index a repository first (box at the top)."
    result = _state["agent"].invoke(
        {"messages": [{"role": "user", "content": message}]},
        {"configurable": {"thread_id": "gradio-session"}},  # same id => memory across turns
    )
    return message_text(result["messages"][-1])


with gr.Blocks(title="CodebaseGuide") as demo:
    gr.Markdown("# 🧭 CodebaseGuide\nAsk about any codebase. Answers cite `file:line` and won't invent code.")
    with gr.Row():
        src = gr.Textbox(label="Repo folder path or GitHub URL",
                         placeholder="C:\\path\\to\\repo  or  https://github.com/pallets/flask", scale=4)
        btn = gr.Button("Index", variant="primary", scale=1)
        clear_btn = gr.Button("Clear cache", scale=1)
    status = gr.Markdown()
    btn.click(do_index, inputs=src, outputs=status)
    clear_btn.click(lambda: clear_clones(), outputs=status)  # delete downloaded GitHub clones
    gr.ChatInterface(chat,
                     examples=["Give me an overview of this codebase",
                               "What does the build_index function do?",
                               "Where is the main entry point?"])

if __name__ == "__main__":
    demo.launch()
