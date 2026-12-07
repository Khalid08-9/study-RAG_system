from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingest import DATA_DIR, get_indexed_sources, ingest_directory, ingest_pdf
from rag_engine import ask_companion

load_dotenv()

st.set_page_config(
    page_title="Study & Research Companion",
    page_icon="📚",
    layout="wide",
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()


def render_source_cards(sources: list[dict]) -> None:
    """Render expandable retrieved source cards below an assistant response."""
    with st.expander("View Retrieved Sources", expanded=False):
        if not sources:
            st.caption("No matching document chunks were retrieved for this query.")
            return

        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**Source {idx}:** `{src['source']}` · **Page {src['page']}** · "
                f"**§ {src['section']}** · Similarity: `{src['similarity']:.4f}`"
            )
            st.info(src["text"])


# --- Sidebar: Upload, Indexing & Query Filtering ---
with st.sidebar:
    st.title("📚 Study & Research Companion")
    st.caption("Local RAG with page & section citations")

    st.subheader("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload lecture notes, textbooks, or papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
        for uploaded_file in uploaded_files:
            upload_signature = f"{uploaded_file.name}:{uploaded_file.size}"
            if upload_signature not in st.session_state.processed_uploads:
                dest_path = Path(DATA_DIR) / uploaded_file.name
                dest_path.write_bytes(uploaded_file.getbuffer())
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    try:
                        result = ingest_pdf(dest_path, force_reindex=False)
                        st.session_state.processed_uploads.add(upload_signature)
                        if result["status"] == "indexed":
                            st.success(
                                f"Indexed `{result['file']}` ({result['chunks']} chunks)"
                            )
                        elif result["status"] == "skipped":
                            st.info(f"`{result['file']}` is already indexed.")
                        else:
                            st.warning(f"`{result['file']}`: {result['reason']}")
                    except Exception as exc:
                        st.error(f"Failed to index `{uploaded_file.name}`: {exc}")

    if st.button("Sync / Re-index `./data` Folder", use_container_width=True):
        with st.spinner("Scanning and re-indexing all PDFs in ./data..."):
            try:
                sync_results = ingest_directory(DATA_DIR, force_reindex=True)
                if not sync_results:
                    st.info("No PDFs found in `./data`.")
                else:
                    st.success(f"Synced {len(sync_results)} PDF(s) from `./data`.")
            except Exception as exc:
                st.error(f"Sync error: {exc}")

    st.divider()

    st.subheader("2. Search Scope")
    indexed_sources = get_indexed_sources()
    filter_options = ["All Documents"] + indexed_sources
    selected_source = st.selectbox(
        "Filter by document",
        options=filter_options,
        index=0,
    )

    top_k = st.slider(
        "Retrieved chunks (Top-K)",
        min_value=2,
        max_value=12,
        value=5,
        step=1,
    )

    st.caption(f"Indexed documents: **{len(indexed_sources)}**")
    if indexed_sources:
        for doc_name in indexed_sources:
            st.markdown(f"- `{doc_name}`")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Chat Interface ---
st.header("Query Your Research & Lecture Notes")
st.caption(
    f"Active scope: **{selected_source}** · "
    "Answers are strictly grounded with `[Filename, p. X, §Section]` citations."
)

# Render conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_source_cards(message.get("sources", []))

# Handle new user prompt
if prompt := st.chat_input("Ask a question about your uploaded PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching notes and verifying citations..."):
            try:
                response = ask_companion(
                    question=prompt,
                    top_k=top_k,
                    source_filter=selected_source,
                )
                answer = response["answer"]
                sources = response["sources"]
            except Exception as exc:
                answer = f"Error querying RAG engine: `{exc}`"
                sources = []

        st.markdown(answer)
        render_source_cards(sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )