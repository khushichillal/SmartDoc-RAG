import os
import faiss
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(page_title="SmartDoc-RAG", page_icon="📄", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0D1117; color: #E0F7FA; }
    h1, h2, h3 { color: #39C5BB; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📄 SmartDoc-RAG")
st.caption("Upload a PDF (notes, syllabus, or research paper) and ask grounded questions.")


@st.cache_resource
def load_embedder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_chunks(uploaded_file, chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    reader = PdfReader(uploaded_file)
    chunks = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": page_num, "text": chunk_text})
            start += max(1, chunk_size - overlap)

    return chunks


def build_index(chunks: list[dict], embedder: SentenceTransformer):
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve_context(question: str, chunks: list[dict], index, embedder: SentenceTransformer, top_k: int = 4) -> list[dict]:
    q_emb = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _, indices = index.search(q_emb, min(top_k, len(chunks)))
    return [chunks[idx] for idx in indices[0] if idx != -1]


def generate_answer(api_key: str, question: str, retrieved: list[dict]) -> str:
    client = genai.Client(api_key=api_key)
    context_block = "\n\n".join(
        f"[Page {item['page']}] {item['text']}" for item in retrieved
    )
    prompt = (
        "Answer the user's question using ONLY the provided PDF context. "
        "Cite page numbers like [Page X] when referencing facts. "
        "If the answer is not in the context, say you don't know based on the document.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    top_k = st.slider("Chunks to retrieve", min_value=2, max_value=8, value=4)

uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_pdf is not None:
    embedder = load_embedder()
    file_sig = f"{uploaded_pdf.name}_{uploaded_pdf.size}"

    if st.session_state.get("file_sig") != file_sig:
        with st.spinner("Indexing PDF pages..."):
            chunks = extract_chunks(uploaded_pdf)
            if not chunks:
                st.error("No extractable text found in this PDF.")
                st.stop()
            st.session_state["chunks"] = chunks
            st.session_state["index"] = build_index(chunks, embedder)
            st.session_state["file_sig"] = file_sig
        st.success(f"Indexed {len(chunks)} chunks from **{uploaded_pdf.name}**.")

    question = st.text_input("Ask a question about your document")
    if st.button("Ask", type="primary") and question.strip():
        if not api_key:
            st.warning("Please enter your Gemini API key in the sidebar first.")
        else:
            with st.spinner("Searching & generating answer..."):
                top_chunks = retrieve_context(
                    question.strip(),
                    st.session_state["chunks"],
                    st.session_state["index"],
                    embedder,
                    top_k=top_k,
                )
                answer = generate_answer(api_key.strip(), question.strip(), top_chunks)

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Retrieved Source Chunks"):
                for item in top_chunks:
                    st.markdown(f"**Page {item['page']}**")
                    st.write(item["text"])
    
