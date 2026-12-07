# SmartDoc-RAG

A Retrieval-Augmented Generation (RAG) web app built with **Streamlit**, **FAISS**, **SentenceTransformers**, and **Gemini** to answer questions from PDF notes, syllabi, and documents with page-level context inspection.

## Tech Stack
- **Frontend:** Streamlit
- **Embeddings & Vector Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`
- **PDF Parsing:** `pypdf`
- **LLM:** Gemini (`gemini-2.5-flash`) via `google-genai`

## Setup
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
