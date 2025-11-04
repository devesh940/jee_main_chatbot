# streamlit_app.py

import os
import pickle
from dotenv import load_dotenv
import streamlit as st
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# -------------------------------------------------------------------
# ✅ Streamlit config MUST come first
# -------------------------------------------------------------------
st.set_page_config(page_title="Chemistry RAG Chatbot", layout="wide")


# -------------------------------------------------------------------
# 1️⃣ Load environment variables
# -------------------------------------------------------------------
load_dotenv()

INDEX_DIR = os.getenv("INDEX_DIR", "./index")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
TOP_K = int(os.getenv("TOP_K", 4))
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.1))

# -------------------------------------------------------------------
# 2️⃣ Initialize OpenAI Client
# -------------------------------------------------------------------
if not OPENAI_API_KEY:
    st.error("❌ Missing OpenAI API key! Please set OPENAI_API_KEY in your .env file.")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)

# -------------------------------------------------------------------
# 3️⃣ Initialize SentenceTransformer safely
# -------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
st.write(f"📦 Using device: {device}")

try:
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device)
except Exception as e:
    st.error(f"Error loading embedding model: {e}")
    st.stop()

# -------------------------------------------------------------------
# 4️⃣ Load FAISS Index and metadata
# -------------------------------------------------------------------
@st.cache_resource
def load_index(index_dir):
    idx_path = os.path.join(index_dir, "faiss_index")
    meta_path = os.path.join(index_dir, "metadatas.pkl")

    if not os.path.exists(idx_path) or not os.path.exists(meta_path):
        st.error("❌ FAISS index or metadata not found. Run ingest.py first.")
        return None, None

    index = faiss.read_index(idx_path)
    with open(meta_path, "rb") as f:
        data = pickle.load(f)

    chunks = data["chunks"]
    metadatas = data["metadatas"]
    return index, (chunks, metadatas)

# -------------------------------------------------------------------
# 5️⃣ Search and retrieval
# -------------------------------------------------------------------
def semantic_search(query, index, chunks, metadatas, k=TOP_K):
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    results = []
    for idx in I[0]:
        if 0 <= idx < len(chunks):
            results.append({"chunk": chunks[idx], "meta": metadatas[idx]})
    return results

# -------------------------------------------------------------------
# 6️⃣ Prompt builder
# -------------------------------------------------------------------
def build_prompt(query, retrieved):
    header = (
        "You are an expert chemistry tutor. Use ONLY the context provided below "
        "to answer the user's question. If you don't know the answer from the context, "
        "say 'I don’t know' and offer to search the textbook. Keep answers concise and factual.\n\n"
    )
    context = "\n\n---\n\n".join([
        f"Source: {r['meta'].get('source', 'Unknown')}\n\n{r['chunk']}"
        for r in retrieved
    ])
    prompt = f"{header}CONTEXT:\n{context}\n\nQUESTION: {query}\n\nAnswer:"
    return prompt

# -------------------------------------------------------------------
# 7️⃣ OpenAI chat call (modern API)
# -------------------------------------------------------------------
def call_openai_chat(prompt, temperature=TEMPERATURE):
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a chemistry tutor who answers only from the given context."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()

# # -------------------------------------------------------------------
# # 8️⃣ Streamlit UI
# # -------------------------------------------------------------------
# st.set_page_config(page_title="Chemistry RAG Chatbot", layout="wide")
# st.title("📘 Class 11 & 12 Chemistry RAG Chatbot")

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    temp = st.slider("Temperature (lower = more factual)", 0.0, 1.0, TEMPERATURE, 0.05)
    top_k = st.number_input("Top-k passages to retrieve", 1, 10, TOP_K, 1)
    if st.button("🔄 Reload Index"):
        load_index.clear()

# Load FAISS
index, meta = load_index(INDEX_DIR)
if index is None:
    st.stop()

chunks, metadatas = meta

# -------------------------------------------------------------------
# 9️⃣ Main Interaction
# -------------------------------------------------------------------
query = st.text_input("💬 Ask a chemistry question from your textbook...")

if st.button("Ask") and query.strip():
    with st.spinner("Retrieving relevant textbook content..."):
        retrieved = semantic_search(query, index, chunks, metadatas, k=top_k)

    st.subheader("📄 Retrieved Passages")
    for i, r in enumerate(retrieved, 1):
        st.markdown(f"**Passage {i} — Source:** `{r['meta'].get('source', 'Unknown')}`")
        st.write(r['chunk'][:1000] + ("..." if len(r["chunk"]) > 1000 else ""))

    prompt = build_prompt(query, retrieved)

    st.subheader("🧠 Model Answer")
    with st.spinner("Thinking..."):
        answer = call_openai_chat(prompt, temperature=temp)
    st.write(answer)

    with st.expander("🔍 Raw Prompt (Debugging)"):
        st.code(prompt[:4000] + ("... (truncated)" if len(prompt) > 4000 else ""))

