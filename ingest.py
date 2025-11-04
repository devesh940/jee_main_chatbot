# ingest.py
import os
import json
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from tqdm import tqdm

import pdfplumber
from langchain.text_splitter import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle

load_dotenv()
INDEX_DIR = Path(os.getenv("INDEX_DIR", "./index"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# initialize embedder
embedder = SentenceTransformer(EMBEDDING_MODEL)

def load_pdfs(pdf_folder: str) -> List[dict]:
    """Read all PDFs in a folder and return list of dicts {source, text}."""
    pdf_folder = Path(pdf_folder)
    docs = []
    for pdf_path in sorted(pdf_folder.glob("*.pdf")):
        with pdfplumber.open(pdf_path) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
            full_text = "\n".join(pages).strip()
            if full_text:
                docs.append({"source": str(pdf_path), "text": full_text})
    return docs

def chunk_text(text: str) -> List[str]:
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        keep_separator=True
    )
    return splitter.split_text(text)

def build_embeddings(docs: List[dict]):
    """Produce embeddings for chunks and save FAISS index + metadata."""
    all_chunks = []
    metadatas = []
    for d in docs:
        chunks = chunk_text(d["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadatas.append({
                "source": d["source"],
                "chunk_index": i,
                "text_start": None  # optional
            })

    print(f"Total chunks: {len(all_chunks)}")
    if not all_chunks:
        raise ValueError("No text found in PDFs in data/")

    # compute embeddings in batches
    batch_size = 64
    embeddings = []
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="Embedding batches"):
        batch = all_chunks[i:i+batch_size]
        emb = embedder.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embeddings.append(emb)
    embeddings = np.vstack(embeddings).astype("float32")

    # build faiss index (Flat L2)
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # use inner product (cosine after normalization)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, str(INDEX_DIR / "faiss_index.ivf")) if False else faiss.write_index(index, str(INDEX_DIR / "faiss_index"))
    # we also save embeddings norm included in index so storing embeddings separately not necessary
    with open(INDEX_DIR / "metadatas.pkl", "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadatas": metadatas}, f)
    print(f"Saved index to {INDEX_DIR}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", default="./data", help="Directory containing PDFs")
    args = parser.parse_args()

    docs = load_pdfs(args.pdf_dir)
    if not docs:
        print("No PDF files found in", args.pdf_dir)
        raise SystemExit(1)
    build_embeddings(docs)
