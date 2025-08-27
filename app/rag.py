import os
import re
from pathlib import Path
from typing import List, Dict

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")  # optional

client = OpenAI(base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI()

def parse_md_books(md_text: str) -> List[Dict]:
    entries = []
    current_title = None
    current_lines = []
    for line in md_text.splitlines():
        if line.strip().startswith("## Title:"):
            if current_title:
                entries.append({"title": current_title, "summary": "\n".join(current_lines).strip()})
                current_lines = []
            current_title = line.split("## Title:",1)[1].strip()
        else:
            current_lines.append(line)
    if current_title:
        entries.append({"title": current_title, "summary": "\n".join(current_lines).strip()})
    return entries

def init_vector_store(persist_dir: str) -> chromadb.Collection:
    db = chromadb.Client(Settings(persist_directory=persist_dir, is_persistent=True))
    coll = db.get_or_create_collection(name="book_summaries", metadata={"hnsw:space":"cosine"})

    # If empty, load from file
    if coll.count() == 0:
        data_path = Path(__file__).resolve().parent.parent / "data" / "book_summaries.md"
        md = data_path.read_text(encoding="utf-8")
        entries = parse_md_books(md)
        ids = []
        docs = []
        metas = []
        for idx, e in enumerate(entries):
            ids.append(f"doc-{idx}")
            docs.append(f"{e['title']}\n{e['summary']}")
            metas.append({"title": e['title']})
        # Compute embeddings via OpenAI on-the-fly using Chroma's embedding function wrapper
        # We'll pass embeddings manually for full control
        vectors = []
        for d in docs:
            emb = client.embeddings.create(model=EMBEDDING_MODEL, input=d).data[0].embedding
            vectors.append(emb)
        coll.add(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)
    return coll

def retrieve(coll, query: str, top_k: int = 3):
    emb = client.embeddings.create(model=EMBEDDING_MODEL, input=query).data[0].embedding
    res = coll.query(query_embeddings=[emb], n_results=top_k, include=["metadatas","documents","distances"])
    items = []
    if res and res["documents"]:
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            items.append({"title": meta.get("title", "Unknown"), "document": doc, "distance": dist})
    return items
