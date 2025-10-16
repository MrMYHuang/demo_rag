#!/usr/bin/env python
# coding: utf-8

"""
demo_rag.py
A simple RAG-based customer support chatbot for a shopping site + support DB.

Features:
- Ingests sample support tickets and product FAQs from an SQLite DB.
- Builds embeddings via sentence-transformers (all-MiniLM-L6-v2).
- Stores embeddings in FAISS index.
- FastAPI server with:
    - POST /chat -> { query, user_id } returns answer + source snippets
    - GET / -> simple HTML test UI

"""

import os
# Run before import HF transformers.
os.environ["HF_HOME"] = "hf_cache"

import sqlite3
import json
from typing import List, Dict, Any
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
import time
import threading

# Embedding & vectorstore imports
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from accelerate import Accelerator

# Paths / DB names
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # compact, fast and good quality
LLM_MODEL_NAME="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

OUTPUTS_PATH = "outputs"
SQLITE_DB = f"{OUTPUTS_PATH}/support.db"
FAISS_INDEX_FILE = f"{OUTPUTS_PATH}/faiss.index"
METADATA_FILE = f"{OUTPUTS_PATH}/faiss_meta.json"

# Retrieval config
TOP_K = 5
MAX_CONTEXT_TOKENS = 1500  # rough guard for prompt size

# ---------------------------------------------------------------------------
# Utilities: DB ingestion (sqlite), embeddings, FAISS index
# ---------------------------------------------------------------------------

class SupportDoc(BaseModel):
    id: int
    source: str  # e.g., "ticket:123", "faq:45", "product:sku123"
    title: str
    content: str
    metadata: Dict[str, Any] = {}

def ensure_sample_db(path: str):
    """
    Create a small sample SQLite DB if not exists, with two tables:
    - tickets (id, user_id, subject, body, status, created_at)
    - faqs (id, question, answer, product_sku)
    """
    if os.path.exists(path):
        return
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    subject TEXT,
                    body TEXT,
                    status TEXT,
                    created_at TEXT
                   )""")
    cur.execute("""CREATE TABLE faqs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT,
                    answer TEXT,
                    product_sku TEXT
                   )""")
    # sample tickets
    cur.executemany("INSERT INTO tickets (user_id, subject, body, status, created_at) VALUES (?, ?, ?, ?, ?)",
                    [
                        ("user_1", "Refund for order #1001", "I returned the item last week. When will I get my refund?", "open", "2025-10-01"),
                        ("user_2", "Missing item from order #1002", "My order is missing a pair of socks. Package says 3 items but I only got 2.", "open", "2025-09-29"),
                        ("user_3", "Change shipping address", "Can I change the shipping address for order #1003?", "closed", "2025-09-25"),
                    ])
    # sample faqs
    cur.executemany("INSERT INTO faqs (question,answer,product_sku) VALUES (?, ?, ?)", [
        ("How long do refunds take?", "Refunds are processed within 5-7 business days after we receive the returned item.", None),
        ("What is your return policy?", "You can return most items within 30 days in original condition. Some items are final sale.", None),
        ("How do I change shipping address?", "If the order hasn't shipped you can update the address in your account or contact support within 24 hours.", None),
    ])
    conn.commit()
    conn.close()
    print("Created sample SQLite DB at", path)

def load_docs_from_sqlite(path: str) -> List[SupportDoc]:
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    docs: List[SupportDoc] = []
    # Tickets -> source "ticket:{id}"
    for row in cur.execute("SELECT id, user_id, subject, body, status, created_at FROM tickets"):
        id_, user_id, subj, body, status, created_at = row
        docs.append(SupportDoc(
            id=id_,
            source=f"ticket:{id_}",
            title=f"Ticket #{id_}: {subj}",
            content=f"User {user_id} ({status}, {created_at}): {body}",
            metadata={"type":"ticket","user_id":user_id,"status":status,"created_at":created_at}
        ))
    # FAQs -> source "faq:{id}"
    for row in cur.execute("SELECT id, question, answer, product_sku FROM faqs"):
        id_, q, a, sku = row
        docs.append(SupportDoc(
            id=100000 + id_,  # separate id space
            source=f"faq:{id_}",
            title=f"FAQ #{id_}: {q}",
            content=f"Q: {q}\nA: {a}",
            metadata={"type":"faq","product_sku":sku}
        ))
    conn.close()
    print(f"Loaded {len(docs)} docs from {path}")
    return docs

# Initialize embedding model
print("Loading embedding model:", EMBED_MODEL_NAME, flush=True)
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# FAISS index wrapper
class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine
        self.ids: List[int] = []
        self.metadatas: Dict[int, Dict] = {}

    def add(self, vectors: np.ndarray, ids: List[int], metadatas: List[Dict]):
        # expect vectors shape (n, dim)
        # normalize to unit vectors for cosine similarity with inner product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms==0] = 1.0
        vectors = vectors / norms
        self.index.add(vectors.astype('float32'))
        for i, id_ in enumerate(ids):
            self.ids.append(id_)
            self.metadatas[id_] = metadatas[i]

    def search(self, vector: np.ndarray, k=5):
        # normalize query
        norm = np.linalg.norm(vector)
        if norm == 0:
            norm = 1.0
        q = (vector / norm).astype('float32').reshape(1, -1)
        scores, idxs = self.index.search(q, k)
        # faiss returns row indices (0..n-1). Map to ids
        results = []
        for s, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            id_ = self.ids[idx]
            results.append({"id": id_, "score": float(s), "metadata": self.metadatas.get(id_)})
        return results

    def save(self, index_path=FAISS_INDEX_FILE, meta_path=METADATA_FILE):
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"ids": self.ids, "metadatas": self.metadatas}, f, ensure_ascii=False, indent=2)
        print("Saved FAISS index and metadata.")

    def load(self, index_path=FAISS_INDEX_FILE, meta_path=METADATA_FILE):
        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.ids = data["ids"]
            self.metadatas = {int(k): v for k, v in data["metadatas"].items()}
            print("Loaded FAISS index and metadata.")
            return True
        return False

# build or load index
faiss_store = FaissStore(dim=embed_model.get_sentence_embedding_dimension())
if not faiss_store.load():
    # build from scratch
    ensure_sample_db(SQLITE_DB)
    docs = load_docs_from_sqlite(SQLITE_DB)
    texts = [f"{d.title}: {d.content}" for d in docs]
    ids = [d.id for d in docs]
    metas = [d.metadata for d in docs]
    print("Embedding", len(texts), "documents...")
    embeddings = embed_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    faiss_store.add(embeddings, ids, metas)
    faiss_store.save()

# ---------------------------------------------------------------------------
# RAG pipeline: retrieval + LLM call
# ---------------------------------------------------------------------------

def retrieve_relevant(query: str, k=TOP_K):
    q_emb = embed_model.encode([query], convert_to_numpy=True)[0]
    hits = faiss_store.search(q_emb, k=k)
    # For each hit, retrieve original text from SQLite (or we could store content in metadata)
    conn = sqlite3.connect(SQLITE_DB)
    cur = conn.cursor()
    results = []
    for hit in hits:
        id_ = hit["id"]
        meta = hit["metadata"]
        if meta and meta.get("type") == "ticket":
            ticket_id = id_
            row = cur.execute("SELECT id, user_id, subject, body, status, created_at FROM tickets WHERE id=?", (ticket_id,)).fetchone()
            if row:
                _, user_id, subj, body, status, created_at = row
                content = f"Ticket #{ticket_id} ({status}, {created_at}) - {subj}\n{body}"
            else:
                content = "<missing ticket>"
        else:
            # faq
            faq_id = id_ - 100000
            row = cur.execute("SELECT question,answer,product_sku FROM faqs WHERE id=?", (faq_id,)).fetchone()
            if row:
                q, a, sku = row
                content = f"FAQ: {q}\nA: {a}"
            else:
                content = "<missing faq>"
        results.append({"id": id_, "score": hit["score"], "content": content, "metadata": meta})
    conn.close()
    return results

def build_prompt(query: str, retrieved: List[Dict], user_id: str = None) -> str:
    """
    Build system + user prompt that includes retrieved docs as context.
    Keep it concise and instruct model to cite sources.
    """
    system = (
        "You are ShopAssist, a helpful customer support assistant for an e-commerce store. "
        "Use the provided knowledge from customer support tickets and FAQs to answer customer queries. "
        "If the question contains a specific order, FAQ, or ticket number, those tickets and FAQs with the number have the higher priority than others."
        "If some tickets and FAQs contain a specific order number other than the order number in question, ignore them."
        "If you can't find a confident in the context, be honest and provide next steps (e.g., ask for order number, escalate to human agent). "
        "When referring to specific policies or tickets, cite the source in parentheses like [ticket:123] or [faq:2]."
    )

    # Build context block
    context_parts = []
    chars = 0
    for r in retrieved:
        snippet = r["content"]
        # keep total prompt context limited
        if chars + len(snippet) > 4000:  # crude guard
            break
        context_parts.append(f"=== SOURCE {r['id']} (score={r['score']:.3f}) ===\n{snippet}")
        chars += len(snippet)
    context = "\n\n".join(context_parts) if context_parts else "No relevant context found."

    user_preface = f"User ID: {user_id}\n" if user_id else ""
    user_message = f"{user_preface}Question: {query}\n\nContext:\n{context}\n\nAnswer concisely and include which source(s) you used."

    # We'll return a message list suitable for OpenAI ChatCompletion
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message}
    ]
    return messages

# Load tokenizer and model
print("Loading LLM model:", LLM_MODEL_NAME, flush=True)
model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)

accelerator = Accelerator()
model = accelerator.prepare(model)

def call_llm(messages: list[dict]):

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Tokenize the input
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True).to(accelerator.device)

    # Generate response
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=4096, num_return_sequences=1)

    # Decode and return the response
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response

# ---------------------------------------------------------------------------
# FastAPI app + endpoints
# ---------------------------------------------------------------------------

app = FastAPI(title="Shopping Site Support RAG Chatbot")

class ChatRequest(BaseModel):
    query: str
    user_id: str = None
    top_k: int = TOP_K

@app.post("/chat")
async def chat(req: ChatRequest):
    start = time.time()
    retrieved = retrieve_relevant(req.query, k=req.top_k)
    messages = build_prompt(req.query, retrieved, user_id=req.user_id)
    answer = call_llm(messages)
    answer = answer.split("</think>", 1)[-1]
    elapsed = time.time() - start
    return {
        "answer": answer,
        "sources": retrieved,
        "latency_seconds": round(elapsed, 3)
    }

@app.get("/", response_class=HTMLResponse)
async def homepage():
    # Simple HTML UI for testing
    html = """
    <!doctype html>
    <html>
      <head>
        <title>Support RAG Chatbot</title>
        <meta charset="utf-8"/>
      </head>
      <body>
        <h2>Support RAG Chatbot — Test UI</h2>
        <div>
          <label>User ID (optional): <input id="user_id" /></label><br/>
          <textarea id="query" rows="4" cols="80" placeholder="Type a customer question, e.g. 'When will my refund for order #1001 arrive?'"></textarea><br/>
          <label>Response verbose:</label><input id="verbose" type="checkbox" /><br/>
          <button onclick="send()">Ask</button>
        </div>
        <pre id="out" style="white-space:pre-wrap;border:1px solid #ddd;padding:10px"></pre>
        <script>
          async function send(){
            const q = document.getElementById('query').value;
            const u = document.getElementById('user_id').value;
            document.getElementById('out').textContent = 'Loadding...';
            const resp = await fetch('/chat', {
              method:'POST', headers:{'content-type':'application/json'},
              body: JSON.stringify({query:q,user_id:u})
            });
            const data = await resp.json();
            const verbose = document.getElementById('verbose').checked;
            const response = verbose ? JSON.stringify(data, null, 2) : data.answer;
            document.getElementById('out').textContent = response;
          }
        </script>
      </body>
    </html>
    """
    return html

# ---------------------------------------------------------------------------
# Optional: small background thread to periodically save index (not required)
# ---------------------------------------------------------------------------
def periodic_save(interval=300):
    while True:
        time.sleep(interval)
        try:
            faiss_store.save()
        except Exception as e:
            print("Error saving FAISS:", e)

# start saver thread (daemon)
t = threading.Thread(target=periodic_save, args=(300,), daemon=True)
t.start()
