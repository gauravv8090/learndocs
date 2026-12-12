"""
rag_engine.py  (version 2)
All the AI logic lives here. The web app (app.py) just calls these functions.

Features:
  - PDF reading, chunking, embeddings, vector search (RAG)
  - Question answering with chat memory and page citations
  - Document summary (short / detailed)
  - Quiz generation (multiple choice)
  - Flashcard generation
"""

# ChromaDB needs a recent SQLite. Some Linux hosts ship an old one, so use
# pysqlite3 when it is installed. On Windows this block does nothing.
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import json
import math
import os
import re
import uuid

import chromadb
import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ---------- Settings ----------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
MAX_SUMMARY_SECTIONS = 10
MODEL_NAME = "nvidia/nemotron-3.5-super-vl-120b-a12b"

# ---------- LLM client ----------
load_dotenv()


def _get_api_key():
    """Local: .env file. Deployed: environment variable or Streamlit secret."""
    key = os.getenv("NVIDIA_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets["NVIDIA_API_KEY"]
    except Exception:
        return None


client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=_get_api_key() or "missing-key",  # a wrong key gives a clear API error
)


# =====================================================================
# 1. Reading and indexing the document
# =====================================================================
def extract_pages_from_bytes(file_bytes):
    """Read an uploaded PDF (as bytes) and return [{"page": n, "text": ...}]."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_chunks(pages):
    all_chunks = []
    for p in pages:
        for piece in chunk_text(p["text"]):
            all_chunks.append({"text": piece, "page": p["page"]})
    return all_chunks


def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def build_vector_store(chunks, model):
    chroma_client = chromadb.Client()
    # unique name so uploading a second PDF never clashes with the first
    collection = chroma_client.create_collection(f"docs_{uuid.uuid4().hex[:8]}")

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts).tolist()

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection


def retrieve(question, collection, model, top_k=TOP_K):
    q_embedding = model.encode([question]).tolist()
    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return [{"text": d, "page": m["page"]} for d, m in zip(docs, metas)]


# =====================================================================
# 2. Talking to the LLM
# =====================================================================
def call_llm(prompt, max_tokens=1024, temperature=0.2):
    """Send a prompt to the LLM. Raises an error if the call fails."""
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return completion.choices[0].message.content.strip()


def ask_llm(prompt, max_tokens=1024):
    """Same as call_llm, but returns the error as text (used for chat)."""
    try:
        return call_llm(prompt, max_tokens=max_tokens)
    except Exception as e:
        return f"LLM error: {e}"


def parse_json_list(text):
    """Pull a JSON list out of the model's reply (it may add code fences)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("The model did not return a valid list. Please try again.")
    return json.loads(text[start:end + 1])


# =====================================================================
# 3. Chat with memory
# =====================================================================
def _shorten(text, limit=500):
    return text if len(text) <= limit else text[:limit] + "..."


def format_history(history, last_n=4):
    recent = history[-last_n:]
    return "\n".join(f"{m['role'].capitalize()}: {_shorten(m['content'])}" for m in recent)


def rewrite_question(question, history):
    """Turn a follow-up like 'explain that simply' into a standalone question."""
    if not history:
        return question
    prompt = (
        "Rewrite the user's last question so that it can be understood on its "
        "own, using the conversation for context. If it is already clear, "
        "return it unchanged. Return ONLY the question.\n\n"
        f"Conversation:\n{format_history(history, 6)}\n\n"
        f"Last question: {question}\n\nStandalone question:"
    )
    try:
        rewritten = call_llm(prompt, max_tokens=100)
        return rewritten if rewritten else question
    except Exception:
        return question


def build_prompt(question, retrieved, history=None):
    context = "\n\n".join(f"[Page {r['page']}]\n{r['text']}" for r in retrieved)
    convo = ""
    if history:
        convo = f"Conversation so far:\n{format_history(history)}\n\n"
    return (
        "You are a study assistant. Answer the question using ONLY the "
        "context below. If the answer is not in the context, say "
        "'I could not find this in the document.'\n\n"
        f"Context:\n{context}\n\n"
        f"{convo}"
        f"Question: {question}\n\nAnswer:"
    )


def answer_question(question, collection, model, history=None):
    """Return (answer_text, sources) where sources = [{"page", "text"}]."""
    standalone = rewrite_question(question, history or [])
    retrieved = retrieve(standalone, collection, model)
    answer = ask_llm(build_prompt(question, retrieved, history))
    return answer, retrieved


# =====================================================================
# 4. Summary
# =====================================================================
def _group_pages(pages, max_chars):
    """Group consecutive pages into sections of about max_chars characters."""
    sections, current, size = [], [], 0
    for p in pages:
        current.append(p)
        size += len(p["text"])
        if size >= max_chars:
            sections.append(current)
            current, size = [], 0
    if current:
        sections.append(current)
    return sections


def summarize_document(pages, style="short"):
    """
    style = "short"    -> 5 to 7 key points
    style = "detailed" -> organised by topic with key terms
    Long documents are summarised section by section, then combined.
    """
    total_chars = sum(len(p["text"]) for p in pages)
    max_chars = max(6000, math.ceil(total_chars / MAX_SUMMARY_SECTIONS))
    sections = _group_pages(pages, max_chars)

    partials = []
    for sec in sections:
        text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in sec)
        prompt = (
            "Summarise the following study material in clear bullet points. "
            "Keep important definitions, terms and facts. Use ONLY this text.\n\n"
            f"{text}\n\nSummary:"
        )
        partials.append(call_llm(prompt, max_tokens=700))

    if len(partials) == 1 and style == "detailed":
        return partials[0]

    joined = "\n\n".join(partials)
    if style == "short":
        instruction = (
            "Combine these notes into one summary of 5 to 7 bullet points "
            "covering the most important ideas."
        )
    else:
        instruction = (
            "Combine these notes into a well organised study summary with "
            "short headings, bullet points and key terms in bold."
        )
    prompt = f"{instruction} Use ONLY the notes below.\n\nNotes:\n{joined}\n\nSummary:"
    return call_llm(prompt, max_tokens=1200)


# =====================================================================
# 5. Quiz and flashcards
# =====================================================================
def sample_chunks(chunks, n):
    """Pick n chunks spread evenly across the whole document."""
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def _context_for(chunks, collection, model, topic, n_chunks):
    if topic and topic.strip():
        selected = retrieve(topic.strip(), collection, model, top_k=n_chunks)
    else:
        selected = sample_chunks(chunks, n_chunks)
    return "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in selected)


def generate_quiz(chunks, collection, model, n_questions=5, topic=""):
    """Return a list of {question, options, answer_index, explanation, page}."""
    context = _context_for(chunks, collection, model, topic, n_chunks=8)
    prompt = (
        f"Create {n_questions} multiple-choice questions based ONLY on the "
        "context below. Each question must have exactly 4 options and exactly "
        "one correct answer. Return ONLY a JSON list, with no other text, in "
        "this format:\n"
        '[{"question": "...", "options": ["...", "...", "...", "..."], '
        '"answer_index": 0, "explanation": "...", "page": 1}]\n'
        "answer_index is the position (0 to 3) of the correct option. "
        "page is the page number from the context.\n\n"
        f"Context:\n{context}"
    )
    items = parse_json_list(call_llm(prompt, max_tokens=2500, temperature=0.4))

    quiz = []
    for q in items:
        try:
            options = [str(o) for o in q["options"]]
            idx = int(q["answer_index"])
            if len(options) == 4 and 0 <= idx < 4:
                quiz.append({
                    "question": str(q["question"]),
                    "options": options,
                    "answer_index": idx,
                    "explanation": str(q.get("explanation", "")),
                    "page": q.get("page", "?"),
                })
        except (KeyError, TypeError, ValueError):
            continue  # skip badly formed questions
    if not quiz:
        raise ValueError("Could not build a valid quiz. Please try again.")
    return quiz


def generate_flashcards(chunks, collection, model, n_cards=8, topic=""):
    """Return a list of {front, back}."""
    context = _context_for(chunks, collection, model, topic, n_chunks=10)
    prompt = (
        f"Create {n_cards} flashcards for revision based ONLY on the context "
        "below. Each card has a short question or term on the front and a "
        "clear, brief answer on the back. Return ONLY a JSON list, with no "
        "other text, in this format:\n"
        '[{"front": "...", "back": "..."}]\n\n'
        f"Context:\n{context}"
    )
    items = parse_json_list(call_llm(prompt, max_tokens=2000, temperature=0.4))

    cards = []
    for c in items:
        try:
            cards.append({"front": str(c["front"]), "back": str(c["back"])})
        except (KeyError, TypeError):
            continue
    if not cards:
        raise ValueError("Could not build flashcards. Please try again.")
    return cards
