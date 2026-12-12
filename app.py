"""
app.py  -  Study Assistant web interface (version 2)
Run with:  streamlit run app.py
"""

import streamlit as st

from rag_engine import (
    answer_question,
    build_chunks,
    build_vector_store,
    extract_pages_from_bytes,
    generate_flashcards,
    generate_quiz,
    load_embedding_model,
    summarize_document,
)

st.set_page_config(page_title="Study Assistant", page_icon="📚", layout="wide")
st.title("📚 AI Study Assistant")
st.caption("Upload a PDF, then chat with it, summarise it, and test yourself.")


# Load the embedding model only once (not on every click)
@st.cache_resource
def get_model():
    return load_embedding_model()


model = get_model()

# ---------- Session state (remembers things between reruns) ----------
defaults = {
    "messages": [],
    "collection": None,
    "doc_name": None,
    "pages": [],
    "chunks": [],
    "summary": None,
    "quiz": None,
    "quiz_id": 0,
    "quiz_submitted": False,
    "cards": None,
    "card_i": 0,
    "card_back": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_document_state():
    """Clear everything that belongs to the previous document."""
    st.session_state.messages = []
    st.session_state.summary = None
    st.session_state.quiz = None
    st.session_state.quiz_submitted = False
    st.session_state.cards = None
    st.session_state.card_i = 0
    st.session_state.card_back = False


def show_sources(sources):
    with st.expander("📄 Sources used"):
        for s in sources:
            st.markdown(f"**Page {s['page']}**")
            st.write(s["text"][:300] + "...")


# =====================================================================
# Sidebar: upload
# =====================================================================
with st.sidebar:
    st.header("Your document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded is not None and uploaded.name != st.session_state.doc_name:
        with st.spinner("Reading and indexing your document..."):
            pages = extract_pages_from_bytes(uploaded.getvalue())
            if not pages:
                st.error("No text found. This may be a scanned PDF (images only).")
            else:
                chunks = build_chunks(pages)
                reset_document_state()
                st.session_state.pages = pages
                st.session_state.chunks = chunks
                st.session_state.collection = build_vector_store(chunks, model)
                st.session_state.doc_name = uploaded.name
                st.success(f"Ready: {len(pages)} pages, {len(chunks)} chunks")

    if st.session_state.doc_name:
        st.write(f"Current document: **{st.session_state.doc_name}**")

# =====================================================================
# Main area
# =====================================================================
if st.session_state.collection is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

tab_chat, tab_summary, tab_quiz, tab_cards = st.tabs(
    ["💬 Chat", "📝 Summary", "🧠 Quiz", "🃏 Flashcards"]
)

# ---------------------------------------------------------------------
# Tab 1: Chat (with memory)
# ---------------------------------------------------------------------
with tab_chat:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"])

    question = st.chat_input("Ask a question about your document")
    if question:
        # earlier messages = the memory used for follow-up questions
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(
                    question, st.session_state.collection, model, history
                )
            st.markdown(answer)
            show_sources(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

# ---------------------------------------------------------------------
# Tab 2: Summary
# ---------------------------------------------------------------------
with tab_summary:
    style_label = st.radio(
        "Summary style",
        ["Short (key points)", "Detailed (by topic)"],
        horizontal=True,
    )
    if st.button("Generate summary"):
        style = "short" if style_label.startswith("Short") else "detailed"
        with st.spinner("Summarising... long documents take a little while"):
            try:
                st.session_state.summary = summarize_document(
                    st.session_state.pages, style
                )
            except Exception as e:
                st.error(f"Could not create the summary. Please try again. ({e})")

    if st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button(
            "Download summary",
            st.session_state.summary,
            file_name="summary.txt",
        )

# ---------------------------------------------------------------------
# Tab 3: Quiz
# ---------------------------------------------------------------------
with tab_quiz:
    n_questions = st.slider("Number of questions", 3, 10, 5)
    quiz_topic = st.text_input(
        "Topic (optional, leave empty to cover the whole document)",
        key="quiz_topic",
    )
    if st.button("Generate quiz"):
        with st.spinner("Creating your quiz..."):
            try:
                st.session_state.quiz = generate_quiz(
                    st.session_state.chunks,
                    st.session_state.collection,
                    model,
                    n_questions,
                    quiz_topic,
                )
                st.session_state.quiz_id += 1
                st.session_state.quiz_submitted = False
            except Exception as e:
                st.error(f"Could not create the quiz. Please try again. ({e})")

    quiz = st.session_state.quiz
    if quiz:
        qid = st.session_state.quiz_id
        with st.form(f"quiz_form_{qid}"):
            for i, q in enumerate(quiz):
                st.markdown(f"**Q{i + 1}. {q['question']}**")
                st.radio(
                    "Choose one",
                    q["options"],
                    index=None,
                    key=f"quiz_{qid}_{i}",
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit answers")
        if submitted:
            st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            results, score = [], 0
            for i, q in enumerate(quiz):
                chosen = st.session_state.get(f"quiz_{qid}_{i}")
                correct = q["options"][q["answer_index"]]
                is_right = chosen == correct
                score += int(is_right)
                results.append((i, q, chosen, correct, is_right))

            st.subheader(f"Your score: {score} / {len(quiz)}")
            for i, q, chosen, correct, is_right in results:
                if is_right:
                    st.success(f"Q{i + 1}: Correct. {correct}")
                else:
                    shown = chosen if chosen else "No answer"
                    st.error(f"Q{i + 1}: Your answer: {shown}. Correct: {correct}")
                st.caption(f"{q['explanation']} (Page {q['page']})")

# ---------------------------------------------------------------------
# Tab 4: Flashcards
# ---------------------------------------------------------------------
with tab_cards:
    n_cards = st.slider("Number of cards", 5, 15, 8, key="n_cards")
    card_topic = st.text_input(
        "Topic (optional, leave empty to cover the whole document)",
        key="card_topic",
    )
    if st.button("Generate flashcards"):
        with st.spinner("Creating flashcards..."):
            try:
                st.session_state.cards = generate_flashcards(
                    st.session_state.chunks,
                    st.session_state.collection,
                    model,
                    n_cards,
                    card_topic,
                )
                st.session_state.card_i = 0
                st.session_state.card_back = False
            except Exception as e:
                st.error(f"Could not create flashcards. Please try again. ({e})")

    cards = st.session_state.cards
    if cards:
        i = st.session_state.card_i
        card = cards[i]
        st.caption(f"Card {i + 1} of {len(cards)}")
        with st.container(border=True):
            if st.session_state.card_back:
                st.markdown("**Answer**")
                st.write(card["back"])
            else:
                st.markdown("**Question**")
                st.subheader(card["front"])

        col_prev, col_flip, col_next = st.columns(3)
        if col_prev.button("⬅ Previous", disabled=(i == 0)):
            st.session_state.card_i -= 1
            st.session_state.card_back = False
            st.rerun()
        if col_flip.button("🔄 Flip"):
            st.session_state.card_back = not st.session_state.card_back
            st.rerun()
        if col_next.button("Next ➡", disabled=(i == len(cards) - 1)):
            st.session_state.card_i += 1
            st.session_state.card_back = False
            st.rerun()
