# LearnDocs – AI-Powered Learning Assistant

Chat with your PDF study material using Retrieval-Augmented Generation (RAG).
Upload a PDF, then ask questions (with page citations), generate short or
detailed summaries, take quizzes and revise with flashcards.

## Tech stack
Python, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2), ChromaDB,
NVIDIA-hosted LLM (OpenAI-compatible API), Streamlit.

## Run locally
```
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
Create a `.env` file containing:
```
NVIDIA_API_KEY=your_key_here
```
Then run:
```
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Add `NVIDIA_API_KEY = "your_key_here"` under the app's Secrets setting.
Never commit the `.env` file or your key.

## Files
- `app.py` – web interface
- `rag_engine.py` – all AI logic (extraction, chunking, embeddings, retrieval, LLM calls)
