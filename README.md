#  Course RAG Assistant

A fully local **Retrieval-Augmented Generation (RAG)** system that helps users find **where specific topics are taught in an online course** by querying YouTube video transcripts.

The system retrieves relevant video segments using semantic search and generates grounded answers using a local LLM (Ollama).

---

##  Features

- Semantic search over course content
- Retrieval using FAISS vector database
- Local LLM (Ollama + LLaMA)
- Timestamped video grounding
- Clickable YouTube links
- Web UI (Streamlit)
- Fully offline, no API keys required

---

##  How It Works (Architecture)
```text
User Query
↓
Embedding (MiniLM)
↓
FAISS Vector Search
↓
Relevant Transcript Chunks
↓
Local LLM (Ollama)
↓
Grounded Answer + Video Links
```

---

##  Project Structure

```text
youtube-course-rag/
│
├── data/
│ ├── videos.json # Source dataset
│
├── ingestion/
│ ├── fetch_transcripts.py
│ ├── chunk_transcripts.py
│
├── embeddings/
│ ├── build_index.py
│
├── app/
│ ├── search.py
│ ├── local_chatbot.py
│ ├── gradio_ui.py
│
├── streamlit_rag_ui.py
├── requirements.txt
└── README.md
```
---

##  Dataset

The system uses **publicly available YouTube course videos** from:

**Front End Developer Learning Path**

For each video:
- Transcript is fetched
- Chunked into semantic segments
- Embedded and stored in FAISS

No paid or restricted content is used.

---
