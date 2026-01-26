import streamlit as st
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

st.set_page_config(page_title="Course RAG Assistant", page_icon="🎓", layout="wide")

INDEX_PATH = "embeddings/course.index"
META_PATH = "embeddings/metadata.json"

@st.cache_resource
def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, metadata, model

index, metadata, model = load_index()

st.title("🎓 Course RAG Assistant")
st.write("Ask questions about the *Java Tutorials* and get timestamped video answers.")

query = st.text_input("Ask a question", placeholder="Where is for loops taught?")

TOP_K = st.slider("Number of retrieved chunks", 1, 6, 3)


def retrieve_context(query, top_k=3):
    query_vector = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vector, top_k)

    contexts = []
    sources = []

    for idx in indices[0]:
        chunk = metadata[idx]
        contexts.append(
            f"""
Video Title: {chunk['metadata']['video_title']}
Section: {chunk['metadata']['section']}
Timestamp: {int(chunk['metadata']['start_time'])}
Content: {chunk['text']}
"""
        )

        sources.append(chunk)

    return "\n".join(contexts), sources


def ask_llm(query, context):
    prompt = f"""
You are a course assistant.

Using ONLY the information from the context below,
answer the user's question.

Context:
{context}

User Question:
{query}

Your answer must include:
- Section
- Video title
- Short explanation
Keep it under 5 lines.
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


if st.button("Search") and query:
    with st.spinner("Retrieving context..."):
        context, sources = retrieve_context(query, TOP_K)

    with st.spinner("Generating answer..."):
        answer = ask_llm(query, context)

    st.subheader(" Answer")
    st.write(answer)

    st.subheader(" Source Videos")

    for src in sources:
        url = src["metadata"]["video_url"]
        ts = int(src["metadata"]["start_time"])
        clickable = f"{url}&t={ts}"

        st.markdown(f"**{src['metadata']['video_title']}**")
        st.markdown(f"Section: {src['metadata']['section']}")
        st.markdown(f"[▶ Watch at {ts}s]({clickable})")
        st.caption(src["text"][:200] + "...")
        st.divider()
