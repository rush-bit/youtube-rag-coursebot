import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

INDEX_PATH = "embeddings/course.index"
META_PATH = "embeddings/metadata.json"

print("Loading index...")
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_context(query, top_k=5):
    query_vector=model.encode([query]).astype("float32")
    distances,indices = index.search(query_vector,top_k)

    contexts=[]
    for idx in indices[0]:
        chunk=metadata[idx]
        contexts.append(
            f"""
            Video Title: {chunk['metadata']['video_title']}
            Section: {chunk['metadata']['section']}
            Timestamp: {int(chunk['metadata']['start_time'])}
            Content: {chunk['text']}
            """
        )
    return "\n".join(contexts)

def ask_llm(query,context):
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
            """
    
    response = ollama.chat(
                model="llama3",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

    return response["message"]["content"]

if __name__ == "__main__":
    while True:
        query = input("\nAsk your question (or 'exit'): ")
        if query.lower() == "exit":
            break

        context = retrieve_context(query)
        answer = ask_llm(query, context)

        print("\n--- Answer ---\n")
        print(answer)
        print("\n----------------\n")