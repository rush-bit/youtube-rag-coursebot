import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "embeddings/course.index"
META_PATH = "embeddings/metadata.json"

print("Loading FAISS index... ")
index = faiss.read_index(INDEX_PATH)

print("Loading metadata...")
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

def search(query, top_k=5):
    query_vector = model.encode([query]).astype("float32")

    distances, indices = index.search(query_vector,top_k)
    
    results=[]

    for idx in indices[0]:
        chunk=metadata[idx]
        result = {
            "section": chunk["metadata"]["section"],
            "video_title": chunk["metadata"]["video_title"],
            "video_url": chunk["metadata"]["video_url"]
            + f"&t={int(chunk['metadata']['start_time'])}",
            "text_snippet": chunk["text"][:300] + "..."
        }

        results.append(result)

    return results

if __name__ == "__main__":
    while True:
        query = input("\nEnter query (or 'exit'): ")

        if query.lower() == "exit":
            break

        print("\nSearching...\n")

        results = search(query)

        for i, r in enumerate(results, 1):
            print(f"Result {i}")
            print("Section:", r["section"])
            print("Video:", r["video_title"])
            print("Link:", r["video_url"])
            print("Snippet:", r["text_snippet"])
            print("-" * 60)
