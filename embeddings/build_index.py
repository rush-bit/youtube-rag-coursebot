import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os

CHUNKS_FILE = "data/chunks/chunks.json"
OUTPUT_DIR = "embeddings"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading chunks...")

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [chunk["text"] for chunk in chunks]

print(f"Total chunks: {len(texts)}")

print("Loading embedding model... ")
model= SentenceTransformer("all-MiniLM-L6-v2")

print("Creating embeddings.. ")
embeddings=model.encode(texts,show_progress_bar=True)

embeddings = np.array(embeddings).astype("float32")
dimension = embeddings.shape[1]

print("Building FAISS index...")
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index
faiss.write_index(index, os.path.join(OUTPUT_DIR, "course.index"))

# Save metadata mapping
with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)

print("Index built successfully!")
print(f"Stored {len(chunks)} vectors.")