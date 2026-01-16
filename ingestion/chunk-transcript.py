import os
import json

TRANSCRIPTS_DIR = "data/transcript"
OUTPUT_DIR = "data/chunks"

CHUNK_SIZE=200
OVERLAP=40

os.makedirs(OUTPUT_DIR,exist_ok=True)

def chunk_words(words,chunk_size,overlap):
    chunks=[]
    start=0
    
    while start<len(words):
        end=start+chunk_size
        chunk=words[start:end]
        chunks.append((start,end,chunk))
        start+=chunk_size-overlap

    return chunks

def process_transcript(file_path):
    with open(file_path,'r',encoding='utf-8') as f:
        data=json.load(f)

    transcript=data['transcript']

    words=[]
    word_timestamps=[]

    for item in transcript:
        item_words = item["text"].split()
        words.extend(item_words)
        word_timestamps.extend([item["start"]] * len(item_words))

    chunks = chunk_words(words, CHUNK_SIZE, OVERLAP)

    chunked_docs = []

    for idx, (start, end, chunk_words_list) in enumerate(chunks):
        chunk_text = " ".join(chunk_words_list)
        chunk_start_time = word_timestamps[start]

        chunked_docs.append({
            "id": f"{data['video_id']}_chunk_{idx}",
            "text": chunk_text,
            "metadata": {
                "course": data["course"],
                "section": data["section"],
                "video_id": data["video_id"],
                "video_title": data["video_title"],
                "video_url": data["url"],
                "start_time": chunk_start_time
            }
        })
    return chunked_docs

def main():
    all_chunks = []

    for file_name in os.listdir(TRANSCRIPTS_DIR):
        if not file_name.endswith(".json"):
            continue

        print(f"Processing {file_name}...")
        file_path = os.path.join(TRANSCRIPTS_DIR, file_name)
        chunks = process_transcript(file_path)
        all_chunks.extend(chunks)

    output_path = os.path.join(OUTPUT_DIR, "chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"[DONE] Saved {len(all_chunks)} chunks to {output_path}")

if __name__ == "__main__":
    main()