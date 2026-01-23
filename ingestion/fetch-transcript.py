import json
import os
import time
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

VideoFile = "data/videos.json"
OUTPUT_DIR = "data/transcript"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def fetch_transcript(video_id):
    try:
        api=YouTubeTranscriptApi()
        raw_transcript=api.fetch(video_id)
        transcript = []
        for item in raw_transcript:
            transcript.append({
                "text": item.text,
                "start": float(item.start),
                "duration": float(item.duration)
            })
        return transcript
    except TranscriptsDisabled:
        print(f"[Skipped] Transcript disabled for {video_id}")
    except NoTranscriptFound:
        print(f"[Skipped] No transcript found for {video_id}")
    except Exception as e:
        print(f"[ERROR] {video_id}: {e}")
    return None

def main():
    with open(VideoFile,'r',encoding="utf-8") as f:
        videos=json.load(f)
    
    for video in videos:
        video_id=video["video_id"]
        print(f"Fetching transcript for {video_id}")

        transcript=fetch_transcript(video_id)
        if transcript is None:
            continue

        output = {
            "video_id": video_id,
            "course": video["course"],
            "section": video["section"],
            "video_title": video["video_title"],
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "transcript": transcript
        }

        output_path = os.path.join(OUTPUT_DIR, f"{video_id}.json")
        with open(output_path, "w", encoding="utf-8") as out:
            json.dump(output, out, indent=2)

        print(f"[SAVED] {output_path}")
        time.sleep(2)

if __name__ == "__main__":
    main()