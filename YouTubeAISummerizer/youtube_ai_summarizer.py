import os
import yt_dlp
import whisper
from transformers import pipeline

# Step 1: Get YouTube video link
url = input("Enter YouTube video URL: ")

# Step 2: Download audio using yt-dlp
print("Downloading audio...")
output_path = "audio.mp3"

ydl_opts = {
    'format': 'bestaudio/best',
    'outtmpl': 'temp_audio.%(ext)s',
    'quiet': True,
    'noplaylist': True,
    'postprocessors': [{
        'key': 'FFmpegExtractAudio',
        'preferredcodec': 'mp3',
        'preferredquality': '192',
    }],
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info_dict = ydl.extract_info(url, download=True)
    title = info_dict.get("title", "YouTube_Lecture")
    output_path = ydl.prepare_filename(info_dict)
    if not output_path.endswith(".mp3"):
        output_path = output_path.rsplit(".", 1)[0] + ".mp3"

print(f"Audio downloaded successfully: {output_path}")

# Step 3: Transcribe audio to text using Whisper
print("Transcribing audio to text (this may take a few minutes)...")
model = whisper.load_model("tiny")
result = model.transcribe(output_path)
transcript = result["text"]

# Step 4: Summarize text using a transformer model
print("Summarizing lecture content...")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
summary = summarizer(transcript, max_length=180, min_length=60, do_sample=False)[0]['summary_text']

# Step 5: Save transcript and summary to text files
transcript_file = f"{title}_transcript.txt"
summary_file = f"{title}_summary.txt"

with open(transcript_file, "w", encoding="utf-8") as f:
    f.write(transcript)

with open(summary_file, "w", encoding="utf-8") as f:
    f.write(summary)

# Step 6: Display result
print("\n✅ SUMMARY:")
print(summary)
print(f"\n📄 Transcript saved as: {transcript_file}")
print(f"📝 Summary saved as: {summary_file}")
