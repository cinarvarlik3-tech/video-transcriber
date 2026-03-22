import argparse
import os
import sys
import yt_dlp
import whisper
from pathlib import Path
from datetime import datetime


DOWNLOADS_DIR = Path("downloads")
TRANSCRIPTS_DIR = Path("transcripts")


def download_video(url: str) -> tuple[str, str]:
    """Download video and extract audio. Returns (video_id, audio_path)."""
    DOWNLOADS_DIR.mkdir(exist_ok=True)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(DOWNLOADS_DIR / "%(id)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info.get("id", "unknown")

    audio_path = DOWNLOADS_DIR / f"{video_id}.mp3"
    if not audio_path.exists():
        # Try finding any audio file with that ID
        matches = list(DOWNLOADS_DIR.glob(f"{video_id}.*"))
        if not matches:
            raise FileNotFoundError(f"Audio file not found for video ID: {video_id}")
        audio_path = matches[0]

    return video_id, str(audio_path)


def transcribe_audio(audio_path: str, model_name: str, language: str | None) -> dict:
    """Transcribe audio file using Whisper. Returns result dict."""
    print(f"Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name)

    options = {}
    if language:
        options["language"] = language

    print("Transcribing...")
    result = model.transcribe(audio_path, **options)
    return result


def save_transcript(video_id: str, url: str, result: dict, model_name: str) -> str:
    """Save transcript to a .txt file. Returns output path."""
    TRANSCRIPTS_DIR.mkdir(exist_ok=True)

    output_path = TRANSCRIPTS_DIR / f"{video_id}.txt"
    detected_language = result.get("language", "unknown")
    text = result.get("text", "").strip()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Video ID: {video_id}\n")
        f.write(f"URL: {url}\n")
        f.write(f"Language detected: {detected_language}\n")
        f.write(f"Transcribed with Whisper ({model_name} model)\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("-" * 40 + "\n\n")
        f.write(text + "\n")

    return str(output_path)


def cleanup(audio_path: str) -> None:
    """Remove temporary audio file."""
    try:
        os.remove(audio_path)
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe YouTube Shorts and Instagram Reels using Whisper."
    )
    parser.add_argument("url", help="YouTube Short or Instagram Reel URL")
    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model to use (default: base)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force language (e.g. 'tr' for Turkish, 'en' for English). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the downloaded audio file after transcription",
    )
    args = parser.parse_args()

    print(f"Downloading: {args.url}")
    try:
        video_id, audio_path = download_video(args.url)
    except Exception as e:
        print(f"Download failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Audio saved to: {audio_path}")

    try:
        result = transcribe_audio(audio_path, args.model, args.language)
    except Exception as e:
        print(f"Transcription failed: {e}", file=sys.stderr)
        if not args.keep_audio:
            cleanup(audio_path)
        sys.exit(1)

    output_path = save_transcript(video_id, args.url, result, args.model)
    print(f"\nTranscript saved to: {output_path}")

    if not args.keep_audio:
        cleanup(audio_path)


if __name__ == "__main__":
    main()
