from yt_dlp import YoutubeDL
import unicodedata
import re
import os


def to_kebab_case(name: str) -> str:
    """
    Converts a string to kebab-case.
    This involves lowercasing, replacing spaces and special characters with hyphens,
    and normalizing unicode characters.
    """
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^a-zA-Z0-9\s-]", "", name).strip().lower()
    name = re.sub(r"\s+", "-", name)
    name = re.sub(r"-+", "-", name)
    return name

def download_youtube_video(video_url, output_path=None):
    if output_path is None:
        output_path = "temp/%(title)s.%(ext)s"

    ydl_opts = {
        "format": "bestaudio/best",
        "noplaylist": True,  # force single video behavior
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",  # container
                "preferredquality": "0",
            }
        ],
        # technically should be this by default but i'd rather not deal w/ whisper dying over a quality setting
        "postprocessor_args": ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"],
    }

    # get video info first to extract title for kebab case filename
    if output_path == "temp/%(title)s.%(ext)s":
        with YoutubeDL({"quiet": True}) as ydl_info:
            info = ydl_info.extract_info(video_url, download=False)
            title = info.get("title", "video")
            kebab_title = to_kebab_case(title)
            ydl_opts["outtmpl"] = f"temp/{kebab_title}.%(ext)s"

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])


def download_youtube_audio_for_stems(video_url, output_path=None):
    """
    Downloads YouTube video audio suitable for stem separation.
    Downloads as stereo WAV at 44.1kHz (or higher if available).
    Returns the path to the downloaded audio file.
    """
    # Ensure temp directory exists
    os.makedirs("temp", exist_ok=True)
    
    if output_path is None:
        output_path = "temp/%(title)s.%(ext)s"

    ydl_opts = {
        "format": "bestaudio/best",
        "noplaylist": True,  # force single video behavior
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",  # container
                "preferredquality": "0",
            }
        ],
        # For stem separation, we want stereo audio at 44.1kHz or higher
        "postprocessor_args": ["-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le"],
    }

    # Get video info first to extract title for kebab case filename
    with YoutubeDL({"quiet": True}) as ydl_info:
        info = ydl_info.extract_info(video_url, download=False)
        title = info.get("title", "video")
        kebab_title = to_kebab_case(title)
        ydl_opts["outtmpl"] = f"temp/{kebab_title}.%(ext)s"
        final_path = f"temp/{kebab_title}.wav"

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])
    
    return final_path