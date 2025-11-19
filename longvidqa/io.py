from pathlib import Path
import shutil
import ffmpeg
from yt_dlp import YoutubeDL
import subprocess

def ensure_workdir(workdir: Path):
    workdir.mkdir(parents=True, exist_ok=True)
    frames_dir = workdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    return frames_dir

def download_youtube(url: str, out_path: Path):
    """Download a YouTube video to out_path.mp4."""
    ydl_opts = {
        "outtmpl": str(out_path.with_suffix(".%(ext)s")),
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        src = Path(info.get("_filename", out_path.with_suffix(".mp4")))
        if src.exists():
            shutil.move(str(src), str(out_path))
        else:
            raise FileNotFoundError("Download failed.")

def transcode_to_mp4(src: Path, dst: Path, fps=30):
    if dst.exists():
        dst.unlink()
    (
        ffmpeg
        .input(str(src))
        .output(str(dst), vcodec="libx264", preset="veryfast", crf=23, r=fps, acodec="aac")
        .overwrite_output()
        .run(quiet=True)
    )

def extract_audio(src: Path, dst: Path, sr=16000):
    if dst.exists():
        dst.unlink()
    (
        ffmpeg
        .input(str(src))
        .output(str(dst), acodec="pcm_s16le", ac=1, ar=sr)
        .overwrite_output()
        .run(quiet=True)
    )

def extract_center_frame(video_path: Path, start: float, end: float, out_path: Path):
    """Extract a center frame between [start, end] into out_path PNG."""
    mid = (start + end) / 2.0
    try:
        (
            ffmpeg
            .input(str(video_path), ss=float(mid))
            .output(str(out_path), vframes=1, format="image2", vcodec="png")
            .overwrite_output()
            .run(quiet=True)
        )
        return out_path if out_path.exists() else None
    except ffmpeg.Error:
        return None

def build_highlight_ffmpeg(spans, video_mp4: Path, out_path: Path, with_audio: bool = True):
    """Low-level helper to concatenate spans via ffmpeg."""
    if out_path.exists():
        out_path.unlink()

    def run_concat(with_audio_flag=True):
        inputs = []
        filters = []
        for i, (st, en) in enumerate(spans):
            inputs += ["-ss", f"{st}", "-to", f"{en}", "-i", str(video_mp4)]
            if with_audio_flag:
                filters.append(f"[{i}:v]")
                filters.append(f"[{i}:a]")
        if with_audio_flag:
            filter_str = "".join(filters) + f"concat=n={len(spans)}:v=1:a=1[outv][outa]"
            cmd = [
                "ffmpeg", "-y", *inputs,
                "-filter_complex", filter_str,
                "-map", "[outv]", "-map", "[outa]", str(out_path)
            ]
        else:
            vtags = "".join([f"[{i}:v]" for i in range(len(spans))])
            filter_str = vtags + f"concat=n={len(spans)}:v=1:a=0[outv]"
            cmd = [
                "ffmpeg", "-y", *inputs,
                "-filter_complex", filter_str,
                "-map", "[outv]", str(out_path)
            ]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    r = run_concat(with_audio_flag=with_audio)
    if r.returncode != 0:
        r = run_concat(with_audio_flag=False)
        if r.returncode != 0:
            raise RuntimeError("FFmpeg concat failed.")
    return out_path
