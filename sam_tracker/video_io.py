"""Read and write video through ffmpeg pipes. Works for rotated phone clips, variable frame rate and any size.

Times are seconds from the start of the video, as a video player shows them. The frame at time t is the one a player
has on screen at t. Memory use does not depend on the video length: frames are streamed one by one.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

PRE_ROLL = 2.0        # seconds decoded before the asked start, to know which frame is on screen at the start
STREAM_PRE_ROLL = 20.0    # the same for camcorder files (.mts, .mpg): there ffmpeg can only jump to a full picture
#                           AFTER the asked time, and these may be 10 seconds apart
LATE = 0.003          # a frame up to this late still counts as on screen (some files round times to 1 ms)


@dataclass
class VideoInfo:
    path: str
    width: int            # as displayed: rotation and pixel shape applied (same as videoWidth in a browser)
    height: int
    fps: float            # average frame rate (variable-frame-rate phones: the mean)
    duration: float       # seconds
    stored_width: int = 0   # what OpenCV returns: rotation applied, pixel shape NOT applied. Differs from width only
    stored_height: int = 0  # for camcorder files with non-square pixels (e.g. 1440x1080 shown as 1920x1080)
    stream: int = 0         # index of the video stream in the file
    start: float = 0.0      # time stamp in the file that a player shows as 0. Camcorder files often start at 1.4 or later
    pre_roll: float = PRE_ROLL


def clock(t: float) -> str:
    """'42 s' below 100 seconds, then minutes and seconds as a video player shows them: '12:05'."""
    t = round(t)
    return f"{t} s" if t < 100 else f"{t // 60}:{t % 60:02d}" if t < 3600 else f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def _ratio(text, default=0.0) -> float:
    """'30000/1001' or '4:3' -> number."""
    try:
        a, _, b = str(text).replace(":", "/").partition("/")
        return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        return default


def _ffprobe(path, *args) -> str:
    r = subprocess.run(["ffprobe", "-v", "error", *args, str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"Cannot read the video {path}: {r.stderr.strip()[-300:] or 'unknown error'}")
    return r.stdout


def _video_stream(path) -> tuple[dict, dict]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    meta = json.loads(_ffprobe(path, "-show_streams", "-show_format", "-of", "json"))
    for s in meta.get("streams", []):
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic"):
            return s, meta.get("format", {})
    raise ValueError(f"No video picture found in {path}")


def _duration(path, stream, fmt) -> tuple[float, int | None]:
    for d in (stream, fmt):
        if _ratio(d.get("duration")) > 0:
            return _ratio(d["duration"]), None
    # browser recordings (webm) often carry no length: read the packet times instead
    out = _ffprobe(path, "-select_streams", str(stream["index"]), "-show_entries", "packet=pts_time", "-of", "csv=p=0")
    ts = [float(x.strip(",")) for x in out.split() if x.strip(",") not in ("", "N/A")]
    if not ts:
        raise ValueError(f"Cannot find the length of {path}")
    span = max(ts) - min(ts)
    return span + (span / (len(ts) - 1) if len(ts) > 1 else 0.04), len(ts)


def probe(path) -> VideoInfo:
    s, fmt = _video_stream(path)
    w, h = int(s["width"]), int(s["height"])
    rot = next((d["rotation"] for d in s.get("side_data_list", []) if "rotation" in d),
               s.get("tags", {}).get("rotate", 0))
    sar = _ratio(s.get("sample_aspect_ratio"), 1.0)
    dw, dh = (w, h) if sar <= 0 or abs(sar - 1) < 0.01 else (round(w * sar), h) if sar > 1 else (w, round(h / sar))
    if round(float(rot) / 90) % 2:
        w, h, dw, dh = h, w, dh, dw
    duration, count = _duration(path, s, fmt)
    fps = count / duration if count else _ratio(s.get("avg_frame_rate")) or _ratio(s.get("r_frame_rate")) or 25.0
    kind = set(str(fmt.get("format_name")).split(","))
    return VideoInfo(str(path), dw, dh, float(fps), float(duration), w, h, int(s["index"]), _ratio(fmt.get("start_time")),
                     STREAM_PRE_ROLL if kind & {"mpegts", "mpeg"} else PRE_ROLL)


def fit(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    """Size with the longest side at most max_side, same shape."""
    k = min(1.0, max_side / max(width, height)) if max_side else 1.0
    return max(1, round(width * k)), max(1, round(height * k))


def _read_into(pipe, buf) -> bool:
    view, got = memoryview(buf).cast("B"), 0
    while got < len(view):
        n = pipe.readinto(view[got:])
        if not n:
            return False
        got += n
    return True


def iter_frames(path, t0: float = 0.0, t1: float | None = None, fps: float | None = None, max_side: int | None = None,
                keyframes_only: bool = False) -> Iterator[tuple[float, np.ndarray]]:
    """Yields (t, RGB picture) at t0, t0 + 1/fps, ... below t1 (or the end of the video). Each picture is a new array.
    keyframes_only: much faster and less exact in time; each picture is the last full picture stored before t."""
    info = probe(path)
    fps, t0 = float(fps or info.fps), max(0.0, float(t0))
    t1 = info.duration if t1 is None else min(float(t1), info.duration)
    n = math.ceil((t1 - t0) * fps - 1e-6)
    if n <= 0:
        return
    w, h = fit(info.width, info.height, max_side)
    start = max(0.0, t0 - info.pre_roll)
    # copyts and the first setpts: count from the start of the file ourselves. After a jump, some versions of ffmpeg
    # forget to take off the first time stamp of a camcorder file, and every picture comes 1.4 seconds too early.
    # setpts=N: number the pictures from 0, or ffmpeg may add a copy of the first one to fill the time before t0
    vf = (f"setpts=PTS-({info.start + LATE:.6f})/TB,fps=fps={fps:.6f}:start_time={t0:.6f}:round=up,setpts=N,"
          f"scale={w}:{h}:flags={'area' if w < info.width else 'bicubic'},setsar=1")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", *(["-skip_frame", "nokey"] if keyframes_only else []),
           "-copyts", "-ss", f"{start:.6f}", "-i", str(path), "-map", f"0:{info.stream}", "-vf", vf,
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        k = 0
        try:
            while k < n:
                img = np.empty((h, w, 3), np.uint8)
                if not _read_into(proc.stdout, img):
                    break
                yield t0 + k / fps, img
                k += 1
            if k == 0 and proc.wait() != 0:
                err.seek(0)
                raise RuntimeError(f"ffmpeg could not read {path}: {err.read().decode(errors='replace')[-500:]}")
        finally:
            proc.kill()
            proc.stdout.close()
            proc.wait()


def read_frame(path, t: float, max_side: int | None = None) -> np.ndarray | None:
    """The picture on screen at time t (None past the end)."""
    return next((img for _, img in iter_frames(path, t, t + 0.5, 1.0, max_side)), None)


def write_video(path, frames_iter, fps: float, size: tuple[int, int] | None = None) -> Path:
    """Writes RGB pictures as an H.264 mp4 that plays everywhere. size = (width, height); default: the first picture's.
    Odd sizes get one extra black row or column, because H.264 needs even sizes."""
    proc, n = None, 0
    with tempfile.TemporaryFile() as err:
        try:
            for img in frames_iter:
                if proc is None:
                    size = tuple(size or img.shape[1::-1])
                    proc = subprocess.Popen(
                        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                         f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE, stderr=err)
                if img.shape != (size[1], size[0], 3) or img.dtype != np.uint8:
                    raise ValueError(f"frame {n} is {img.shape} {img.dtype}, expected {(size[1], size[0], 3)} uint8")
                proc.stdin.write(np.ascontiguousarray(img))
                n += 1
            if proc is None:
                raise ValueError(f"No pictures to write to {path}")
            proc.stdin.close()
            ok = proc.wait() == 0
        except BrokenPipeError:
            ok = False
        finally:
            if proc is not None and proc.poll() is None:   # stopped half way: do not leave ffmpeg waiting
                proc.kill()
                proc.wait()
        if not ok:
            err.seek(0)
            raise RuntimeError(f"ffmpeg could not write {path}: {err.read().decode(errors='replace')[-500:]}")
    return Path(path)
