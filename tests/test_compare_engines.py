#!/usr/bin/env python3
"""Tests for tools/compare_engines.py and the Colab notebook. Needs numpy, pandas, pillow and ffmpeg, no GPU.

  python3 tests/test_compare_engines.py                 # all tests (about 4 minutes)
  python3 tests/test_compare_engines.py notebook        # only tests with "notebook" in their name
  CLIPS=folder YOLOX=yolox_s.onnx OUT=folder python3 tests/test_compare_engines.py real     # on real videos

The trackers here are stand-ins that exist only in this file: they find drawn people by their color (or, on real
videos, chain YOLOX boxes) and make planted mistakes. So this checks the comparison around the trackers, NOT the
trackers. SAM 3, SAM 2.1 and run_classroom.py are never started here.
"""
import atexit
import importlib.metadata
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import compare_engines as ce  # noqa: E402
from sam_tracker.engines import EngineError, EngineResult  # noqa: E402
from sam_tracker.table import load_labels, load_table  # noqa: E402
from sam_tracker.video_io import fit, iter_frames, probe, read_frame, write_video  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="compare_test_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
COLORS = np.array([(230, 30, 30), (30, 200, 40), (40, 70, 240), (240, 220, 20), (220, 40, 220), (20, 210, 220)])


# ------------------------------------------------------------------ a drawn classroom: 5 seated, 1 walks past them
def place(p, t, w, h):
    """Head middle of person p and the size of the head."""
    s = 0.075 * max(w, h)
    if p < 5:
        return w * (0.12 + 0.19 * p), h * (0.42 + 0.06 * (p % 2)), s
    x = np.interp(t % 40, [0, 11, 21, 29, 37, 40], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]) * 1.4 - 0.2       # walks to and fro
    return w * x, h * 0.36, s


def draw_room(path, seconds, w=640, h=360, fps=12, extra=()):
    rng = np.random.default_rng(1)
    wall = Image.fromarray(rng.integers(70, 180, (h // 8, w // 8, 1), np.uint8).repeat(3, 2)).resize((w, h), 0)

    def pictures():
        for k in range(round(seconds * fps)):
            img = wall.copy()
            d = ImageDraw.Draw(img)
            for p in (5, 0, 1, 2, 3, 4):
                x, y, s = place(p, k / fps, w, h)
                d.rectangle((x - s, y + 0.5 * s, x + s, y + 3 * s), fill=tuple(COLORS[p]))
                d.ellipse((x - s / 2, y - 0.6 * s, x + s / 2, y + 0.6 * s), fill=tuple(COLORS[p]))
            yield np.asarray(img)
    write_video(path, pictures(), fps)
    if extra:                                # e.g. rotation, another container
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), *map(str, extra)], check=True)
        path.unlink()


def truth_for(times, w=640, h=360, people=range(5)):
    rows = [(t, f"P{p + 1}", *np.round(place(p, t, w, h)[:2], 1), "visible") for t in times for p in people]
    return pd.DataFrame(rows, columns=["t", "person", "x", "y", "state"])


def find_drawn(img):
    """Which person each pixel shows: 1 to 6, 0 = nobody."""
    img = img.astype(int)
    d = np.abs(img[:, :, None] - COLORS[None, None]).sum(3)
    return np.where((d.min(2) < 110) & (np.ptp(img, 2) > 90), d.argmin(2) + 1, 0)


def boxes_of(m, sx=1.0, sy=1.0):
    for k in np.unique(m[m > 0]):
        ys, xs = np.nonzero(m == k)
        if len(ys) > 0.0008 * m.size:
            yield int(k), xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy, len(ys) * sx * sy


# ------------------------------------------------------------------ stand-ins for the trackers and the person finder
def note_run(name, video, t0):
    with open(os.environ["RUNS"], "a") as f:
        f.write(f"{name} {Path(video).stem} {t0:g}\n")


def runs():
    path = Path(os.environ["RUNS"])
    out = path.read_text().splitlines() if path.is_file() else []
    path.unlink(missing_ok=True)
    return out


class Finder:
    def __init__(self, conf=0.4):
        pass

    def __call__(self, rgb):
        return np.array([(*b[:4], 0.9) for _, *b in boxes_of(find_drawn(rgb))]).reshape(-1, 5)


class Drawn:
    """name "sam3": right numbers and label maps, plus a second number on P2. "current": boxes only; P1 and P2 trade
    numbers half way and P4 gets a new one. "sam2": like sam3 without the double, but it fails where told to."""

    def __init__(self, name):
        self.name = name

    def run(self, video, info, t0, t1, fps=10, prompt="person", on_progress=None):
        asked = self.name == "current" and t0 == 0 and fps == 2           # only the question for its earlier numbers
        if not asked:
            note_run(self.name, video, t0)
        stem = Path(video).stem
        if self.name == "sam2" and stem == "upright":
            raise RuntimeError("made-up trouble with tensors")
        if self.name == "sam2" and stem == "Class A" and t0 > 20:
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(float(os.environ.get("SLOW", 0)))
        rows, labels, start, half = [], {}, time.time(), 1e9 if asked else (t0 + min(t1, info.duration)) / 2
        for k, (t, img) in enumerate(iter_frames(video, t0, t1, fps, 640)):
            m = find_drawn(img)
            for i, *b, area in boxes_of(m, info.width / m.shape[1], info.height / m.shape[0]):
                if self.name == "current":
                    i, area = {1: 2, 2: 1, 4: 40}.get(i, i) if t > half else i, np.nan
                rows.append((round(t, 3), k, i, *b, 0.9, area))
                if self.name == "sam3" and i == 2:
                    rows.append((round(t, 3), k, 77, b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1, 0.5, area * 0.95))
            if k % round(fps) == 0 and self.name != "current":
                labels[round(t, 3)] = m.astype(np.uint16)
            if on_progress:
                on_progress(k + 1, 100)
        sec = time.time() - start
        return EngineResult(pd.DataFrame(rows, columns="t frame id x1 y1 x2 y2 score area".split()), labels,
                            dict(seconds=round(sec, 2), frames=k + 1, frames_per_sec=round((k + 1) / sec, 2),
                                 peak_gpu_gb=None if self.name == "current" else 1.5, notes=["This is a stand-in."]))

    def close(self):
        pass


def stand_ins():
    ce.YoloPeople = Finder
    ce.MAKE = {n: (lambda folder, end, n=n: Drawn(n)) for n in ce.NAMES}
    ce.graphics_card = lambda: "Pretend card, 1.0 GB"
    os.environ.setdefault("RUNS", str(TMP / "runs.txt"))


def run(*args):
    """main() with its output"""
    out = io.StringIO()
    with redirect_stdout(out):          # what the separate processes print is not in here, but it is in log.txt
        code = ce.main([str(a) for a in args])
    return code, out.getvalue()


# ------------------------------------------------------------------ the whole way through
def make_videos(folder):
    folder.mkdir()
    draw_room(folder / "Class A.mp4", 40)
    draw_room(TMP / "side.mp4", 17, 480, 270, 25, ["-vf", "transpose=1", "-c:v", "libvpx-vp9", "-deadline", "realtime",
                                                  "-cpu-used", 8, folder / "upright.webm"])
    draw_room(folder / "tiny.mov", 0.6)
    (folder / "broken.mp4").write_bytes((folder / "Class A.mp4").read_bytes()[:5000])
    (folder / "._Class A.mp4").write_bytes(b"Mac leftovers")
    (folder / "notes.txt").write_text("not a video")
    # a second download in a browser gets " (1)" in its name; the older file has nonsense in it
    (folder / "Class A_truth.csv").write_text("t,person,x,y,state\n0,P1,1,1,visible\n")
    os.utime(folder / "Class A_truth.csv", (1, 1))
    truth_for([*range(10, 22), *range(30, 36)]).to_csv(folder / "Class A_truth (1).csv", index=False)


def test_full_comparison():
    stand_ins()
    videos, out = TMP / "videos", TMP / "out"
    make_videos(videos)
    code, text = run("--videos", videos, "--truth", videos, "--out", out)
    assert code == 0 and "contains pictures of the people" in text and str(out / "all_results.zip") in text, text
    first = runs()
    data, words = json.loads((out / "results.json").read_text()), (out / "results.md").read_text()
    v = {x["name"]: x for x in data["videos"]}
    assert sorted(v) == ["Class A.mp4", "broken.mp4", "tiny.mov", "upright.webm"], sorted(v)
    assert "could not be opened" in v["broken.mp4"]["problem"] and "could not be opened" in words

    # the marked parts are used, and the planted mistakes are counted
    a = v["Class A.mp4"]
    assert [(p["t0"], p["t1"]) for p in a["parts"]] == [(10, 22), (30, 36)]
    assert "You marked people" in a["parts"][0]["reason"]
    assert a["camera"]["moving"] is False
    for p in a["parts"]:
        now, best = p["trackers"]["current"], p["trackers"]["sam3"]
        o = now["score"]["overall"]
        assert (o["people"], o["takes_other"], o["new_number"], o["extra_numbers"]) == (5, 2, 1, 1), o
        o = best["score"]["overall"]
        assert (o["swaps"], o["extra_numbers"], o["double_boxes"]) == (0, 0, 0), o
        assert best["joined"] == 1 and best["numbers"] == 6 == best["people_at_once"], best
        assert now["numbers"] == 7 and now["joined"] == 0 and now["start_in_middle"] == 1, now
    assert a["totals"]["sam3"]["score"]["swaps"] == 0 and a["totals"]["current"]["score"]["swaps"] == 3
    assert "1 of 2 parts" in a["totals_note"]                               # SAM 2.1 has no result for part 2

    # one tracker is killed on part 2 of one video and fails on another video: the rest goes on
    assert a["parts"][0]["trackers"]["sam2"]["finished"] and not a["parts"][1]["trackers"]["sam2"]["finished"]
    assert "memory (RAM)" in a["parts"][1]["trackers"]["sam2"]["problem"]
    u = v["upright.webm"]
    assert (u["width"], u["height"]) == (270, 480) and len(u["parts"]) == 1
    t = u["parts"][0]["trackers"]
    assert "made-up trouble" in t["sam2"]["problem"] and t["sam3"]["finished"] and t["current"]["finished"]
    assert "made-up trouble" in words and "Traceback" not in words
    logged = (out / "log.txt").read_text()
    assert "RuntimeError: made-up trouble with tensors" in logged and "Cannot read the video" in logged
    assert v["tiny.mov"]["parts"][0]["trackers"]["sam2"]["numbers"] == 5, v["tiny.mov"]
    assert "\u2014" not in words + text and "scores" in words

    # files: tables and maps have the joined numbers, videos have the right size and length
    here = out / "Class_A" / "part1_10-22s"
    t = load_table(here / "sam3" / "sam3.csv")
    assert 77 not in set(t["id"]) and len(load_labels(here / "sam3" / "labels")) == 12
    i = probe(here / "side_by_side.mp4")
    assert 1900 < i.width <= 1920 and 1070 < i.height <= 1080 and i.fps == 10 and abs(i.duration - 12) < 0.11, i
    i = probe(out / "upright" / u["parts"][0]["folder"] / "side_by_side.mp4")
    assert 1200 < i.width < 1240 and i.height == 1080, i                    # two upright pictures: SAM 2.1 failed here
    with zipfile.ZipFile(out / "all_results.zip") as z:
        inside = z.namelist()
    for want in ("results.md", "results.json", "log.txt", "Class_A/part1_10-22s/side_by_side.mp4",
                 "Class_A/part1_10-22s/sam3/strips.jpg", "Class_A/part1_10-22s/current/current.csv"):
        assert f"comparison/{want}" in inside, want
    assert not [f for f in out.rglob("*") if ".part" in f.suffixes]

    # again: only what failed is tried again, and nothing else changes
    # (start_marking.csv is written again from the same table, so only its text has to stay the same)
    def files():
        return {f: (f.read_text(), f.name == "start_marking.csv" or f.stat().st_mtime_ns) for f in out.rglob("*.csv")}
    kept = files()
    code, text = run("--videos", videos, "--truth", videos, "--out", out)
    second = runs()
    starts = "Class A 10", "Class A 30", f"upright {u['parts'][0]['t0']:g}", "tiny 0"
    assert sorted(first) == sorted(f"{n} {x}" for n in ce.NAMES for x in starts), first
    assert sorted(second) == ["sam2 " + starts[1], "sam2 " + starts[2]], second
    assert text.count("already finished") == 7 and kept == files()
    # another number of pictures per second: everything is done again; small zip: the videos stay out of it
    code, text = run("--videos", videos / "tiny.mov", "--out", out, "--fps", 5, "--zip-mb", 0.01)
    assert len(runs()) == 3 and "left out" in text
    assert len(load_table(next(out.glob("tiny/part1*/sam3/sam3.csv")))["t"].unique()) == 3


def test_hints():
    """Counted by hand. 20 seconds at 10 pictures per second, picture 1000 x 600."""
    def seen(i, a, b, x, y=200, w=100, h=200):
        return pd.DataFrame(dict(t=np.round(np.arange(a, b, 0.1), 3), id=i, x1=x, y1=y, x2=x + w, y2=y + h))
    table = pd.concat([
        seen(1, 10, 30, 100), seen(2, 11.2, 30, 300),                      # there from the start, or nearly
        seen(3, 15, 30, 500),                                              # starts in the middle
        seen(4, 15, 30, 5), seen(5, 15, 30, 890), seen(6, 15, 30, 700, 500, 200, 99),  # from the left, right, below
        seen(7, 20, 20.5, 600), seen(8, 10, 10.4, 700), seen(9, 29.5, 30, 800),        # 7 is short, 8 and 9 are cut off
        seen(10, 21, 30, 400)])                                            # an old number of the current tracker
    info = types.SimpleNamespace(width=1000, height=600, duration=100)
    got = ce.hints(table, dict(t0=10, t1=30), info, 10, known=[10])
    assert got == dict(numbers=10, people_at_once=8, start_in_middle=3, under_1_second=1), got      # middle: 3, 7, 9


def test_marks_that_come_later():
    """First run without marks, then the user marks the parts it chose: scores without running a tracker again."""
    stand_ins()
    videos, out = TMP / "later", TMP / "later_out"
    videos.mkdir()
    draw_room(videos / "lesson.mp4", 40)
    args = ["--videos", videos, "--truth", videos, "--out", out, "--engines", "sam3,current", "--moments", 1]
    run(*args)
    assert len(runs()) == 4
    data, words = json.loads((out / "results.json").read_text()), (out / "results.md").read_text()
    parts = data["videos"][0]["parts"]
    assert len(parts) == 2 and "pass or lean" in parts[0]["reason"] and "calm" in parts[1]["reason"], parts
    assert "hints, not accuracy" in words and "score" not in data["totals"]["sam3"]
    start = load_table(out / "lesson" / "start_marking.csv")                # from the current tracker, both parts
    assert {p["part"] for p in parts for t in start["t"] if p["t0"] <= t < p["t1"]} == {1, 2}
    assert "start_marking.csv" in words
    t0 = int(np.ceil(parts[0]["t0"]))
    truth_for(range(t0, t0 + 10)).to_csv(videos / "lesson_truth.csv", index=False)
    run(*args)
    assert runs() == []
    data, words = json.loads((out / "results.json").read_text()), (out / "results.md").read_text()
    assert data["totals"]["current"]["score"]["swaps"] == 3 and data["totals"]["sam3"]["score"]["idf1"] > 0.9
    assert "Some people were marked by hand" in words and "somebody else had it before" in words
    (videos / "lesson_truth.csv").write_text("t;person;x;y;state\n1;P1;5;5;visible\n")            # saved by Excel
    code, text = run(*args)
    assert "cannot be used" in text and "hints, not accuracy" in (out / "results.md").read_text() and runs() == []
    truth_for(range(900, 905)).to_csv(videos / "lesson_truth.csv", index=False)
    run(*args)
    assert "could not be used" in (out / "results.md").read_text() and runs() == []


def test_chosen_parts_and_minutes():
    stand_ins()
    video, out = TMP / "chosen.mp4", TMP / "chosen_out"
    draw_room(video, 40)
    run("--videos", video, "--out", out, "--engines", "sam3", "--windows", "30-33,2-4,50-60")
    v = json.loads((out / "results.json").read_text())["videos"][0]
    assert [(p["t0"], p["t1"]) for p in v["parts"]] == [(2, 4), (30, 33)] and "left out" in v["notes"][0]
    assert not list(out.rglob("side_by_side.mp4"))                         # only one tracker
    run("--videos", video, "--out", out, "--engines", "sam3", "--minutes", 0.25)
    v = json.loads((out / "results.json").read_text())["videos"][0]
    assert v["used"] == 15 and v["parts"][-1]["t1"] <= 15 and pd.read_csv(out / "chosen" / "people.csv")["t"].max() < 15
    assert "Only the first 15 s were used" in (out / "results.md").read_text()
    ce.YoloPeople = lambda conf=0: (_ for _ in ()).throw(ImportError("No module named 'ultralytics'"))
    code, text = run("--videos", video, "--out", TMP / "blind", "--engines", "sam3", "--moments", 1)
    assert "picked by the clock" in text and "ultralytics" in text and not list((TMP / "blind").rglob("plan.json"))
    for bad in (["--windows", "5-9,8-12"], ["--windows", "9-5"], ["--engines", "sam9"]):
        try:
            with open(os.devnull, "w") as null:
                keep, sys.stderr = sys.stderr, null
                run("--videos", video, "--out", out, *bad)
            raise AssertionError(bad)
        except SystemExit as e:
            assert e.code == 2
        finally:
            sys.stderr = keep
    assert run("--videos", TMP / "blind", "--out", out)[0] == 2            # a folder without videos


def test_half_a_video():
    """A video that was not completely copied: it says 40 seconds, but only the start can be read."""
    stand_ins()
    video, out = TMP / "half.mp4", TMP / "half_out"
    draw_room(TMP / "all.mp4", 40)
    video.write_bytes((TMP / "all.mp4").read_bytes()[:int(0.55 * (TMP / "all.mp4").stat().st_size)])
    code, text = run("--videos", video, "--out", out, "--moments", 1, "--engines", "sam3", "--work", TMP)
    v = json.loads((out / "results.json").read_text())["videos"][0]
    assert "not completely copied" in text and v["duration"] == 40 and 15 < v["used"] < 30, v
    assert all(p["t1"] <= v["used"] and p["trackers"]["sam3"]["finished"] for p in v["parts"]), v["parts"]
    assert not [f for f in TMP.glob("tmp*")], "the copy of the video was not removed"


def test_no_people():
    stand_ins()
    ce.YoloPeople = lambda conf=0: lambda rgb: np.zeros((0, 5))
    video = TMP / "empty.mp4"
    write_video(video, (np.random.default_rng(k // 6).integers(90, 110, (90, 160, 3), np.uint8) for k in range(60)), 6)
    run("--videos", video, "--out", TMP / "empty_out", "--engines", "sam2,sam3")
    v = json.loads((TMP / "empty_out" / "results.json").read_text())["videos"][0]
    assert v["totals"]["sam3"]["numbers"] == 0 and v["totals"]["sam3"]["numbers_per_person"] is None
    assert "| SAM 3 | 0 | 0 | - |" in (TMP / "empty_out" / "results.md").read_text()


def test_stop_and_go_on():
    """The user presses stop (or Colab does) while a tracker works: what is finished stays, the next run goes on."""
    video, out = TMP / "stop.mp4", TMP / "stop_out"
    draw_room(video, 40)
    env = dict(os.environ, RUNS=str(TMP / "stop_runs.txt"), SLOW="2")
    cmd = [*map(str, [sys.executable, __file__, "--as-main", "--videos", video, "--out", out, "--moments", 2,
                      "--engines", "sam2,sam3"])]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if "SAM 2.1, part 1: done" in line:
            time.sleep(0.5)
            os.killpg(p.pid, signal.SIGINT)              # Jupyter sends it to all programs, the notebook once more
            p.send_signal(signal.SIGINT)
    text = "".join(lines)
    assert p.wait() == 0 and "Stopped" in text and "Traceback" not in text, text
    assert not subprocess.run(["pgrep", "-f", str(out)], capture_output=True, text=True).stdout, "something still runs"
    assert "Not done yet" in (out / "results.md").read_text()
    before = (TMP / "stop_runs.txt").read_text().splitlines()
    text = subprocess.run(cmd, env=dict(env, SLOW="0"), capture_output=True, text=True).stdout
    after = (TMP / "stop_runs.txt").read_text().splitlines()[len(before):]
    assert before[0] not in after and len(after) == 5, (before, after)
    assert "Not done yet" not in (out / "results.md").read_text()


def test_quick():
    stand_ins()
    videos = TMP / "quick"
    videos.mkdir()
    draw_room(videos / "Class A.mp4", 15)
    (videos / "bad.mp4").write_bytes(b"nothing")

    class NoAccess(Drawn):
        def run(self, *a, **k):
            raise EngineError("facebook/sam3 is only for people who asked for access.")
    ce.MAKE["sam3"] = lambda folder, end: NoAccess("sam3")
    code, text = run("--videos", videos, "--out", TMP / "quick_out", "--quick")
    forks, ce.multiprocessing.get_all_start_methods = ce.multiprocessing.get_all_start_methods, lambda: ["spawn"]
    try:                                       # Windows cannot start the trackers in a process of their own: same lines
        same = run("--videos", videos, "--out", TMP / "quick_out", "--quick")[1]
    finally:
        ce.multiprocessing.get_all_start_methods = forks
    assert [x[:20] for x in same.splitlines()] == [x[:20] for x in text.splitlines()], same
    lines = [x for x in text.splitlines() if x.startswith(("OK ", "PROBLEM "))]
    good = [x.split(":")[0].split(None, 1)[1] for x in lines if x.startswith("OK")]
    assert code == 0 and good == ["Graphics card", "Class A.mp4", "Finding people", "Current tracker", "SAM 2.1"], text
    assert "up to 6 people" in text or "up to 5 people" in text
    assert text.count("PROBLEM") == 3 and "still runs" in text and "Traceback" not in text   # access, bad.mp4, SAM 3


# ------------------------------------------------------------------ the Colab notebook, with pretended Colab around it
FAKE_PYTHON = """#!{real}
import os, sys
a = sys.argv[1:]
if a[:2] == ["-m", "pip"]:
    open("{base}/pip.txt", "a").write(" ".join(a) + "\\n")
    print("ERROR: made-up pip trouble" if os.path.exists("{base}/pip_fails") else "")
    sys.exit(os.path.exists("{base}/pip_fails"))
if a[0] == "-c":
    compile(a[1], "check", "exec")
    print("some warning\\nOK  packages: pretended")
elif a[0] == "tools/compare_engines.py":
    os.execv("{real}", ["{real}", "{test}", "--as-main", *a[1:]])
"""


def test_notebook():
    base, shown = TMP / "colab", []
    (base / "bin").mkdir(parents=True)
    nb = json.loads((ROOT / "cloud" / "compare_engines_on_colab.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 5 and not any(line.lstrip().startswith(("!", "%")) for c in cells for line in c.splitlines())
    assert "\u2014" not in json.dumps(nb, ensure_ascii=False)
    cells = [compile(c.replace("/content", str(base)), f"cell {k}", "exec") for k, c in enumerate(cells, 1)]

    def program(name, text):
        (base / "bin" / name).write_text(text)
        (base / "bin" / name).chmod(0o755)
    program("python", FAKE_PYTHON.format(real=sys.executable, base=base, test=Path(__file__).resolve()))
    program("git", f"""#!/bin/sh
[ "$1" != clone ] || mkdir -p {base}/classroom-pose-analysis/.git
echo "$@" >> {base}/git.txt; [ "$3" != log ] || echo "abc1234 pretended"\n""")

    def mount(where):
        draw_room(TMP / "lesson.mp4", 15)
        folder = Path(where) / "MyDrive" / "classroom_videos"
        folder.mkdir(parents=True)
        (TMP / "lesson.mp4").rename(folder / "Lesson 1 (it's new).mp4")
    secrets = {}
    fake = {n: types.ModuleType(n) for n in ("google", "google.colab", "IPython", "IPython.display")}
    fake["google.colab"].drive = types.SimpleNamespace(mount=mount)
    fake["google.colab"].userdata = types.SimpleNamespace(get=secrets.__getitem__)
    for n in ("Image", "Markdown", "Video", "display"):
        setattr(fake["IPython.display"], n, lambda *a, n=n, **k: shown.append((n, a, k)))
    keep = dict(os.environ), sys.executable, {n: sys.modules.get(n) for n in fake}, importlib.metadata.version
    names = {"__name__": "__main__"}

    def step(k):
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                exec(cells[k - 1], names)
        except Exception as e:
            told = e._render_traceback_()[0] if hasattr(e, "_render_traceback_") else f"{type(e).__name__}: {e}"
            return out.getvalue() + told
        return out.getvalue()
    try:
        sys.modules.update(fake)
        sys.executable = str(base / "bin" / "python")
        importlib.metadata.version = lambda n: {"torch": "2.14.1+cu130"}.get(n) or keep[3](n)
        os.environ.update(PATH=f"{base / 'bin'}:{os.environ['PATH']}", RUNS=str(TMP / "nb_runs.txt"))
        assert step(3) == "AssertionError: Run step 2 first." and "Run steps 1 and 2 first" in step(5)
        step(1)
        text = step(2)
        assert text.startswith("STOPPED: This Colab computer has no graphics card"), text
        program("nvidia-smi", "#!/bin/sh\necho 'Pretend card, 15360 MiB'\n")
        (base / "pip_fails").touch()
        text = step(2)
        assert "STOPPED: The packages could not be installed" in text and "made-up pip trouble" in text, text
        (base / "pip_fails").unlink()
        text = step(2)
        assert "SAM 3 will not work. Everything else will" in text and text.strip().endswith("Go on with step 3."), text
        secrets["HF_TOKEN"] = " hf_secret \n"
        text = step(2)
        assert "token found" in text and "hf_secret" not in text and os.environ["HF_TOKEN"] == "hf_secret", text
        assert "fetch" in (base / "git.txt").read_text()
        assert (base / "keep_these.txt").read_text() == "torch==2.14.1+cu130\n"
        assert "transformers[kernels]==5.27.1" in (base / "pip.txt").read_text()
        text = step(3)
        assert "OK       SAM 3:" in text and "Pretend card" in text and "Lesson 1" in text, text
        assert "no results yet" in step(5)
        text = step(4)
        assert "Done. Read this first" in text and "Copying the video" in text, text
        text = step(5)
        assert [n for n, _, _ in shown if n != "display"] == ["Markdown", "Video"] + ["Image"] * 3, shown
        assert "part 1" in text, text
        assert (base / "drive/MyDrive/classroom_comparison/all_results.zip").is_file()
    finally:
        os.environ.clear()
        os.environ.update(keep[0])
        sys.executable, importlib.metadata.version = keep[1], keep[3]
        for n, m in keep[2].items():
            sys.modules.pop(n) if m is None else sys.modules.update({n: m})


# ------------------------------------------------------------------ real videos (needs CLIPS and YOLOX, see the top)
class Yolox:
    """YOLOX-S person boxes (COCO). https://github.com/Megvii-BaseDetection/YOLOX"""

    def __init__(self, conf=0.4):
        import onnxruntime
        self.net, self.conf = onnxruntime.InferenceSession(os.environ["YOLOX"]), conf
        grid = [np.stack(np.meshgrid(np.arange(640 // s), np.arange(640 // s)), -1).reshape(-1, 2) for s in (8, 16, 32)]
        self.grid = np.concatenate(grid)
        self.step = np.repeat((8, 16, 32), [len(g) for g in grid])[:, None]

    def __call__(self, rgb):
        w, h = fit(rgb.shape[1], rgb.shape[0], 640)
        page = np.full((640, 640, 3), 114, np.uint8)
        page[:h, :w] = np.asarray(Image.fromarray(rgb).resize((w, h), 2))
        page = page[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        o = self.net.run(None, {self.net.get_inputs()[0].name: page})[0][0]
        mid, size, s = (o[:, :2] + self.grid) * self.step, np.exp(o[:, 2:4]) * self.step, o[:, 4] * o[:, 5]
        b = np.hstack([mid - size / 2, mid + size / 2])[s > self.conf].clip(0, [w, h, w, h]) * rgb.shape[1] / w
        from sam_tracker.engines import box_iou, greedy_nms
        s = s[s > self.conf]
        keep = greedy_nms(box_iou(b, b), s, 0.65)
        return np.hstack([b[keep], s[keep, None]])


class Chained(Drawn):
    """YOLOX boxes joined from picture to picture by overlap; ellipses as masks. "current" forgets a person after
    0.3 seconds, "sam3" after 3 seconds, "sam2" fails on every second video."""

    def run(self, video, info, t0, t1, fps=10, prompt="person", on_progress=None):
        if self.name == "sam2" and "people" in Path(video).stem:
            raise EngineError("The graphics card ran out of memory (planted).")
        from sam_tracker.engines import box_iou
        columns = "t frame id x1 y1 x2 y2 score area".split()
        if self.name == "current" and t0 == 0 and fps == 2:                # this stand-in has no numbers from before
            return EngineResult(pd.DataFrame(columns=columns))
        find, live, rows, labels, new, start = Yolox(), {}, [], {}, 1, time.time()
        for k, (t, img) in enumerate(iter_frames(video, t0, t1, fps, 1280)):
            scale = info.width / img.shape[1]
            b = find(img)
            live = {i: v for i, v in live.items() if t - v[1] < (0.3 if self.name == "current" else 3)}
            iou, ids = box_iou(b[:, :4], [v[0] for v in live.values()]), {}
            while iou.size and iou.max() > 0.3:
                i, j = np.unravel_index(iou.argmax(), iou.shape)
                ids[i], iou[i], iou[:, j] = list(live)[j], 0, 0
            for i in range(len(b)):
                if i not in ids:
                    ids[i], new = new, new + 1
                live[ids[i]] = b[i, :4], t
                x1, y1, x2, y2 = b[i, :4] * scale
                rows.append((round(t, 3), k, ids[i], x1, y1, x2, y2, b[i, 4], 0.78 * (x2 - x1) * (y2 - y1)))
            if k % round(fps) == 0 and self.name != "current":
                m = Image.new("I;16", fit(info.width, info.height, 640))
                for i in range(len(b)):
                    ImageDraw.Draw(m).ellipse(tuple(b[i, :4] * m.width / img.shape[1]), fill=ids[i])
                labels[round(t, 3)] = np.asarray(m)
        sec = time.time() - start
        done = round((k + 1) * info.fps / fps) if self.name == "current" else k + 1
        return EngineResult(pd.DataFrame(rows, columns=columns), labels, dict(
            seconds=round(sec, 2), frames=done, frames_per_sec=round(done / sec, 2), peak_gpu_gb=None, notes=[]))


def test_real_videos():
    if not {"CLIPS", "YOLOX"} <= set(os.environ):
        return print("      skipped: set CLIPS (a folder with videos) and YOLOX (yolox_s.onnx)")
    ce.YoloPeople, ce.MAKE = Yolox, {n: (lambda folder, end, n=n: Chained(n)) for n in ce.NAMES}
    out = Path(os.environ.get("OUT", TMP / "real"))
    code, text = run("--videos", os.environ["CLIPS"], "--truth", os.environ["CLIPS"], "--out", out, "--moments", 1)
    data = json.loads((out / "results.json").read_text())
    assert code == 0 and all(v["problem"] or v["totals"] for v in data["videos"]), text


def main():
    if sys.argv[1:2] == ["--as-main"]:                                     # the program itself, with the stand-ins
        stand_ins()
        sys.exit(ce.main(sys.argv[2:]))
    want, failed, tests = sys.argv[1:], 0, [(k, f) for k, f in globals().items() if k.startswith("test_")]
    for name, f in tests:
        if want and not any(w in name for w in want):
            continue
        t = time.time()
        try:
            f()
            print(f"ok    {name}  ({time.time() - t:.1f} s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
