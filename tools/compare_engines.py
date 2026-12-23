#!/usr/bin/env python3
"""Compare people trackers on your own videos: which one keeps one number per person?

  python tools/compare_engines.py --videos my_videos/ --out comparison/ --quick        first: a short test of the set-up
  python tools/compare_engines.py --videos my_videos/ --out comparison/
  python tools/compare_engines.py --videos class.mp4 --out comparison/ --engines current,sam3 --windows 65-77,300-312

For every video it checks the camera, looks for the hard parts (people lean across each other, get covered, crowd) and
one calm part, and lets every tracker follow the people there. Then open OUT/results.md . docs/COMPARE_ENGINES.md tells
what every file means and how to mark people, so that real scores are possible.

Nothing is lost when it stops half way: every finished piece is saved at once, and the same command again only does what
is missing. Every tracker runs in a process of its own, so a crash or a full graphics card cannot stop the others.
Everything stays in OUT. The SAM trackers need a graphics card (GPU) and have not been run on one yet.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
import zipfile
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from sam_tracker.camera import camera_motion  # noqa: E402
from sam_tracker.engines import (CurrentTracker, EngineError, Sam3Engine, Sam21Engine, YoloPeople,  # noqa: E402
                                 explain)
from sam_tracker.moments import hard_moments  # noqa: E402
from sam_tracker.report import overlay_video, strips  # noqa: E402
from sam_tracker.score import score, tidy_text  # noqa: E402
from sam_tracker.table import Labels, clean_table, load_labels, load_table, merge_duplicates, save_labels  # noqa: E402
from sam_tracker.video_io import clock, fit, iter_frames, probe, read_frame, write_video  # noqa: E402
from score_ids import windows as read_windows  # noqa: E402

VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts", ".mpg", ".mpeg", ".3gp", ".wmv"}
NAMES = dict(current="Current tracker", sam2="SAM 2.1", sam3="SAM 3")
MAKE = dict(current=lambda folder, end: CurrentTracker(folder, ["--max-seconds", math.ceil(end) + 1]),
            sam2=lambda folder, end: Sam21Engine(), sam3=lambda folder, end: Sam3Engine())
LOOKS = 3.0           # pictures per second in which people are searched, to find the hard parts
LENGTH = 12.0         # seconds per part
START = 1.5           # a number that starts within this many seconds of the start of a part was there from the start
LOG = None            # OUT/log.txt


# ------------------------------------------------------------------ small helpers
def log(text):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")


def say(text=""):
    print(text, flush=True)
    log(text)


def plain(exc) -> str:
    """The error as something the user can act on. The full traceback goes to log.txt."""
    log("".join(traceback.format_exception(exc)))
    if not isinstance(exc, EngineError):
        return explain(exc)
    return re.split(r" The full text is in | Last lines:", str(exc))[0]


def log_run(work):
    """What run_classroom.py printed (the current tracker): its folder is removed afterwards."""
    for f in Path(work).glob("*_run.log"):
        log(f"The end of {f.name}:\n{f.read_text(errors='replace')[-20000:]}")


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):              # not there, or cut off when the computer stopped
        return {}


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    part = Path(f"{path}.part")                # first complete, then in place: a half file never looks finished
    part.write_text(json.dumps(data, indent=1, default=lambda v: v.item()), encoding="utf-8")
    os.replace(part, path)


def _child(pipe, job, args):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))      # so that programs started by the job are stopped too
    try:
        pipe.send((True, job(*args)))
    except KeyboardInterrupt:
        pass                                   # the main program tells the user
    except Exception as exc:
        pipe.send((False, plain(exc)))


def apart(job, *args):
    """job(*args) in a process of its own. When it ends the graphics card is empty again, and when it crashes this
    program goes on. Raises EngineError with one plain sentence."""
    if "fork" not in multiprocessing.get_all_start_methods():      # Windows: no safety net
        try:
            return job(*args)
        except Exception as exc:
            raise EngineError(plain(exc)) from exc
    ctx = multiprocessing.get_context("fork")
    get, give = ctx.Pipe(False)
    proc = ctx.Process(target=_child, args=(give, job, args))
    proc.start()
    give.close()
    try:
        fine, answer = get.recv()
    except EOFError:
        proc.join()
        raise EngineError(f"It was stopped from outside, without an error message (code {proc.exitcode}). Most often "
                          "the computer ran out of memory (RAM).") from None
    except BaseException:                      # the stop button
        proc.terminate()
        raise
    finally:
        proc.join(30)
        if proc.is_alive():
            proc.kill()
    if not fine:
        raise EngineError(answer)
    return answer


class Progress:
    """Prints how far it is, at most every 20 seconds."""

    def __init__(self, name):
        self.name, self.start, self.last = name, time.time(), time.time()

    def __call__(self, done, total):
        now = time.time()
        if now - self.last >= 20 and done:
            left = (now - self.start) / done * (total - done)
            print(f"    {self.name}: {done} of {total} pictures, about {max(1, round(left / 60))} min left", flush=True)
            self.last = now


def find_videos(paths) -> dict:
    """{video: name of its folder in OUT}. Looks into folders, but not into folders inside them."""
    found = []
    for p in (Path(p).absolute() for p in paths):
        found += [p] if not p.is_dir() else sorted(
            f for f in p.iterdir() if f.suffix.lower() in VIDEO_TYPES and not f.name.startswith(".") and f.is_file())
    found = list(dict.fromkeys(found))
    stems, names = [f.stem.lower() for f in found], {}
    for f in found:
        name = f.stem if stems.count(f.stem.lower()) == 1 else f"{f.stem}_{f.suffix[1:]}"
        name = re.sub(r"[^\w.-]+", "_", name)[:60].strip("._") or "video"
        while name in names.values():
            name += "_2"
        names[f] = name
    return names


def open_video(video):
    try:
        return probe(video)
    except FileNotFoundError as exc:
        raise EngineError(f"There is no file or folder {video} .") from exc
    except (ValueError, OSError) as exc:
        raise EngineError("This video could not be opened. The file may be damaged or not completely copied. "
                          "Check whether it plays on your computer.") from exc


def find_truth(video, folder) -> pd.DataFrame | None:
    """The newest <video>_truth.csv in the folder. A browser may have saved it as '<video>_truth (1).csv'."""
    fits = re.compile(re.escape(Path(video).stem) + r"_truth( ?\(\d+\))?\.csv", re.I)
    files = [f for f in Path(folder).iterdir() if fits.fullmatch(f.name)] if folder and Path(folder).is_dir() else []
    if not files:
        return None
    file = max(files, key=lambda f: f.stat().st_mtime)
    try:
        truth = pd.read_csv(file)
        score(truth, None)                     # complains when something is wrong with the file
        say(f"  Marked people: {file.name}")
        return truth
    except Exception as exc:
        log("".join(traceback.format_exception(exc)))
        say(f"  The marks in {file.name} cannot be used, so there will be no scores. Save the file again with "
            f"tools/mark_people.html. ({str(exc).splitlines()[0]})")


def graphics_card() -> str:
    """'Tesla T4, 15.0 GB', or '' when there is none."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        name, _, mb = r.stdout.strip().splitlines()[0].rpartition(",")
        return f"{name}, {float(mb) / 1024:.1f} GB" if r.returncode == 0 else ""
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return ""


def machine() -> dict:
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    code = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    return dict(card=graphics_card(), code=code.stdout.strip(), python=sys.version.split()[0],
                **{n: version(n) for n in ("torch", "transformers", "kernels", "ultralytics", "numpy")})


# ------------------------------------------------------------------ the video: camera, people, hard parts
def find_people(video, info) -> tuple[pd.DataFrame, float]:
    """Person boxes a few times per second up to info.duration: t, x1, y1, x2, y2, score in full-size pixels. Also the
    time of the last picture that could be read."""
    finder, rows, step, t = YoloPeople(conf=0.25), [], Progress("Looking for people"), 0.0
    scale = info.width / fit(info.width, info.height, 1280)[0]
    for k, (t, rgb) in enumerate(iter_frames(video, 0.0, info.duration, LOOKS, max_side=1280)):
        rows += [(round(t, 3), *np.round(b[:4] * scale, 1), round(float(b[4]), 4)) for b in np.asarray(finder(rgb))]
        step(k + 1, math.ceil(info.duration * LOOKS))
    return pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "score"]).astype(float), t


def pick_parts(people, end, n, truth) -> list:
    """The n hardest parts and a calm one. With marks: the marked parts, or the hardest parts inside a long one."""
    spans = [(0.0, end)]
    marks = np.unique(truth["t"]) if truth is not None else np.array([])
    marks = marks[marks < end]
    if len(marks):
        every = float(np.median(np.diff(marks))) if len(marks) > 1 else 1.0
        spans = [(float(g[0]), min(end, float(g[-1]) + every)) for g in
                 np.split(marks, np.nonzero(np.diff(marks) > 3 * every)[0] + 1)]
    out = []
    for a, b in spans:
        inside = None if people is None else people[(people["t"] >= a) & (people["t"] < b)].assign(t=people["t"] - a)
        for m in hard_moments(inside, b - a, n, LENGTH):
            back, reason = m.t0 % 1, m.reason      # start on a whole second: easier to read and to mark
            if len(marks):
                reason = reason.replace("The whole video (it is short).", "You marked people here.")
            out.append(dict(t0=round(a + m.t0 - back, 3), t1=round(a + m.t1 - back, 3), reason=reason))
    return out


def prepare(video, here, args, truth):
    """Facts about the video and the parts to test. They are saved, so a second run uses the same parts."""
    info = open_video(video)
    end = min(info.duration, 60 * args.minutes) if args.minutes else info.duration
    if args.windows:
        end = min(info.duration, max(end, args.windows[-1][1]))
    key = dict(video=[Path(video).name, Path(video).stat().st_size], minutes=args.minutes, moments=args.moments,
               windows=[list(w) for w in args.windows or []])
    plan = read_json(here / "plan.json")
    if plan.get("key") == key:
        return replace(info, duration=plan["used"]), plan
    say("  Looking for people and hard parts ...")
    people, notes = None, []
    try:
        people, last = apart(find_people, video, replace(info, duration=end))
        people.to_csv(here / "people.csv", index=False)
        if last < end - 2:
            end = last + 1 / LOOKS
            notes.append(f"Only the first {clock(end)} of this video can be read, although it says it is "
                         f"{clock(info.duration)} long. Maybe it was not completely copied.")
    except EngineError as exc:
        notes.append(f"The search for people did not work, so the parts were picked by the clock. {exc}")
    try:
        cam = camera_motion(video, info, people=people)
    except Exception as exc:
        cam = dict(note=f"The camera could not be checked. {plain(exc)}")
    if args.windows:
        parts = [dict(t0=a, t1=min(b, end), reason="You chose this part.") for a, b in args.windows if a < end - 0.05]
        if not parts:
            raise EngineError(f"The parts you chose start after the end of this video ({clock(info.duration)}).")
        if len(parts) < len(args.windows):
            notes.append("Some of the parts you chose start after the end of this video. They were left out.")
    else:
        parts = pick_parts(people, end, args.moments, truth)
    for k, p in enumerate(parts, 1):
        p.update(part=k, folder=f"part{k}_{p['t0']:g}-{p['t1']:g}s")
    plan = dict(key=key, width=info.width, height=info.height, fps=round(info.fps, 3), duration=round(info.duration, 3),
                used=round(end, 3), camera={k: v for k, v in cam.items() if k != "per_time"}, notes=notes, parts=parts)
    if people is not None:                     # without people the parts are only a guess: search again next time
        write_json(here / "plan.json", plan)
    return replace(info, duration=end), plan


# ------------------------------------------------------------------ one tracker on the parts of one video
def piece_key(name, plan, part, fps) -> dict:
    """What a saved piece depends on. A piece with another key is done again."""
    code = [REPO / "sam_tracker/engines.py", REPO / "sam_tracker/table.py"]
    code += [REPO / "run_classroom.py"] if name == "current" else []
    return dict(video=plan["key"]["video"], t0=part["t0"], t1=part["t1"], fps=round(fps, 4),
                code=hashlib.sha1(b"".join(f.read_bytes() for f in code)).hexdigest()[:12],
                **(dict(used=plan["used"]) if name == "current" else {}))


def finished(folder, key) -> dict | None:
    done = read_json(folder / "done.json")
    return done if done.get("key") == key else None


def save_piece(folder, result, info, key, known=()) -> int:
    """Joins two numbers on one body, then writes the table and the label maps. done.json comes last. Returns how many
    numbers there are."""
    labels = Labels.from_dict(result.labels, (info.width, info.height))
    table, joined = merge_duplicates(result.table, labels)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    clean_table(table).round(3).to_csv(folder / f"{folder.name}.csv", index=False)
    if len(labels):
        save_labels(folder / "labels", labels.renamed(joined["mapping"]))
    write_json(folder / "done.json", dict(key=key, stats=result.stats, joined=joined["merged"], known=sorted(known)))
    return table["id"].nunique()


def run_parts(name, video, info, parts, keys, here, fps):
    """The job of the separate process: one tracker, all parts that are missing. Loads the model once."""
    last = None
    with tempfile.TemporaryDirectory() as work:
        engine = MAKE[name](Path(work), info.duration)
        try:
            for n, (part, key) in enumerate(zip(parts, keys)):
                folder = here / part["folder"] / name
                try:
                    r = engine.run(str(video), info, part["t0"], part["t1"], fps=fps,
                                   on_progress=Progress(f"{NAMES[name]}, part {part['part']}"))
                    # The current tracker has seen the video from the start: its numbers from before are not new here.
                    known = engine.run(str(video), info, 0, part["t0"], fps=2).table["id"].unique().tolist() \
                        if name == "current" and part["t0"] > 0 else ()
                    n_ids, s, last = save_piece(folder, r, info, key, known), r.stats, None
                    say(f"  {NAMES[name]}, part {part['part']}: done in {clock(s['seconds'])}, {n_ids} numbers"
                        + "".join(f"\n    {x}" for x in s.get("notes", [])))
                except Exception as exc:
                    text = plain(exc)
                    # Same trouble twice, or in the one long run of the current tracker: the other parts will fail too.
                    stop = name == "current" or text == last
                    for p in parts[n:] if stop else [part]:
                        write_json(here / p["folder"] / name / "problem.json", dict(problem=text))
                    say(f"  {NAMES[name]}, part {part['part']}: PROBLEM. {text}")
                    if stop:
                        break
                    last = text
        finally:
            log_run(work)
            engine.close()


def track(name, video, info, plan, here, fps):
    """Lets one tracker do every part that is not finished yet."""
    work = {p["part"]: (p, piece_key(name, plan, p, fps)) for p in plan["parts"]}
    todo = {n: pk for n, pk in work.items() if not finished(here / pk[0]["folder"] / name, pk[1])}
    if not todo:
        return say(f"  {NAMES[name]}: already finished, nothing to do")
    say(f"  {NAMES[name]}: starting (the first time, its model is downloaded)")
    for p, _ in todo.values():
        shutil.rmtree(here / p["folder"] / name, ignore_errors=True)
        (here / p["folder"] / "side_by_side.mp4").unlink(missing_ok=True)
    crashes = 0
    while todo:
        text = None
        try:
            apart(run_parts, name, video, info, *zip(*todo.values()), here, fps)
        except EngineError as exc:
            text, crashes = str(exc), crashes + 1
        todo = {n: (p, k) for n, (p, k) in todo.items() if not finished(here / p["folder"] / name, k)
                and not (here / p["folder"] / name / "problem.json").is_file()}
        if text is None:
            return
        for n in list(todo) if crashes == 2 or name == "current" else list(todo)[:1]:      # it crashed on this part
            write_json(here / todo.pop(n)[0]["folder"] / name / "problem.json", dict(problem=text))
        say(f"  {NAMES[name]}: PROBLEM. {text}")


def start_marking(plan, here, names, fps):
    """One table for all parts, from which tools/mark_people.html can start, so that nobody has to click every head.
    From the current tracker if possible: its numbers are the same in all parts, and it knows where the faces are."""
    for name in names:
        done = [here / p["folder"] / name / f"{name}.csv" for p in plan["parts"]
                if finished(here / p["folder"] / name, piece_key(name, plan, p, fps))]
        if done:
            tables, used = [load_table(f) for f in done], 0
            for t in tables if name != "current" else []:          # the others start at 1 again in every part
                t["id"] += used
                used = int(t["id"].max()) if len(t) else used
            pd.concat(tables).sort_values(["t", "id"]).to_csv(here / "start_marking.csv", index=False)
            return


# ------------------------------------------------------------------ pictures and videos
def draw(video, info, plan, part, here, names, fps):
    """Strips and a video per tracker, then one video with all of them."""
    folder = here / part["folder"]
    ready = [n for n in names if finished(folder / n, piece_key(n, plan, part, fps))]
    for n in ready:
        if not (folder / n / "video.mp4").is_file():           # it is made last: when it is there, the strips are too
            table = load_table(folder / n / f"{n}.csv")
            strips(video, table, folder / n / "strips.jpg", title=NAMES[n])
            half = overlay_video(video, table, None, folder / n / "video.part.mp4", part["t0"], part["t1"], fps,
                                 title=NAMES[n])
            os.replace(half, folder / n / "video.mp4")
    if len(ready) > 1 and not (folder / "side_by_side.mp4").is_file():
        missing = [f"{NAMES[n]} did not work here." for n in names if n not in ready]
        side_by_side([folder / n / "video.mp4" for n in ready], folder / "side_by_side.mp4", [
            f"Part {part['part']} of {len(plan['parts'])}: {clock(part['t0'])} to {clock(part['t1'])}", part["reason"],
            "Look for two mistakes: a number that jumps to another person, and a person who gets a new number.",
            "Each tracker counts on its own, so the numbers differ between the pictures.", *missing])


def side_by_side(files, out, text):
    """All videos in one, as large as a screen allows: upright ones in a row, wide ones two per row. A free place holds
    the text."""
    a = probe(files[0])
    cols = len(files) if a.height > a.width else 2
    rows, gap = math.ceil(len(files) / cols), 6
    k = min((1920 - (cols - 1) * gap) / cols / a.width, (1080 - (rows - 1) * gap) / rows / a.height)
    w, h = int(a.width * k), int(a.height * k)
    page = Image.new("RGB", (cols * (w + gap) - gap, rows * (h + gap) - gap), (24, 26, 30))
    if len(files) < cols * rows:
        d, size, y = ImageDraw.Draw(page), round(h / 19), (rows - 1) * (h + gap) + h // 12
        for n, t in enumerate(text):
            font = ImageFont.load_default(round(size * (1.25 if n == 0 else 1)))
            lines = "\n".join(textwrap.wrap(t, int(0.9 * w / font.getlength("n"))))
            at = (cols - 1) * (w + gap) + w // 18, y
            d.multiline_text(at, lines, font=font, fill=(240, 240, 240), spacing=size // 4)
            y = d.multiline_textbbox(at, lines, font=font, spacing=size // 4)[3] + size

    def pictures():
        for shots in zip(*(iter_frames(f) for f in files)):
            for n, (_, img) in enumerate(shots):
                page.paste(Image.fromarray(img).resize((w, h), Image.Resampling.BICUBIC),
                           (n % cols * (w + gap), n // cols * (h + gap)))
            yield np.asarray(page)
    half = write_video(out.with_name("side_by_side.part.mp4"), pictures(), a.fps)
    os.replace(half, out)


# ------------------------------------------------------------------ results
def hints(table, part, info, fps, known=()) -> dict:
    """What can be counted without marks. People who come in at the side of the picture may start a new number."""
    if not len(table):
        return dict(numbers=0, people_at_once=0, start_in_middle=0, under_1_second=0)
    count = np.sort(table.groupby("t").size().to_numpy())
    ids = table.sort_values("t").groupby("id")
    one = ids[["x1", "y1", "x2", "y2"]].first().assign(first=ids["t"].first(), last=ids["t"].last(), n=ids.size())
    w, h, new = one.x2 - one.x1, one.y2 - one.y1, ~one.index.isin(list(known))
    at_side = (one.x1 < 0.15 * w) | (one.x2 > info.width - 0.15 * w) | ((one.y2 > 0.98 * info.height) & (h < 1.3 * w))
    end = min(part["t1"], info.duration)
    whole = (one["first"] > part["t0"] + 1.5 / fps) & (one["last"] < end - 2.5 / fps)      # not cut off by the part
    return dict(numbers=len(one), people_at_once=int(count[-min(len(count), max(1, round(0.5 * fps)))]),   # for 0.5 s
                start_in_middle=int((new & (one["first"] > part["t0"] + START) & ~at_side).sum()),
                under_1_second=int((new & whole & (one["n"] / fps < 1)).sum()))


def look_up(name, plan, part, here, info, fps, truth) -> dict:
    """Everything known about one tracker on one part."""
    folder = here / part["folder"] / name
    done = finished(folder, piece_key(name, plan, part, fps))
    if done is None:
        return dict(finished=False, problem=read_json(folder / "problem.json").get("problem", "Not done yet."))
    table, s = load_table(folder / f"{name}.csv"), done["stats"]
    out = dict(finished=True, **hints(table, part, info, fps, done["known"]), joined=len(done["joined"]),
               video_seconds=s["frames"] / (info.fps if name == "current" else fps), notes=s.get("notes", []),
               **{k: s[k] for k in ("seconds", "frames", "frames_per_sec", "peak_gpu_gb")})
    if truth is not None and ((truth["t"] >= part["t0"]) & (truth["t"] < part["t1"] - 1e-3)).any():
        out["score"] = score(truth, table, load_labels(folder / "labels"), [(part["t0"], part["t1"])])
    return out


def add_up(found) -> dict:
    """Totals over several parts. The match is an average, weighted by how long people were visible."""
    keys = ("numbers", "people_at_once", "start_in_middle", "under_1_second", "joined")
    out = dict(parts=len(found), **{k: sum(f[k] for f in found) for k in keys})
    time_needed, time_shown = (sum(f[k] for f in found) for k in ("seconds", "video_seconds"))
    out.update(numbers_per_person=round(out["numbers"] / out["people_at_once"], 2) if out["people_at_once"] else None,
               minutes_per_video_minute=round(time_needed / max(1e-9, time_shown), 2),
               peak_gpu_gb=max((f["peak_gpu_gb"] for f in found if f["peak_gpu_gb"]), default=None))
    marked = [f["score"]["overall"] for f in found if "score" in f and f["score"]["overall"]["idf1"] is not None]
    if marked:
        keys = ("people", "extra_numbers", "swaps", "new_number", "takes_other", "seconds_visible",
                "seconds_visible_without_number", "double_boxes", "numbers_on_nobody")
        out["score"] = {k: round(sum(m[k] for m in marked), 3) for k in keys}
        out["score"].update(parts=len(marked), idf1=round(sum(m["idf1"] * m["seconds_visible"] for m in marked) /
                                                         out["score"]["seconds_visible"], 4))
    return out


HINTS = {"Numbers used": "numbers", "People at once": "people_at_once", "Numbers per person": "numbers_per_person",
         "Start in the middle": "start_in_middle", "Under 1 second": "under_1_second", "Doubles joined": "joined",
         "Minutes per video minute": "minutes_per_video_minute", "Graphics memory (GB)": "peak_gpu_gb"}
SCORES = {"People marked, in all parts": "people", "Extra numbers": "extra_numbers",
          "Changes to a wrong number": "swaps", "of these: a new number": "new_number",
          "of these: somebody else's": "takes_other", "Match": "idf1",
          "Seconds without a number": "seconds_visible_without_number", "Two numbers on one person": "double_boxes",
          "Numbers on nobody": "numbers_on_nobody"}
ABOUT_HINTS = """
- **Numbers used**: 1 number per person is the goal.
- **People at once**: the most people with a number at the same time. A tracker that misses people also uses fewer
  numbers, so a low count here is not good.
- **Numbers per person**: numbers used, divided by people at once. Close to 1 is good. People who come and go make it
  higher, and that is not a mistake.
- **Start in the middle**: numbers that begin later, away from the sides of the picture. Often this is somebody who was
  already there and got a new number. It can also be a person who came through a door.
- **Under 1 second**: numbers that were gone again at once. Mostly mistakes.
- **Doubles joined**: one person had two numbers at the same time, and we joined them.
- **Minutes per video minute**: computing time. The current tracker also makes its videos in this time.
- **Graphics memory**: the most that was used. Not measured for the current tracker.
"""
ABOUT_SCORES = """
- **Extra numbers**: 0 means that every person had one number.
- **Changes to a wrong number**: how often a person got a new number or somebody else's number.
- **Match**: 100% means that everybody had one and the same number all the time.
"""


def sheet(columns, rows) -> str:
    """A Markdown table. rows: {tracker: {key: value}}"""
    def cell(key, v):
        return "-" if v is None else f"{100 * v:.0f}%" if key == "idf1" else f"{v:g}"
    lines = ["| Tracker | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    return "\n".join(lines + [f"| {NAMES[n]} | " + " | ".join(cell(k, r.get(k)) for k in columns.values()) + " |"
                              for n, r in rows.items()])


def totals(parts, names):
    """({tracker: totals}, one sentence). Only parts that every working tracker finished, or it would not be fair."""
    works = [n for n in names if any(p["trackers"][n]["finished"] for p in parts)]
    fair = [p for p in parts if all(p["trackers"][n]["finished"] for n in works)]
    if not works:
        return {}, "No tracker has finished a part."
    text = f"Added up over {len(fair)} of {len(parts)} parts, the ones that every tracker in this table finished."
    if not fair:
        text = "Careful: no part was finished by all of these trackers, so each one was counted on other parts."
    return {n: add_up([p["trackers"][n] for p in fair or parts if p["trackers"][n]["finished"]]) for n in works}, text


def report(out, videos, args):
    """Reads all finished pieces and writes results.json and results.md. Trouble here must not stop the long run."""
    try:
        data = collect(out, videos, args)
        write_json(out / "results.json", data)
        (out / "results.md").write_text(in_words(data), encoding="utf-8")
    except Exception as exc:
        say(f"The summary could not be written. {plain(exc)}")


def collect(out, videos, args) -> dict:
    asked = {k: getattr(args, k) for k in ("engines", "fps", "windows", "moments", "minutes")}
    data = dict(made=time.strftime("%Y-%m-%d %H:%M"), machine=machine(), settings=asked, videos=[])
    for video, name in videos.items():
        here = out / name
        v = dict(name=video.name, folder=name, problem=read_json(here / "problem.json").get("problem"), parts=[])
        data["videos"].append(v)
        plan = args.plans.get(name)
        if v["problem"] or not plan:
            v["problem"] = v["problem"] or "Not done yet."
            continue
        info, truth = plan["info"], plan["truth"]
        v.update({k: plan[k] for k in ("width", "height", "fps", "duration", "used", "camera", "notes")},
                 marked=truth is not None)
        fps = min(args.fps, info.fps)
        for p in plan["parts"]:
            v["parts"].append(dict(p, trackers={n: look_up(n, plan, p, here, info, fps, truth) for n in args.engines}))
        v["totals"], v["totals_note"] = totals(v["parts"], args.engines)
        if truth is not None and not any("score" in t for p in v["parts"] for t in p["trackers"].values()):
            v["notes"] = v["notes"] + [
                f"Your marks ({clock(truth['t'].min())} to {clock(truth['t'].max())}) could not be used, because no "
                "finished part has marks in it. Mark the parts that are listed below."]
    data["totals"], data["totals_note"] = totals([p for v in data["videos"] for p in v["parts"]], args.engines)
    return data


def in_words(data) -> str:
    """results.md"""
    videos, every = data["videos"], data["totals"]
    marked = any("score" in t for t in every.values())
    n = sum(not v["problem"] for v in videos)
    m = data["machine"]
    lines = ["# Which tracker keeps one number per person?", "",
             f"{data['made']}. Videos that could be read: {n} of {len(videos)}. Graphics card: {m['card'] or 'none'}. "
             f"Code: {m['code'].split(' ')[0] or 'unknown'}.", ""]
    if not every:
        lines += ["**No tracker has finished a part.** The reasons are below.", ""]
    elif marked:
        lines += ["**Some people were marked by hand, so there are real scores below.** The other numbers are only "
                  "hints.", ""]
    else:
        lines += ["**These numbers are hints, not accuracy.** Nobody has marked the people in these videos yet, so "
                  "nobody knows how many mistakes each tracker made. Look at the videos and the strips before you "
                  "decide. How to mark people: docs/COMPARE_ENGINES.md .", ""]
    if every:
        lines += ["## All videos together", "", data["totals_note"], ""]
        if marked:
            lines += ["Scores (compared with your marks):", "", _scores(every), ABOUT_SCORES, "Hints:", ""]
        lines += [sheet(HINTS, every), ABOUT_HINTS]
    for v in videos:
        lines += [f"## {v['name']}", ""]
        if v["problem"]:
            lines += [f"**Problem:** {v['problem']}", ""]
            continue
        used = "" if v["used"] >= v["duration"] - 0.1 else f" Only the first {clock(v['used'])} were used."
        lines += [f"{v['width']} x {v['height']}, {v['fps']:g} pictures per second, {clock(v['duration'])} long.{used} "
                  f"{v['camera']['note']}", "", *(f"{x}\n" for x in v["notes"])]
        if v["totals"] and len(videos) > 1 and len(v["parts"]) > 1:
            lines += [v["totals_note"], ""]
            if any("score" in t for t in v["totals"].values()):
                lines += [_scores(v["totals"]), ""]
            lines += [sheet(HINTS, v["totals"]), ""]
        for p in v["parts"]:
            lines += [f"### Part {p['part']}: {clock(p['t0'])} to {clock(p['t1'])}", "", p["reason"], ""]
            ok = {k: t for k, t in p["trackers"].items() if t["finished"]}
            if ok:
                lines += [sheet(HINTS, {k: add_up([t]) for k, t in ok.items()}), "",
                          f"Look here: folder `{v['folder']}/{p['folder']}`" +
                          (", start with `side_by_side.mp4`." if len(ok) > 1 else "."), ""]
            for k, t in p["trackers"].items():
                if not t["finished"]:
                    lines += [f"**{NAMES[k]} has no result here.** {t['problem']}", ""]
                elif "score" in t:
                    lines += ["```", tidy_text(t["score"], NAMES[k]), "```", ""]
        if not v["marked"] and v["totals"]:
            lines += ["To mark the people in this video: open tools/mark_people.html, choose the video, then choose "
                      f"`{v['folder']}/start_marking.csv` as the earlier file. The parts are then filled in.", ""]
        told = {(k, x) for p in v["parts"] for k, t in p["trackers"].items() for x in t.get("notes", [])}
        lines += [*(f"- {NAMES[k]}: {x}" for k, x in sorted(told)), ""] if told else []
    lines += ["The full error texts are in log.txt.", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def _scores(rows) -> str:
    return sheet(SCORES, {n: t["score"] for n, t in rows.items() if "score" in t})


def pack(out, folders, limit_mb) -> tuple[Path, list]:
    """One zip with everything worth looking at. Videos go in as long as there is room, side_by_side first."""
    files = [out / f for f in ("results.md", "results.json", "log.txt")]
    inside = [f for name in folders for f in sorted((out / name).rglob("*"))
              if f.is_file() and ".part" not in f.suffixes]
    files += [f for f in inside if f.suffix != ".mp4"]
    videos = sorted((f for f in inside if f.suffix == ".mp4"), key=lambda f: f.name != "side_by_side.mp4")
    room, left_out = limit_mb * 1e6 - sum(f.stat().st_size for f in files), []
    for f in videos:
        if f.stat().st_size <= room:
            files.append(f)
            room -= f.stat().st_size
        else:
            left_out.append(f)
    target = out / "all_results.zip"
    with zipfile.ZipFile(f"{target}.part", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("comparison") / f.relative_to(out))
    os.replace(f"{target}.part", target)
    return target, left_out


# ------------------------------------------------------------------ the short test
def sam3_access():
    from huggingface_hub import auth_check, get_token
    try:
        auth_check("facebook/sam3")
    except Exception as exc:
        raise EngineError(explain(exc, "facebook/sam3", bool(get_token()))) from exc


def busiest(video, info) -> tuple[float, int]:
    """Looks at 8 pictures spread over the video: (time, people) of the one with the most people."""
    finder, best = YoloPeople(conf=0.4), (0.0, 0)
    for t in info.duration * (np.arange(8) + 0.5) / 8:
        img = read_frame(video, t, 1280)
        n = 0 if img is None else len(finder(img))
        best = (float(t), n) if n > best[1] else best
    return best


def try_engine(name, clip, info, fps) -> str:
    with tempfile.TemporaryDirectory() as work:
        engine = MAKE[name](Path(work), info.duration)
        try:
            r = engine.run(str(clip), info, 0.0, info.duration, fps=fps, on_progress=Progress(NAMES[name]))
        finally:
            log_run(work)
            engine.close()
    s, people = r.stats, r.table["id"].nunique()
    text = f"{people} numbers in 2 seconds." if people else "It ran, but it found nobody in these 2 seconds."
    if name != "current":
        text += (f" {s['frames_per_sec']:.1f} pictures per second, so one part of {LENGTH:g} seconds takes about "
                 f"{max(1, round(LENGTH * fps / s['frames_per_sec'] / 60))} min.")
    if s["peak_gpu_gb"]:
        text += f" Graphics memory used: {s['peak_gpu_gb']:g} GB."
    return text + "".join(f"\n      {x}" for x in s.get("notes", []) if name != "current")


def quick_check(videos, args) -> int:
    """One line per thing that has to work, each with OK or PROBLEM."""
    bad = []

    def line(what, job, *a, show=lambda x: x):
        try:
            answer = job(*a)
            say(f"OK       {what}: {show(answer)}")
            return answer
        except Exception as exc:
            say(f"PROBLEM  {what}: {plain(exc)}")
            bad.append(what)

    def card():
        if not graphics_card():
            raise EngineError("none found. SAM 2.1 and SAM 3 need one. On Colab: Runtime > Change runtime type.")
        return graphics_card()
    line("Graphics card", card)
    if "sam3" in args.engines:
        line("Access to SAM 3", apart, sam3_access, show=lambda _: "yes")
    infos = {v: line(v.name, open_video, v, show=lambda i: f"can be read, {i.width} x {i.height}, {clock(i.duration)}")
             for v in videos}
    video, info = next(((v, i) for v, i in infos.items() if i), (None, None))
    if video:
        best = line("Finding people", apart, busiest, video, info,
                    show=lambda b: f"up to {b[1]} people in 8 test pictures" if b[1] else
                    "it works, but there was nobody in 8 test pictures. Is this the right video?")
        with tempfile.TemporaryDirectory() as work:
            t0, fps = max(0.0, min((best or (info.duration / 2,))[0] - 1, info.duration - 2)), min(30.0, info.fps)
            clip = write_video(Path(work) / "test.mp4", (img for _, img in iter_frames(video, t0, t0 + 2, fps)), fps)
            say(f"         Now each tracker does 2 seconds of {video.name}, from {clock(t0)}. "
                "This downloads the models.")
            for name in args.engines:
                line(NAMES[name], apart, try_engine, name, clip, probe(clip), min(args.fps, fps))
    say()
    say("Everything works. You can start the full comparison." if not bad else
        f"With a problem: {', '.join(bad)}. Read the lines above. The full comparison still runs with everything "
        f"that is OK.\nThe full error texts are in {LOG} .")
    return 0


# ------------------------------------------------------------------ all together
def compare(video, here, args, name):
    here.mkdir(parents=True, exist_ok=True)
    (here / "problem.json").unlink(missing_ok=True)
    saved = read_json(here / "plan.json").get("parts", [])
    ready = [(here / p["folder"] / n / "video.mp4").is_file() for p in saved for n in args.engines]
    if not args.work or ready and all(ready):              # nothing left to do: no copy needed
        return compare_here(video, here, args, name)
    open_video(video)
    with tempfile.TemporaryDirectory(dir=args.work) as near:
        try:
            say("  Copying the video to this computer's own disk ...")
            video = Path(shutil.copy(video, near))
        except OSError as exc:
            say(f"  That did not work, so it is read from where it is. {plain(exc)}")
        compare_here(video, here, args, name)


def compare_here(video, here, args, name):
    truth = find_truth(video, args.truth)
    info, plan = prepare(video, here, args, truth)
    args.plans[name] = dict(plan, info=info, truth=truth)
    say(f"  {info.width} x {info.height}, {clock(plan['duration'])}. {plan['camera']['note']}")
    for x in plan["notes"]:
        say(f"  {x}")
    for p in plan["parts"]:
        say(f"  Part {p['part']}, {clock(p['t0'])} to {clock(p['t1'])}: {p['reason']}")
    fps = min(args.fps, info.fps)
    for engine in args.engines:
        track(engine, video, info, plan, here, fps)
    start_marking(plan, here, args.engines, fps)
    say("  Making the pictures and videos ...")
    for p in plan["parts"]:
        try:
            draw(video, info, plan, p, here, args.engines, fps)
        except Exception as exc:
            say(f"  The pictures of part {p['part']} could not be made. {plain(exc)}")


def options(argv):
    def names(text):
        chosen = [n.strip().lower() for n in text.split(",") if n.strip()]
        if not chosen or set(chosen) - set(NAMES):
            raise argparse.ArgumentTypeError(f"choose from {', '.join(NAMES)}")
        return [n for n in NAMES if n in chosen]

    def parts(text):
        found = sorted(read_windows(text)) if text.strip().lower() != "auto" else []
        if any(b[0] < a[1] for a, b in zip(found, found[1:])):
            raise argparse.ArgumentTypeError("the parts must not overlap")
        return found
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True, help="video files, or a folder with videos")
    ap.add_argument("--out", required=True, help="folder for the results")
    ap.add_argument("--engines", type=names, default=list(NAMES), help="default: current,sam2,sam3")
    ap.add_argument("--windows", type=parts, default=[], help="auto (default), or seconds, for example 5-15,20-35")
    ap.add_argument("--moments", type=int, default=4, help="hard parts per video; one calm part is added (default 4)")
    ap.add_argument("--minutes", type=float, default=0, help="use only the first so many minutes of each video "
                    "(default: all). The current tracker goes through all of it, which takes hours for a long video")
    ap.add_argument("--truth", help="folder with <video>_truth.csv files from tools/mark_people.html")
    ap.add_argument("--work", help="fast disk to copy each video to while it is used, for videos on Google Drive")
    ap.add_argument("--fps", type=float, default=10, help="pictures per second that the trackers see (default 10)")
    ap.add_argument("--zip-mb", type=float, default=100,
                    help="above this size, videos are left out of the zip (default 100)")
    ap.add_argument("--quick", action="store_true", help="only test the set-up: each tracker on 2 seconds of a video")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    global LOG
    args = options(argv)
    args.plans, out = {}, Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "log.txt"
    log(f"START {json.dumps(machine())} {' '.join(sys.argv[1:] if argv is None else argv)}")
    videos = find_videos(args.videos)
    if not videos:
        say(f"No videos found in {', '.join(args.videos)} . Put them there (mp4, mov, avi, mkv, webm) and try again.")
        return 2
    if args.quick:
        return quick_check(videos, args)
    try:
        for n, (video, name) in enumerate(videos.items(), 1):
            say(f"\nVideo {n} of {len(videos)}: {video.name}")
            try:
                compare(video, out / name, args, name)
            except Exception as exc:
                text = plain(exc)
                write_json(out / name / "problem.json", dict(problem=text))
                say(f"  PROBLEM. {text}")
            report(out, videos, args)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # Colab may send it twice
        say("\nStopped. Everything finished so far is saved. Run it again to go on from here.")
        report(out, videos, args)
    target, left_out = pack(out, videos.values(), args.zip_mb)
    say(f"\nDone. Read this first: {out / 'results.md'}")
    say(f"One file with everything to look at: {target} ({target.stat().st_size / 1e6:.0f} MB)")
    if left_out:
        say(f"  {len(left_out)} videos were left out of it to keep it small. They are still in {out} .")
    say("This file contains pictures of the people in your videos. Share it only with people who may see them.")
    say("To ask for help, results.md and log.txt are enough. They contain no pictures, only the names of your video files.")
    say("The videos and pictures were not sent anywhere.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
