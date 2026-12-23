"""The people trackers that are compared: SAM 3, SAM 2.1 and the current one (run_classroom.py).

Every engine has run(video, info, t0, t1, fps) -> EngineResult and close(). Nothing here has run on a GPU yet: the SAM
code was written against the source of transformers 5.27.1 and only its plain-numpy part has been tested.

Memory does not grow with the length of a window. Pictures are given to the models one at a time: the library's own way
keeps every picture of the window, which is 0.9 GB for 15 s at 10 fps in half precision, plus 0.9 GB for the full-size
pictures of a 1080p video or 3.7 GB for 4K. What the library remembers about past frames is dropped as soon as it is no
longer read (see forget). torch, transformers and ultralytics are imported only when an engine is used.
"""
from __future__ import annotations

import gc
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import video_io

REPO = Path(__file__).resolve().parent.parent
COLUMNS = ["t", "frame", "id", "x1", "y1", "x2", "y2", "score", "area"]
TRANSFORMERS = "5.27.1"   # the version whose source this file was checked against
MAP_SIDE = 640            # longest side of the label maps; boxes and areas are measured at this size too
SPECK = 0.02              # loose bits smaller than this share of a person's mask are dropped
SLIVER = 0.02             # less than this share of the usual size left: the person is hidden, no row
CHECK_SECONDS = 1.0       # SAM 2.1: how often the detector looks for people without a mask


class EngineError(RuntimeError):
    """The message is meant for the user. The technical cause is chained to it."""


@dataclass
class EngineResult:
    table: pd.DataFrame                             # COLUMNS, one row per person per frame where they can be seen
    labels: dict = field(default_factory=dict)      # {t: uint16 picture, value = id, 0 = nobody}, one per second
    stats: dict = field(default_factory=dict)       # seconds, frames, frames_per_sec, peak_gpu_gb, notes


# ---------------------------------------------------------------------------------------------------------------------
# Plain logic on numpy arrays (tested in tests/test_engines_logic.py)
# ---------------------------------------------------------------------------------------------------------------------
def greedy_nms(iou, scores, limit: float) -> np.ndarray:
    """Which candidates stay: best score first, and one goes when it overlaps an already kept one by more than limit."""
    keep = np.zeros(len(scores), bool)
    for i in np.argsort(-np.asarray(scores, np.float64), kind="stable"):
        keep[i] = not (iou[i][keep] > limit).any()
    return keep


def box_iou(a, b) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4)[:, None], np.asarray(b, float).reshape(-1, 4)[None]
    inter = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    return inter / np.maximum(union, 1e-9)


def mask_box(mask) -> tuple[int, int, int, int] | None:
    """x1, y1, x2, y2 around a mask (x2 and y2 are one past the last pixel), or None when it is empty."""
    xs, ys = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1) if len(xs) else None


def clean_mask(mask, speck: float = SPECK) -> np.ndarray:
    """The mask without loose bits smaller than `speck` of its size. A person cut in two by a desk keeps both parts."""
    box = mask_box(mask)
    if box is None:
        return mask
    x1, y1, x2, y2 = box
    edges = np.diff(np.pad(mask[y1:y2, x1:x2], ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)      # horizontal runs of mask pixels: row, first column, one past the last
    ends = np.nonzero(edges == -1)[1]
    wide = x2 - x1 + 2                         # runs i and j touch when they are in neighbour rows and share a corner
    first = np.searchsorted(rows * wide + ends, (rows + 1) * wide + starts, "left")
    last = np.searchsorted(rows * wide + starts, (rows + 1) * wide + ends, "right")
    part = list(range(len(rows)))

    def root(i):
        while part[i] != i:
            part[i] = i = part[part[i]]
        return i

    for i, (a, b) in enumerate(zip(first.tolist(), last.tolist())):
        for j in range(a, b):
            part[root(j)] = root(i)
    part = np.array([root(i) for i in range(len(rows))])
    size = np.bincount(part, weights=ends - starts, minlength=len(rows))
    small = size[part] < speck * size.sum()
    if not small.any():
        return mask
    mask = mask.copy()
    for r, a, b in zip(rows[small] + y1, starts[small] + x1, ends[small] + x1):
        mask[r, a:b] = False
    return mask


def paint(logits, masks, numbers) -> np.ndarray:
    """uint16 picture with each person's number on their pixels. Where two masks overlap, the surer one wins."""
    label = np.zeros(masks.shape[1:], np.uint16)
    if len(masks):
        inside = masks.any(0)
        best = np.where(masks, logits, -np.inf).argmax(0)
        label[inside] = np.asarray(numbers, np.uint16)[best[inside]]
    return label


class Sheet:
    """Collects one window: table rows, label maps, and the numbers 1, 2, 3 ... in the order people are first seen."""

    def __init__(self, full_size, fps: float):
        self.full, self.fps = full_size, float(fps)
        self.map = video_io.fit(*full_size, MAP_SIDE)      # (width, height)
        self.rows, self.labels, self.numbers, self.usual = [], {}, {}, {}

    def add(self, k: int, t: float, keys, logits, scores):
        """Frame k of the window. keys: the engine's own ids. logits: (people, h, w) at map size, above 0 = person.
        A person with (almost) nothing left of the mask is hidden: no row on this frame, the number stays theirs. When
        the small rest stays for some seconds it counts again: somebody who was close before may be far away now."""
        w, h = self.map
        sx, sy = self.full[0] / w, self.full[1] / h
        masks = [clean_mask(m) for m in np.asarray(logits) > 0] if len(keys) else []
        seen = []
        for i, (key, mask, score) in enumerate(zip(keys, masks, scores)):
            area = int(mask.sum())
            usual = self.usual.get(key, area)
            sliver = area < SLIVER * usual
            if area:                                           # follows slow changes: about 1 s, or 3 s for a sliver
                self.usual[key] = usual + (area - usual) / max(1.0, self.fps * (3 if sliver else 1))
            if not area or sliver:
                continue
            number = self.numbers.setdefault(key, len(self.numbers) + 1)
            x1, y1, x2, y2 = mask_box(mask)
            self.rows.append((round(t, 3), k, number, round(x1 * sx, 1), round(y1 * sy, 1), round(x2 * sx, 1),
                              round(y2 * sy, 1), round(float(score), 4), round(area * sx * sy)))
            seen.append((i, number))
        if k == round(round(k / self.fps) * self.fps):     # the frame nearest to a whole second of the window
            idx = [i for i, _ in seen]
            self.labels[round(t, 3)] = paint(np.asarray(logits)[idx], np.stack([masks[i] for i in idx]),
                                             [n for _, n in seen]) if seen else np.zeros((h, w), np.uint16)

    def result(self, stats: dict) -> EngineResult:
        return EngineResult(pd.DataFrame(self.rows, columns=COLUMNS), self.labels, stats)


class Delay:
    """Holds frames back until they can no longer change. SAM 3 may take back a person until `frames` - 1 frames after
    they first appeared (a double, or something the detector did not see again)."""

    def __init__(self, frames: int):
        self.frames, self.waiting, self.removed = max(1, int(frames)), deque(), set()

    def push(self, item, removed=()) -> list:
        """Adds a frame; gives back the frames that are final now."""
        self.removed.update(removed)
        self.waiting.append(item)
        return [self.waiting.popleft()] if len(self.waiting) >= self.frames else []

    def rest(self) -> list:
        out, self.waiting = list(self.waiting), deque()
        return out


def forget(session, frame: int, maskmem: int, pointers: int, max_cond: int, own=lambda x: x):
    """Drops what the library stored about past frames and never reads again (it never drops anything itself, about
    3.5 MB per person per frame). Call it when `frame` is finished and the next one is frame + 1, going forward only.

    These must stay for every person; _gather_memory_frame_outputs and _get_object_pointers read them on frame + 1:
      tracked frames       maskmem_* of the last maskmem - 1 frames, object_pointer of the last pointers - 1 frames
      conditioning frames  (the person was added or refreshed there) object_pointer of ALL of them, whatever their age;
                           maskmem_* of the max_cond newest (-1: of all) and of those in the last maskmem - 1 frames
    pred_masks and object_score_logits are read only on their own frame, high_res_masks not at all. Hotstart and
    remove_object read no stored outputs, but remove_object needs the outer keys of every dict, so those stay.
    own: copies a tensor. The memory of one frame is one block for all people, so a slice that is kept for long would
    keep the whole block alive."""
    memory_from, pointer_from = frame + 2 - maskmem, frame + 2 - pointers
    for store in session.output_dict_per_obj.values():
        tracked, cond = store["non_cond_frame_outputs"], store["cond_frame_outputs"]
        for t in [t for t in tracked if t < min(memory_from, pointer_from)]:
            del tracked[t]
        newest = sorted(cond)[-max_cond:] if max_cond > 0 else list(cond)
        for out_by_frame, always in ((tracked, ()), (cond, newest)):
            for t, out in out_by_frame.items():
                memory = t >= memory_from or t in always
                for key in list(out):
                    if key != "object_pointer" and not (memory and key.startswith("maskmem")):
                        del out[key]
                    elif t == frame and out_by_frame is cond and key.startswith("maskmem"):
                        out[key] = own(out[key])
    for per_person in (session.mask_inputs_per_obj, session.point_inputs_per_obj, session.frames_tracked_per_obj):
        for by_frame in per_person.values():
            by_frame.clear()                   # only the current frame is ever looked up


def trim_notes(session, unmatched: int, doubles: int):
    """SAM 3 only: its notes per frame are copied on every frame and grow. The scores and hidden ids of past frames are
    never read; of the two lists only "has it reached the limit" is asked, so the last `limit` entries are enough."""
    session.obj_id_to_tracker_score_frame_wise = defaultdict(dict)
    session.suppressed_obj_ids = defaultdict(set)
    for lists, limit in ((session.unmatched_frame_inds, unmatched), (session.overlap_pair_to_frame_inds, doubles)):
        for frames in lists.values():
            del frames[:-max(1, limit)]


def feed_side(width: int, height: int, side: int) -> int | None:
    """Longest side to decode a video at for a model that squeezes every picture to side x side. The short side stays at
    least `side`, so the model sees the same detail. None: full size."""
    longest = math.ceil(side * max(width, height) / min(width, height))
    return longest if longest < max(width, height) else None


def uncovered(boxes, masks, share: float = 0.5) -> list[int]:
    """Which detector boxes stand for somebody without a mask. boxes: (n, 4) in mask pixels, masks: (people, h, w) bool.
    Boxes and masks are paired one to one first, so two people behind each other need two masks. A box that is left over
    is still covered when its head zone (upper middle part) is mostly mask: a second box on the same body."""
    h, w = masks.shape[1:]
    boxes = np.clip(np.asarray(boxes, float).reshape(-1, 4), 0, [w, h, w, h])
    iou = box_iou(boxes, [mask_box(m) or (0, 0, 0, 0) for m in masks])
    paired = set()
    while iou.size and iou.max() >= share:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        paired.add(int(i))
        iou[i], iou[:, j] = 0, 0
    filled, free = masks.any(0) if len(masks) else np.zeros((h, w), bool), []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        zone = filled[int(y1):math.ceil(y1 + 0.3 * (y2 - y1)),
                      int(x1 + 0.25 * (x2 - x1)):math.ceil(x2 - 0.25 * (x2 - x1))]
        if i not in paired and zone.size and zone.mean() < share:
            free.append(i)
    return free


def same_body(mask, others, share: float = 0.5) -> bool:
    """Is a new mask empty, or mostly the same pixels as a mask that is already there?"""
    area = int(mask.sum())
    return not area or any(m.any() and (mask & m).sum() >= share * min(area, m.sum()) for m in others)


class NewPeople:
    """Which detector boxes may become new people. In the first picture every clear box. Later only a box that had no
    mask in two checks in a row: less than two body lengths apart (longest side of the box). One is not enough: in a
    second, somebody who walks gets further than their box is high when desks hide the legs or the camera looks down."""

    def __init__(self, sure: float = 0.6):
        self.sure, self.waiting = sure, None

    def check(self, boxes, scores, masks) -> list[int]:
        """Indices of the boxes to start, best score first."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        free = sorted(uncovered(boxes, masks), key=lambda i: -scores[i])
        if self.waiting is None:
            start = [i for i in free if scores[i] >= self.sure]
        else:
            start = [i for i in free if any(self._near(boxes[i], b) for b in self.waiting)]
        self.waiting = [boxes[i] for i in free if i not in start]
        return start

    @staticmethod
    def _near(a, b) -> bool:
        return math.dist(a[:2] + a[2:], b[:2] + b[2:]) / 2 <= 2 * max(*(a[2:] - a[:2]), *(b[2:] - b[:2]))


def _chain(exc) -> list:
    out = []
    while exc is not None and all(exc is not e for e in out):
        out.append(exc)
        exc = exc.__cause__ or exc.__context__
    return out


def is_out_of_memory(exc) -> bool:
    return any(type(e).__name__ == "OutOfMemoryError" or re.search(r"CUDA.*out of memory|ALLOC_FAILED", str(e))
               for e in _chain(exc))


def explain(exc, model_id: str = "", has_token: bool = False) -> str:
    """What went wrong and what to do about it, in plain words."""
    chain = _chain(exc)
    names, text = {type(e).__name__ for e in chain}, " ".join(str(e) for e in chain)
    page = f"https://huggingface.co/{model_id}"
    if is_out_of_memory(exc):
        return ("The graphics card ran out of memory, also with smaller pictures. Restart the runtime so that nothing "
                "else uses the card, or choose a card with more memory.")
    if "GatedRepoError" in names or "gated repo" in text.lower():
        ask = f"Open {page} , sign in, ask for access and wait for the yes."
        if has_token:
            return (f"Your Hugging Face account may not use {model_id} yet. {ask} If you already have access, make a "
                    "new token of the type Read at https://huggingface.co/settings/tokens and use that one.")
        return (f"{model_id} is only for people who asked for access, and no Hugging Face token was found. 1. {ask} "
                "2. Make a token of the type Read at https://huggingface.co/settings/tokens . "
                "3. On Colab, save it under Secrets (key symbol on the left) as HF_TOKEN and allow this notebook to "
                "use it. On your own computer, run: hf auth login")
    if "RepositoryNotFoundError" in names or re.search(r"\b401\b|[Ii]nvalid (user )?token|[Ii]nvalid cred", text):
        return (f"Hugging Face did not accept the request for {model_id}. Check the name, and make a new token at "
                "https://huggingface.co/settings/tokens if yours is old.")
    if re.search(r"couldn't connect|connection error|Max retries|offline mode|Name or service", text, re.I):
        return "Could not reach huggingface.co to download the model. Check the internet connection and try again."
    if names & {"ImportError", "ModuleNotFoundError"} or "module transformers has no" in text:
        return (f"Something is missing or too old on this computer: {text.splitlines()[0]} . "
                f"Run: pip install transformers=={TRANSFORMERS} ultralytics , then restart the runtime.")
    first = next(iter(str(exc).splitlines()), "")
    return f"Unexpected problem: {type(exc).__name__}: {first[:300]}"


def cut_window(tracks: pd.DataFrame, times, scale, t0: float, t1: float, fps: float) -> pd.DataFrame:
    """Rows of run_classroom.py's tracks table for t0, t0 + 1/fps, ... below t1. times[f]: when native frame f comes on
    screen. scale: (x, y) from its pixels to displayed ones. The head points stay in extra columns for fair scoring."""
    # the last picture stays on screen as long as pictures usually do here, like in video_io.iter_frames
    end = times[-1] + (np.median(np.diff(times)) if len(times) > 1 else 1 / fps) - video_io.LATE
    wanted = t0 + np.arange(max(0, math.ceil((min(t1, end) - t0) * fps - 1e-6))) / fps
    native = np.clip(np.searchsorted(times, wanted + video_io.LATE, "right") - 1, 0, None)
    heads = [f"{p}_{a}" for p in ("nose", "l_eye", "r_eye", "l_ear", "r_ear") for a in ("x", "y", "conf")]
    out = pd.DataFrame({"t": np.round(wanted, 3), "frame": np.arange(len(wanted)), "native": native}).merge(
        tracks.rename(columns={"frame": "native", "stable_id": "id", "conf": "score"})
        [["native", "id", "x1", "y1", "x2", "y2", "score", *(c for c in heads if c in tracks)]]
        .astype({"native": int}), on="native")
    for c in out.columns:
        if c in ("x1", "x2") or c.endswith("_x"):
            out[c] = out[c] * scale[0]
        elif c in ("y1", "y2") or c.endswith("_y"):
            out[c] = out[c] * scale[1]
    out["area"] = np.nan
    return out[COLUMNS + [c for c in heads if c in out]].sort_values(["frame", "id"], ignore_index=True)


def native_times(packets: str, start: float, frames: int, rate: float) -> np.ndarray:
    """When each native frame comes on screen, from ffprobe lines "time,flags". Phone videos have an uneven rate, and
    run_classroom.py only counts frames. Falls back to an even rate when the counts cannot fit."""
    found = sorted(float(p[0]) for p in (line.split(",") for line in packets.split())
                   if len(p) > 1 and p[0] not in ("", "N/A") and "D" not in p[1])      # D: not shown (edit list)
    if len(found) < max(2, frames):
        return np.arange(max(1, frames)) / rate
    return np.array(found) - start


# ---------------------------------------------------------------------------------------------------------------------
# Models (thin: everything that can be decided without torch is above)
# ---------------------------------------------------------------------------------------------------------------------
class _BadNumbers(Exception):
    """Half precision overflowed."""


class _OneFrame(dict):
    """Frame store that only holds the current picture. The library takes len() as the length of the video and looks
    back at most that many frames, so it has to answer 'long' (with 1 it would even divide by zero)."""

    def __len__(self):
        return 10 ** 9


def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise EngineError("PyTorch is not installed here. Use the Colab notebook, or run: "
                          "pip install torch torchvision") from exc


def _device(torch, device):
    device = torch.device(device or "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise EngineError("No graphics card (GPU) found, and this model is far too slow without one. On Colab choose "
                          "Runtime > Change runtime type > T4 GPU, then run all cells again.")
    return device


def _best_dtype(torch, device):
    """bfloat16 where the card really has it. A T4 only imitates it, slowly: float16 there. float32 without a card."""
    if device.type != "cuda":
        return torch.float32
    try:
        real = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:                          # older torch has no such argument
        real = torch.cuda.get_device_properties(device).major >= 8
    return torch.bfloat16 if real else torch.float16


def _finite(numbers, what: str):
    """Gives the numbers back, or stops when half precision broke them. The scores have to be checked as well as the
    masks: for the library a broken score means 'cannot be seen', and it swaps the mask for a clean empty one."""
    if not sys.modules["torch"].isfinite(numbers).all():
        raise _BadNumbers(f"{what} are not finite")
    return numbers


def _free():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _has_token() -> bool:
    try:
        import huggingface_hub
        return bool(huggingface_hub.get_token())
    except Exception:
        return False


class _SamEngine:
    side = small_side = 0                      # the model squeezes every picture to side x side

    def __init__(self, device=None, dtype=None, model_id: str = ""):
        self.asked_device, self.dtype, self.model_id = device, dtype, model_id
        self.device = self.model = self.processor = None
        self.notes, self.load_notes = [], []

    def run(self, video, info, t0: float, t1: float, fps: float = 10, prompt: str = "person",
            on_progress=None) -> EngineResult:
        """on_progress(done, total) is called after every picture."""
        torch, self.notes = _torch(), []
        self.device = _device(torch, self.asked_device)
        self.dtype = getattr(torch, self.dtype) if isinstance(self.dtype, str) else \
            self.dtype or _best_dtype(torch, self.device)
        while True:                            # at most two retries: smaller pictures, full precision
            try:
                return self._once(torch, video, info, t0, t1, fps, prompt, on_progress)
            except EngineError:
                raise
            except Exception as exc:
                if is_out_of_memory(exc) and self.side > self.small_side:
                    # Fewer frames per second would not help: what is kept per person does not depend on it.
                    self.side = self.small_side
                    note = (f"The graphics card ran out of memory, so the pictures were made smaller ({self.side} "
                            "pixels). Small or far away people may be followed less well.")
                elif isinstance(exc, _BadNumbers) and self.dtype != torch.float32:
                    self.dtype = torch.float32
                    note = "The fast number format gave broken results here, so the exact one was used (slower)."
                else:
                    self._unload()             # a half loaded model must not be used for the next window
                    raise EngineError(explain(exc, self.model_id, _has_token())) from exc
            # Only here, outside the except block, is the error gone, and with it the tensors its traceback held.
            self.load_notes.append(note)
            self._unload()

    def _once(self, torch, video, info, t0, t1, fps, prompt, on_progress) -> EngineResult:
        if self.model is None:
            import transformers
            self._load(torch, transformers)
            if transformers.__version__ != TRANSFORMERS:
                self.load_notes.append(f"transformers {transformers.__version__} is installed; this code was checked "
                                       f"against {TRANSFORMERS}.")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        sheet, store, start = Sheet((info.width, info.height), fps), _OneFrame(), time.time()
        total = max(1, math.ceil((min(t1, info.duration) - max(0.0, t0)) * fps - 1e-6))
        done = 0

        def feed():
            nonlocal done
            for k, (t, rgb) in enumerate(video_io.iter_frames(video, t0, t1, fps, feed_side(*sheet.full, self.side))):
                store.clear()
                store[k] = self.processor(images=rgb, size={"height": self.side, "width": self.side},
                                          device=self.device, return_tensors="pt").pixel_values[0].to(self.dtype)
                yield k, t, rgb
                done = k + 1
                if on_progress:
                    on_progress(done, total)

        with torch.inference_mode():
            self._track(torch, feed(), store, sheet, prompt)
        seconds = time.time() - start
        if not sheet.rows:
            self.notes.append("Nobody was found in this part of the video.")
        return sheet.result(dict(
            seconds=round(seconds, 2), frames=done, frames_per_sec=round(done / max(seconds, 1e-9), 3),
            peak_gpu_gb=round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2) if cuda else None,
            notes=list(dict.fromkeys(self.load_notes + self.notes)), model=self.model_id,
            dtype=str(self.dtype).replace("torch.", ""), model_side=self.side))

    def _session(self, store):
        session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
        session.processed_frames = store
        return session

    @staticmethod
    def _to_map(torch, logits, size) -> np.ndarray:
        """(people, a, a) mask scores from the model -> float32 numpy at the size of the label map."""
        big = torch.nn.functional.interpolate(logits[:, None].float(), size=size[::-1], mode="bilinear",
                                              align_corners=False)[:, 0]
        return _finite(big, "the masks").cpu().numpy()

    def _unload(self):
        self.model = self.processor = None
        _free()

    def close(self):
        """Frees the graphics card. The engine loads its model again when it is used again."""
        self._unload()


def _nms_masks(pred_probs, pred_masks, prob_threshold, iou_threshold):
    """Same arguments, result and rule as nms_masks in modeling_sam3_video.py, without the optional 'kernels' package.
    pred_probs (n,), pred_masks (n, h, w) scores -> bool (n,)."""
    torch = sys.modules["torch"]
    keep = _finite(pred_probs, "the detector scores") > prob_threshold
    chosen = torch.nonzero(keep)[:, 0]
    if len(chosen) > 1:
        flat = (pred_masks[chosen] > 0).flatten(1).float()     # float32 counts pixels exactly up to 16 million
        inter = flat @ flat.T
        area = inter.diagonal()
        iou = inter / (area[:, None] + area[None] - inter).clamp(min=1)
        good = greedy_nms(iou.cpu().numpy(), pred_probs[chosen].float().cpu().numpy(), iou_threshold)
        keep[chosen] = torch.from_numpy(good).to(keep.device)
    return keep


def _repair_sam3(model) -> SimpleNamespace:
    """Two faults in Sam3VideoModel 5.27.1, found by comparing it with the original facebookresearch/sam3 code. The
    methods are wrapped on this one model object; the library calls all three by keyword. Returns an object with the
    tracker's scores of the current frame, by id.

    1. build_outputs and the tracker scores pair masks with session.obj_ids AFTER hotstart removed somebody, so on that
       frame everyone behind the removed person gets the mask of the person before them. Here: ids from before.
    2. Adding a person re-runs the tracker for everybody and replaces the memory of this frame (cleaned of overlaps) by
       a hard-edged raw mask. The original tracks new people apart. Here: the others get their own memory back."""
    propagate, add_new, build = model.run_tracker_propagation, model._tracker_add_new_objects, model.build_outputs
    state = SimpleNamespace(ids=[], scores={})

    def run_tracker_propagation(**kw):
        state.ids = list(kw["inference_session"].obj_ids)
        masks, logits = propagate(**kw)        # (people, h, w), (people,)
        state.scores = dict(zip(state.ids, _finite(logits, "the tracker scores").float().sigmoid().tolist()))
        return masks, logits

    def _tracker_add_new_objects(**kw):
        frame = kw["frame_idx"]
        stores = [s["non_cond_frame_outputs"] for s in kw["inference_session"].output_dict_per_obj.values()]
        before = [(s, s[frame]) for s in stores if frame in s]
        add_new(**kw)
        for s, out in before:
            s[frame] = out

    def build_outputs(**kw):
        session = kw["inference_session"]
        after, session.obj_ids = session.obj_ids, state.ids
        try:
            return build(**kw)
        finally:
            session.obj_ids = after

    model.run_tracker_propagation = run_tracker_propagation
    model._tracker_add_new_objects = _tracker_add_new_objects
    model.build_outputs = build_outputs
    return state


class Sam3Engine(_SamEngine):
    """SAM 3 video with a text prompt: finds and follows everybody itself. Gated weights: needs a Hugging Face account
    with access. The library already follows people one after the other, so there is nothing to split up. Computed from
    the tensor sizes, not measured: about 15 MB per person is remembered, and storing one frame takes about 30 MB per
    person for a moment. 35 people: about 1.5 GB on top of the model."""
    side, small_side = 1008, 672               # 672: 48 patches of 14, two whole attention windows of 24

    def __init__(self, device=None, dtype=None, model_id: str = "facebook/sam3"):
        super().__init__(device, dtype, model_id)

    def _load(self, torch, transformers):
        config = {}
        if self.side != Sam3Engine.side:       # the setter passes the size on to every part of the model
            config["config"] = transformers.Sam3VideoConfig.from_pretrained(self.model_id)
            config["config"].image_size = self.side
        # dtype goes to from_pretrained, not to .to(): .to(dtype) would also round the float32 position tables.
        # Attention: PyTorch's own (sdpa) is the default; flash attention is never asked for.
        model = transformers.Sam3VideoModel.from_pretrained(self.model_id, dtype=self.dtype, **config)
        self.model = model.to(self.device).eval()
        self.processor = transformers.Sam3VideoProcessor.from_pretrained(self.model_id)
        self.repair = _repair_sam3(self.model)
        module = sys.modules[type(self.model).__module__]
        module.nms_masks = _nms_masks          # run_detection, its only caller, looks the name up in the module
        # Without the kernel every area comes back as h * w + 1, so ask for the area of one single pixel.
        probe = torch.zeros((1, 1, 8, 8), dtype=torch.bool, device=self.device)
        probe[0, 0, 2, 2] = True
        if int(module._get_connected_components_with_padding(probe)[1][0, 0, 2, 2]) != 1:
            self.load_notes.append("The optional 'kernels' package does not work here, so SAM 3 does not fill small "
                                   "holes in its masks. Double people are removed by our own code, and loose specks "
                                   "too, so the result does not depend on it.")

    def _track(self, torch, feed, store, sheet, prompt):
        # model(session, frame_idx=k) is what propagate_in_video_iterator calls. Passing frame= instead would be the
        # streaming mode, which turns off the removal of doubles in the first frames (hotstart).
        model, tracker = self.model, self.model.tracker_model
        session = self._session(store)
        self.processor.add_text_prompt(session, prompt)
        limits = tracker.num_maskmem, tracker.config.max_object_pointers_in_encoder, tracker.config.max_cond_frame_num
        delay = Delay(model.hotstart_delay)

        def write(k, t, ids, logits, scores):
            stay = [i for i, key in enumerate(ids) if key not in delay.removed]
            sheet.add(k, t, [ids[i] for i in stay], self._to_map(torch, logits[stay], sheet.map) if stay else [],
                      [scores[i] for i in stay])

        for k, t, _ in feed:
            out = model(inference_session=session, frame_idx=k)
            ids = sorted(out.obj_id_to_mask)
            logits = torch.cat([out.obj_id_to_mask[i] for i in ids]).to(torch.float16) if ids else None
            # score of this frame from the tracker; on somebody's first frame there is only the detector's
            scores = [self.repair.scores.get(i, out.obj_id_to_score.get(i, 0.0)) for i in ids]
            for item in delay.push((k, t, ids, logits, scores), out.removed_obj_ids):
                write(*item)
            forget(session, k, *limits, own=torch.clone)
            trim_notes(session, model.hotstart_unmatch_thresh, model.hotstart_dup_thresh)
        for item in delay.rest():
            write(*item)
        if delay.removed:
            self.notes.append(f"SAM 3 took back {len(delay.removed)} short-lived doubles or false finds.")


class YoloPeople:
    """Person boxes from the detector this repo already uses. Give it an RGB picture, get (n, 5): x1, y1, x2, y2, score
    in the pixels of that picture."""

    def __init__(self, device=None, conf: float = 0.4, weights=REPO / "yolo11m-pose.pt"):
        self.device, self.conf, self.weights, self.model = device, conf, str(weights), None

    def load(self):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(self.weights)    # downloads the file when it is not there

    def __call__(self, rgb) -> np.ndarray:
        self.load()
        side = min(1280, math.ceil(max(rgb.shape[:2]) / 32) * 32)      # same rule as run_classroom.py
        boxes = self.model(rgb[:, :, ::-1].copy(), conf=self.conf, imgsz=side, device=self.device,
                           verbose=False)[0].boxes                    # numpy pictures must be BGR
        return np.hstack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()[:, None]])

    def close(self):
        self.model = None
        _free()


class Sam21Engine(_SamEngine):
    """SAM 2.1 video, started from detector boxes. detector: anything called like YoloPeople.

    In 5.27.1 a person can be added to a running session, but that frame is then done again for everybody, and with a
    different (hard-edged) memory of it. So each person has a session of their own, and all sessions share the picture
    and its features, which are computed once. Nothing is lost: the library follows people one by one inside a session
    too. Adding somebody leaves the others exactly as they were, and memory stays low with 35 people."""
    side, small_side = 1024, 768

    def __init__(self, device=None, dtype=None, model_id: str = "facebook/sam2.1-hiera-base-plus", detector=None):
        super().__init__(device, dtype, model_id)
        self.detector = detector

    def _load(self, torch, transformers):
        config = {}
        if self.side != Sam21Engine.side:      # no setter here: every size has to be set by hand
            c = config["config"] = transformers.Sam2VideoConfig.from_pretrained(self.model_id)
            c.image_size = c.prompt_encoder_config.image_size = c.vision_config.backbone_config.image_size = self.side
            c.vision_config.backbone_feature_sizes = [[self.side // n] * 2 for n in (4, 8, 16)]
            c.memory_attention_rope_feat_sizes = [self.side // 16] * 2
        model = transformers.Sam2VideoModel.from_pretrained(self.model_id, dtype=self.dtype, **config)
        self.model = model.to(self.device).eval()
        self.processor = transformers.Sam2VideoProcessor.from_pretrained(self.model_id)
        self.processor.target_size = self.side         # boxes are scaled to this
        self.detector = self.detector or YoloPeople(self.device)
        getattr(self.detector, "load", lambda: None)()

    def _ask(self, torch, people, k):
        """One step for everybody: mask scores (people, 256, 256) and how sure the model is that they can be seen."""
        outs = [self.model(inference_session=p, frame_idx=k) for p in people]
        seen = _finite(torch.cat([o.object_score_logits.flatten() for o in outs]), "the scores")
        return torch.cat([o.pred_masks[0] for o in outs]), seen.float().sigmoid().tolist()

    def _track(self, torch, feed, store, sheet, prompt):
        if prompt != "person":
            self.notes.append(f"SAM 2.1 cannot read text. It follows people, not '{prompt}'.")
        config, people, rule, cache = self.model.config, [], NewPeople(), None
        limits = self.model.num_maskmem, config.max_object_pointers_in_encoder, config.max_cond_frame_num
        every = max(1, round(CHECK_SECONDS * sheet.fps))
        for k, t, rgb in feed:
            maps, scores = np.zeros((0, *sheet.map[::-1]), np.float32), []
            if people:                         # also the hidden ones: their mask is empty until they are back
                logits, scores = self._ask(torch, people, k)
                maps = self._to_map(torch, logits, sheet.map)
            if k % every == 0:
                h, w = rgb.shape[:2]
                found = np.asarray(self.detector(rgb), float).reshape(-1, 5)
                small = found[:, :4] * np.tile([sheet.map[0] / w, sheet.map[1] / h], 2)
                for i in rule.check(small, found[:, 4], maps > 0):
                    new = self._session(store)
                    new.cache = cache = cache or new.cache     # picture features: computed once, used by all
                    self.processor.add_inputs_to_inference_session(
                        inference_session=new, frame_idx=k, obj_ids=1, input_boxes=[[found[i, :4].tolist()]],
                        original_size=(h, w))
                    logits, score = self._ask(torch, [new], k)
                    mask = self._to_map(torch, logits, sheet.map)
                    if not same_body(mask[0] > 0, maps > 0):
                        people.append(new)
                        maps, scores = np.concatenate([maps, mask]), scores + score
            sheet.add(k, t, range(len(people)), maps, scores)
            for p in people:
                forget(p, k, *limits)

    def close(self):
        super().close()
        getattr(self.detector, "close", lambda: None)()


def detect_people(video, info, hz: float = 3.0, detector=None, on_progress=None) -> pd.DataFrame:
    """Person boxes a few times per second over the whole video, to find its hard parts: t, x1, y1, x2, y2, score."""
    own, rows = detector is None, []
    detector = detector or YoloPeople(conf=0.25)
    w, h = video_io.fit(info.width, info.height, 1280)
    scale = np.tile([info.width / w, info.height / h], 2)
    total = max(1, math.ceil(info.duration * hz - 1e-6))
    try:
        for k, (t, rgb) in enumerate(video_io.iter_frames(video, 0.0, None, hz, max_side=1280)):
            rows += [(round(t, 3), *np.round(b[:4] * scale, 1), round(float(b[4]), 4)) for b in detector(rgb)]
            if on_progress:
                on_progress(k + 1, total)
    except ImportError as exc:
        raise EngineError(explain(exc)) from exc
    finally:
        if own:
            detector.close()
    return pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "score"]).astype(float)


class CurrentTracker:
    """The tracker of this repo. It needs the whole video, so run_classroom.py runs once per video (Gemini off) and
    every window is cut out of its table. Boxes only: no label maps, area is empty. Give out_dir to keep its files."""

    def __init__(self, out_dir=None, extra_args=(), python=sys.executable):
        self.temp = None if out_dir else tempfile.TemporaryDirectory(prefix="current_tracker_")
        self.out_dir, self.extra, self.python = Path(out_dir or self.temp.name), [*map(str, extra_args)], python
        self.done = {}

    def run(self, video, info, t0: float, t1: float, fps: float = 10, prompt: str = "person",
            on_progress=None) -> EngineResult:
        key = str(Path(video).resolve())
        if key not in self.done:
            self.done[key] = self._whole_video(key, info, on_progress)
        tracks, times, seconds = self.done[key]
        scale = info.width / (info.stored_width or info.width), info.height / (info.stored_height or info.height)
        return EngineResult(cut_window(tracks, times, scale, max(0.0, t0), min(t1, info.duration), fps), {}, dict(
            seconds=round(seconds, 2), frames=len(times), frames_per_sec=round(len(times) / max(seconds, 1e-9), 3),
            peak_gpu_gb=None, notes=["The current tracker always does the whole video, so its time is for the whole "
                                     "video. It includes making the annotated video."]))

    def _whole_video(self, video, info, on_progress):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem, start = Path(video).stem, time.time()
        log_path, table = self.out_dir / f"{stem}_run.log", self.out_dir / f"{stem}_tracks.csv"
        table.unlink(missing_ok=True)          # never read an old table when the run fails
        # No Gemini keys, and no display: with one, run_classroom.py opens a window and waits for clicks on the floor.
        drop = {"GEMINI_API_KEY", "GOOGLE_API_KEY", "DISPLAY", "WAYLAND_DISPLAY"}
        total = 2 * max(1, round(info.duration * info.fps))    # it goes through the video twice
        frames = 0                             # how many it did: fewer than there are, with --max-seconds
        with open(log_path, "w") as log:
            proc = subprocess.Popen([self.python, "-u", str(REPO / "run_classroom.py"), "--video", video, "--out",
                                     str(self.out_dir), "--no-vlm", *self.extra], cwd=REPO, text=True, errors="replace",
                                    env={k: v for k, v in os.environ.items() if k not in drop},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                for line in proc.stdout:
                    log.write(line)
                    step = re.search(r"\[(progress|render)\] frame (\d+)", line)
                    if step and step[1] == "render":
                        frames = int(step[2])
                    if step and on_progress:
                        on_progress(min(total, int(step[2]) + (total // 2 if step[1] == "render" else 0)), total)
                code = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
        if code != 0 or not table.is_file():
            tail = " | ".join(log_path.read_text(errors="replace").strip().splitlines()[-4:])
            raise EngineError(f"The current tracker stopped with an error. The full text is in {log_path} . "
                              f"Last lines: {tail[-600:]}")
        tracks = pd.read_csv(table)
        frames = max(frames, int(tracks["frame"].max()) + 1 if len(tracks) else 0)
        packets = video_io._ffprobe(video, "-select_streams", str(info.stream), "-show_entries",
                                    "packet=pts_time,flags", "-of", "csv=p=0")
        first = video_io._ffprobe(video, "-show_entries", "format=start_time", "-of", "csv=p=0").strip()
        times = native_times(packets, video_io._ratio(first), frames, info.fps)[:frames or None]
        return tracks, times, time.time() - start

    def close(self):
        """Removes the temporary files. The finished tables stay in memory, so nothing has to run again."""
        if self.temp:
            shutil.rmtree(self.out_dir, ignore_errors=True)
