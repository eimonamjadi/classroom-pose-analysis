"""Find the hard parts of a video: the places where a tracker is most likely to mix people up.

Input is only person boxes at a few pictures per second. Boxes are chained into short tracks, and three things are
counted: people who pass or lean across each other, people who get covered and come back, and people who stand close
together. All distances are relative to the size of the boxes, all times are in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BIN = 0.5             # seconds, time resolution of the search
WEIGHT = dict(cross=3.0, hidden=2.0, meet=1.2, gone=0.7, crowd=1.0)


@dataclass
class Moment:
    t0: float
    t1: float
    reason: str
    score: float


def _overlap(b):
    """For boxes (N, 4): intersection / smaller box and intersection / union, both (N, N)."""
    iw = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
    ih = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
    inter, area = iw.clip(0) * ih.clip(0), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / np.maximum(np.minimum(area[:, None], area[None]), 1e-6),
            inter / np.maximum(area[:, None] + area[None] - inter, 1e-6))


def _frames(dets):
    """Boxes per time, best score first, without double boxes on one person."""
    d = dets.dropna(subset=["t", "x1", "y1", "x2", "y2"])
    d = d[(d.x2 > d.x1) & (d.y2 > d.y1)]
    d = d.assign(score=d["score"].fillna(1.0) if "score" in d else 1.0)
    d = d.sort_values(["t", "score"], ascending=[True, False])
    for t, g in d.groupby("t", sort=True):
        b, s = g[["x1", "y1", "x2", "y2"]].to_numpy(float), g["score"].to_numpy(float)
        _, iou = _overlap(b)
        keep = [i for i in range(len(b)) if not (iou[i, :i] > 0.75).any()]
        yield float(t), b[keep], s[keep]


def _tracks(frames, step):
    """Chains boxes that stay close from one picture to the next. Returns a list of dict(t=[], box=[], score=[])."""
    memory, live, done = max(1.0, 2.1 * step), [], []
    for t, b, s in frames:
        done += [k for k in live if t - k["t"][-1] > memory]
        live = [k for k in live if t - k["t"][-1] <= memory]
        free = set(range(len(b)))
        if live and len(b):
            a = np.array([k["box"][-1] for k in live])
            wa, wb, ha, hb = a[:, 2] - a[:, 0], b[:, 2] - b[:, 0], a[:, 3] - a[:, 1], b[:, 3] - b[:, 1]
            size = 0.5 * (wa[:, None] + wb[None])
            # top middle of the box: it stays put when only the lower body gets covered
            dist = np.hypot((a[:, None, 0] + a[:, None, 2] - b[None, :, 0] - b[None, :, 2]) / 2, a[:, None, 1] - b[None, :, 1])
            cost = dist / size + 0.5 * np.abs(np.log(ha[:, None] / hb[None])) + 0.3 * np.abs(np.log(wa[:, None] / wb[None]))
            for i, j in zip(*np.unravel_index(np.argsort(cost, axis=None), cost.shape)):
                if cost[i, j] > 0.9:
                    break
                if j in free and live[i]["t"][-1] < t:
                    free.remove(j)
                    for key, v in (("t", t), ("box", b[j]), ("score", s[j])):
                        live[i][key].append(v)
        live += [dict(t=[t], box=[b[j]], score=[s[j]]) for j in sorted(free)]
    return done + live


def _events(dets, duration):
    """List of (time, kind, weight) and arrays (times, people in the picture, people close together)."""
    frames = list(_frames(dets))
    times = np.array([t for t, _, _ in frames])
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    tracks = _tracks(frames, step)
    W, H = (max(b[:, k].max() for _, b, _ in frames) for k in (2, 3))
    typical = np.median(np.concatenate([s for _, _, s in frames]))
    solid = [k for k in tracks if k["t"][-1] - k["t"][0] >= max(1.0, 2 * step)]
    for k in solid:
        k["trust"] = min(1.0, float(np.mean(k["score"])) / typical)
    ev = []

    # somebody disappears or appears, but not at the left or right edge of the picture
    def at_side(box):
        m = 0.15 * (box[2] - box[0])
        return box[0] < m or box[2] > W - m
    cut_off = lambda box: box[3] > 0.98 * H and box[3] - box[1] < 1.3 * (box[2] - box[0])     # walks in from below
    ends = [(k["t"][-1], k["box"][-1], k) for k in solid if k["t"][-1] < duration - 1.5 and not at_side(k["box"][-1])]
    starts = [(k["t"][0], k["box"][0], k) for k in solid if k["t"][0] > 1.5 and not at_side(k["box"][0])]
    for t, box, k in sorted(ends, key=lambda e: e[0]):
        back = [(u - t, n) for n, (u, b2, _) in enumerate(starts) if 0 < u - t < 8 and
                abs(b2[0] + b2[2] - box[0] - box[2]) / 2 + abs(b2[1] - box[1]) < 1.5 * max(box[2] - box[0], b2[2] - b2[0])]
        if back:
            u, _, k2 = starts.pop(min(back)[1])
            # with somebody else in front it is a real cover-up; otherwise the detector may just have missed them
            i, j = np.searchsorted(times, [t - 1e-6, u + 1e-6])
            seen = [_overlap(np.vstack([box, b]))[0][0, 1:] for _, b, _ in frames[i + 1:max(i + 2, j - 1)] if len(b)]
            covered = any((o > 0.3).any() for o in seen)
            ev.append(((t + u) / 2, "hidden", min(k["trust"], k2["trust"]) * (1.0 if covered else 0.4)))
        elif not cut_off(box):
            ev.append((t, "gone", k["trust"]))
    ev += [(t, "gone", k["trust"]) for t, box, k in starts if not cut_off(box)]

    # two people overlap for a while: did they change sides (cross), or only come together (meet)?
    at = {}
    for n, k in enumerate(solid):
        for t, b in zip(k["t"], k["box"]):
            at.setdefault(t, []).append((n, b))
    pairs, close = {}, np.zeros(len(times))
    for f, t in enumerate(times):
        if len(at.get(t, [])) < 2:
            continue
        ids, b = np.array([n for n, _ in at[t]]), np.array([b for _, b in at[t]])
        ios, _ = _overlap(b)
        np.fill_diagonal(ios, 0)
        close[f] = (ios.max(1) > 0.35).sum()
        cx, w = (b[:, 0] + b[:, 2]) / 2, b[:, 2] - b[:, 0]
        for i, j in zip(*np.nonzero(np.triu(ios > 0.15))):
            side = (cx[i] - cx[j]) / (0.5 * (w[i] + w[j]))
            p, q = sorted((int(ids[i]), int(ids[j])))
            pairs.setdefault((p, q), []).append((t, ios[i, j], side if ids[i] == p else -side))
    for (p, q), seq in pairs.items():
        trust, seq = min(solid[p]["trust"], solid[q]["trust"]), np.array(seq)
        for part in np.split(seq, np.nonzero(np.diff(seq[:, 0]) > max(1.0, 2.1 * step))[0] + 1):
            sure = part[np.abs(part[:, 2]) > 0.12]          # clearly left or right of each other
            flips = np.nonzero(np.diff(np.sign(sure[:, 2])))[0]
            for f in flips:
                ev.append(((sure[f, 0] + sure[f + 1, 0]) / 2, "cross", trust))
            if not len(flips) and part[:, 1].max() > 0.5 and part[-1, 0] - part[0, 0] < 10 and len(part) >= 2:
                ev.append((part[part[:, 1].argmax(), 0], "meet", trust))
    return ev, (times, np.array([len(b) for _, b, _ in frames]), close), step


def _reason(kinds, people, close):
    n = {k: sum(1 for x in kinds if x == k) for k in WEIGHT}

    def times(c):
        return "" if c == 1 else f" ({c} times)"
    parts = []
    if n["cross"]:
        parts.append(f"People pass or lean across each other{times(n['cross'])}.")
    if n["hidden"]:
        # boxes alone cannot tell "covered" from "missed by the detector", so do not claim it
        parts.append(f"Someone is covered or not found for a moment and comes back{times(n['hidden'])}.")
    if n["meet"]:
        parts.append(f"One person partly covers another{times(n['meet'])}.")
    if n["gone"] and len(parts) < 2:
        parts.append(f"Someone appears or disappears in the middle of the picture{times(n['gone'])}.")
    if close >= 3 and len(parts) < 3:
        parts.append(f"{int(close)} people are close together.")
    return " ".join(parts or ["One of the busier parts that were left."]) + _view(people)


def _view(people):
    if not people:
        return " No people were found."
    return " One person in view." if people == 1 else f" Up to {int(people)} people in view."


def hard_moments(dets: pd.DataFrame, duration: float, n: int = 4, length: float = 12.0,
                 include_calm: bool = True) -> list[Moment]:
    """Up to n hard windows of `length` seconds (hardest first), then one calm window as a control (if asked and if
    there is room). Fewer windows come back when the video has fewer hard parts. Windows never overlap.
    dets: person boxes t, x1, y1, x2, y2, score at a few pictures per second. A video that is hardly longer than one
    window comes back as one window."""
    duration, length = float(duration), float(length)
    if duration <= 1.25 * length:
        people = dets.groupby("t").size().max() if dets is not None and len(dets) else 0
        return [Moment(0.0, round(duration, 3), "The whole video (it is short)." + _view(people), 0.0)]
    if dets is None or not len(dets):
        room = int(duration // length)
        k = min(n + include_calm, room)
        gap = (duration - k * length) / (k + 1)
        return [Moment(round(gap + i * (length + gap), 3), round(gap + i * (length + gap) + length, 3),
                       "No people were found, so this part was picked by the clock only.", 0.0) for i in range(k)]
    ev, (times, count, close), step = _events(dets, duration)
    nb, L = int(np.ceil(duration / BIN)), int(round(length / BIN))
    grid = lambda t: np.clip((np.asarray(t) / BIN).astype(int), 0, nb - 1)
    # events in the middle of a window count fully; near its ends a tracker has too little before or after them
    kernel = np.interp(np.abs(np.arange(L) - (L - 1) / 2) / (L / 2), [0, 0.6, 1], [1, 1, 0.2])
    slide = lambda x: np.convolve(x, kernel[::-1], "valid")
    total = np.zeros(nb - L + 1)
    for kind, weight in WEIGHT.items():
        x = np.zeros(nb)
        for t, k, trust in ev:
            if k == kind:
                x[grid(t)] += trust
        if kind != "crowd":
            total += weight * np.sqrt(slide(x))       # square root: ten small events do not outweigh everything else
    people, near = np.zeros(nb), np.zeros(nb)
    width = max(1, int(np.ceil(step / BIN)))
    for t, c, q in zip(times, count, close):
        g = int(grid(t))
        people[g:g + width], near[g:g + width] = np.maximum(people[g:g + width], c), np.maximum(near[g:g + width], q)
    crowd = WEIGHT["crowd"] * slide(near) / kernel.sum() / max(1.0, np.percentile(count, 95))
    total += crowd + 0.2 * slide(people) / kernel.sum() / max(1.0, count.max())
    present = np.convolve(people, np.ones(L), "valid") / L
    free = np.ones(len(total), bool)

    def take(i, score, calm=False):
        t0 = min(i * BIN, duration - length)
        free[max(0, i - L + 1):i + L] = False
        inside = [k for t, k, _ in ev if t0 <= t < t0 + length]
        lo, hi = grid(t0), grid(t0 + length - 1e-6) + 1
        name = "The calmest part, but still busy" if score > 1 else "A calm part"
        reason = (f"{name}. Used as a check." + _view(people[lo:hi].max()) if calm else
                  _reason(inside, people[lo:hi].max(), near[lo:hi].max()))
        return Moment(round(t0, 3), round(t0 + length, 3), reason, round(float(score), 3))
    def find_calm(limit):
        """Quiet, but with a normal number of people in view (an empty room proves nothing); if need be, fewer."""
        for least in (0.7 * np.median(present[present > 0]), 0.5):
            ok = free & (present >= least) & (total <= limit)
            if ok.any():
                i = int(np.where(ok, total, np.inf).argmin())
                return [take(i, total[i], True)]
        return []
    hard, calm = [], []
    while len(hard) < n and free.any():
        i = int(np.where(free, total, -1).argmax())
        if hard and (present[i] == 0 or total[i] < max(0.3, 0.15 * hard[0].score)):     # nothing hard is left
            break
        hard.append(take(i, total[i]))
        if include_calm and not calm:
            calm = find_calm(max(0.5, 0.4 * total.max()))      # early, so that the hard windows leave room for it
    if include_calm and not calm:
        calm = find_calm(np.inf)
    return hard + calm
