"""Compare the numbers a tracker gave with the people a human marked. One check per marked second.

At every marked time each marked head is matched with at most one number (best total fit, Hungarian method). Then the
numbers of every person are followed over time:

  extra_numbers   numbers that were on people, minus the people who had a number. 0 = one number per person
  swaps           times a person's number changed to a wrong one = new_number + takes_other
    new_number    the person got a number that nobody had before
    takes_other   the person got a number that somebody else had before, for at least 2 marks. Two people who trade
                  numbers count as 2, one for each. If they trade back, that counts again
  own_number_back the person got an old number of their own back that nobody else ever had (told, not counted as swap)
  idf1            share of marks with the right number when every person is given one number for the whole window
                  (1.0 = perfect; also goes down for double boxes and numbers on nobody)
  double_boxes    numbers that sat on somebody who already had another number
  numbers_on_nobody  numbers that sat on no marked person (a poster, a chair, or somebody who was not marked)

People marked hidden or away never count against a tracker. All distances are relative to the size of the person.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .table import BOX, as_labels, clean_table, head_size
from .video_io import clock

STATES = ("visible", "hidden", "away")
GATE = 0.8          # a number fits a head when the misfit is below this (0 = perfect)
STAY = 0.2          # bonus for the number the person had last, so that two equally good boxes do not alternate
IGNORED = 0.2       # hidden people take a number only if no visible person fits it about as well
MAP_LATE = 0.12     # a label map this many seconds away still shows where a walking person is; if not, the boxes do
FACE = ("nose", "l_eye", "r_eye", "l_ear", "r_ear")


# ------------------------------------------------------------------ matching
def hungarian(cost) -> list[tuple[int, int]]:
    """Pairs (row, column) with the lowest total cost. Every row is used if there are at least as many columns, and
    the other way round."""
    c = np.asarray(cost, float)
    if c.size == 0:
        return []
    if c.shape[0] > c.shape[1]:
        return sorted((i, j) for j, i in hungarian(c.T))
    n, m = c.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)             # shortest augmenting paths; row / column 0 are helpers
    match, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        match[0], j0 = i, 0
        best, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while match[j0]:
            used[j0] = True
            i0 = match[j0]
            now = c[i0 - 1] - u[i0] - v[1:]
            better = ~used[1:] & (now < best[1:])
            best[1:][better], way[1:][better] = now[better], j0
            j1 = 1 + int(np.where(used[1:], np.inf, best[1:]).argmin())
            step = best[j1]
            u[match[used]] += step
            v[used] -= step
            best[~used] -= step
            j0 = j1
        while j0:
            match[j0], j0 = match[way[j0]], way[j0]
    return sorted((int(match[j]) - 1, j - 1) for j in range(1, m + 1) if match[j])


def _box_misfit(x, y, b):
    """How badly the heads (x, y) fit boxes b (M, 4): 0 = head at the top middle. Returns (N, M)."""
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[:, None]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    side = np.abs(x - (b[:, 0] + b[:, 2]) / 2) / (w / 2)                      # 0 = middle, 1 = left or right edge
    down = (y - b[:, 1]) / h                                                  # 0 = top, 1 = bottom
    out = np.hypot(np.maximum(np.maximum(b[:, 0] - x, x - b[:, 2]), 0),
                   np.maximum(np.maximum(b[:, 1] - y, y - b[:, 3]), 0)) / np.maximum(head_size(w, h), 1e-6)
    return 0.4 * np.minimum(side, 1.2) + 1.2 * np.maximum(down - 0.3, 0) + 0.8 * out


def _face_misfit(x, y, rows):
    """The same with the body points of run_classroom.py: distance to the face, in head sizes. NaN = no face seen."""
    miss = np.full((len(x), len(rows)), np.nan)
    if not all(f"{k}_{a}" in rows for k in FACE for a in ("x", "y", "conf")):
        return miss
    px, py, ok = (np.stack([rows[f"{k}_{a}"].to_numpy(float) for k in FACE], 1) for a in ("x", "y", "conf"))
    ok = (np.nan_to_num(ok) > 0.5) & np.isfinite(px) & np.isfinite(py)
    n, px, py = ok.sum(1), np.where(ok, px, 0), np.where(ok, py, 0)
    head = head_size(rows.x2 - rows.x1, rows.y2 - rows.y1)
    for j in np.nonzero(n >= 2)[0]:
        fx, fy = px[j].sum() / n[j], py[j].sum() / n[j]
        wide = 1.2 * np.ptp(px[j][ok[j]])                # the face itself, when the box shows little more than it
        miss[:, j] = np.hypot(np.asarray(x) - fx, np.asarray(y) - fy) / max(head[j], wide, 1e-6) / 1.5
    return miss


def _mask_misfit(x, y, rows, m, scale):
    """Distance from the head to the pixels of each number, in head sizes. inf = too far, NaN = number not in the map."""
    ids, head = rows["id"].to_numpy(), head_size(rows.x2 - rows.x1, rows.y2 - rows.y1) * scale[1]
    out = np.full((len(x), len(rows)), np.inf)
    out[:, ~np.isin(ids, np.unique(m))] = np.nan
    r = int(np.ceil(0.6 * head.max())) + 1
    for i, (hx, hy) in enumerate(zip(np.asarray(x) * scale[0] - 0.5, np.asarray(y) * scale[1] - 0.5)):
        x0, y0 = max(0, int(hx) - r), max(0, int(hy) - r)
        part = m[y0:max(0, int(hy) + r + 1), x0:max(0, int(hx) + r + 1)]
        for j, k in enumerate(ids):
            py, px = np.nonzero(part == k)
            if len(py):
                d = max(0.0, np.hypot(px + x0 - hx, py + y0 - hy).min() - 0.75) / max(head[j], 1e-6)   # < 1 pixel: inside
                out[i, j] = min(out[i, j], d) if d <= 0.6 else out[i, j]
    return out


def _misfit(x, y, rows, m=None, scale=None):
    box = _box_misfit(x, y, rows[BOX].to_numpy(float))
    face = _face_misfit(x, y, rows)
    fit = np.where(np.isnan(face), box, 0.7 * np.minimum(face, 1) + 0.3 * np.minimum(box, 1))
    if m is None:
        return fit
    mask = _mask_misfit(x, y, rows, m, scale)
    # a number whose pixels are all covered by another one still has a box on screen: possible, but a worse fit
    return np.where(np.isnan(mask), 0.4 + 0.5 * fit, mask + 0.3 * np.minimum(fit, 1))


# ------------------------------------------------------------------ one window
def _clean_truth(df):
    need = ["t", "person", "x", "y", "state"]
    if df is None or not len(df):
        return pd.DataFrame(columns=need)
    missing = [c for c in need if c not in df]
    if missing:
        raise ValueError(f"The file with the marked people has no column {', '.join(missing)}")
    df = df[need].copy()
    df["state"] = df["state"].astype(str).str.strip().str.lower()
    bad = sorted(set(df["state"]) - set(STATES))
    if bad:
        raise ValueError(f"Unknown state in the marked people: {', '.join(bad)}. Use {', '.join(STATES)}")
    df["person"], df["t"] = df["person"].astype(str).str.strip(), pd.to_numeric(df["t"]).round(3)
    lost = (df["state"] != "away") & (df["x"].isna() | df["y"].isna())       # no position: as if not marked
    return df[~lost].drop_duplicates(["t", "person"], keep="last").sort_values(["t", "person"]).reset_index(drop=True)


def _natural(name):
    digits = "".join(c for c in str(name) if c.isdigit())
    return (int(digits) if digits else 0, str(name))


def _unmarked(truth, times):
    """People who were skipped at a marked time but marked shortly before and after: {time: [(person, (x, y))]}, where
    they probably were. Their number is then not blamed for sitting on nobody."""
    extra = {}
    for p, g in truth.groupby("person"):
        t, away = g["t"].to_numpy(), (g["state"] == "away").to_numpy()
        for u in np.setdiff1d(times, t):
            k = np.searchsorted(t, u)
            if 0 < k < len(t) and not away[k - 1] and not away[k] and t[k] - t[k - 1] <= 5:
                at = [np.interp(u, t[k - 1:k + 1], g[c].to_numpy(float)[k - 1:k + 1]) for c in "xy"]
                extra.setdefault(u, []).append((p, at))
    return extra


def _match_all(truth, pred, lab, skip=()):
    """One dict per marked time: on {person: number}, double {number: person}, excused {number: hidden or unmarked
    person}, ids (all numbers there). Numbers in skip are listed but never matched with a visible person."""
    times, seen = np.unique(truth["t"]), np.unique(pred["t"])
    step = float(np.median(np.diff(seen))) if len(seen) > 1 else 0.1
    near = float(np.clip(1.05 * step, 0.1, 0.6))        # how far the nearest picture of the tracker may be
    ghosts, last, marks = _unmarked(truth, times), {}, []
    by_time = {t: g for t, g in pred.groupby("t", sort=True)}
    for t, g in truth.groupby("t", sort=True):
        out = dict(t=float(t), visible=list(g.loc[g["state"] == "visible", "person"]), on={}, double={}, excused={}, ids=[])
        marks.append(out)
        lt = lab.nearest(t, MAP_LATE) if lab else None
        at = t if lt is None else lt
        k = seen[np.abs(seen - at).argmin()] if len(seen) else np.inf
        if abs(k - at) > near:
            continue
        rows, who, ghost = by_time[k], g[g["state"] != "away"], ghosts.get(t, [])
        ids = out["ids"] = [int(i) for i in rows["id"]]
        names = [(p, s == "visible") for p, s in zip(who["person"], who["state"])] + [(p, False) for p, _ in ghost]
        if not names:
            continue
        xy = np.vstack([who[["x", "y"]].to_numpy(float), *[[at] for _, at in ghost]])
        fit = _misfit(xy[:, 0], xy[:, 1], rows, *((lab.at(lt), lab.scale(lt)) if lt is not None else ()))
        cost = np.where(fit < GATE, fit, 1e3)
        for i, (p, vis) in enumerate(names):
            if p in last and last[p] in ids and vis:
                cost[i, ids.index(last[p])] -= STAY
            cost[i] += np.where(np.isin(ids, list(skip)), 1e3, 0) if vis else IGNORED
        # one spare column per person at the price GATE: "no number" beats a bad fit
        for i, j in hungarian(np.hstack([cost, np.full((len(names), len(names)), GATE)])):
            if j < len(ids) and cost[i, j] < GATE:
                p, vis = names[i]
                if vis:
                    out["on"][p] = last[p] = ids[j]
                else:
                    out["excused"][ids[j]] = p
        for j, k in enumerate(ids):
            if k not in out["on"].values() and k not in out["excused"] and k not in skip:
                i = int(fit[:, j].argmin())
                if fit[i, j] < 0.5 and (names[i][0] in out["on"] or not names[i][1]):     # a second number on somebody
                    out["double" if names[i][1] else "excused"][k] = names[i][0]
    return marks


def _steady(marks):
    """With two numbers on one person, either could be called theirs. Take the one that stays longest, so that the
    count does not depend on tiny differences between the boxes. The other one is the double."""
    for p in {p for m in marks for p in m["double"].values()}:
        seq = [(m, {m["on"][p], *(k for k, q in m["double"].items() if q == p)}) for m in marks if p in m["on"]]
        i = 0
        while i < len(seq):
            def stay(k):
                return next((n for n, (_, ks) in enumerate(seq[i:]) if k not in ks), len(seq) - i)
            best = max(seq[i][1], key=lambda k: (stay(k), k == seq[i][0]["on"][p], -k))
            for m, _ in seq[i:i + stay(best)]:
                if m["on"][p] != best:
                    m["double"][m["on"][p]] = m["double"].pop(best)
                    m["on"][p] = best
            i += stay(best)
    return marks


def _joined(runs):
    """Neighbouring runs with the same number become one. A run is [number, first mark, last mark, count of marks]."""
    out = []
    for r in runs:
        if out and out[-1][0] == r[0]:
            out[-1][2:] = [r[2], out[-1][3] + r[3]]
        else:
            out.append(list(r))
    return out


def _follow(marks, people):
    """The numbers of every person over time, and what each change was. {person: [dict(number, start, end, marks, what)]}

    One-mark flickers are not changes: a visit of a number that somebody else holds for longer, and A A B A A."""
    runs = {p: _joined([m["on"][p], m["t"], m["t"], 1] for m in marks if p in m["on"]) for p in people}
    holders = {}
    for p, rs in runs.items():
        for k, _, _, n in rs:
            if n >= 2:
                holders.setdefault(k, set()).add(p)
    for p, rs in runs.items():
        rs = _joined(r for r in rs if r[3] >= 2 or not holders.get(r[0], set()) - {p})
        flicker = [0 < i < len(rs) - 1 and r[3] == 1 and rs[i - 1][0] == rs[i + 1][0] for i, r in enumerate(rs)]
        runs[p] = _joined(r for r, f in zip(rs, flicker) if not f)
    had, out = {}, {p: [] for p in people}                    # number -> {person: when first}
    for t, _, p, n in sorted((r[1], _natural(p), p, n) for p, rs in runs.items() for n, r in enumerate(rs)):
        k, _, end, count = runs[p][n]
        if any(q != p and since < t for q, since in had.get(k, {}).items()):
            what = "takes_other"
        elif not out[p]:
            what = ""
        else:
            what = "own_number_back" if p in had.get(k, {}) else "new_number"
        had.setdefault(k, {}).setdefault(p, t)
        out[p].append(dict(number=k, start=t, end=end, marks=count, what=what))
    return out


def _tally(marks):
    """Per number: on / hidden {person: marks}, double and free (on nobody) counts, and first: on somebody at first?"""
    n = {}
    for m in marks:
        owner = {k: p for p, k in m["on"].items()}
        for k in m["ids"]:
            c = n.setdefault(k, dict(on={}, hidden={}, double=0, free=0, first=k in owner))
            if k in owner or k in m["excused"]:
                d, p = (c["on"], owner[k]) if k in owner else (c["hidden"], m["excused"][k])
                d[p] = d.get(p, 0) + 1
            else:
                c["double" if k in m["double"] else "free"] += 1
    return n


def _score_window(truth, pred, lab, t0, t1):
    times = np.unique(truth["t"])
    mark = float(np.median(np.diff(times))) if len(times) > 1 else 1.0         # seconds one mark stands for
    marks = _steady(_match_all(truth, pred, lab))
    count = _tally(marks)
    # a number that sits on a thing, or on somebody hidden, and fits a passer-by once is not that person's number. But
    # a number that starts on a person and then slides onto a thing was theirs: they lost it, and that has to count
    stray = set()
    for k, c in count.items():
        fits, else_ = sum(c["on"].values()), c["free"] + sum(n for p, n in c["hidden"].items() if p not in c["on"])
        if fits and not c["first"] and else_ >= 2 and (fits < 2 or fits < 0.1 * (fits + else_)):
            stray.add(k)
    if stray:
        marks = _steady(_match_all(truth, pred, lab, stray))
        count = _tally(marks)
    people = sorted({p for m in marks for p in m["visible"]}, key=_natural)
    follow = _follow(marks, people)
    on = {k for k, c in count.items() if c["on"]}
    double = {k for k, c in count.items() if c["double"]}
    nobody = {k for k, c in count.items() if not c["on"] and not c["double"] and c["free"] > sum(c["hidden"].values())}
    what = [r["what"] for rs in follow.values() for r in rs]

    # one number per person for the whole window, chosen as well as possible: how many marks are right?
    numbers = sorted(on | double)
    right = np.zeros((len(people), len(numbers)))
    for m in marks:
        for p, k in [*m["on"].items(), *((p, k) for k, p in m["double"].items())]:
            right[people.index(p), numbers.index(k)] += 1
    good = int(sum(right[i, j] for i, j in hungarian(-right)))
    visible = sum(len(m["visible"]) for m in marks)
    drawn = sum(len(m["ids"]) - len(m["excused"]) for m in marks)
    per_person = []
    for p in people:
        there = [m for m in marks if p in m["visible"]]
        without = [m["t"] for m in there if p not in m["on"]]
        per_person.append(dict(person=p, seconds_visible=round(len(there) * mark, 3),
                               seconds_without_number=round(len(without) * mark, 3),
                               numbers=sorted({m["on"][p] for m in there if p in m["on"]}), runs=follow[p]))
    with_number = sum(1 for p in per_person if p["numbers"])
    return dict(
        t0=t0, t1=t1, marks=len(times), people=len(people), people_without_any_number=len(people) - with_number,
        numbers_used=int(pred["id"].nunique()), extra_numbers=max(0, len(on) - with_number),
        swaps=what.count("new_number") + what.count("takes_other"), new_number=what.count("new_number"),
        takes_other=what.count("takes_other"), own_number_back=what.count("own_number_back"),
        idf1=round(2 * good / (visible + drawn), 4) if visible else None,
        seconds_visible=round(visible * mark, 3),
        seconds_visible_without_number=round(sum(p["seconds_without_number"] for p in per_person), 3),
        double_boxes=len(double), double_box_seconds=round(sum(c["double"] for c in count.values()) * mark, 3),
        numbers_on_nobody=len(nobody), seconds_on_nobody=round(sum(c["free"] for c in count.values()) * mark, 3),
        per_person=per_person, _right=good, _visible=visible, _drawn=drawn)


# ------------------------------------------------------------------ the whole comparison
def _window(w):
    if isinstance(w, dict):
        return float(w["t0"]), float(w["t1"])
    return (float(w.t0), float(w.t1)) if hasattr(w, "t0") else (float(w[0]), float(w[1]))


def score(truth_df: pd.DataFrame, pred_df: pd.DataFrame, labels=None, windows=None, full_size=None) -> dict:
    """truth_df: marked people (t, person, x, y, state). pred_df: a track table. labels: Labels, a folder, or
    {time: map} with full_size. windows: list of (t0, t1) or Moment; a mark belongs to a window when t0 <= t < t1.
    Without windows everything is one window.

    IMPORTANT: give the windows if the tracker started afresh in each of them, or its new numbers look like swaps.
    Numbers are only compared inside one window. Returns {"windows": [...], "overall": {...}}; the keys are explained
    at the top of this file. In overall, counts and seconds are sums over the windows, people is the number of
    different people, idf1 is taken over all marks."""
    truth, pred, lab = _clean_truth(truth_df), clean_table(pred_df), as_labels(labels, full_size)
    out = []
    if windows is None:
        ts = np.concatenate([truth["t"].to_numpy(float), pred["t"].to_numpy(float)])
        spans = [(float(ts.min()), float(ts.max()))] if len(ts) else [(0.0, 0.0)]
        out.append(_score_window(truth, pred, lab, *spans[0]))
    else:
        for t0, t1 in map(_window, windows):
            cut = [d[(d["t"] >= t0 - 1e-3) & (d["t"] < t1 - 1e-3)] for d in (truth, pred)]
            out.append(_score_window(*cut, lab, t0, t1))
    keys = ["marks", "people_without_any_number", "numbers_used", "extra_numbers", "swaps", "new_number", "takes_other",
            "own_number_back", "seconds_visible", "seconds_visible_without_number", "double_boxes", "double_box_seconds",
            "numbers_on_nobody", "seconds_on_nobody"]
    total = {k: round(sum(w[k] for w in out), 3) for k in keys}
    total["people"] = len({p["person"] for w in out for p in w["per_person"]})
    right, visible, drawn = (sum(w.pop(k) for w in out) for k in ("_right", "_visible", "_drawn"))
    total["idf1"] = round(2 * right / (visible + drawn), 4) if visible else None
    total["windows"] = len(out)
    return dict(windows=out, overall=total)


def _s(n, one, many=None):
    return f"{n:g} {one if n == 1 else many or one + 's'}"


def _history(p) -> str:
    """'P3: number 4 until 12 s, then 9 (new number), then 2 (somebody else's number) from 15 s.'"""
    why = dict(new_number="a new number", takes_other="somebody else had it before", own_number_back="an old number again")
    first, *rest = p["runs"]
    text = f"{p['person']}: number {first['number']}"
    if first["what"]:
        text += f" ({why[first['what']]})"
    for r in rest:
        text += f", from {clock(r['start'])} number {r['number']}" + (f" ({why[r['what']]})" if r["what"] else "")
    return text + "."


def tidy_text(result: dict, name: str = "", details: bool = True, limit: int = 12) -> str:
    """The result in plain words: totals first, then what happened to whom in each window."""
    o, ws = result["overall"], result["windows"]
    head = f"{name}: " if name else ""
    if not o["marks"] or o["idf1"] is None:
        return head + "nothing to check, because no visible people were marked in this part of the video."
    parts = "" if len(ws) == 1 else f" in {len(ws)} parts of the video"
    lines = [f"{head}checked {_s(o['people'], 'person', 'people')}{parts}, {_s(o['marks'], 'marked moment')}.",
             f"  Extra numbers: {o['extra_numbers']} (0 is best: every person has one number).",
             f"  Changes to a wrong number: {o['swaps']} ({_s(o['new_number'], 'time')} a brand-new number, "
             f"{_s(o['takes_other'], 'time')} a number somebody else had).",
             f"  Overall match: {100 * o['idf1']:.0f}% (100% means every person has one and the same number all the time)."]
    if o["seconds_visible_without_number"]:
        lines.append(f"  Without a number: {o['seconds_visible_without_number']:g} of {o['seconds_visible']:g} seconds in "
                     "which people were visible (all people added up).")
    if o["double_boxes"]:
        lines.append(f"  Two numbers on one person: {_s(o['double_boxes'], 'number')} too many, for "
                     f"{o['double_box_seconds']:g} seconds.")
    if o["numbers_on_nobody"]:
        lines.append(f"  Numbers on nobody you marked: {o['numbers_on_nobody']}.")
    for k, w in enumerate(ws if details else [], 1):
        told = [_history(p) for p in w["per_person"] if len(p["runs"]) > 1 or any(r["what"] for r in p["runs"])]
        told += [f"{p['person']}: never got a number." for p in w["per_person"] if not p["numbers"]]
        if len(ws) > 1:
            lines.append(f"  Part {k} ({clock(w['t0'])} to {clock(w['t1'])}): {_s(w['people'], 'person', 'people')}, "
                         f"{_s(w['numbers_used'], 'number')} used" + (":" if told else ", no wrong changes."))
        lines += [f"    {x}" for x in told[:limit]]
        if len(told) > limit:
            lines.append(f"    ... and {len(told) - limit} more people.")
    return "\n".join(lines)
