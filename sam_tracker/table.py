"""Track tables (one row per person per picture), label maps (which pixel belongs to which number) and the clean-up of
two numbers drawn on one person. File formats: see the contracts in docs/COMPARE_ENGINES.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

COLUMNS = ["t", "frame", "id", "x1", "y1", "x2", "y2", "score", "area"]
BOX = ["x1", "y1", "x2", "y2"]


# ------------------------------------------------------------------ track tables
def empty_table() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="int64" if c in ("frame", "id") else "float64") for c in COLUMNS})


def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Any track table in one form: columns t, frame, id, x1..y2, score, area first, then what else was there (body
    points of run_classroom.py). Rows without a usable box and a number listed twice at one time are dropped."""
    if df is None or not len(df):
        return empty_table()
    df = df.copy()
    if "id" not in df and "stable_id" in df:
        df = df.rename(columns={"stable_id": "id"})
    if "score" not in df:
        df["score"] = df["conf"] if "conf" in df else np.nan
    missing = [c for c in ["t", "id", *BOX] if c not in df]
    if missing:
        raise ValueError(f"The track table has no column {', '.join(missing)}. Found: {', '.join(map(str, df.columns))}")
    if "area" not in df:
        df["area"] = np.nan
    df = df.dropna(subset=["t", "id", *BOX])
    df = df[(df.x2 > df.x1) & (df.y2 > df.y1)]
    if "frame" not in df:
        df["frame"] = df["t"].rank(method="dense").astype(int) - 1
    df["id"], df["frame"] = df["id"].astype(int), df["frame"].astype(int)
    df = df.sort_values(["t", "id", "score"], ascending=[True, True, False]).drop_duplicates(["t", "id"])
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]].reset_index(drop=True)


def save_table(df: pd.DataFrame, path) -> Path:
    df = clean_table(df)[COLUMNS]
    df = df.round({"t": 3, "score": 4, "area": 0, **{c: 1 for c in BOX}})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return Path(path)


def load_table(path) -> pd.DataFrame:
    """Reads a table of this package or a <video>_tracks.csv of run_classroom.py."""
    return clean_table(pd.read_csv(path))


# ------------------------------------------------------------------ label maps
class Labels:
    """Label maps by time: labels.at(t) is a (h, w) picture of numbers, 0 = nobody. Maps from a folder are read one
    by one when asked for, so a long video needs no more memory than a short one."""

    def __init__(self, times, get, full_size):
        self.times = np.asarray(sorted(float(t) for t in times))
        self.full_size, self._get, self._last = tuple(int(v) for v in full_size), get, (None, None)

    @classmethod
    def from_dict(cls, maps: dict, full_size):
        return cls(maps.keys(), maps.__getitem__, full_size)

    def __len__(self):
        return len(self.times)

    def nearest(self, t: float, within: float = 0.26) -> float | None:
        """Time of the nearest map, if there is one within so many seconds."""
        if not len(self.times):
            return None
        k = float(self.times[np.abs(self.times - t).argmin()])
        return k if abs(k - t) <= within else None

    def at(self, t: float) -> np.ndarray:
        """The map stored for time t (one of .times)."""
        if self._last[0] != t:
            self._last = (t, np.asarray(self._get(t)))
        return self._last[1]

    def scale(self, t: float) -> tuple[float, float]:
        """Map pixels per full-size pixel (x, y)."""
        h, w = self.at(t).shape
        return w / self.full_size[0], h / self.full_size[1]

    def renamed(self, mapping: dict) -> "Labels":
        """The same maps after numbers were merged: mapping = {old number: new number}."""
        def get(t):
            m, out = self._get(t), None
            for old, new in mapping.items():
                hit = m == old
                if hit.any():
                    out = np.array(m) if out is None else out
                    out[hit] = new
            return m if out is None else out
        return Labels(self.times, get, self.full_size) if mapping else self


def as_labels(labels, full_size=None) -> Labels | None:
    """Accepts None, Labels, a folder made by save_labels, or {time: map} together with full_size (width, height)."""
    if labels is None or isinstance(labels, Labels):
        return labels if labels is not None and len(labels) else None
    if isinstance(labels, dict):
        if not labels:
            return None
        if full_size is None:
            raise ValueError("Label maps without full_size=(width, height) of the video")
        return Labels.from_dict(labels, full_size)
    return load_labels(labels)


def _label_file(folder, t) -> Path:
    return Path(folder) / f"t_{t:010.3f}.png"


def save_labels(folder, labels, full_size=None) -> Path:
    """Writes one 16-bit PNG per map and index.json. labels: Labels, or {time: map} with full_size (width, height)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("t_*.png"):       # maps of an earlier run must not mix with this one
        old.unlink()
    lab, size = as_labels(labels, full_size), None
    for t in (lab.times if lab else []):
        m = np.asarray(lab.at(t))
        if m.max(initial=0) > 65535 or m.min(initial=0) < 0:
            raise ValueError("A label map can hold numbers from 0 to 65535 only")
        size = [m.shape[1], m.shape[0]]
        Image.fromarray(m.astype(np.uint16)).save(_label_file(folder, t))
    full = lab.full_size if lab else full_size
    (folder / "index.json").write_text(json.dumps(dict(full_size=[int(v) for v in full] if full else None, map_size=size,
                                                       times=[round(float(t), 3) for t in lab.times] if lab else [])))
    return folder


def load_labels(folder) -> Labels | None:
    """The label maps in a folder, or None when there are none."""
    index = Path(folder) / "index.json"
    if not index.is_file():
        return None
    meta = json.loads(index.read_text())
    times = [float(t) for t in meta["times"] if _label_file(folder, float(t)).is_file()]
    if not times:
        return None
    return Labels(times, lambda t: np.asarray(Image.open(_label_file(folder, t))).astype(np.uint16), meta["full_size"])


# ------------------------------------------------------------------ two numbers on one person
def head_size(w, h):
    """Rough head height from a person box: about 1/7 of a standing person, up to 0.3 of a head-and-shoulders box."""
    return np.minimum(0.45 * np.asarray(w, float), 0.3 * np.asarray(h, float))


def _same_by_box(a, b, ios, iou) -> bool:
    """Nested boxes with the head in the same place. A person in front of or leaning over another has it elsewhere."""
    if iou > 0.8:
        return True
    head = min(head_size(a[2] - a[0], a[3] - a[1]), head_size(b[2] - b[0], b[3] - b[1]))
    return ios > 0.85 and np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[1] - b[1]) < 0.6 * head


def _same_by_mask(rows, m, scale):
    """True: one mask lies on the other. False: two bodies, each with its own pixels. None: cannot tell.
    A map holds one number per pixel, so a mask that lies on another one shows up as missing pixels: the area in the
    table is larger than what is left in the map. Without areas, a number with hardly any pixels tells the same."""
    px = [int((m == r["id"]).sum()) for r in rows]
    area = [r["area"] * scale[0] * scale[1] for r in rows]
    box = [(r["x2"] - r["x1"]) * scale[0] * (r["y2"] - r["y1"]) * scale[1] for r in rows]
    if all(a > 0 for a in area):       # (also False for NaN)
        return max(0, area[0] - px[0]) + max(0, area[1] - px[1]) > 0.6 * min(area)
    thin = [p < 0.12 * b for p, b in zip(px, box)]
    if not any(thin):
        return False
    r, other = (rows[0], rows[1]) if px[0] < px[1] else (rows[1], rows[0])
    part = m[max(0, int(r["y1"] * scale[1])):int(np.ceil(r["y2"] * scale[1])),
             max(0, int(r["x1"] * scale[0])):int(np.ceil(r["x2"] * scale[0]))]
    return True if (part == other["id"]).sum() > 0.5 * max(1, (part > 0).sum()) else None


def merge_duplicates(table: pd.DataFrame, labels=None, full_size=None) -> tuple[pd.DataFrame, dict]:
    """Two numbers drawn on one body at the same time become one number (the one that was there first).

    Merged only if one lies on the other for at least 80% of the time both are there (and for a second or more), and
    they are never clearly apart for a second in total. With label maps, two bodies that each have their own pixels
    are never merged. Returns the new table and info: mapping {old: new} (use it with Labels.renamed) and merged."""
    df, lab = clean_table(table), as_labels(labels, full_size)
    times = np.unique(df["t"])
    info = dict(mapping={}, merged=[])
    if len(times) < 2 or df["id"].nunique() < 2:
        return df, info
    step = float(np.median(np.diff(times)))
    pick = times[::max(1, int(0.2 / step))]              # five looks per second are enough
    step *= max(1, int(0.2 / step))
    map_time = {}
    for m in (lab.times if lab else []):
        k = float(pick[np.abs(pick - m).argmin()])
        if abs(k - m) <= step:
            map_time[k] = float(m)
    pairs = {}                  # (id, id) -> [looks together, looks apart, same by box, [same by mask], first, last]
    for t, g in df[df["t"].isin(pick)].groupby("t", sort=True):
        if len(g) < 2:
            continue
        b, ids, recs = g[BOX].to_numpy(float), g["id"].to_numpy(), None
        iw = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
        ih = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
        inter, size = iw.clip(0) * ih.clip(0), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        ios = inter / np.minimum(size[:, None], size[None])
        for i, j in zip(*np.triu_indices(len(b), 1)):
            p = pairs.setdefault((int(ids[i]), int(ids[j])), [0, 0, 0, [], t, t])
            p[0], p[5] = p[0] + 1, t
            if ios[i, j] < 0.5:
                p[1] += 1
                continue
            p[2] += _same_by_box(b[i], b[j], ios[i, j], inter[i, j] / (size[i] + size[j] - inter[i, j]))
            if t in map_time:
                recs = recs or g.to_dict("records")
                p[3].append(_same_by_mask([recs[i], recs[j]], lab.at(map_time[t]), lab.scale(map_time[t]))
                            if ios[i, j] > 0.8 else False)
    apart = {k for k, p in pairs.items() if p[1] * step >= 1.0}
    group = {int(i): {int(i)} for i in df["id"].unique()}
    first = df.groupby("id")["t"].min()
    for (a, b), (n, far, box, mask, t0, t1) in sorted(pairs.items(), key=lambda kv: -kv[1][0]):
        known = [x for x in mask if x is not None]
        share = (sum(known) / len(known) if known else box / n) * (n - far) / n
        if n * step < 1.0 or share < 0.8 or (a, b) in apart or group[a] is group[b]:
            continue
        if any((min(x, y), max(x, y)) in apart for x in group[a] for y in group[b]):
            continue
        both = group[a] | group[b]
        for x in both:
            group[x] = both
        kept, gone = sorted((a, b), key=lambda i: (first[i], i))
        info["merged"].append(dict(kept=kept, removed=gone, t0=round(float(t0), 3), t1=round(float(t1), 3),
                                   seconds=round(n * step, 2)))
    for i, g in group.items():
        new = min(g, key=lambda k: (first[k], k))
        if new != i:
            info["mapping"][i] = new
    for m in info["merged"]:
        m["kept"] = info["mapping"].get(m["kept"], m["kept"])
    if info["mapping"]:
        df["_size"] = (df.x2 - df.x1) * (df.y2 - df.y1)
        df["id"] = df["id"].replace(info["mapping"])
        df = (df.sort_values(["t", "id", "_size"], ascending=[True, True, False]).drop_duplicates(["t", "id"])
              .drop(columns="_size").reset_index(drop=True))
    return df, info
