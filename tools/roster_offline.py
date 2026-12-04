#!/usr/bin/env python3
"""Re-run the roster identity step without re-running detection (for tuning).

  # 1) from a finished run: build the identity data (detections + appearance samples) from its tracks CSV
  python tools/roster_offline.py prepare --video V.mp4 --tracks OUT/V_tracks.csv --calib OUT/floor_calib.json \
      --data /tmp/V_identity_data.npz
  # 2) group the people, compare with the IDs of that run (or another reference column), print the report
  python tools/roster_offline.py roster --data /tmp/V_identity_data.npz [--set ROSTER_SIM=0.94 ...] [--json r.json]

Runs of run_classroom.py save <out>/cache/<stem>_identity_data.npz; step 1 is only needed for
runs made before roster mode existed. Step 1 embeds crops with SigLIP exactly like pass 1 does (one sample per
tracker ID every ROSTER_SAMPLE_SEC, and whenever a tracker ID (re)starts).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_classroom as rc  # noqa: E402


def prepare(a) -> None:
    calib = json.loads(Path(a.calib).read_text())
    Hm = rc.homography_from_calib(calib)
    with open(a.tracks, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: (int(r["frame"]), int(r["raw_id"])))
    rec = np.zeros((len(rows), len(rc.REC_COLS)), np.float32)
    for i, r in enumerate(rows):
        v = rec[i]
        v[rc.RC["frame"]] = int(r["frame"])
        v[rc.RC["raw_id"]] = int(r["raw_id"])
        v[rc.RC["online_id"]] = int(r.get("online_id") or r["stable_id"])
        for c in ("x1", "y1", "x2", "y2"):
            v[rc.RC[c]] = float(r[c])
        v[rc.RC["conf"]] = float(r["conf"] or 0)
        v[rc.RC["anchor_x"]], v[rc.RC["anchor_y"]] = float(r["anchor_x"]), float(r["anchor_y"])
        v[rc.RC["anchor_mode"]] = rc.ANCHOR_MODES.index(r["anchor_mode"])
        v[rc.RC["occluded_frac"]] = float(r["occluded_frac"])
        v[rc.RC["truncated"]] = int(r["truncated"])
        v[rc.RC["provisional"]] = int(r["provisional"])
        for k, n in enumerate(rc.KP_NAMES):
            v[rc.RC[f"kp{k}_x"]] = float(r[f"{n}_x"])
            v[rc.RC[f"kp{k}_y"]] = float(r[f"{n}_y"])
            v[rc.RC[f"kp{k}_conf"]] = float(r[f"{n}_conf"])
    fl = rc.to_floor(Hm, rec[:, [rc.RC["anchor_x"], rc.RC["anchor_y"]]].astype(np.float64))
    rec[:, rc.RC["floor_x_raw"]], rec[:, rc.RC["floor_y_raw"]] = fl[:, 0], fl[:, 1]

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    embedder = rc.AppearanceEmbedder(rc.SIGLIP_MODEL)
    fr = rec[:, rc.RC["frame"]].astype(int)
    last_sample, last_seen = {}, {}
    s_frame, s_raw, s_emb, s_col, s_bad = [], [], [], [], []
    f_idx, lo = 0, 0
    n_frames = int(fr.max()) + 1 if len(fr) else 0
    while f_idx < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        hi = lo
        while hi < len(rec) and fr[hi] == f_idx:
            hi += 1
        t = f_idx / fps
        due = []
        for i in range(lo, hi):
            raw = int(rec[i, rc.RC["raw_id"]])
            back = t - last_seen.get(raw, -1e9) > rc.TRACKLET_GAP_SEC
            if back or t - last_sample.get(raw, -1e9) >= rc.ROSTER_SAMPLE_SEC:
                due.append(i)
            last_seen[raw] = t
        crops, owners = [], []
        for i in due:
            v = rec[i]
            box = v[[rc.RC["x1"], rc.RC["y1"], rc.RC["x2"], rc.RC["y2"]]]
            kxy = np.stack([v[rc.RC["kp0_x"]::3][:17], v[rc.RC["kp0_y"]::3][:17]], axis=1)
            kc = v[rc.RC["kp0_conf"]::3][:17]
            c = rc.appearance_crop(frame, box, kxy, kc)
            if c is not None:
                crops.append(c)
                owners.append((i, box, kxy, kc))
        embs = embedder.embed(crops)
        for e, (i, box, kxy, kc) in zip(embs, owners):
            raw = int(rec[i, rc.RC["raw_id"]])
            last_sample[raw] = t
            s_frame.append(f_idx)
            s_raw.append(raw)
            s_emb.append(e.astype(np.float16))
            s_col.append(rc.color_signature(frame, box, kxy, kc))
            s_bad.append(bool(rec[i, rc.RC["occluded_frac"]] > rc.OCCLUDED_FRAC or rec[i, rc.RC["truncated"]]))
        lo = hi
        f_idx += 1
        if f_idx % 300 == 0:
            print(f"  frame {f_idx}/{n_frames}, samples {len(s_frame)}", flush=True)
    p1 = dict(rec=rec, n_frames=f_idx, pass1_sec=0.0, tracker_desc=f"from {Path(a.tracks).name}",
              s_frame=np.array(s_frame, np.int64), s_raw=np.array(s_raw, np.int64),
              s_emb=np.array(s_emb, np.float16).reshape(len(s_frame), embedder.dim),
              s_col=np.array(s_col, np.float32).reshape(len(s_frame), 30), s_bad=np.array(s_bad, bool),
              online=dict(merged={}, events=[], remaps=[], raw_ids=len(np.unique(rec[:, rc.RC["raw_id"]])),
                          seat_candidates={}, siglip_forward_passes=embedder.n_forward, siglip_crops=embedder.n_crops))
    rc.save_identity_data(a.data, p1, "offline-prepare", fps, W, H)
    print(f"saved {a.data}: {len(rec)} detections, {len(s_frame)} samples")


def apply_overrides(items) -> None:
    for item in items:
        name, _, val = item.partition("=")
        cur = getattr(rc, name)
        setattr(rc, name, type(cur)(float(val)) if not isinstance(cur, bool) else val.lower() in ("1", "true"))


def roster(a) -> dict:
    apply_overrides(a.set)
    d = rc.load_identity_data(Path(a.data))
    assert d is not None, "identity data was saved with a different column layout"
    rec, fps = d["rec"], d["fps"]
    size = d["size"] if d.get("size") and min(d["size"]) > 0 else None
    final, tracklets, tr_final, rep = rc.build_roster(rec, d["s_frame"], d["s_raw"], d["s_emb"].astype(np.float32),
                                                     d["s_col"], d["s_bad"], fps, frame_size=size, cover=d["s_cover"])
    ref = np.array([rc.resolve_id(d["online"]["merged"], int(v)) for v in rec[:, rc.RC["online_id"]]])
    # reference IDs (online run) vs roster IDs, by detections
    pairs = Counter(zip(ref.tolist(), final.tolist()))
    vis = Counter(final.tolist())
    long_ids = sorted(k for k, v in vis.items() if v >= rc.MIN_ID_SEC * fps)
    print(f"{Path(a.data).name}: {rep['tracker_ids']} tracker IDs -> {rep['tracklets']} tracklets "
          f"({len(rep['swap_cuts'])} swap cuts) -> {rep['people']} people ({len(long_ids)} visible >= {rc.MIN_ID_SEC:g}s)"
          f"; reference had {len(set(ref.tolist()))}")
    print(f"  joins by context: {rep['joins_by_context']}; no usable look for {rep['tracklets_without_usable_look']} "
          f"tracklets ({rep['attached_at_handoff']} attached to the track they continue)")
    print(f"  different people (seen together): {rep['different_people_similarity']}")
    print(f"  same tracklet halves            : {rep['same_tracklet_halves_similarity']}")
    for j in rep["joins"]:
        if j["similarity"] is None:
            print(f"  join t={j['t']:7.2f}s -> #{j['stable_id']:<3} {j['context']:8s} (no usable look; continues that "
                  f"track) tracklets {j['tracklets']}")
            continue
        print(f"  join t={j['t']:7.2f}s -> #{j['stable_id']:<3} {j['context']:8s} sim {j['similarity']:.4f} "
              f">= thr {j['threshold']:.4f} (closest known-different {j['closest_known_different']:.4f}) "
              f"tracklets {j['tracklets']}")
    for nm in rep["near_misses"][:8]:
        print(f"  near miss #{nm['a']} / #{nm['b']}: sim {nm['similarity']:.4f} thr {nm['threshold']:.4f} "
              f"{'handoff ' if nm['handoff'] else ''}({nm['reason']})")
    for c in rep["swap_cuts"]:
        print(f"  swap cut: raw {c['raw_id']} at t={c['t']:.2f}s: later part vs earlier {c['self_similarity']}, "
              f"vs the person next to it (raw {c['neighbour_raw_id']}) {c['similarity_to_neighbour']}"
              + (" [partner cut]" if c["partner_cut"] else ""))
    print("  roster ID <- reference IDs (detections):")
    by_final = defaultdict(list)
    for (r, f), cnt in pairs.items():
        by_final[f].append((r, cnt))
    for f in sorted(by_final):
        trs = [t for t, g in zip(tracklets, tr_final) if g == f]
        span = f"{min(t.f0 for t in trs) / fps:6.1f}-{max(t.f1 for t in trs) / fps:6.1f}s"
        print(f"    #{f:<3} {span} {vis[f]:6d} det  tracklets {len(trs):2d}  <- "
              + ", ".join(f"ref {r}: {c}" for r, c in sorted(by_final[f], key=lambda x: -x[1])))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--video", required=True)
    p.add_argument("--tracks", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--data", required=True)
    r = sub.add_parser("roster")
    r.add_argument("--data", required=True)
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--json", default=None)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else roster(a)


if __name__ == "__main__":
    main()
