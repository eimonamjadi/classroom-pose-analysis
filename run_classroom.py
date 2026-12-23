#!/usr/bin/env python3
"""
run_classroom.py - offline classroom video analysis (single script).

Pass 1 (per frame):
  YOLO11 pose (conf=DET_CONF)
    -> tracker: ByteTrack (default) or Ultralytics BoT-SORT + ReID           -> raw tracker IDs
    -> online IdentityManager: raw IDs -> stable IDs (SigLIP clothing embedding + floor position)
    -> appearance samples (SigLIP + clothing colours) per tracker ID every ROSTER_SAMPLE_SEC
Identity step:
  IDENTITY_MODE "roster" (default): build_roster() groups the tracklets of the whole video into people
  (never seen together, walkable, clothing similarity with context-dependent thresholds); "online": the online IDs.
Pass 2 (per frame, final IDs):
    -> homography floor projection + per-ID EMA smoothing                    -> 2D radar
    -> raised-hand detection from pose keypoints (must hold HAND_UP_SEC)
    -> every VLM_INTERVAL_SEC: Gemini keyframe labels (role, behavior, attention, appearance, id_mismatch)
  -> annotated video (frame on top, floor radar panel underneath), skeleton video, events JSON, CSVs, maps.

All outputs (labels, radar, VLM tags, state cache, JSON log, CSVs) use the FINAL stable IDs.

Privacy: no face recognition, names or biometric identification. Stable IDs are anonymous numbers that only
exist within one video. The appearance embedding is computed on a body crop that excludes the head (clothing
is the identity cue) and is not written to disk unless you ask (--keep-identity-data). The Gemini step is off unless
you ask (--vlm), because it sends whole video frames, faces included, to Google; it is told not to identify anyone.

Usage:
  python run_classroom.py --video input_videos/class.mp4 [--out output/class] [--max-seconds 30]
                          [--calib floor_calib.json] [--calibrate] [--tracker bytetrack|botsort_reid]
                          [--identity roster|online] [--keep-identity-data] [--reuse-detections]
                          [--vlm] [--set NAME=VALUE]
Gemini is off unless you pass --vlm; it also needs GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", message=".*template_mgs.*")  # supervision import-time deprecation noise

import cv2
import numpy as np
import supervision as sv
import torch
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment

# =====================================================================================================
# TUNABLES
# =====================================================================================================
# --- detection / pose ---
POSE_MODEL = "yolo11m-pose.pt"     # Ultralytics pose weights (auto-downloaded on first run)
DET_CONF = 0.1                     # pose conf; low so the tracker's 2nd (low-score) stage receives weak boxes
DET_IMGSZ = 1280                   # max inference size (>640 helps small back-row students); smaller videos run native
KP_CONF = 0.35                     # min keypoint confidence for a keypoint to count as visible

# --- tracking ---
TRACKER = "bytetrack"              # "bytetrack" (default) or "botsort_reid" (Ultralytics BoT-SORT with ReID)
TRACK_ACTIVATION_THRESHOLD = 0.6   # min box confidence to START a track; weaker boxes can only extend tracks
TRACK_HIGH_THRESH = 0.5            # split between 1st (high-score) and 2nd (low-score) association stages
TRACK_MIN_IOU = 0.2                # min IoU between a track's prediction and a box to associate them
LOST_TRACK_BUFFER_SEC = 2.0        # how long the tracker keeps a lost track before dropping it
TRACK_MIN_FRAMES = 3               # consecutive frames before a new track gets an ID (ByteTrack; filters flicker)

# --- stable identity layer ---
SIGLIP_MODEL = os.environ.get("SIGLIP_MODEL", "google/siglip-base-patch16-224")  # HF id or local dir
EMBED_CROP = "body"                # "body": person box below the head (clothing; non-facial) | "box": full box
EMBED_REFRESH_SEC = 1.0            # refresh each active ID's gallery embedding about this often
GALLERY_EMA = 0.2                  # weight of a fresh embedding in the gallery EMA (running mean until 1/EMA obs)
MIN_SIM = 0.90                     # min cosine sim (crop vs gallery) to reclaim a lost ID  (raise -> fewer wrong merges)
MAX_DIST = 1.5                     # max floor distance (m) to the lost ID's last position  (lower -> fewer wrong merges)
REMAP_WINDOW_SEC = 30.0            # lost IDs last seen within this window can be reclaimed (raise -> fewer new IDs)
OCCLUDED_FRAC = 0.3                # don't update a gallery from a crop whose box is >30% covered by another detection
EDGE_MARGIN_FRAC = 0.01            # boxes this close to the frame edge are truncated: no gallery update/drift check
PENDING_SEC = 3.0                  # new ID whose first crop was occluded/cut off stays provisional this long and is
                                   #   re-tested (same MIN_SIM/MAX_DIST rule) on clean crops; merged if it passes
PENDING_RETEST_SEC = 0.25          # how often a provisional ID is re-embedded and re-tested
LONG_ABSENCE_SEC = 600.0           # after REMAP_WINDOW_SEC a missing ID stays reclaimable this long, but only with
LONG_MIN_SIM = 0.93                #   this stricter similarity AND reappearing within MAX_DIST of where it vanished
SEAT_DWELL_SEC = 5.0               # staying within SEAT_RADIUS this long marks a seat; longest-held seat = home seat
SEAT_RADIUS = 0.6                  # m
SEAT_MATCH_DIST = 0.75             # m: a newcomer settling this close to a missing ID's home seat is compared with it
SEAT_MIN_SIM = 0.95                # seat rule compares two averaged galleries, which score higher than crop-vs-gallery
                                   #   for everyone (same person 0.968 vs different people <= 0.928 in tests)
SEAT_CLAIM_WINDOW_SEC = 180.0      # a newcomer can be merged into a missing ID (seat rule) up to this long after it
                                   #   first appeared
DRIFT_SIM = 0.80                   # refresh below this sim to its own gallery = "appearance drift": logged, not merged
MIN_CROP_PX = 16                   # don't embed crops smaller than this (either side)
MIN_ID_SEC = 1.0                   # summary also counts stable IDs visible at least this long (filters blips)

# --- roster mode: learn the people in the whole video first, then number them (two passes) ---
KEEP_IDENTITY_DATA = False         # save the clothing embeddings + detections to <out>/cache (--keep-identity-data)
IDENTITY_MODE = "roster"           # "roster": learn the people from the whole video, then number them | "online":
                                   #   the frame-by-frame IDs (both run the same two passes)
ROSTER_SAMPLE_SEC = 0.5            # pass 1 keeps an appearance sample (SigLIP + clothing colours) per track this often
TRACKLET_GAP_SEC = 0.5             # a tracker ID that disappears longer than this and comes back = a new tracklet
SEGMENTER = "auto"                 # cut each person out (SAM 2 masks) before taking appearance samples: "sam2",
                                   #   "none", or "auto" (= sam2 when a GPU is available; slow on CPU)
SAM_MODEL = "sam2.1_b.pt"          # Ultralytics SAM 2 weights, downloaded on first use (sam2.1_t.pt: faster, coarser)
MASK_FILL = (124, 116, 104)        # colour put where a sample crop is not the person (neutral grey)
SPLIT_SIM = 0.90                   # tracker swap check: a tracklet whose earlier and later parts look less alike ...
SPLIT_MARGIN = 0.05                # ... is cut if its later part looks this much more like a person who was right
                                   #   there (within SPLIT_NEAR_BODY body heights) just before, than like itself
SPLIT_NEAR_BODY = 1.5
HANDOFF_SEC = 3.0                  # tracklet B starting <= this long after A ended ...
HANDOFF_BODY = 1.0                 # ... within this many body heights (image) of where A ended = a "handoff"
ROSTER_SIM_HANDOFF = 0.85          # clothing similarity needed to join tracklets at a handoff
ROSTER_SIM = 0.95                  # ... anywhere else (e.g. someone who left the frame and came back elsewhere)
ROSTER_SIM_INFORMED = 0.92         # ... lowered to this when both people were seen next to >= ROSTER_MIN_CONTEMP others
ROSTER_MIN_CONTEMP = 3             #   and all of those look clearly different from them (local check, see README)
ROSTER_MARGIN = 0.03               # a join (outside handoffs) must beat the closest known-different person by this
                                   #   much, and no rival candidate may come within this much of it
ROSTER_WALK_MPS = 2.5              # never join tracklets that would need walking faster than this ...
ROSTER_WALK_SLACK_M = 1.5          # ... plus this slack (floor positions are approximate)
ROSTER_NEG_MIN_SEC = 0.5           # two tracks seen together this long = known-different people (for the local check)
HIDDEN_SEC = 10.0                  # a piece with no clean look (mostly hidden / cut off) joins the only person last seen
HIDDEN_BODY = 2.0                  #   (or next seen) within this long and this many body heights of where it appeared

# --- raised hand ---
HAND_UP_SEC = 0.5                  # wrist-above-nose AND elbow-above-shoulder must hold this long to be reported

# --- floor radar ---
RADAR_EMA_ALPHA = 0.3              # per-ID EMA on floor positions (anchor mode switches ankle/hip/box cause jumps)
HIP_TO_FLOOR = 1.0                 # hip-mode anchor: drop the hip midpoint by this x torso length (px)
RADAR_HEIGHT_FRAC = 0.5            # radar panel height as a fraction of the video frame height
RADAR_PAD_M = 0.5                  # radar shows the calibrated floor area plus this margin (m)
TRAIL_SEC = 10.0                   # movement trails on the radar and skeleton video cover this many seconds

# --- extra outputs ---
SAVE_SKELETON_VIDEO = True         # also write <video>_skeletons.mp4 (skeletons + trails, no faces/background)
SKELETON_BG = "black"              # "black" or "faded" (dimmed video behind the skeletons)
MOVE_DEADBAND_M = 0.15             # distance travelled only counts steps larger than this (filters jitter)
MOVING_SPEED_MPS = 0.3             # per-ID summary: faster than this counts as moving

# --- VLM (Gemini) ---
VLM_ENABLED = False                # --vlm turns it on. It sends whole frames (faces visible) to Google's API;
                                   # also requires GEMINI_API_KEY / GOOGLE_API_KEY
GEMINI_MODEL = "gemini-3.8-flash"
VLM_INTERVAL_SEC = 5.0             # seconds between labeled keyframes
VLM_FIRST_SEC = 1.0                # first keyframe time (lets tracks settle)
GEMINI_MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"  # small ID tags need high input resolution
GEMINI_TIMEOUT_MS = 180_000        # per-request HTTP timeout
GEMINI_MAX_RETRIES = 4             # retries for retryable API errors
GEMINI_RETRY_CODES = (429, 500, 503)
GEMINI_BACKOFF_SEC = 2.0           # backoff = GEMINI_BACKOFF_SEC * 2**attempt (+ jitter)
VLM_JPEG_QUALITY = 90
SAVE_VLM_FRAMES = True             # keep the tagged JPEGs sent to Gemini (for auditing id_mismatch flags)
STATE_TTL_SEC = 3 * VLM_INTERVAL_SEC  # cached Gemini labels older than this are ignored

# =====================================================================================================
KP = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_sh=5, r_sh=6, l_el=7, r_el=8, l_wr=9, r_wr=10,
          l_hip=11, r_hip=12, l_knee=13, r_knee=14, l_ank=15, r_ank=16)
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def log(msg: str) -> None:
    print(msg, flush=True)


def id_color(sid: int) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR color per stable ID."""
    hue = int((sid * 0.61803398875 % 1.0) * 179)
    hsv = np.uint8([[[hue, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def put_label(img, text, org, color, scale, thickness=1, text_color=(255, 255, 255)):
    """Text with a filled background box. org = bottom-left of the text."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - tw - 4))
    y = max(th + 4, min(y, img.shape[0] - base))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thickness, cv2.LINE_AA)


# =====================================================================================================
# Floor calibration (image -> floor homography, meters)
# =====================================================================================================
CALIB_HELP = ("Click 4 floor points forming a rectangle on the floor, in order: near-left, near-right, "
              "far-right, far-left (near = closest to the camera). Enter = accept, r = reset, Esc = cancel.")


def interactive_calibration(frame: np.ndarray) -> Optional[dict]:
    """Click 4 floor corners on the first frame, then type the rectangle's size in meters."""
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return None
    win = "floor calibration"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    except cv2.error:
        return None  # headless OpenCV build
    pts: list[list[float]] = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([float(x), float(y)])

    cv2.setMouseCallback(win, on_mouse)
    log(CALIB_HELP)
    names = ["near-left", "near-right", "far-right", "far-left"]
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, (int(p[0]), int(p[1])), 6, (0, 255, 255), -1)
            put_label(vis, names[i], (p[0] + 8, p[1] - 8), (0, 0, 0), 0.6)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (0, 255, 255), 2)
        put_label(vis, CALIB_HELP[:110], (10, 30), (0, 0, 0), 0.55)
        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == 4:
            break
        if key == ord("r"):
            pts.clear()
        if key == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    w = float(input("Width of the clicked rectangle (near-left -> near-right), meters: "))
    d = float(input("Depth of the clicked rectangle (near edge -> far edge), meters: "))
    return {"image_points": pts, "floor_points": [[0, 0], [w, 0], [w, d], [0, d]], "source": "interactive"}


def default_calibration(w: int, h: int) -> dict:
    """Rough guess used only when no calibration exists and no display is available."""
    return {
        "image_points": [[0.02 * w, 0.98 * h], [0.98 * w, 0.98 * h], [0.78 * w, 0.42 * h], [0.22 * w, 0.42 * h]],
        "floor_points": [[0, 0], [8.0, 0], [8.0, 8.0], [0, 8.0]],
        "source": "auto_default (UNCALIBRATED - edit this file or rerun with --calibrate)",
    }


def load_or_create_calibration(path: Path, first_frame: np.ndarray, force: bool) -> dict:
    if path.exists() and not force:
        calib = json.loads(path.read_text())
        log(f"[calib] loaded {path} ({calib.get('source', 'file')})")
        return calib
    calib = interactive_calibration(first_frame)
    if calib is None:
        calib = default_calibration(first_frame.shape[1], first_frame.shape[0])
        log(f"[calib] WARNING: no display for interactive calibration; using a rough default homography. "
            f"Distances (MAX_DIST) will be approximate. Edit {path} or rerun with --calibrate on a machine "
            f"with a display.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calib, indent=2))
    log(f"[calib] saved {path}")
    return calib


def homography_from_calib(calib: dict) -> np.ndarray:
    img = np.float32(calib["image_points"])
    flr = np.float32(calib["floor_points"])
    if len(img) == 4:
        return cv2.getPerspectiveTransform(img, flr)
    H, _ = cv2.findHomography(img, flr, 0)
    return H


def radar_extent(calib: dict) -> tuple[float, float, float, float]:
    if "radar_extent_m" in calib:
        return tuple(float(v) for v in calib["radar_extent_m"])
    f = np.float32(calib["floor_points"])
    return (float(f[:, 0].min() - RADAR_PAD_M), float(f[:, 1].min() - RADAR_PAD_M),
            float(f[:, 0].max() + RADAR_PAD_M), float(f[:, 1].max() + RADAR_PAD_M))


# =====================================================================================================
# Ground anchors + floor projection
# =====================================================================================================
def estimate_ground_anchors(xyxy: np.ndarray, kp_xy: np.ndarray, kp_conf: np.ndarray):
    """Image point where each person touches the floor. Modes: ankle > hip (+torso offset) > box bottom.
    Mode switches cause jumps; positions are smoothed per stable ID downstream (FloorSmoother)."""
    anchors = np.zeros((len(xyxy), 2), dtype=np.float64)
    modes: list[str] = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        p, c = kp_xy[i], kp_conf[i]
        ank = [p[k] for k in (KP["l_ank"], KP["r_ank"]) if c[k] > KP_CONF]
        hips = [p[k] for k in (KP["l_hip"], KP["r_hip"]) if c[k] > KP_CONF]
        shs = [p[k] for k in (KP["l_sh"], KP["r_sh"]) if c[k] > KP_CONF]
        if ank:
            anchors[i] = [np.mean([a[0] for a in ank]), max(a[1] for a in ank)]
            modes.append("ankle")
        elif hips and shs:
            hip, sh = np.mean(hips, axis=0), np.mean(shs, axis=0)
            torso = max(hip[1] - sh[1], 1.0)
            anchors[i] = [hip[0], hip[1] + HIP_TO_FLOOR * torso]
            modes.append("hip")
        else:
            anchors[i] = [(x1 + x2) / 2.0, y2]
            modes.append("box")
    return anchors, modes


def to_floor(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


class FloorSmoother:
    """Per-stable-ID EMA on floor positions. Restarts after a gap (e.g. an ID reclaimed somewhere else)."""

    def __init__(self, alpha: float = RADAR_EMA_ALPHA, reset_sec: float = 1.0):
        self.alpha, self.reset_sec = alpha, reset_sec
        self.pos: dict[int, np.ndarray] = {}
        self.last_t: dict[int, float] = {}

    def update(self, sid: int, xy: np.ndarray, t: float) -> np.ndarray:
        prev = self.pos.get(sid)
        if prev is None or t - self.last_t.get(sid, t) > self.reset_sec:
            cur = np.asarray(xy, dtype=np.float64)
        else:
            cur = (1 - self.alpha) * prev + self.alpha * xy
        self.pos[sid], self.last_t[sid] = cur, t
        return cur


# =====================================================================================================
# Radar panel
# =====================================================================================================
class FloorRadar:
    """Top-down floor map. Far side of the room (away from the camera) is at the top of the panel."""

    def __init__(self, extent: tuple[float, float, float, float], width: int, height: int):
        self.x0, self.y0, self.x1, self.y1 = extent
        self.w, self.h = width, height
        m = 28
        self.scale = min((width - 2 * m) / max(self.x1 - self.x0, 1e-3), (height - 2 * m) / max(self.y1 - self.y0, 1e-3))
        self.ox = (width - self.scale * (self.x1 - self.x0)) / 2
        self.oy = (height - self.scale * (self.y1 - self.y0)) / 2
        self.fs = min(max(0.4, height / 700), 0.9)
        self.base = self._background()

    def to_px(self, xy) -> tuple[int, int]:
        x = min(max(float(xy[0]), self.x0), self.x1)
        y = min(max(float(xy[1]), self.y0), self.y1)
        return (int(round(self.ox + (x - self.x0) * self.scale)), int(round(self.oy + (self.y1 - y) * self.scale)))

    def _background(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 28, np.uint8)
        for gx in range(math.ceil(self.x0), math.floor(self.x1) + 1):
            cv2.line(img, self.to_px((gx, self.y0)), self.to_px((gx, self.y1)), (55, 55, 55), 1)
        for gy in range(math.ceil(self.y0), math.floor(self.y1) + 1):
            cv2.line(img, self.to_px((self.x0, gy)), self.to_px((self.x1, gy)), (55, 55, 55), 1)
        cv2.rectangle(img, self.to_px((self.x0, self.y1)), self.to_px((self.x1, self.y0)), (120, 120, 120), 1)
        put_label(img, "floor radar (1 m grid) - camera side at bottom", (8, 22), (28, 28, 28), self.fs * 0.8)
        return img

    def render(self, positions: dict[int, np.ndarray], hand_raised: dict[int, bool],
               states: dict[int, "PersonState"], trails: Optional[dict[int, list]] = None) -> np.ndarray:
        """All inputs keyed by stable ID. trails: {id: [(t, xy), ...]} recent floor positions."""
        img = self.base.copy()
        r = max(5, int(self.h / 70))
        for sid, pts in (trails or {}).items():  # movement trails (broken at gaps)
            color = tuple(int(c * 0.7) for c in id_color(sid))
            for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
                if t1 - t0 <= 1.0:
                    cv2.line(img, self.to_px(p0), self.to_px(p1), color, 1, cv2.LINE_AA)
        for sid, st in states.items():  # attention arrows first (underneath dots)
            if st is None or sid not in positions:
                continue
            tgt = st.attuned_to_id
            if tgt is not None and tgt != sid and tgt in positions:
                cv2.arrowedLine(img, self.to_px(positions[sid]), self.to_px(positions[tgt]), (200, 200, 90), 1,
                                cv2.LINE_AA, tipLength=0.08)
        for sid, xy in positions.items():
            c = self.to_px(xy)
            st = states.get(sid)
            color = id_color(sid)
            if st is not None and st.role == "teacher":
                cv2.rectangle(img, (c[0] - r - 2, c[1] - r - 2), (c[0] + r + 2, c[1] + r + 2), color, -1)
            else:
                cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
            if hand_raised.get(sid, False):
                cv2.circle(img, c, r + 6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(img, str(sid), (c[0] + r + 3, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, self.fs * 0.6,
                        (235, 235, 235), 1, cv2.LINE_AA)
        legend = "o student  [] teacher  red ring = hand raised  arrow = attending to"
        put_label(img, legend, (8, self.h - 8), (28, 28, 28), self.fs * 0.7)
        return img


# =====================================================================================================
# Trackers
# =====================================================================================================
class ByteTrackAdapter:
    """Supervision-style ByteTrack. supervision>=0.31 moved ByteTrack into Roboflow `trackers`
    (trackers.ByteTrackTracker); older supervision has sv.ByteTrack. Both return a subset of the input
    sv.Detections built by indexing, so detections.data['kp_idx'] survives tracking."""

    def __init__(self, fps: float):
        buffer_30fps = int(round(LOST_TRACK_BUFFER_SEC * 30))  # both implementations count 30-FPS frames
        try:
            from trackers import ByteTrackTracker
            self.impl = ByteTrackTracker(
                lost_track_buffer=buffer_30fps, frame_rate=fps,
                track_activation_threshold=TRACK_ACTIVATION_THRESHOLD,
                high_conf_det_threshold=TRACK_HIGH_THRESH,
                minimum_iou_threshold=TRACK_MIN_IOU,
                minimum_consecutive_frames=TRACK_MIN_FRAMES)
            self.kind = "trackers.ByteTrackTracker"
        except ImportError:
            if not hasattr(sv, "ByteTrack"):
                raise ImportError("ByteTrack not found: `pip install trackers` (supervision>=0.31) "
                                  "or use supervision<=0.30")
            # sv.ByteTrack: track_activation_threshold is the high/low split; new tracks need +0.1 above it.
            self.impl = sv.ByteTrack(
                track_activation_threshold=TRACK_HIGH_THRESH, lost_track_buffer=buffer_30fps,
                minimum_matching_threshold=1.0 - TRACK_MIN_IOU, frame_rate=int(round(fps)),
                minimum_consecutive_frames=TRACK_MIN_FRAMES)
            self.kind = "supervision.ByteTrack"

    def update(self, dets: sv.Detections) -> sv.Detections:
        if self.kind.startswith("trackers"):
            out = self.impl.update(dets)  # returns every detection; untracked ones have tracker_id == -1
            return out if len(out) == 0 else out[out.tracker_id != -1]
        return self.impl.update_with_detections(dets)


def write_botsort_yaml(path: Path, fps: float) -> Path:
    """Ultralytics' installed botsort.yaml defaults with ReID enabled + our thresholds."""
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
    cfg = dict(YAML.load(check_yaml("botsort.yaml")))
    cfg.update(
        tracker_type="botsort", with_reid=True, model="auto",  # "auto" = reuse YOLO features as ReID embedding
        gmc_method="none",                                     # fixed camera: no global motion compensation
        track_high_thresh=TRACK_HIGH_THRESH, track_low_thresh=DET_CONF,
        new_track_thresh=TRACK_ACTIVATION_THRESHOLD,
        track_buffer=int(round(LOST_TRACK_BUFFER_SEC * fps)),  # Ultralytics trackers assume 30 FPS -> use frames
        match_thresh=1.0 - TRACK_MIN_IOU,
    )
    import yaml
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def keypoints_of(res) -> tuple[np.ndarray, np.ndarray]:
    if res.keypoints is None or len(res.boxes) == 0:
        return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
    xy = res.keypoints.xy.cpu().numpy()
    conf = res.keypoints.conf
    conf = conf.cpu().numpy() if conf is not None else np.ones(xy.shape[:2], np.float32)
    return xy, conf


# =====================================================================================================
# Appearance embedding (SigLIP, as in roboflow/sports TeamClassifier)
# =====================================================================================================
class AppearanceEmbedder:
    def __init__(self, model_id: str = SIGLIP_MODEL):
        from transformers import AutoImageProcessor, SiglipVisionModel
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = SiglipVisionModel.from_pretrained(model_id).to(self.device).eval()
        self.dim = self.model.config.hidden_size
        self.n_forward = 0
        self.n_crops = 0

    @torch.inference_mode()
    def embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """One forward pass for all crops -> (n, d) L2-normalized mean of last_hidden_state."""
        if not crops_bgr:
            return np.zeros((0, self.dim), np.float32)
        rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr]
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        feats = self.model(**inputs).last_hidden_state.mean(dim=1)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        self.n_forward += 1
        self.n_crops += len(crops_bgr)
        return feats.float().cpu().numpy()


class PersonSegmenter:
    """SAM 2 person masks from box prompts (Ultralytics). Used only on the frames where appearance samples are
    taken, so a person's crop holds only that person: not the desk, the wall or whoever stands in front."""

    def __init__(self, weights: str = SAM_MODEL):
        from ultralytics import SAM
        self.model = SAM(weights)
        self.calls, self.seconds = 0, 0.0

    def masks(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if not len(boxes):
            return np.zeros((0, h, w), bool)
        t0 = time.time()
        res = self.model(frame, bboxes=np.asarray(boxes, dtype=np.float64).tolist(), verbose=False)[0]
        self.calls += 1
        self.seconds += time.time() - t0
        if res.masks is None or len(res.masks.data) != len(boxes):
            return np.zeros((len(boxes), h, w), bool)
        m = res.masks.data.cpu().numpy() > 0.5
        if m.shape[1:] != (h, w):
            m = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
        return m


def appearance_crop(frame: np.ndarray, box, kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[np.ndarray]:
    """Person crop for the appearance embedding. EMBED_CROP='body' drops the head (starts at the shoulder line)
    so the embedding keys on clothing and contains no facial information."""
    b = appearance_crop_box(frame.shape, box, kp_xy, kp_conf)
    return None if b is None else frame[b[1]:b[3], b[0]:b[2]]


def appearance_crop_box(shape, box, kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of the appearance crop (see appearance_crop), or None if too small."""
    h, w = shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if EMBED_CROP == "body":
        sh = [kp_xy[k][1] for k in (KP["l_sh"], KP["r_sh"]) if kp_conf[k] > KP_CONF]
        if sh:
            top = min(sh)
        elif kp_conf[KP["nose"]] > KP_CONF:
            top = kp_xy[KP["nose"]][1] + 0.15 * (y2 - y1)
        else:
            top = y1 + 0.3 * (y2 - y1)
        y1 = int(max(y1, min(top, y2 - MIN_CROP_PX)))
    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
        return None
    return x1, y1, x2, y2


def color_signature(frame: np.ndarray, box, kp_xy: np.ndarray, kp_conf: np.ndarray) -> np.ndarray:
    """Clothing colours, no head: a 15-bin histogram (12 hues + dark/mid/light for greys) of the torso (shoulders to
    hips) and of the legs (hips to box bottom), central 60% of the box width. 30 values, each half sums to 1."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bh = max(y2 - y1, 1.0)

    def mean_y(names, frac):
        ys = [kp_xy[KP[k]][1] for k in names if kp_conf[KP[k]] > KP_CONF]
        return float(np.mean(ys)) if ys else y1 + frac * bh

    sh, hip = mean_y(("l_sh", "r_sh"), 0.2), mean_y(("l_hip", "r_hip"), 0.55)
    if hip < sh + 0.1 * bh:
        sh, hip = y1 + 0.2 * bh, y1 + 0.55 * bh
    cx0, cx1 = int(max(0, x1 + 0.2 * (x2 - x1))), int(min(w, x2 - 0.2 * (x2 - x1)))
    out = []
    for a, b in ((sh, hip), (hip, y2)):
        a, b = int(np.clip(a, 0, h)), int(np.clip(b, 0, h))
        region = frame[a:b, cx0:cx1]
        if region.shape[0] < 4 or region.shape[1] < 4:
            out.append(np.zeros(15, np.float32))
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
        chroma = (hsv[:, 1] >= 60) & (hsv[:, 2] >= 50)
        bins = np.where(chroma, (hsv[:, 0] * 12) // 180, 12 + np.minimum(hsv[:, 2] // 86, 2))
        hist = np.bincount(bins, minlength=15)[:15].astype(np.float32)
        out.append(hist / max(float(hist.sum()), 1.0))
    return np.concatenate(out)


def color_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram intersection (0..1), averaged over the torso/legs halves present in both signatures."""
    sims = [float(np.minimum(a[k:k + 15], b[k:k + 15]).sum()) for k in (0, 15)
            if a[k:k + 15].sum() > 0 and b[k:k + 15].sum() > 0]
    return float(np.mean(sims)) if sims else float("nan")


def occlusion_fraction(xyxy: np.ndarray, others: Optional[np.ndarray] = None) -> np.ndarray:
    """For each box: max fraction of its area covered by any other box. `others` (e.g. all confident detections,
    tracked or not) defaults to xyxy itself; a box in `others` that is (nearly) identical to the query is itself."""
    others = xyxy if others is None else others
    if len(xyxy) == 0 or len(others) == 0:
        return np.zeros(len(xyxy))
    x1 = np.maximum(xyxy[:, None, 0], others[None, :, 0])
    y1 = np.maximum(xyxy[:, None, 1], others[None, :, 1])
    x2 = np.minimum(xyxy[:, None, 2], others[None, :, 2])
    y2 = np.minimum(xyxy[:, None, 3], others[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = np.clip((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]), 1e-6, None)
    area_o = np.clip((others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]), 1e-6, None)
    iou = inter / (area[:, None] + area_o[None, :] - inter)
    frac = np.where(iou > 0.95, 0.0, inter / area[:, None])  # ignore self
    return frac.max(axis=1)


def truncated(xyxy: np.ndarray, w: int, h: int) -> np.ndarray:
    """Boxes touching the frame edge (person partly outside the frame)."""
    m = EDGE_MARGIN_FRAC * min(w, h)
    if len(xyxy) == 0:
        return np.zeros(0, dtype=bool)
    return (xyxy[:, 0] <= m) | (xyxy[:, 1] <= m) | (xyxy[:, 2] >= w - m) | (xyxy[:, 3] >= h - m)


# =====================================================================================================
# Stable identity layer
# =====================================================================================================
@dataclass
class Identity:
    sid: int
    first_t: float
    last_t: float
    last_frame: int
    gallery: Optional[np.ndarray] = None
    n_gallery: int = 0
    last_embed_t: float = -1e9
    floor: Optional[np.ndarray] = None       # last smoothed floor position (m) = where it was last seen
    entry_floor: Optional[np.ndarray] = None # first floor position (where it appeared)
    raw_ids: list = field(default_factory=list)
    frames_seen: int = 0
    drifting: bool = False
    provisional_until: float = -1.0          # > t while the ID is provisional (first crop was not clean)
    pos_hist: deque = field(default_factory=deque)   # recent (t, floor xy) for stillness / seat detection
    last_floor_t: Optional[float] = None
    still_at: Optional[np.ndarray] = None    # where it is currently standing/sitting still, else None
    seats: list = field(default_factory=list)  # [[center xy, dwell seconds], ...]
    last_seat_check_t: float = -1e9
    best_seat_candidate: Optional[dict] = None  # closest seat-rule comparison seen (for tuning / auditing)

    @property
    def home_seat(self) -> Optional[np.ndarray]:
        """The place this ID stayed still the longest (at least SEAT_DWELL_SEC)."""
        best = max(self.seats, key=lambda s: s[1], default=None)
        return best[0] if best is not None and best[1] >= SEAT_DWELL_SEC else None


def track_seat(ident: Identity, xy: np.ndarray, t: float) -> None:
    """Update an identity with its smoothed floor position: last position, whether it is standing/sitting still
    (within SEAT_RADIUS for SEAT_DWELL_SEC) and the dwell time per seat (the longest-held one = home seat)."""
    xy = np.asarray(xy, dtype=np.float64)
    ident.floor = xy
    if ident.entry_floor is None:
        ident.entry_floor = xy.copy()
    h = ident.pos_hist
    h.append((t, xy))
    while h and t - h[0][0] > SEAT_DWELL_SEC:
        h.popleft()
    dt = 0.0 if ident.last_floor_t is None else min(t - ident.last_floor_t, 1.0)
    ident.last_floor_t = t
    ident.still_at = None
    if t - h[0][0] >= 0.9 * SEAT_DWELL_SEC:
        pts = np.array([p for _, p in h])
        med = np.median(pts, axis=0)
        if float(np.max(np.linalg.norm(pts - med, axis=1))) <= SEAT_RADIUS:
            ident.still_at = med
            if not any(np.linalg.norm(st[0] - med) <= SEAT_RADIUS for st in ident.seats):
                add_dwell(ident, med, SEAT_DWELL_SEC)  # credit the whole stillness window once
            else:
                add_dwell(ident, med, dt)


def add_dwell(ident: Identity, center: np.ndarray, dwell: float) -> None:
    for st in ident.seats:
        if np.linalg.norm(st[0] - center) <= SEAT_RADIUS:
            total = st[1] + dwell
            if total > 0:
                st[0] = (st[0] * st[1] + center * dwell) / total
            st[1] = total
            return
    ident.seats.append([np.asarray(center, dtype=np.float64).copy(), dwell])


class IdentityManager:
    """Maps raw tracker IDs to stable anonymous IDs.

    A new raw tracker ID may reclaim a stable ID that is not visible now and vanished before this person appeared
    (two people seen at the same time are never merged):
      - short rule: missing <= REMAP_WINDOW_SEC, cosine similarity >= MIN_SIM, and within MAX_DIST of where it was
        last seen;
      - long rule: missing <= LONG_ABSENCE_SEC, similarity >= LONG_MIN_SIM, and appearing within MAX_DIST of where
        it was last seen (e.g. back through the same door or frame edge);
      - seat rule: a newcomer (first seen <= SEAT_CLAIM_WINDOW_SEC ago) who settles within SEAT_MATCH_DIST of a
        missing ID's home seat and whose gallery matches with similarity >= SEAT_MIN_SIM is merged into it.
    Multiple new raw IDs in one frame are matched jointly (Hungarian, max similarity); otherwise a new stable ID is
    created. If its first crop was occluded or cut off, it is provisional for PENDING_SEC and re-tested on clean
    crops. One SigLIP forward pass per frame embeds all needed crops."""

    def __init__(self, embedder: AppearanceEmbedder):
        self.embedder = embedder
        self.raw_to_sid: dict[int, int] = {}
        self.ids: dict[int, Identity] = {}
        self.next_sid = 1
        self.all_raw_ids: set[int] = set()
        self.remaps: list[dict] = []
        self.events: list[dict] = []           # identity_new / identity_remap / appearance_drift
        self.merged: dict[int, int] = {}       # stable ID -> stable ID it was later merged into
        self.record_samples = False            # roster mode: keep appearance samples for the whole video
        self.samples: list[tuple] = []         # (frame, raw_id, embedding fp16, colour signature, bad crop)
        self.last_sample_t: dict[int, float] = {}
        self.raw_last_seen: dict[int, float] = {}
        self.segmenter: Optional[PersonSegmenter] = None   # with masks: samples at a common tick, masked crops
        self.sample_tick = 0                               # frames between those ticks

    # ---- helpers ----
    def _gallery_update(self, ident: Identity, emb: np.ndarray) -> None:
        if ident.gallery is None:
            ident.gallery, ident.n_gallery = emb.copy(), 1
            return
        a = max(GALLERY_EMA, 1.0 / (ident.n_gallery + 1))  # running mean first, then EMA
        g = (1 - a) * ident.gallery + a * emb
        ident.gallery = g / (np.linalg.norm(g) + 1e-12)
        ident.n_gallery += 1

    def _gate(self, d: Identity, sim: float, pos_now: np.ndarray, pos_entry: np.ndarray, t: float,
              appeared_t: float, active: set[int]) -> tuple[bool, float, str]:
        """Can lost ID `d` be reclaimed by a person who appeared at `appeared_t` (entry position pos_entry, now at
        pos_now) with appearance similarity `sim`? Returns (ok, distance used, rule)."""
        if d.sid in active or d.gallery is None or d.floor is None or d.last_t > appeared_t + 1e-6:
            return False, float("inf"), ""
        dist = float(min(np.linalg.norm(pos_now - d.floor), np.linalg.norm(pos_entry - d.floor)))
        gap = t - d.last_t
        if gap <= REMAP_WINDOW_SEC and sim >= MIN_SIM and dist <= MAX_DIST:
            return True, dist, "short"
        if gap <= LONG_ABSENCE_SEC and sim >= LONG_MIN_SIM and dist <= MAX_DIST:
            return True, dist, "long"
        return False, dist, ""

    def _log_remap(self, frame_idx: int, t: float, raw: int, ident: Identity, sim: float, dist: float,
                   rule: str, merged_id: Optional[int] = None, young: Optional[Identity] = None):
        gap = t - ident.last_t if young is None else young.first_t - ident.last_t
        ev = dict(type="identity_remap", frame=frame_idx, t=round(t, 3), raw_id=raw, stable_id=ident.sid,
                  rule=rule, similarity=round(sim, 4), distance_m=round(dist, 3), gap_sec=round(gap, 3))
        if merged_id is not None:
            ev.update(deferred=True, merged_id=merged_id, merged_after_sec=round(t - young.first_t, 3))
        self.remaps.append(ev)
        self.events.append(ev)
        how = f"; temporary #{merged_id} merged after {t - young.first_t:.1f}s" if merged_id is not None else ""
        log(f"[remap:{rule}] frame {frame_idx} t={t:.2f}s raw {raw} -> stable {ident.sid} "
            f"(sim {sim:.3f}, dist {dist:.2f} m, missing {gap:.1f}s{how})")

    def _merge(self, young: Identity, into: Identity, raw: int, frame_idx: int, t: float, sim: float,
               dist: float, rule: str, emb: Optional[np.ndarray]) -> None:
        """Merge a recently created ID into the lost ID it turned out to be."""
        for rr in [rr for rr, s in self.raw_to_sid.items() if s in (into.sid, young.sid)]:
            del self.raw_to_sid[rr]
        self._log_remap(frame_idx, t, raw, into, sim, dist, rule, merged_id=young.sid, young=young)
        self.merged[young.sid] = into.sid
        del self.ids[young.sid]
        self.raw_to_sid[raw] = into.sid
        into.raw_ids.append(raw)
        into.frames_seen += young.frames_seen
        into.drifting = False
        into.last_embed_t = t
        into.pos_hist, into.still_at, into.last_floor_t = young.pos_hist, young.still_at, young.last_floor_t
        for center, dwell in young.seats:
            add_dwell(into, center, dwell)
        if emb is not None:
            self._gallery_update(into, emb)

    def _record_masked_samples(self, frame_idx: int, frame: np.ndarray, raw_ids: np.ndarray, xyxy: np.ndarray,
                               kp_xy: np.ndarray, kp_conf: np.ndarray, due: set[int]) -> None:
        """One SAM 2 call for everyone in the frame; each sample crop keeps only that person's pixels, and its cover =
        the part of the crop that lies behind the masks of people in front (lower box bottom = closer)."""
        masks = self.segmenter.masks(frame, xyxy)
        cut = truncated(xyxy, frame.shape[1], frame.shape[0])
        fill = np.array(MASK_FILL, np.uint8)
        crops, info = [], []
        for i in sorted(due):
            b = appearance_crop_box(frame.shape, xyxy[i], kp_xy[i], kp_conf[i])
            if b is None:
                continue
            x1, y1, x2, y2 = b
            c = frame[y1:y2, x1:x2].copy()
            own = masks[i, y1:y2, x1:x2] if i < len(masks) else np.zeros(c.shape[:2], bool)
            front = np.zeros(c.shape[:2], bool)
            for o in range(len(masks)):
                if o != i and xyxy[o][3] > xyxy[i][3]:
                    front |= masks[o, y1:y2, x1:x2]
            cover = float(front.mean())
            if own.mean() >= 0.05:              # a usable mask (else keep the plain crop)
                c[~own] = fill
            crops.append(c)
            info.append((i, cover))
        embs = self.embedder.embed(crops)
        for e, (i, cover) in zip(embs, info):
            self.samples.append((frame_idx, int(raw_ids[i]), e.astype(np.float16),
                                 color_signature(frame, xyxy[i], kp_xy[i], kp_conf[i]),
                                 bool(cover > OCCLUDED_FRAC or cut[i]), cover))

    # ---- per-frame update ----
    def update(self, frame_idx: int, t: float, frame: np.ndarray, raw_ids: np.ndarray, xyxy: np.ndarray,
               kp_xy: np.ndarray, kp_conf: np.ndarray, floor_raw: np.ndarray,
               occluders: Optional[np.ndarray] = None) -> np.ndarray:
        """occluders: all confident detection boxes this frame (tracked or not), for the occlusion check."""
        n = len(raw_ids)
        sids = np.full(n, -1, dtype=int)
        new_idx: list[int] = []
        for i, r in enumerate(raw_ids):
            r = int(r)
            self.all_raw_ids.add(r)
            sid = self.raw_to_sid.get(r)
            if sid is None:
                new_idx.append(i)
            else:
                sids[i] = sid
        active = set(int(s) for s in sids if s >= 0)
        # crops that must not update a gallery: covered by another detection, or cut off by the frame edge
        bad = (occlusion_fraction(xyxy, occluders) > OCCLUDED_FRAC) | truncated(xyxy, frame.shape[1], frame.shape[0])

        # ---- one batched SigLIP pass: new tracks immediately, provisional IDs (clean crop) every
        #      PENDING_RETEST_SEC, ~1 Hz gallery refresh for the other active IDs ----
        pending_idx = [i for i in range(n) if sids[i] >= 0 and not bad[i] and self.ids[sids[i]].provisional_until > t
                       and t - self.ids[sids[i]].last_embed_t >= PENDING_RETEST_SEC]
        refresh_idx = [i for i in range(n) if sids[i] >= 0 and not bad[i] and self.ids[sids[i]].provisional_until <= t
                       and t - self.ids[sids[i]].last_embed_t >= EMBED_REFRESH_SEC]
        want = new_idx + pending_idx + refresh_idx
        sample_due: set[int] = set()
        masked_samples = self.record_samples and self.segmenter is not None and self.sample_tick > 0
        if masked_samples:  # with person masks: everyone is sampled together every ROSTER_SAMPLE_SEC (one SAM call)
            for i in range(n):
                self.raw_last_seen[int(raw_ids[i])] = t
            if frame_idx % self.sample_tick == 0:
                sample_due = set(range(n))
        elif self.record_samples:  # an appearance sample per tracker ID every ROSTER_SAMPLE_SEC (any crop)
            for i in range(n):
                raw = int(raw_ids[i])
                back = t - self.raw_last_seen.get(raw, -1e9) > TRACKLET_GAP_SEC   # (re)started: sample at once
                since = t - self.last_sample_t.get(raw, -1e9)
                if back or since >= ROSTER_SAMPLE_SEC or (since >= 0.5 * ROSTER_SAMPLE_SEC and i in want):
                    sample_due.add(i)
                self.raw_last_seen[raw] = t
            chosen = set(want)
            want += [i for i in sorted(sample_due) if i not in chosen]
        if masked_samples and sample_due:
            self._record_masked_samples(frame_idx, frame, raw_ids, xyxy, kp_xy, kp_conf, sample_due)
            sample_due = set()
        crops, owners = [], []
        for i in want:
            c = appearance_crop(frame, xyxy[i], kp_xy[i], kp_conf[i])
            if c is not None:
                crops.append(c)
                owners.append(i)
        embs = self.embedder.embed(crops)
        emb_of = {i: embs[k] for k, i in enumerate(owners)}
        for i in sorted(sample_due):
            e = emb_of.get(i)
            if e is not None:
                raw = int(raw_ids[i])
                self.last_sample_t[raw] = t
                self.samples.append((frame_idx, raw, e.astype(np.float16),
                                     color_signature(frame, xyxy[i], kp_xy[i], kp_conf[i]), bool(bad[i]), -1.0))

        # ---- gallery refresh (skip if the crop no longer looks like this ID: possible swap) ----
        for i in refresh_idx:
            ident = self.ids[sids[i]]
            ident.last_embed_t = t
            e = emb_of.get(i)
            if e is None:
                continue
            if ident.gallery is not None and ident.n_gallery >= 3:
                sim = float(ident.gallery @ e)
                if sim < DRIFT_SIM:
                    if not ident.drifting:
                        ev = dict(type="appearance_drift", frame=frame_idx, t=round(t, 3), stable_id=ident.sid,
                                  raw_id=int(raw_ids[i]), similarity=round(sim, 4))
                        self.events.append(ev)
                        log(f"[drift] frame {frame_idx} t={t:.2f}s stable {ident.sid} (raw {int(raw_ids[i])}) "
                            f"crop sim {sim:.3f} < {DRIFT_SIM}: possible swap or contaminated crop, gallery frozen")
                    ident.drifting = True
                    continue
            ident.drifting = False
            self._gallery_update(ident, e)

        # ---- new raw IDs: reclaim a lost stable ID (short / long rule) or create a new one ----
        if new_idx:
            cands = [d for d in self.ids.values() if d.sid not in active and d.gallery is not None
                     and d.floor is not None and t - d.last_t <= max(REMAP_WINDOW_SEC, LONG_ABSENCE_SEC)]
            S = np.full((len(new_idx), len(cands)), -1.0)
            D = np.full((len(new_idx), len(cands)), np.inf)
            ok = np.zeros((len(new_idx), len(cands)), dtype=bool)
            rule = np.full((len(new_idx), len(cands)), "", dtype=object)
            for a, i in enumerate(new_idx):
                e = emb_of.get(i)
                for b, d in enumerate(cands):
                    S[a, b] = float(d.gallery @ e) if e is not None else -1.0
                    ok[a, b], D[a, b], rule[a, b] = self._gate(d, S[a, b], floor_raw[i], floor_raw[i], t, t, active)
            matched: dict[int, int] = {}
            if ok.any():
                rows, cols = linear_sum_assignment(np.where(ok, 1.0 - S, 1e6))
                matched = {int(r): int(c) for r, c in zip(rows, cols) if ok[r, c]}
            for a, i in enumerate(new_idx):
                raw = int(raw_ids[i])
                e = emb_of.get(i)
                if a in matched:
                    ident = cands[matched[a]]
                    for rr in [rr for rr, s in self.raw_to_sid.items() if s == ident.sid]:
                        del self.raw_to_sid[rr]  # retire the old raw ID; if it comes back it is re-matched
                    self._log_remap(frame_idx, t, raw, ident, float(S[a, matched[a]]), float(D[a, matched[a]]),
                                    str(rule[a, matched[a]]))
                    if e is not None and not bad[i]:
                        self._gallery_update(ident, e)
                    ident.drifting = False
                    ident.pos_hist.clear()
                    ident.still_at = None
                else:
                    ident = Identity(sid=self.next_sid, first_t=t, last_t=t, last_frame=frame_idx)
                    self.next_sid += 1
                    self.ids[ident.sid] = ident
                    clean = e is not None and not bad[i]
                    if clean:
                        self._gallery_update(ident, e)
                    else:  # unreliable first crop: decide again on clean crops before committing
                        ident.provisional_until = t + PENDING_SEC
                    ev = dict(type="identity_new", frame=frame_idx, t=round(t, 3), raw_id=raw, stable_id=ident.sid,
                              provisional=not clean)
                    if len(cands):  # closest rejected candidate (prefer ones within MAX_DIST), for tuning
                        b = int(np.argmax(np.where(D[a] <= MAX_DIST, S[a], S[a] - 10)))
                        ev.update(best_candidate=cands[b].sid, best_sim=round(float(S[a, b]), 4),
                                  best_dist_m=round(float(D[a, b]), 3),
                                  best_missing_sec=round(float(t - cands[b].last_t), 2))
                    self.events.append(ev)
                ident.last_embed_t = t
                ident.raw_ids.append(raw)
                self.raw_to_sid[raw] = ident.sid
                sids[i] = ident.sid
                active.add(ident.sid)

        # ---- deferred re-check of provisional IDs on clean crops (short / long rule, from where they appeared) ----
        for i in pending_idx:
            prov = self.ids[sids[i]]
            prov.last_embed_t = t
            e = emb_of.get(i)
            if e is None:
                continue
            entry = prov.entry_floor if prov.entry_floor is not None else floor_raw[i]
            best = None
            for d in self.ids.values():
                if d.sid == prov.sid or d.gallery is None:
                    continue
                sim = float(d.gallery @ e)
                good, dist, r = self._gate(d, sim, floor_raw[i], entry, t, prov.first_t, active)
                if good and (best is None or sim > best[1]):
                    best = (d, sim, dist, r)
            if best is None:
                self._gallery_update(prov, e)  # clean evidence for the provisional ID itself
                continue
            ident, sim, dist, r = best
            self._merge(prov, ident, int(raw_ids[i]), frame_idx, t, sim, dist, r, e)
            active.discard(prov.sid)
            active.add(ident.sid)
            sids[i] = ident.sid

        # ---- seat rule: a newcomer settling in a missing ID's home seat, with matching clothing ----
        for i in range(n):
            young = self.ids[sids[i]]
            if (young.still_at is None or young.gallery is None or young.n_gallery < 3
                    or t - young.first_t > SEAT_CLAIM_WINDOW_SEC or t - young.last_seat_check_t < 0.5):
                continue
            young.last_seat_check_t = t
            best = None
            for d in self.ids.values():
                home = d.home_seat
                if (d.sid in active or d.gallery is None or home is None or d.last_t > young.first_t + 1e-6
                        or t - d.last_t > LONG_ABSENCE_SEC):
                    continue
                dist = float(np.linalg.norm(young.still_at - home))
                sim = float(d.gallery @ young.gallery)
                if dist <= SEAT_MATCH_DIST:
                    bc = young.best_seat_candidate
                    if bc is None or sim > bc["similarity"]:
                        young.best_seat_candidate = dict(stable_id=d.sid, similarity=round(sim, 4),
                                                         distance_m=round(dist, 3), t=round(t, 3))
                    if sim >= SEAT_MIN_SIM and (best is None or sim > best[1]):
                        best = (d, sim, dist)
            if best is not None:
                ident, sim, dist = best
                self._merge(young, ident, int(raw_ids[i]), frame_idx, t, sim, dist, "seat", None)
                active.discard(young.sid)
                active.add(ident.sid)
                sids[i] = ident.sid

        for i in range(n):
            ident = self.ids[sids[i]]
            ident.last_t, ident.last_frame = t, frame_idx
            ident.frames_seen += 1
        return sids

    def set_floor(self, sid: int, xy: np.ndarray, t: float) -> None:
        """Record the smoothed floor position; detects standing/sitting still and accumulates seat dwell time."""
        track_seat(self.ids[sid], xy, t)

    def resolve(self, sid: int) -> int:
        """Final stable ID after all merges (merges can chain)."""
        while sid in self.merged:
            sid = self.merged[sid]
        return sid


# =====================================================================================================
# Roster identity (two-pass mode): learn who is in the whole video, then number them
# =====================================================================================================
REC_COLS = (["frame", "raw_id", "online_id", "x1", "y1", "x2", "y2", "conf", "floor_x_raw", "floor_y_raw",
             "anchor_x", "anchor_y", "anchor_mode", "occluded_frac", "truncated", "provisional"]
            + [f"kp{k}_{c}" for k in range(17) for c in ("x", "y", "conf")])
RC = {c: i for i, c in enumerate(REC_COLS)}
ANCHOR_MODES = ("ankle", "hip", "box")


def save_identity_data(path: Path, p1: dict, signature: str, fps: float, W: int, H: int) -> None:
    """Everything pass 1 produced (detections, appearance samples, online identity decisions), so the identity step
    and pass 2 can be re-run without detecting again (--reuse-detections, tools/roster_offline.py)."""
    np.savez(path, rec=p1["rec"], rec_cols=np.array(REC_COLS), sample_frame=p1["s_frame"].astype(np.int64),
             sample_raw=p1["s_raw"].astype(np.int64), sample_emb=p1["s_emb"].astype(np.float16),
             sample_color=p1["s_col"].astype(np.float32), sample_bad=p1["s_bad"].astype(bool),
             sample_cover=np.asarray(p1.get("s_cover", np.full(len(p1["s_frame"]), -1.0)), np.float32), fps=fps,
             size=np.array([W, H]), n_frames=p1["n_frames"], signature=signature,
             online=json.dumps(p1["online"], default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
             tracker_desc=p1["tracker_desc"], pass1_sec=p1["pass1_sec"],
             calibration=p1.get("calibration") or "", interrupted=bool(p1.get("interrupted")))


def load_identity_data(path: Path, signature: Optional[str] = None) -> Optional[dict]:
    """Identity data saved by save_identity_data; None if it was made with another detection signature."""
    d = np.load(path)
    if list(d["rec_cols"]) != REC_COLS:
        return None
    if signature is not None and ("signature" not in d.files or str(d["signature"]) != signature):
        return None
    get = lambda k, default: d[k] if k in d.files else default  # noqa: E731  (files written by older versions)
    online = json.loads(str(get("online", "{}")))
    online["merged"] = {int(k): int(v) for k, v in online.get("merged", {}).items()}
    for k, v in dict(events=[], remaps=[], seat_candidates={}, siglip_forward_passes=0, siglip_crops=0,
                     raw_ids=len(np.unique(d["rec"][:, RC["raw_id"]]))).items():
        online.setdefault(k, v)
    n_frames = int(get("n_frames", d["rec"][:, RC["frame"]].max() + 1 if len(d["rec"]) else 0))
    return dict(rec=d["rec"].copy(), n_frames=n_frames, pass1_sec=float(get("pass1_sec", 0.0)),
                tracker_desc=str(get("tracker_desc", "?")), s_frame=d["sample_frame"], s_raw=d["sample_raw"],
                s_emb=d["sample_emb"], s_col=d["sample_color"], s_bad=d["sample_bad"], online=online,
                s_cover=get("sample_cover", np.full(len(d["sample_frame"]), -1.0, np.float32)),
                fps=float(d["fps"]), reused=True, calibration=str(get("calibration", "")) or None,
                size=tuple(int(v) for v in get("size", [0, 0])))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


@dataclass
class Tracklet:
    """A piece of one tracker ID: continuous (gaps <= TRACKLET_GAP_SEC) and, as far as we can tell, one person."""
    tid: int
    raw: int
    rows: np.ndarray                    # indices into the detection records, frame order
    samples: np.ndarray                 # indices into the appearance samples, frame order
    split_from: Optional[int] = None    # tracklet it was cut from (tracker swap)
    f0: int = 0
    f1: int = 0
    emb_sum: Optional[np.ndarray] = None  # sum of the sample embeddings used for matching (clean crops preferred)
    n_emb: int = 0
    color: Optional[np.ndarray] = None
    start_pt: Optional[np.ndarray] = None   # image ground point / body height / floor position at both ends
    end_pt: Optional[np.ndarray] = None
    start_h: float = 0.0
    end_h: float = 0.0
    start_floor: Optional[np.ndarray] = None
    end_floor: Optional[np.ndarray] = None


def body_coverage(rec: np.ndarray, rows: np.ndarray, W: int, H: int, scale: int = 8) -> np.ndarray:
    """For the given detection rows: fraction of each one's body crop (shoulder line down, as embedded) covered by
    the BODY of someone in front of it (feet lower in the image = closer to the camera). A body is the convex hull of
    its confident pose keypoints, widened by about a head; boxes are not used, because a large box of a person close
    to the camera also contains the people visible beside and above them."""
    out = np.zeros(len(rows))
    if not len(rows):
        return out
    fr = rec[:, RC["frame"]].astype(np.int64)
    gw, gh = max(1, W // scale), max(1, H // scale)
    want = {}
    for k, r in enumerate(rows):
        want.setdefault(int(fr[r]), []).append((k, int(r)))
    starts = np.searchsorted(fr, sorted(want))
    for f, lo in zip(sorted(want), starts):
        hi = lo
        while hi < len(fr) and fr[hi] == f:
            hi += 1
        idx = np.arange(lo, hi)
        boxes = rec[idx][:, [RC["x1"], RC["y1"], RC["x2"], RC["y2"]]].astype(np.float64)
        kp = rec[idx, RC["kp0_x"]:].reshape(-1, 17, 3).astype(np.float64)
        masks = []
        for b, k3 in zip(boxes, kp):
            m = np.zeros((gh, gw), np.uint8)
            vis = k3[k3[:, 2] > KP_CONF][:, :2]
            h = b[3] - b[1]
            if len(vis) >= 3:
                r_ = 0.08 * h
                pts = np.concatenate([vis + [dx, dy] for dx, dy in ((r_, 0), (-r_, 0), (0, r_), (0, -r_))])
                edge = EDGE_MARGIN_FRAC * min(W, H)              # cut off by a frame edge: the body goes on there
                xs, ys = vis[:, 0], vis[:, 1]
                if b[3] >= H - edge:
                    pts = np.vstack([pts, [[xs.min() - r_, H], [xs.max() + r_, H]]])
                if b[0] <= edge:
                    pts = np.vstack([pts, [[0, ys.min()], [0, max(ys.max(), b[3])]]])
                if b[2] >= W - edge:
                    pts = np.vstack([pts, [[W, ys.min()], [W, max(ys.max(), b[3])]]])
                hull = cv2.convexHull((pts / scale).astype(np.int32))
                cv2.fillConvexPoly(m, hull, 1)
                inside = np.zeros_like(m)                      # a body never reaches outside its own box
                cv2.rectangle(inside, (int(b[0] / scale), int(b[1] / scale)), (int(b[2] / scale), int(b[3] / scale)), 1, -1)
                m &= inside
            else:
                w = b[2] - b[0]
                cv2.rectangle(m, (int((b[0] + 0.15 * w) / scale), int(b[1] / scale)),
                              (int((b[2] - 0.15 * w) / scale), int(b[3] / scale)), 1, -1)
            masks.append(m.astype(bool))
        order = np.argsort(-boxes[:, 3])                      # front (lowest feet) first
        front = np.zeros((gh, gw), bool)
        cover_of = {}
        for pos, j in enumerate(order):
            cover_of[j] = front.copy()                         # bodies of everyone in front of j
            front |= masks[j]
        for k, r in want[f]:
            j = int(r - lo)
            b, k3 = boxes[j], kp[j]
            sh = [k3[q][1] for q in (KP["l_sh"], KP["r_sh"]) if k3[q][2] > KP_CONF]
            top = min(sh) if sh else b[1] + 0.3 * (b[3] - b[1])
            x0, x1 = int(max(0, b[0]) / scale), int(min(W, b[2]) / scale) + 1
            y0, y1 = int(max(0, top) / scale), int(min(H, b[3]) / scale) + 1
            region = cover_of[j][y0:y1, x0:x1]
            out[k] = float(region.mean()) if region.size else 0.0
    return out


def _make_tracklets(rec: np.ndarray, smp_frame: np.ndarray, smp_raw: np.ndarray, fps: float) -> list[Tracklet]:
    gap = max(1, int(round(TRACKLET_GAP_SEC * fps)))
    fr, raw = rec[:, RC["frame"]].astype(np.int64), rec[:, RC["raw_id"]].astype(np.int64)
    order = np.lexsort((fr, raw))
    s_order = np.lexsort((smp_frame, smp_raw))
    out: list[Tracklet] = []
    if not len(order):
        return out
    bounds = np.flatnonzero(np.diff(raw[order])) + 1
    for idx in np.split(order, bounds):
        r = int(raw[idx[0]])
        lo, hi = np.searchsorted(smp_raw[s_order], [r, r + 1])
        s_idx = s_order[lo:hi]                       # this raw ID's samples, frame order
        for piece in np.split(idx, np.flatnonzero(np.diff(fr[idx]) > gap) + 1):
            a, b = np.searchsorted(smp_frame[s_idx], [fr[piece[0]], fr[piece[-1]] + 1])
            out.append(Tracklet(tid=len(out), raw=r, rows=piece, samples=s_idx[a:b]))
    return out


def _split_swaps(tracklets: list[Tracklet], rec: np.ndarray, smp_frame: np.ndarray, emb: np.ndarray,
                 bad: np.ndarray, fps: float) -> tuple[list[Tracklet], list[dict]]:
    """Cut tracklets where the tracker ID jumped to another person. Evidence needed: just after the cut the
    tracklet looks like someone who was right next to it (within SPLIT_NEAR_BODY body heights) looked just before,
    by SPLIT_MARGIN more than it looks like itself just before AND more than it looked like that person before.
    A mere change of look (turning around, being half hidden by the neighbour) is not enough. When the neighbour's
    own tracklet continues, it is cut at the same moment if it looks more like the first person afterwards."""
    fr = rec[:, RC["frame"]].astype(np.int64)
    ground = rec[:, [RC["anchor_x"], RC["anchor_y"]]].astype(np.float64)
    height = (rec[:, RC["y2"]] - rec[:, RC["y1"]]).astype(np.float64)
    E = emb.astype(np.float64)
    m, look, near_win = 3, int(round(10 * fps)), int(round(0.5 * fps))

    def mean_unit(idx):
        return _unit(E[idx].sum(axis=0))

    def clean_of(tr: Tracklet, lo: int, hi: int) -> np.ndarray:
        """Clean samples of tr with lo <= frame < hi."""
        sm = tr.samples
        return sm[(~bad[sm]) & (smp_frame[sm] >= lo) & (smp_frame[sm] < hi)]

    def neighbours(tr: Tracklet, pool: list[Tracklet], span: np.ndarray, fa: int, fb: int):
        """Tracklets that started by fa and came within SPLIT_NEAR_BODY body heights of tr in [fa, fb]."""
        here = tr.rows[(fr[tr.rows] >= fa - near_win) & (fr[tr.rows] <= fb + near_win)]
        if not len(here):
            return
        h = max(float(np.median(height[here])), 1.0)
        for j in np.flatnonzero((span[:, 0] <= fa) & (span[:, 1] >= fa - near_win)):
            o = pool[j]
            if o is tr:
                continue
            o_here = o.rows[(fr[o.rows] >= fa - near_win) & (fr[o.rows] <= fb + near_win)]
            if not len(o_here):
                continue
            _, ia, ib = np.intersect1d(fr[here], fr[o_here], assume_unique=True, return_indices=True)
            if len(ia):
                d = float(np.linalg.norm(ground[here[ia]] - ground[o_here[ib]], axis=1).min())
            else:  # not detected in the same frames (one of them lost): nearest positions
                d = float(np.linalg.norm(ground[o_here][:, None, :] - ground[here][None, :, :], axis=2).min())
            if d <= SPLIT_NEAR_BODY * h:
                yield o

    def find_cut(tr: Tracklet, pool: list[Tracklet], span: np.ndarray):
        clean = tr.samples[~bad[tr.samples]]
        nc = len(clean)
        if nc < 2 * m:
            return None
        cs = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(E[clean], axis=0)])
        ks = np.arange(m, nc - m + 1)
        early = _unit(cs[ks] - cs[np.maximum(0, ks - 4)])          # look just before / just after each cut
        late = _unit(cs[np.minimum(nc, ks + 4)] - cs[ks])
        s_self = np.einsum("ij,ij->i", early, late)
        # candidate cuts: every dip in self-similarity below SPLIT_SIM (a swap makes one), lowest first (a large
        # safety cap only guards against pathological input)
        dip = (s_self < SPLIT_SIM) & (s_self <= np.r_[np.inf, s_self[:-1]]) & (s_self <= np.r_[s_self[1:], np.inf])
        best, tested = None, 0
        for c in np.flatnonzero(dip)[np.argsort(s_self[dip])]:
            if tested >= 64:
                break
            k = int(ks[c])
            fa, fb = int(smp_frame[clean[k - 1]]), int(smp_frame[clean[k]])
            near = list(neighbours(tr, pool, span, fa, fb))
            tested += bool(near)
            for o in near:
                prior = clean_of(o, fa - look, fa + 1)[-4:]          # the neighbour's latest look before fa
                if len(prior) < 2:
                    continue
                look_o = mean_unit(prior)
                s_other = float(late[c] @ look_o)
                # the later part looks like that person did, more than like itself before AND more than its
                # earlier part looked like that person (a real swap; not a lookalike or a half-hidden crop)
                gain = s_other - max(float(s_self[c]), float(early[c] @ look_o))
                if gain >= SPLIT_MARGIN and (best is None or gain > best["gain"]):
                    # a swap within the last / first m clean samples can lie beyond (fa, fb]: look for a jump of
                    # the ground point up to the tracklet's end; without one, the closest approach in (fa, fb]
                    lo = int(fr[tr.rows[0]]) if c == 0 else fa
                    hi = int(fr[tr.rows[-1]]) if c == len(ks) - 1 else fb
                    f_cut, kind = swap_frame(tr, o, lo, hi, fa, fb)
                    best = dict(gain=gain, f_cut=f_cut, kind=kind, fa=fa, fb=fb, s_self=float(s_self[c]),
                                s_other=s_other, neighbour=o)
        return best

    def swap_frame(tr: Tracklet, o: Tracklet, lo: int, hi: int, fa: int, fb: int) -> tuple[int, str]:
        """Where the ID jumped: a sudden jump of tr's ground point in [lo, hi], else where tr and o were closest
        in (fa, fb], else the middle of (fa, fb]. Returns (first frame after the swap, how it was found)."""
        r = tr.rows[(fr[tr.rows] >= lo) & (fr[tr.rows] <= hi)]
        before = tr.rows[fr[tr.rows] < lo]
        if len(before):
            r = np.r_[before[-1:], r]
        if len(r) >= 2:
            step = np.linalg.norm(np.diff(ground[r], axis=0), axis=1)
            j = int(np.argmax(step))
            if step[j] > 0.5 * max(float(np.median(height[r])), 1.0):
                return int(fr[r[j + 1]]), "jump"
        return closest(tr, o, fa, fb)

    def closest(tr: Tracklet, o: Tracklet, fa: int, fb: int) -> tuple[int, str]:
        r = tr.rows[(fr[tr.rows] > fa) & (fr[tr.rows] <= fb)]
        ro = o.rows[(fr[o.rows] > fa) & (fr[o.rows] <= fb)]
        both, ia, ib = np.intersect1d(fr[r], fr[ro], return_indices=True) if len(r) and len(ro) else ([], [], [])
        if len(both):
            return int(both[int(np.argmin(np.linalg.norm(ground[r[ia]] - ground[ro[ib]], axis=1)))]), "closest"
        return (fa + fb + 1) // 2, "middle"

    def shared_frame(tr: Tracklet, c: dict, o: Tracklet, co: dict) -> int:
        """Both tracklets of one swap are cut at the same frame (else the same person is detected twice in the
        frames in between, and could never be joined again)."""
        for x in (c, co):
            if x["kind"] == "jump":
                return x["f_cut"]
        fa, fb = max(c["fa"], co["fa"]), min(c["fb"], co["fb"])
        if fa >= fb:
            fa, fb = min(c["fa"], co["fa"]), max(c["fb"], co["fb"])
        return closest(tr, o, fa, fb)[0]

    def partner_cut(o: Tracklet, tr: Tracklet, c: dict) -> Optional[dict]:
        """After tr's ID jumped onto o's person, did o's ID jump onto tr's person at the same time? Returns o's cut."""
        if fr[o.rows[-1]] <= c["fb"] or fr[o.rows[0]] >= c["f_cut"]:
            return None
        o_before, o_after = clean_of(o, c["fa"] - look, c["fa"] + 1)[-4:], clean_of(o, c["fb"], c["fb"] + look)[:4]
        tr_before = clean_of(tr, c["fa"] - look, c["fa"] + 1)[-4:]
        if min(len(o_before), len(o_after), len(tr_before)) < 2:
            return None
        before, after = mean_unit(o_before), mean_unit(o_after)
        s_self, s_other = float(before @ after), float(after @ mean_unit(tr_before))
        if s_self < SPLIT_SIM and s_other > s_self:
            return dict(c, gain=None, partner_of=tr.raw, neighbour=tr, s_self=s_self, s_other=s_other)
        return None

    def cut_at(tr: Tracklet, f_cut: int) -> list[Tracklet]:
        left, right = tr.rows[fr[tr.rows] < f_cut], tr.rows[fr[tr.rows] >= f_cut]
        sl, sr = tr.samples[smp_frame[tr.samples] < f_cut], tr.samples[smp_frame[tr.samples] >= f_cut]
        if len(left) < m or len(right) < m or not len(sl) or not len(sr):
            return [tr]                    # never leave a sliver without an appearance sample
        origin = tr.split_from if tr.split_from is not None else tr.tid
        return [Tracklet(tid=tr.tid, raw=tr.raw, rows=left, samples=sl, split_from=origin),
                Tracklet(tid=tr.tid, raw=tr.raw, rows=right, samples=sr, split_from=origin)]

    pool, cuts = list(tracklets), []
    sample_gap = max(1, int(round(ROSTER_SAMPLE_SEC * fps)))
    max_rounds = max(3, len(smp_frame) // (2 * m) + 1)  # safety cap: every cut leaves samples on both sides
    for _ in range(max_rounds):
        found: dict[int, tuple[Tracklet, list[dict]]] = {}
        span = np.array([[fr[t.rows[0]], fr[t.rows[-1]]] for t in pool], np.int64).reshape(-1, 2)
        for tr in pool:
            c = find_cut(tr, pool, span)
            if c is not None:
                found[id(tr)] = (tr, [c])
        own = {k: v[1][0] for k, v in found.items()}
        for tr, cs in list(found.values()):
            c, o = cs[0], cs[0]["neighbour"]
            co = own.get(id(o))
            if co is not None and co["neighbour"] is tr:
                # both sides found the swap themselves: one shared frame (when the two found the same swap)
                if max(c["fa"], co["fa"]) <= min(c["fb"], co["fb"]) + sample_gap:
                    c["f_cut"] = co["f_cut"] = shared_frame(tr, c, o, co)
                continue
            pc = partner_cut(o, tr, c)
            if pc is not None:
                found.setdefault(id(o), (o, []))[1].append(pc)
        new_pool, n_split = [], 0
        for tr in pool:
            if id(tr) not in found:
                new_pool.append(tr)
                continue
            todo = []
            for c in sorted(found[id(tr)][1], key=lambda c: c["f_cut"]):
                if todo and c["f_cut"] - todo[-1]["f_cut"] <= sample_gap:  # the same swap, seen twice
                    if todo[-1].get("partner_of") is not None and c.get("partner_of") is None:
                        todo[-1] = c                                       # prefer its own evidence
                    continue
                todo.append(c)
            pieces = [tr]
            for c in todo:                                                 # ascending: always cut the last piece
                parts = cut_at(pieces.pop(), c["f_cut"])
                pieces.extend(parts)
                if len(parts) == 2:
                    n_split += 1
                    cuts.append(dict(raw_id=tr.raw, frame=c["f_cut"], t=round(c["f_cut"] / fps, 3),
                                     self_similarity=round(c["s_self"], 4),
                                     similarity_to_neighbour=round(c["s_other"], 4),
                                     neighbour_raw_id=c["neighbour"].raw, partner_cut=c.get("partner_of") is not None))
            new_pool.extend(pieces)
        pool = new_pool
        if not n_split:
            break
    else:
        log(f"[roster] swap search stopped after {max_rounds} rounds; some swaps may be left uncut")
    pool.sort(key=lambda t: (t.raw, int(fr[t.rows[0]])))
    for i, tr in enumerate(pool):
        tr.tid = i
    return pool, cuts


def _tracklet_features(tr: Tracklet, rec: np.ndarray, covered: np.ndarray, emb: np.ndarray, col: np.ndarray,
                       bad: np.ndarray) -> None:
    rows = tr.rows
    tr.f0, tr.f1 = int(rec[rows[0], RC["frame"]]), int(rec[rows[-1], RC["frame"]])
    clean = tr.samples[~bad[tr.samples]]
    use = clean
    if len(clean) < 2:  # prefer crops only cut off by the frame edge over crops covered by someone else
        uncovered = tr.samples[~covered[tr.samples]]
        use = uncovered if len(uncovered) >= 2 else tr.samples
    if len(use):
        tr.emb_sum = emb[use].astype(np.float64).sum(axis=0)
        tr.n_emb = len(use)
        tr.color = col[use].mean(axis=0)
    ground = rec[rows][:, [RC["anchor_x"], RC["anchor_y"]]].astype(np.float64)
    height = (rec[rows, RC["y2"]] - rec[rows, RC["y1"]]).astype(np.float64)
    floor = rec[rows][:, [RC["floor_x_raw"], RC["floor_y_raw"]]].astype(np.float64)
    k = min(5, len(rows))
    tr.start_pt, tr.end_pt = np.median(ground[:k], axis=0), np.median(ground[-k:], axis=0)
    tr.start_h, tr.end_h = float(np.median(height[:k])), float(np.median(height[-k:]))
    tr.start_floor, tr.end_floor = np.median(floor[:k], axis=0), np.median(floor[-k:], axis=0)


def build_roster(rec: np.ndarray, smp_frame: np.ndarray, smp_raw: np.ndarray, emb: np.ndarray, col: np.ndarray,
                 bad: np.ndarray, fps: float, frame_size: Optional[tuple[int, int]] = None,
                 cover: Optional[np.ndarray] = None) -> tuple[np.ndarray, list[Tracklet], np.ndarray, dict]:
    """Group the tracklets of the whole video into people. Returns (final ID per detection record, tracklets,
    final ID per tracklet, report). Final IDs are 1..K in order of first appearance.

    Two tracklets can be the same person only if they were never seen in the same frame and the move between them
    is walkable. Joins are made most-convincing-first:
      - handoff (B starts <= HANDOFF_SEC after A ended, about where A ended, and those two tracklets look alike by
        >= ROSTER_SIM_HANDOFF): group similarity >= ROSTER_SIM_HANDOFF;
      - anywhere else: similarity >= ROSTER_SIM, or >= ROSTER_SIM_INFORMED when both were seen together with
        >= ROSTER_MIN_CONTEMP other people (known to be different from them), and ROSTER_MARGIN more alike than they
        look to the most similar known-different person;
      - always: no rival (someone known to be different from one of the two who matches the other within
        ROSTER_MARGIN of how well they match each other).
    Similarity = cosine between the mean SigLIP clothing embeddings of the two groups."""
    t_start = time.time()
    # which appearance samples are hidden behind someone: judged by body shapes (pose keypoints) of the people in
    # front, not by box overlap (pass 1's quick test), which flags everyone standing beside / behind a large box
    fr_col = rec[:, RC["frame"]].astype(np.int64)
    W, H = frame_size if frame_size else (int(np.ceil(rec[:, RC["x2"]].max())) if len(rec) else 1,
                                          int(np.ceil(rec[:, RC["y2"]].max())) if len(rec) else 1)
    srow = np.full(len(smp_frame), -1, np.int64)
    if len(rec) and len(smp_frame):
        o = np.lexsort((fr_col, rec[:, RC["raw_id"]]))
        keys = rec[o, RC["raw_id"]].astype(np.int64) * (10 ** 9) + fr_col[o]
        q = smp_raw.astype(np.int64) * (10 ** 9) + smp_frame.astype(np.int64)
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        found = keys[pos] == q
        srow[found] = o[pos[found]]
    have = srow >= 0
    covered = np.zeros(len(smp_frame), bool)
    masked = (np.asarray(cover) >= 0) if cover is not None and len(cover) == len(smp_frame) else \
        np.zeros(len(smp_frame), bool)
    if masked.any():                                   # measured with SAM 2 masks in pass 1
        covered[masked] = np.asarray(cover)[masked] > OCCLUDED_FRAC
    est = have & ~masked                               # otherwise estimated from pose keypoints
    if est.any():
        covered[est] = body_coverage(rec, srow[est], W, H) > OCCLUDED_FRAC
    if have.any():
        cut = np.zeros(len(smp_frame), bool)
        cut[have] = rec[srow[have], RC["truncated"]] > 0.5
        bad = np.where(have, covered | cut, bad)

    def covered_sample(t: Tracklet) -> np.ndarray:
        """Per sample of t: was its crop covered by someone in front (not just cut off by the frame edge)?"""
        return covered[t.samples]

    tr0 = _make_tracklets(rec, smp_frame, smp_raw, fps)
    tracklets, cuts = _split_swaps(tr0, rec, smp_frame, emb, bad, fps)
    for tr in tracklets:
        _tracklet_features(tr, rec, covered, emb, col, bad)
    n = len(tracklets)
    if n == 0:  # nobody was detected
        return (np.zeros(len(rec), np.int64), [], np.zeros(0, np.int64),
                dict(people=0, tracklets=0, tracker_ids=0, swap_cuts=[], tracklets_without_usable_look=0,
                     attached_at_handoff=0, joins=[], joins_by_context={"handoff": 0, "informed": 0, "return": 0, "no-look": 0},
                     different_people_similarity={}, same_tracklet_halves_similarity={}, near_misses=[],
                     thresholds={}, seconds=0.0))
    fr = rec[:, RC["frame"]].astype(np.int64)
    f0 = np.array([t.f0 for t in tracklets], np.int64)
    f1 = np.array([t.f1 for t in tracklets], np.int64)

    # ---- pairwise relations between tracklets ----
    co = np.zeros((n, n), np.int64)                     # frames in which both were detected
    ov = (f0[:, None] <= f1[None, :]) & (f0[None, :] <= f1[:, None])
    np.fill_diagonal(ov, False)
    frames_of = [np.sort(fr[t.rows]) for t in tracklets]
    for a, b in zip(*np.nonzero(np.triu(ov))):
        co[a, b] = co[b, a] = len(np.intersect1d(frames_of[a], frames_of[b], assume_unique=True))
    cannot = co > 0
    raw = np.array([t.raw for t in tracklets], np.int64)
    ep, sp = np.array([t.end_pt for t in tracklets]), np.array([t.start_pt for t in tracklets])
    eh, sh = np.array([t.end_h for t in tracklets]), np.array([t.start_h for t in tracklets])
    ef, sf = np.array([t.end_floor for t in tracklets]), np.array([t.start_floor for t in tracklets])
    later = f0[None, :] > f1[:, None]                   # [a, b]: b starts after a ended
    gap = (f0[None, :] - f1[:, None]) / fps
    veto = later & (np.linalg.norm(sf[None, :, :] - ef[:, None, :], axis=2) > ROSTER_WALK_MPS * gap + ROSTER_WALK_SLACK_M)
    near = np.linalg.norm(sp[None, :, :] - ep[:, None, :], axis=2) <= HANDOFF_BODY * np.maximum(
        np.maximum(eh[:, None], sh[None, :]), 1.0)
    ho = later & ~veto & (((gap <= HANDOFF_SEC) & near)
                          | ((raw[:, None] == raw[None, :]) & (gap <= LOST_TRACK_BUFFER_SEC + 0.5)))
    walk_veto, handoff = veto | veto.T, ho | ho.T
    known_diff = co >= max(1, int(round(ROSTER_NEG_MIN_SEC * fps)))   # long enough together = different people

    # ---- statistics for the report: different people vs the same person ----
    n_clean = np.array([int((~bad[t.samples]).sum()) for t in tracklets])
    n_uncovered = np.array([int((~covered_sample(t)).sum()) for t in tracklets])
    # appearance is usable with >= 2 clean crops, or >= 4 crops that are only cut off by the frame edge (partial but
    # not mixed with anyone). A piece seen only behind someone has a look mixed with whoever was in front, so it is
    # placed by where and when it appeared instead
    has = np.array([t.n_emb > 0 and (n_clean[i] >= 2 or n_uncovered[i] >= 4) for i, t in enumerate(tracklets)], bool)
    U = np.zeros((n, emb.shape[1] if emb.ndim == 2 else 1))
    for i, t in enumerate(tracklets):
        if t.n_emb:
            U[i] = _unit(t.emb_sum)
    neg = [float(U[a] @ U[b]) for a, b in zip(*np.nonzero(np.triu(known_diff)))
           if tracklets[a].n_emb >= 3 and tracklets[b].n_emb >= 3]
    pos = []
    for t in tracklets:
        c = t.samples[~bad[t.samples]]
        if len(c) >= 6:
            h = len(c) // 2
            pos.append(float(_unit(emb[c[:h]].astype(np.float64).sum(0)) @ _unit(emb[c[h:]].astype(np.float64).sum(0))))

    # ---- agglomerative grouping with constraints ----
    idx = [i for i in range(n) if has[i]]                # tracklets with appearance samples take part
    k = len(idx)
    members = [[i] for i in range(k)]
    sums = np.array([tracklets[i].emb_sum for i in idx]) if k else np.zeros((0, U.shape[1]))
    CL = (cannot | walk_veto)[np.ix_(idx, idx)]
    KD = known_diff[np.ix_(idx, idx)]
    # handoffs are judged on the two tracklets that meet there, not on whole groups: HS = similarity of the best
    # handoff pair between two groups (-1 = none), HF = the frame where that handoff happened
    Ut = U[idx]
    HS = np.where(handoff[np.ix_(idx, idx)], Ut @ Ut.T, -1.0)
    f0_idx = np.array([tracklets[i].f0 for i in idx], np.int64)
    f1_idx = np.array([tracklets[i].f1 for i in idx], np.int64)
    HF = np.maximum(f0_idx[:, None], f0_idx[None, :])
    alive = np.ones(k, bool)
    joins: list[dict] = []
    C = _unit(sums) if k else sums
    S = C @ C.T

    def thresholds():
        local = np.where(KD, S, -1.0).max(axis=1) if k else np.zeros(0)  # most similar known-different person
        informed = KD.sum(axis=1) >= ROSTER_MIN_CONTEMP
        base = np.where(informed[:, None] & informed[None, :], ROSTER_SIM_INFORMED, ROSTER_SIM)
        near_diff = np.maximum(local[:, None], local[None, :])
        HO = HS >= ROSTER_SIM_HANDOFF  # a handoff whose own two tracklets look alike enough
        # handoff: >= ROSTER_SIM_HANDOFF (groups and the two tracklets that meet there); elsewhere: >= the base
        # threshold and ROSTER_MARGIN more alike than the closest known-different person
        thr = np.where(HO, ROSTER_SIM_HANDOFF, np.maximum(base, near_diff + ROSTER_MARGIN))
        return local, base, thr, HO

    def rivals(a: int, b: int, thr: np.ndarray) -> bool:
        """Someone known to be different from a (or b) who matches b (or a) nearly as well as they match each other,
        AND could itself be joined with b (or a): within ROSTER_MARGIN of its own threshold for that pair (e.g. not a
        person seen elsewhere who would need the higher 'return' bar to compete with a handoff)."""
        s_ab = S[a, b]
        ra = alive & KD[a] & ~CL[b] & (S[b] >= s_ab - ROSTER_MARGIN) & (S[b] >= thr[b] - ROSTER_MARGIN)
        rb = alive & KD[b] & ~CL[a] & (S[a] >= s_ab - ROSTER_MARGIN) & (S[a] >= thr[a] - ROSTER_MARGIN)
        ra[[a, b]] = rb[[a, b]] = False
        return bool(ra.any() or rb.any())

    while k:
        if alive.sum() < 0.6 * len(alive):  # drop merged-away groups from the matrices (keeps the loop fast)
            keep = np.flatnonzero(alive)
            S, C, sums = S[np.ix_(keep, keep)], C[keep], sums[keep]
            CL, KD = CL[np.ix_(keep, keep)], KD[np.ix_(keep, keep)]
            HS, HF = HS[np.ix_(keep, keep)], HF[np.ix_(keep, keep)]
            members, alive = [members[i] for i in keep], np.ones(len(keep), bool)
        local, base, thr, HO = thresholds()
        ok = np.triu(alive[:, None] & alive[None, :] & ~CL & (S >= thr), 1)
        cand = np.argwhere(ok)
        if not len(cand):
            break
        marg = S[ok] - thr[ok]
        merged = False
        for ci in np.argsort(-marg):
            a, b = (int(v) for v in cand[ci])
            s_ab = S[a, b]
            if rivals(a, b, thr):
                continue
            first_a = min(tracklets[idx[i]].f0 for i in members[a])
            first_b = min(tracklets[idx[i]].f0 for i in members[b])
            later_g = b if first_b > first_a else a
            if HO[a, b]:
                when = int(HF[a, b])
            else:  # where one group comes back after the other: the start after the shortest gap between them
                when, best_gap = int(max(first_a, first_b)), None
                for x, y in ((members[a], members[b]), (members[b], members[a])):
                    g = f0_idx[y][None, :] - f1_idx[x][:, None]       # y starts after x ended
                    g = np.where(g > 0, g, np.iinfo(np.int64).max)
                    j = np.unravel_index(int(np.argmin(g)), g.shape)
                    if g[j] < np.iinfo(np.int64).max and (best_gap is None or g[j] < best_gap):
                        best_gap, when = int(g[j]), int(f0_idx[y][j[1]])
            joins.append(dict(frame=when,
                              tracklets=sorted(int(idx[i]) for i in members[later_g]),
                              into=int(idx[min(members[a] + members[b])]),
                              similarity=round(float(s_ab), 4), threshold=round(float(thr[a, b]), 4),
                              context="handoff" if HO[a, b] else ("informed" if base[a, b] < ROSTER_SIM else "return"),
                              closest_known_different=round(float(max(local[a], local[b])), 4)))
            members[a] += members[b]
            members[b] = []
            sums[a] += sums[b]
            alive[b] = False
            for M in (CL, KD):
                M[a] |= M[b]
                M[:, a] = M[a]
                M[a, a] = False
                M[b] = False
                M[:, b] = False
            better = HS[b] > HS[a]
            HF[a] = np.where(better, HF[b], HF[a])
            HS[a] = np.maximum(HS[a], HS[b])
            HS[:, a], HF[:, a] = HS[a], HF[a]
            HS[a, a] = HS[b] = HS[:, b] = -1.0
            C[a] = _unit(sums[a])
            S[a] = C @ C[a]
            S[:, a] = S[a]
            merged = True
            break
        if not merged:
            break
    members = [[idx[i] for i in m] for m in members]
    groups = [m for m in members if m]

    # near misses (pairs left apart that came closest to their threshold) for tuning
    near_misses = []
    if k:
        local, base, thr, HO = thresholds()
        al = np.flatnonzero(alive)
        for x in range(len(al)):
            for y in range(x + 1, len(al)):
                a, b = int(al[x]), int(al[y])
                if not CL[a, b] and S[a, b] >= thr[a, b] - 0.05:
                    near_misses.append(dict(
                        a=int(min(members[a])), b=int(min(members[b])), similarity=round(float(S[a, b]), 4),
                        threshold=round(float(thr[a, b]), 4), handoff=bool(HO[a, b]),
                        reason="rival matches nearly as well" if S[a, b] >= thr[a, b] else "below threshold"))
        near_misses.sort(key=lambda d: d["similarity"] - d["threshold"], reverse=True)

    # ---- pieces without a usable look (tiny, cut off by the frame edge or mostly hidden): join the tracklet the
    #      tracker itself continued (same tracker ID), else an unambiguous handoff, else the only person last seen /
    #      next seen there within HIDDEN_SEC; otherwise their own ID ----
    group_of = {}
    for g, m in enumerate(groups):
        for i in m:
            group_of[i] = g
    attached = 0
    resumed = handoff & (raw[:, None] == raw[None, :])

    def near_in_time(i: int, j: int) -> bool:
        """j ended <= HIDDEN_SEC before i started (or starts <= HIDDEN_SEC after i ended), near where i appeared."""
        A, B = tracklets[i], tracklets[j]
        if B.f1 < A.f0:
            gap, d, h = A.f0 - B.f1, B.end_pt - A.start_pt, max(B.end_h, A.start_h, 1.0)
        elif B.f0 > A.f1:
            gap, d, h = B.f0 - A.f1, A.end_pt - B.start_pt, max(A.end_h, B.start_h, 1.0)
        else:
            return False
        return gap <= HIDDEN_SEC * fps and float(np.linalg.norm(d)) <= HIDDEN_BODY * h
    for i in sorted(np.flatnonzero(~has), key=lambda i: tracklets[i].f0):
        allowed = lambda g: not any(cannot[i, j] or walk_veto[i, j] for j in groups[g])  # noqa: E731
        opts = {group_of[j] for j in np.flatnonzero(resumed[i]) if j in group_of}
        opts = {g for g in opts if allowed(g)}
        if len(opts) != 1:
            opts = {group_of[j] for j in np.flatnonzero(handoff[i]) if j in group_of}
            opts = {g for g in opts if allowed(g)}
        if len(opts) != 1:
            opts = {g for g in range(len(groups)) if allowed(g) and any(near_in_time(i, j) for j in groups[g])}
        if len(opts) == 1:
            g = opts.pop()
            joins.append(dict(frame=int(tracklets[i].f0), tracklets=[int(i)], into=int(groups[g][0]), similarity=None,
                              threshold=None, context="no-look", closest_known_different=None))
            groups[g].append(i)
            group_of[i] = g
            attached += 1
        else:
            group_of[i] = len(groups)
            groups.append([i])

    # ---- final IDs by first appearance ----
    order = sorted(range(len(groups)), key=lambda g: min(tracklets[i].f0 for i in groups[g]))
    final_of_group = {g: r + 1 for r, g in enumerate(order)}
    tr_final = np.array([final_of_group[group_of[i]] for i in range(n)], np.int64)
    final = np.zeros(len(rec), np.int64)
    for i, t in enumerate(tracklets):
        final[t.rows] = tr_final[i]
    for j in joins:
        j["stable_id"] = int(tr_final[j["into"]])
        j["t"] = round(j["frame"] / fps, 3)
        del j["into"]
    for nm in near_misses:
        nm["a"], nm["b"] = int(tr_final[nm["a"]]), int(tr_final[nm["b"]])
    near_misses = [nm for nm in near_misses if nm["a"] != nm["b"]][:20]

    def q(v, p):
        return round(float(np.percentile(v, p)), 4) if len(v) else None
    report = dict(
        people=len(groups), tracklets=n, tracker_ids=len({t.raw for t in tr0}),
        swap_cuts=cuts, tracklets_without_usable_look=int((~has).sum()), attached_at_handoff=attached,
        joins=joins, joins_by_context={c: sum(j["context"] == c for j in joins) for c in ("handoff", "informed", "return", "no-look")},
        different_people_similarity=dict(pairs=len(neg), median=q(neg, 50), p99=q(neg, 99), max=q(neg, 100)),
        same_tracklet_halves_similarity=dict(tracklets=len(pos), p5=q(pos, 5), median=q(pos, 50)),
        near_misses=near_misses,
        thresholds=dict(handoff=ROSTER_SIM_HANDOFF, anywhere=ROSTER_SIM, informed=ROSTER_SIM_INFORMED,
                        margin=ROSTER_MARGIN, split=SPLIT_SIM, split_margin=SPLIT_MARGIN),
        seconds=round(time.time() - t_start, 2),
    )
    return final, tracklets, tr_final, report


# =====================================================================================================
# Raised hand
# =====================================================================================================
def hand_up_pose(xy: np.ndarray, conf: np.ndarray) -> bool:
    """(wrist above nose) AND (same-side elbow above same-side shoulder); all keypoints confident.
    Image y grows downward, so 'above' = smaller y."""
    if conf[KP["nose"]] <= KP_CONF:
        return False
    nose_y = xy[KP["nose"]][1]
    for wr, el, sh in ((KP["l_wr"], KP["l_el"], KP["l_sh"]), (KP["r_wr"], KP["r_el"], KP["r_sh"])):
        if min(conf[wr], conf[el], conf[sh]) > KP_CONF and xy[wr][1] < nose_y and xy[el][1] < xy[sh][1]:
            return True
    return False


class HandRaiseTracker:
    """Per stable ID: report a raised hand only after the pose held for HAND_UP_SEC."""

    def __init__(self):
        self.since: dict[int, float] = {}
        self.reported: dict[int, float] = {}   # sid -> time the raise started
        self.events: list[dict] = []
        self.last_seen: dict[int, float] = {}

    def update(self, sid: int, pose_up: bool, t: float, frame_idx: int) -> bool:
        self.last_seen[sid] = t
        if pose_up:
            start = self.since.setdefault(sid, t)
            if sid not in self.reported and t - start >= HAND_UP_SEC:
                self.reported[sid] = start
                self.events.append(dict(type="hand_raise_start", frame=frame_idx, t=round(t, 3), stable_id=sid,
                                        raised_since=round(start, 3)))
        else:
            self.since.pop(sid, None)
            self._end(sid, t, frame_idx)
        return sid in self.reported

    def _end(self, sid: int, t: float, frame_idx: int) -> None:
        if sid in self.reported:
            start = self.reported.pop(sid)
            self.events.append(dict(type="hand_raise_end", frame=frame_idx, t=round(t, 3), stable_id=sid,
                                    duration_sec=round(t - start, 3)))

    def close_all(self, t: float, frame_idx: int) -> None:
        for sid in list(self.reported):
            self._end(sid, t, frame_idx)
        self.since.clear()

    def expire_missing(self, present: set[int], t: float, frame_idx: int) -> None:
        for sid in list(set(self.since) | set(self.reported)):
            if sid not in present and t - self.last_seen.get(sid, t) > HAND_UP_SEC:
                self.since.pop(sid, None)
                self._end(sid, t, frame_idx)


# =====================================================================================================
# Gemini keyframe labeling
# =====================================================================================================
class Role(str, Enum):
    teacher = "teacher"
    student = "student"
    other = "other"


class Behavior(str, Enum):
    listening = "listening"            # attending to teacher/board/speaker
    writing = "writing"
    reading = "reading"
    using_device = "using_device"      # laptop/phone/tablet
    talking = "talking"                # talking with a peer
    hand_raised = "hand_raised"
    presenting = "presenting"          # lecturing / presenting / explaining at the board
    walking = "walking"
    off_task = "off_task"              # e.g. head down, looking away for long, sleeping
    other = "other"


class PersonLabel(BaseModel):
    id: int
    role: Role
    behavior: Behavior
    attuned_to_id: Optional[int] = None
    appearance: str                    # clothing color, hair, glasses, seat area (no identity)
    id_mismatch: bool


class KeyframeLabels(BaseModel):
    people: list[PersonLabel]


@dataclass
class PersonState:
    role: str
    behavior: str
    attuned_to_id: Optional[int]
    appearance: str
    id_mismatch: bool
    frame: int
    t: float


class StateCache:
    """Last Gemini label per stable ID, with timestamp; entries older than STATE_TTL_SEC are ignored."""

    def __init__(self, ttl: float = STATE_TTL_SEC):
        self.ttl = ttl
        self._d: dict[int, tuple[PersonState, float]] = {}

    def put(self, sid: int, state: PersonState, t: float) -> None:
        self._d[sid] = (state, t)

    def get(self, sid: int, t: float) -> Optional[PersonState]:
        entry = self._d.get(sid)
        if entry is None or t - entry[1] > self.ttl:
            return None
        return entry[0]

    def fresh(self, sids, t: float) -> dict[int, PersonState]:
        out = {}
        for sid in sids:
            st = self.get(sid, t)
            if st is not None:
                out[sid] = st
        return out


def head_anchor(box, kp_xy: np.ndarray, kp_conf: np.ndarray) -> tuple[float, float]:
    """Point just above the head: from the nose keypoint if confident, else top-center of the box."""
    x1, y1, x2, y2 = box
    if kp_conf[KP["nose"]] > KP_CONF:
        nx, ny = kp_xy[KP["nose"]]
        shs = [kp_xy[k][1] for k in (KP["l_sh"], KP["r_sh"]) if kp_conf[k] > KP_CONF]
        head = 1.25 * (np.mean(shs) - ny) if shs else 0.15 * (y2 - y1)  # nose -> crown, from neck length
        head = float(np.clip(head, 6, 0.4 * (y2 - y1)))
        return float(nx), float(max(y1 - 2, ny - head))
    return float((x1 + x2) / 2), float(y1)


def draw_vlm_tags(frame: np.ndarray, people: list[dict]) -> np.ndarray:
    """ID tags only (no boxes/skeletons), each just above the person's head with a short pointer."""
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.6, h / 1100)
    th = max(2, int(round(scale * 2)))
    placed: list[tuple[int, int, int, int]] = []

    def overlaps(r):
        return any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed)

    for p in sorted(people, key=lambda q: head_anchor(q["box"], q["kp_xy"], q["kp_conf"])[1]):
        ax, ay = head_anchor(p["box"], p["kp_xy"], p["kp_conf"])
        text = str(p["sid"])
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        bw, bh = tw + 8, tht + base + 6
        gap = int(6 * scale)
        def rect_at(dx, dy):  # tag box whose bottom-center sits at (ax+dx, ay-gap+dy), kept inside the frame
            x0 = int(max(0, min(ax + dx - bw / 2, w - bw)))
            y0 = int(max(0, min(ay - gap + dy - bh, h - bh)))
            return (x0, y0, x0 + bw, y0 + bh)

        candidates = [rect_at(dx, dy) for dx, dy in ((0, 0), (0, -bh), (-bw, 0), (bw, 0), (0, -2 * bh))]
        rect = next((r for r in candidates if not overlaps(r)), candidates[0])
        placed.append(rect)
        cv2.line(img, ((rect[0] + rect[2]) // 2, rect[3]), (int(ax), int(ay)), (255, 255, 255), max(1, th - 1),
                 cv2.LINE_AA)
        cv2.rectangle(img, rect[:2], rect[2:], (0, 0, 0), -1)
        cv2.rectangle(img, rect[:2], rect[2:], (255, 255, 255), 1)
        cv2.putText(img, text, (rect[0] + 4, rect[3] - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), th, cv2.LINE_AA)
    return img


def build_prompt(active_ids: list[int], memory: dict[int, str]) -> str:
    notes = "\n".join(f"  #{sid}: {memory[sid]}" if sid in memory else f"  #{sid}: (no notes yet)"
                      for sid in active_ids)
    roles = ", ".join(r.value for r in Role)
    behaviors = ", ".join(b.value for b in Behavior)
    return f"""You are labeling one frame from a fixed classroom camera for an anonymous classroom-activity study.
Each tracked person has a white-on-black number tag drawn just above their head, with a short line pointing down
to the head. The number is an anonymous tracking ID. Do NOT identify anyone, guess names, age, ethnicity, or any
facial features other than whether glasses are worn.

Tagged IDs in this frame: {", ".join(map(str, active_ids))}

Stored appearance notes for these IDs from earlier frames:
{notes}

Return one entry per tagged ID that you can see (only IDs from the list above):
- id: the tag number.
- role: one of [{roles}].
- behavior: one of [{behaviors}] - what the person is doing right now.
- attuned_to_id: tag number of the person this person is visibly attending to (looking at, listening to,
  talking with), or null if none, if it is the board/screen, or if that person has no tag.
- appearance: short non-identifying description: clothing colors/type, hair color/length, glasses yes/no,
  and seat area (e.g. "row 2, left side", "standing at the front"). Max ~20 words.
- id_mismatch: true ONLY if a stored note exists for this ID AND the person under the tag now clearly differs
  from it (e.g. clearly different clothing color or type). Lighting, pose, partial occlusion or a changed
  seat/position alone are NOT mismatches. Use false when unsure or when there is no stored note."""


class GeminiLabeler:
    def __init__(self):
        from google import genai
        from google.genai import errors, types
        self.types, self.errors = types, errors
        self.client = genai.Client(http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
        self.memory: dict[int, str] = {}     # stable ID -> latest accepted appearance description
        self.calls = 0
        self.failed = 0
        self.mismatch_flags = 0
        self.ignored_ids = 0

    def _generate(self, jpeg: bytes, prompt: str) -> KeyframeLabels:
        """Retry APIError 429/500/503 with exponential backoff; raise anything else immediately."""
        types = self.types
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=KeyframeLabels,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
            media_resolution=GEMINI_MEDIA_RESOLUTION,
        )
        contents = [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt]
        for attempt in range(GEMINI_MAX_RETRIES + 1):
            try:
                resp = self.client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
                break
            except self.errors.APIError as e:
                if e.code in GEMINI_RETRY_CODES and attempt < GEMINI_MAX_RETRIES:
                    delay = GEMINI_BACKOFF_SEC * (2 ** attempt) * (1 + 0.25 * random.random())
                    log(f"[gemini] {e.code} {e.status}; retry {attempt + 1}/{GEMINI_MAX_RETRIES} in {delay:.1f}s")
                    time.sleep(delay)
                    continue
                raise
        parsed = resp.parsed
        if isinstance(parsed, KeyframeLabels):
            return parsed
        if not resp.text:
            raise ValueError("Gemini returned no text (blocked or empty response)")
        return KeyframeLabels.model_validate_json(resp.text)

    def label(self, frame: np.ndarray, people: list[dict], frame_idx: int, t: float,
              save_dir: Optional[Path]) -> tuple[list[PersonLabel], list[dict]]:
        """Returns (valid labels for active stable IDs, possible-swap events). Raises on failure."""
        active_ids = sorted(p["sid"] for p in people)
        tagged = draw_vlm_tags(frame, people)
        ok, jpg = cv2.imencode(".jpg", tagged, [cv2.IMWRITE_JPEG_QUALITY, VLM_JPEG_QUALITY])
        if save_dir is not None:
            cv2.imwrite(str(save_dir / f"keyframe_{frame_idx:06d}.jpg"), tagged)
        self.calls += 1
        result = self._generate(jpg.tobytes(), build_prompt(active_ids, self.memory))

        active, seen = set(active_ids), set()
        labels, swaps = [], []
        for lab in result.people:
            if lab.id not in active or lab.id in seen:
                self.ignored_ids += 1
                continue
            seen.add(lab.id)
            if lab.attuned_to_id is not None and (lab.attuned_to_id not in active or lab.attuned_to_id == lab.id):
                lab.attuned_to_id = None
            prior = self.memory.get(lab.id)
            if lab.id_mismatch and prior is not None:
                self.mismatch_flags += 1
                ev = dict(type="possible_swap", source="gemini_id_mismatch", frame=frame_idx, t=round(t, 3),
                          stable_id=lab.id, stored_appearance=prior, observed_appearance=lab.appearance)
                swaps.append(ev)
                log(f"[gemini] id_mismatch on stable {lab.id} at t={t:.2f}s: stored '{prior}' vs "
                    f"observed '{lab.appearance}' (stored appearance kept)")
            else:
                lab.id_mismatch = False  # a flag without a stored note to compare against is meaningless
                self.memory[lab.id] = lab.appearance
            labels.append(lab)
        return labels, swaps


# =====================================================================================================
# Drawing
# =====================================================================================================
def draw_annotations(frame: np.ndarray, people: list[dict], states: dict[int, PersonState],
                     hand_up: dict[int, bool], header: str) -> np.ndarray:
    out = frame.copy()
    h = frame.shape[0]
    lw = max(1, round(h / 540))
    fs = max(0.4, h / 1800)
    for p in people:
        sid, (x1, y1, x2, y2) = p["sid"], (int(v) for v in p["box"])
        color = id_color(sid)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, lw)
        xy, c = p["kp_xy"], p["kp_conf"]
        for a, b in SKELETON:
            if c[a] > KP_CONF and c[b] > KP_CONF:
                cv2.line(out, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), color, max(1, lw - 1),
                         cv2.LINE_AA)
        for k in range(17):
            if c[k] > KP_CONF:
                cv2.circle(out, tuple(int(v) for v in xy[k]), lw + 1, color, -1)
        label = f"#{sid}"
        st = states.get(sid)
        if st is not None:
            label += f" {st.role[:1].upper()}:{st.behavior}"
        put_label(out, label, (x1, y1 - 2), color, fs, 1, (0, 0, 0))
        if hand_up.get(sid, False):
            put_label(out, "HAND UP", (x1, y1 + int(30 * fs) + 4), (0, 0, 255), fs, 1)
    put_label(out, header, (8, int(34 * fs) + 8), (0, 0, 0), fs * 1.1, 1)
    return out


# =====================================================================================================
# Extra outputs: motion stats, skeleton video, trajectory maps, per-ID summary
# =====================================================================================================
KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
            "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
TRACK_COLUMNS = (["frame", "t", "stable_id", "raw_id", "online_id", "tracklet", "x1", "y1", "x2", "y2", "conf",
                  "floor_x", "floor_y", "floor_x_raw", "floor_y_raw", "anchor_x", "anchor_y", "anchor_mode",
                  "speed_mps", "heading_deg", "dist_cum_m", "still", "dist_home_seat_m", "hand_raised",
                  "occluded_frac", "truncated", "provisional", "role", "behavior", "attuned_to_id", "appearance"]
                 + [f"{n}_{c}" for n in KP_NAMES for c in ("x", "y", "conf")])


class MotionTracker:
    """Per stable ID: speed over the last second, heading, and distance travelled (deadband filters jitter).
    Nothing is counted across a gap (e.g. while the person was out of view)."""

    def __init__(self):
        self.hist: dict[int, deque] = {}
        self.anchor: dict[int, np.ndarray] = {}
        self.dist: dict[int, float] = {}

    def update(self, sid: int, xy: np.ndarray, t: float) -> tuple[float, float, float]:
        h = self.hist.setdefault(sid, deque())
        if h and t - h[-1][0] > 1.0:  # gap: restart the window and the deadband anchor
            h.clear()
            self.anchor[sid] = xy.copy()
        h.append((t, xy.copy()))
        while t - h[0][0] > 1.0:
            h.popleft()
        dt = t - h[0][0]
        d = xy - h[0][1]
        speed = float(np.linalg.norm(d) / dt) if dt >= 0.3 else 0.0
        heading = float(math.degrees(math.atan2(d[1], d[0]))) if speed > 0.1 else float("nan")
        a = self.anchor.get(sid)
        if a is None:
            self.anchor[sid], self.dist[sid] = xy.copy(), 0.0
        elif np.linalg.norm(xy - a) > MOVE_DEADBAND_M:
            self.dist[sid] = self.dist.get(sid, 0.0) + float(np.linalg.norm(xy - a))
            self.anchor[sid] = xy.copy()
        return speed, heading, self.dist.get(sid, 0.0)


def draw_skeleton_frame(frame: np.ndarray, people: list[dict], img_trails: dict[int, list], t: float) -> np.ndarray:
    """Skeletons only (no faces/background unless SKELETON_BG='faded'), ID labels and movement trails."""
    h, w = frame.shape[:2]
    canvas = (frame * 0.25).astype(np.uint8) if SKELETON_BG == "faded" else np.zeros_like(frame)
    lw = max(2, round(h / 300))
    fs = max(0.5, h / 1400)
    for sid, pts in img_trails.items():
        color = id_color(sid)
        for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
            if t1 - t0 > 1.0:
                continue
            fade = max(0.15, 1.0 - (t - t1) / TRAIL_SEC)
            cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                     tuple(int(c * fade) for c in color), max(1, lw - 1), cv2.LINE_AA)
    for p in people:
        color = id_color(p["sid"])
        xy, c = p["kp_xy"], p["kp_conf"]
        for a, b in SKELETON:
            if c[a] > KP_CONF and c[b] > KP_CONF:
                cv2.line(canvas, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), color, lw, cv2.LINE_AA)
        for k in range(17):
            if c[k] > KP_CONF:
                cv2.circle(canvas, tuple(int(v) for v in xy[k]), lw + 1, (255, 255, 255), -1, cv2.LINE_AA)
        ax, ay = head_anchor(p["box"], xy, c)
        put_label(canvas, f"#{p['sid']}", (ax - 14, ay - 4), color, fs, max(1, lw // 2), (0, 0, 0))
    put_label(canvas, f"t={t:6.2f}s  skeletons + {TRAIL_SEC:g}s trails", (8, int(30 * fs) + 8), (40, 40, 40), fs, 1)
    return canvas


def write_id_summary(rows: list[dict], idents: dict[int, Identity], hand_events: list[dict], fps: float,
                     memory: dict, path: Path, extra: dict[int, dict]) -> list[dict]:
    """One row per stable ID with everything derivable from the per-frame data. `extra`: per-ID identity
    bookkeeping (how many joins/remaps made the ID, tracklets, online IDs)."""
    by_sid: dict[str, list[dict]] = {}
    for r in rows:
        by_sid.setdefault(r["stable_id"], []).append(r)
    behaviors = [b.value for b in Behavior]
    out = []
    for sid_s, rs in sorted(by_sid.items(), key=lambda kv: int(kv[0])):
        sid = int(sid_s)
        ident = idents.get(sid)
        ex = extra.get(sid, {})
        xy = np.array([[float(r["floor_x"]), float(r["floor_y"])] for r in rs])
        speed = np.array([float(r["speed_mps"]) for r in rs])
        home = ident.home_seat if ident is not None else None
        at_home = (np.linalg.norm(xy - home, axis=1) <= SEAT_RADIUS) if home is not None else np.zeros(len(rs), bool)
        roles = [r["role"] for r in rs if r["role"]]
        attn = [r["attuned_to_id"] for r in rs if r["attuned_to_id"]]
        raises = [e for e in hand_events if e["type"] == "hand_raise_start" and e["stable_id"] == sid]
        row = dict(
            stable_id=sid, first_t=rs[0]["t"], last_t=rs[-1]["t"], visible_sec=round(len(rs) / fps, 2),
            frames=len(rs), raw_tracker_ids=" ".join(map(str, ident.raw_ids)) if ident else "",
            remaps=ex.get("joins", 0), tracklets=ex.get("tracklets", ""), online_ids=ex.get("online_ids", ""),
            total_distance_m=rs[-1]["dist_cum_m"],
            mean_speed_mps=round(float(speed.mean()), 3), p95_speed_mps=round(float(np.percentile(speed, 95)), 3),
            moving_sec=round(float((speed > MOVING_SPEED_MPS).sum()) / fps, 2),
            still_sec=round(sum(r["still"] == "1" for r in rs) / fps, 2),
            mean_floor_x=round(float(xy[:, 0].mean()), 3), mean_floor_y=round(float(xy[:, 1].mean()), 3),
            home_seat_x=round(float(home[0]), 3) if home is not None else "",
            home_seat_y=round(float(home[1]), 3) if home is not None else "",
            sec_at_home_seat=round(float(at_home.sum()) / fps, 2),
            hand_raises=len(raises), hand_raised_sec=round(sum(r["hand_raised"] == "1" for r in rs) / fps, 2),
            role=max(set(roles), key=roles.count) if roles else "",
            top_attention_id=max(set(attn), key=attn.count) if attn else "",
            appearance=memory.get(sid, ""),
        )
        for b in behaviors:
            row[f"behavior_sec_{b}"] = round(sum(r["behavior"] == b for r in rs) / fps, 2)
        out.append(row)
    if out:
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            wr.writeheader()
            wr.writerows(out)
    return out


def write_trajectory_maps(rows: list[dict], idents: dict[int, Identity], calib: dict, first_frame: np.ndarray,
                          out_dir: Path, stem: str) -> list[Path]:
    """Floor-plan trajectories, camera-view trajectories and a floor occupancy heatmap (PNG)."""
    by_sid: dict[int, list[dict]] = {}
    for r in rows:
        by_sid.setdefault(int(r["stable_id"]), []).append(r)
    ext = radar_extent(calib)
    aspect = (ext[3] - ext[1]) / max(ext[2] - ext[0], 1e-3)
    W = 1200
    radar = FloorRadar(ext, W, int(np.clip(W * aspect, 500, 1600)) + 60)
    paths = []

    def segments(rs, kx, ky, win=15):
        """Continuous pieces of a path (split at gaps > 1 s), drawn as a rolling median over `win` frames so that
        brief ground-point glitches (e.g. while the person is partly hidden) don't draw spikes. Display only."""
        seg, last = [], None
        def smooth(s):
            a = np.array(s)
            h = win // 2
            return [tuple(np.median(a[max(0, i - h):i + h + 1], axis=0)) for i in range(len(a))]
        for r in rs:
            t = float(r["t"])
            if last is not None and t - last > 1.0 and seg:
                yield smooth(seg)
                seg = []
            seg.append((float(r[kx]), float(r[ky])))
            last = t
        if seg:
            yield smooth(seg)

    # floor plan
    img = radar.base.copy()
    put_label(img, "trajectories (floor, m): ring = start, dot = end, square = home seat", (8, 52), (28, 28, 28),
              0.7)
    for sid, rs in sorted(by_sid.items()):
        color = id_color(sid)
        segs = list(segments(rs, "floor_x", "floor_y"))
        for seg in segs:
            pts = np.array([radar.to_px(p) for p in seg], np.int32)
            cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
        s, e = radar.to_px(segs[0][0]), radar.to_px(segs[-1][-1])
        cv2.circle(img, s, 7, color, 2, cv2.LINE_AA)
        cv2.circle(img, e, 7, color, -1, cv2.LINE_AA)
        home = idents[sid].home_seat if sid in idents else None
        if home is not None:
            hp = radar.to_px(home)
            cv2.rectangle(img, (hp[0] - 10, hp[1] - 10), (hp[0] + 10, hp[1] + 10), color, 2)
        cv2.putText(img, f"#{sid}", (e[0] + 9, e[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    p = out_dir / f"{stem}_trajectories_floor.png"
    cv2.imwrite(str(p), img)
    paths.append(p)

    # camera view
    img = (first_frame * 0.45).astype(np.uint8)
    for sid, rs in sorted(by_sid.items()):
        color = id_color(sid)
        segs = list(segments(rs, "anchor_x", "anchor_y"))
        for seg in segs:
            cv2.polylines(img, [np.array(seg, np.int32)], False, color, max(2, first_frame.shape[0] // 400), cv2.LINE_AA)
        e = (int(segs[-1][-1][0]), int(segs[-1][-1][1]))
        cv2.circle(img, e, 6, color, -1, cv2.LINE_AA)
        put_label(img, f"#{sid}", (e[0] + 8, e[1] - 6), color, max(0.5, first_frame.shape[0] / 1400), 1, (0, 0, 0))
    put_label(img, "movement trajectories (ground point, camera view)", (8, 30), (0, 0, 0),
              max(0.5, first_frame.shape[0] / 1400), 1)
    p = out_dir / f"{stem}_trajectories_camera.png"
    cv2.imwrite(str(p), img)
    paths.append(p)

    # occupancy heatmap (time spent per 0.25 m cell)
    cell = 0.25
    nx, ny = max(1, int((ext[2] - ext[0]) / cell)), max(1, int((ext[3] - ext[1]) / cell))
    grid = np.zeros((ny, nx), np.float32)
    for r in rows:
        gx = int((float(r["floor_x"]) - ext[0]) / cell)
        gy = int((ext[3] - float(r["floor_y"])) / cell)
        if 0 <= gx < nx and 0 <= gy < ny:
            grid[gy, gx] += 1
    if grid.max() > 0:
        x0, y0 = radar.to_px((ext[0], ext[3]))
        x1, y1 = radar.to_px((ext[2], ext[1]))
        hm = cv2.GaussianBlur(cv2.resize(grid, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST), (0, 0), 6)
        hm = (255 * np.sqrt(hm / hm.max())).astype(np.uint8)
        colored = cv2.applyColorMap(hm, cv2.COLORMAP_INFERNO)
        img = radar.base.copy()
        roi = img[y0:y1, x0:x1]
        mask = (hm > 8)[..., None]
        img[y0:y1, x0:x1] = np.where(mask, cv2.addWeighted(roi, 0.3, colored, 0.7, 0), roi)
        put_label(img, "occupancy heatmap (time spent on the floor)", (8, 52), (28, 28, 28), 0.7)
        p = out_dir / f"{stem}_heatmap_floor.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def resolved_segmenter() -> str:
    """SEGMENTER with "auto" resolved: SAM 2 masks only when a GPU is available (on CPU it adds ~2 s per sample
    frame, i.e. ~4 s per second of video)."""
    if SEGMENTER == "auto":
        return "sam2" if torch.cuda.is_available() else "none"
    return SEGMENTER


def detection_signature(video: Path, W: int, H: int, fps: float, max_frames: Optional[int], total: int) -> str:
    """Settings that change pass 1 (detection, tracking, online identities, appearance samples). Identity data saved
    with the same signature can be reused (--reuse-detections); roster, radar, hands, VLM and output settings can
    change freely."""
    keys = ("POSE_MODEL", "DET_CONF", "DET_IMGSZ", "KP_CONF", "TRACKER", "TRACK_ACTIVATION_THRESHOLD",
            "TRACK_HIGH_THRESH", "TRACK_MIN_IOU", "LOST_TRACK_BUFFER_SEC", "TRACK_MIN_FRAMES", "EMBED_CROP",
            "EMBED_REFRESH_SEC", "GALLERY_EMA", "MIN_SIM", "MAX_DIST", "REMAP_WINDOW_SEC", "OCCLUDED_FRAC",
            "EDGE_MARGIN_FRAC", "PENDING_SEC", "PENDING_RETEST_SEC", "LONG_ABSENCE_SEC", "LONG_MIN_SIM",
            "SEAT_DWELL_SEC", "SEAT_RADIUS", "SEAT_MATCH_DIST", "SEAT_MIN_SIM", "SEAT_CLAIM_WINDOW_SEC", "DRIFT_SIM",
            "MIN_CROP_PX", "ROSTER_SAMPLE_SEC", "TRACKLET_GAP_SEC", "HIP_TO_FLOOR", "RADAR_EMA_ALPHA")
    sig = {k: globals()[k] for k in keys}
    sig.update(segmenter=resolved_segmenter())
    if sig["segmenter"] == "sam2":
        sig.update(sam_model=Path(SAM_MODEL).name, mask_fill=list(MASK_FILL))
    sig.update(video=video.name, video_bytes=video.stat().st_size, frames=total, size=[W, H], fps=round(fps, 3),
               max_frames=max_frames, siglip=Path(SIGLIP_MODEL).name, rec_cols=len(REC_COLS))
    return json.dumps(sig, sort_keys=True)


def run_pass1(video: Path, cap, fps: float, W: int, H: int, max_frames: Optional[int], Hm: np.ndarray,
              out_dir: Path, cache_dir: Path) -> dict:
    """Pass 1: detect + track people, online stable identities, appearance samples. Returns the detection records
    (REC_COLS), the samples and what the online identity layer decided."""
    from ultralytics import YOLO
    model = YOLO(POSE_MODEL)
    imgsz = min(DET_IMGSZ, int(math.ceil(max(W, H) / 32) * 32))  # never upscale beyond native resolution
    if TRACKER == "bytetrack":
        tracker = ByteTrackAdapter(fps)
        tracker_desc = f"bytetrack ({tracker.kind})"
    elif TRACKER == "botsort_reid":
        botsort_yaml = write_botsort_yaml(out_dir / "botsort_reid.yaml", fps)
        tracker_desc = f"botsort_reid (ultralytics, {botsort_yaml})"
    else:
        raise ValueError(f"unknown TRACKER {TRACKER!r}")
    log(f"[tracker] {tracker_desc}; pose imgsz={imgsz}")
    embedder = AppearanceEmbedder(SIGLIP_MODEL)
    log(f"[identity] SigLIP {SIGLIP_MODEL} on {embedder.device}")
    idm = IdentityManager(embedder)
    idm.record_samples = True          # cheap; lets either identity mode use (and reuse) this pass
    if resolved_segmenter() == "sam2":
        idm.segmenter = PersonSegmenter(SAM_MODEL)
        idm.sample_tick = max(1, int(round(ROSTER_SAMPLE_SEC * fps)))
        log(f"[identity] SAM 2 person masks ({SAM_MODEL}) for the appearance samples, every {idm.sample_tick} frames")
    else:
        log("[identity] no person masks for the appearance samples" + (" (no GPU: --segmenter sam2 to force)"
                                                                         if SEGMENTER == "auto" else ""))
    smoother1 = FloorSmoother(RADAR_EMA_ALPHA)
    rec_path = cache_dir / f"{video.stem}_detections.f32"
    n_cols = len(REC_COLS)
    log("[pass 1/2] detecting and tracking people")
    interrupted = False
    frame_idx, t, t0 = 0, 0.0, time.time()
    try:
        with open(rec_path, "wb") as rec_fh:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_idx / fps

                # ---------------- detection + tracking (keypoints aligned 1:1 with tracks) ----------------
                if TRACKER == "bytetrack":
                    res = model(frame, conf=DET_CONF, imgsz=imgsz, verbose=False)[0]
                    dets = sv.Detections.from_ultralytics(res)
                    occluders = dets.xyxy[dets.confidence >= TRACK_HIGH_THRESH] if len(dets) else None
                    kxy_all, kconf_all = keypoints_of(res)
                    dets.data["kp_idx"] = np.arange(len(dets))
                    dets = tracker.update(dets)
                    kp_idx = np.asarray(dets.data.get("kp_idx", np.zeros(0, int)), dtype=int)  # empty -> no data
                    kp_xy, kp_conf = kxy_all[kp_idx], kconf_all[kp_idx]
                else:
                    res = model.track(frame, persist=True, tracker=str(botsort_yaml), conf=DET_CONF, imgsz=imgsz,
                                      verbose=False)[0]
                    dets = sv.Detections.from_ultralytics(res)  # IDs + keypoints from the same results object
                    kp_xy, kp_conf = keypoints_of(res)
                    occluders = None  # Ultralytics returns tracked boxes only; occlusion is checked among those
                    if dets.tracker_id is None:
                        keep = np.zeros(len(dets), dtype=bool)
                        dets.tracker_id = np.full(len(dets), -1, dtype=int)
                    else:
                        keep = dets.tracker_id >= 0
                    dets, kp_xy, kp_conf = dets[keep], kp_xy[keep], kp_conf[keep]
                raw_ids = dets.tracker_id.astype(int) if len(dets) else np.zeros(0, int)
                xyxy = dets.xyxy.astype(np.float64)

                # ---------------- floor + online stable identities ----------------
                anchors, modes = estimate_ground_anchors(xyxy, kp_xy, kp_conf)
                floor_raw = to_floor(Hm, anchors)
                sids = idm.update(frame_idx, t, frame, raw_ids, xyxy, kp_xy, kp_conf, floor_raw, occluders)
                for i, sid in enumerate(sids):
                    idm.set_floor(int(sid), smoother1.update(int(sid), floor_raw[i], t), t)

                # ---------------- record everything pass 2 needs ----------------
                n = len(sids)
                if n:
                    block = np.zeros((n, n_cols), np.float32)
                    block[:, RC["frame"]] = frame_idx
                    block[:, RC["raw_id"]] = raw_ids
                    block[:, RC["online_id"]] = sids
                    block[:, RC["x1"]:RC["y2"] + 1] = xyxy
                    block[:, RC["conf"]] = dets.confidence if dets.confidence is not None else 0.0
                    block[:, RC["floor_x_raw"]:RC["floor_y_raw"] + 1] = floor_raw
                    block[:, RC["anchor_x"]:RC["anchor_y"] + 1] = anchors
                    block[:, RC["anchor_mode"]] = [ANCHOR_MODES.index(m) for m in modes]
                    block[:, RC["occluded_frac"]] = occlusion_fraction(xyxy, occluders)
                    block[:, RC["truncated"]] = truncated(xyxy, W, H)
                    block[:, RC["provisional"]] = [idm.ids[int(sd)].provisional_until > t for sd in sids]
                    block[:, RC["kp0_x"]:] = np.concatenate([kp_xy, kp_conf[..., None]], axis=2).reshape(n, 51)
                    rec_fh.write(block.tobytes())

                frame_idx += 1
                if frame_idx % 50 == 0:
                    el = time.time() - t0
                    log(f"[progress] frame {frame_idx} t={t:.1f}s  {frame_idx / el:.2f} fps  people={n} "
                        f"tracker IDs={len(idm.all_raw_ids)}")
    except KeyboardInterrupt:
        log(f"[pass 1/2] interrupted at frame {frame_idx}: finishing with the frames processed so far")
        interrupted = True
    cap.release()
    rec = np.fromfile(rec_path, dtype=np.float32).reshape(-1, n_cols)
    rec_path.unlink()
    pass1_sec = time.time() - t0
    log(f"[pass 1/2] done: {frame_idx} frames, {len(rec)} detections, {len(idm.all_raw_ids)} tracker IDs "
        f"in {pass1_sec:.0f}s")
    ns = len(idm.samples)
    return dict(
        rec=rec, n_frames=frame_idx, pass1_sec=pass1_sec, tracker_desc=tracker_desc, interrupted=interrupted,
        s_frame=np.array([x[0] for x in idm.samples], np.int64), s_raw=np.array([x[1] for x in idm.samples], np.int64),
        s_emb=np.array([x[2] for x in idm.samples], np.float16).reshape(ns, embedder.dim),
        s_col=np.array([x[3] for x in idm.samples], np.float32).reshape(ns, 30),
        s_bad=np.array([x[4] for x in idm.samples], bool),
        s_cover=np.array([x[5] for x in idm.samples], np.float32),
        online=dict(merged={int(k): int(v) for k, v in idm.merged.items()}, events=idm.events, remaps=idm.remaps,
                    raw_ids=len(idm.all_raw_ids), segmenter=resolved_segmenter(),
                    segmenter_calls=idm.segmenter.calls if idm.segmenter else 0,
                    segmenter_sec=round(idm.segmenter.seconds, 1) if idm.segmenter else 0.0,
                    seat_candidates={str(k): d.best_seat_candidate for k, d in idm.ids.items() if d.best_seat_candidate},
                    siglip_forward_passes=embedder.n_forward, siglip_crops=embedder.n_crops))


def resolve_id(merged: dict[int, int], sid: int) -> int:
    while sid in merged:
        sid = merged[sid]
    return sid


# =====================================================================================================
# Main
# =====================================================================================================
def config_snapshot() -> dict:
    return {k: v for k, v in globals().items()
            if k.isupper() and isinstance(v, (int, float, str, bool, tuple)) and k not in ("CALIB_HELP",)}


def main() -> int:
    global TRACKER, VLM_ENABLED, SIGLIP_MODEL, IDENTITY_MODE, SEGMENTER, KEEP_IDENTITY_DATA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None, help="output directory (default: output/<video stem>)")
    ap.add_argument("--calib", default=None, help="floor calibration JSON (default: <out>/floor_calib.json)")
    ap.add_argument("--calibrate", action="store_true", help="force interactive floor calibration")
    ap.add_argument("--max-seconds", type=float, default=None, help="process only the first N seconds")
    ap.add_argument("--tracker", choices=["bytetrack", "botsort_reid"], default=None, help=f"default: {TRACKER}")
    ap.add_argument("--identity", choices=["roster", "online"], default=None,
                    help=f"roster: learn the people from the whole video, then number them (two passes); "
                         f"online: decide frame by frame (default: {IDENTITY_MODE})")
    vlm = ap.add_mutually_exclusive_group()
    vlm.add_argument("--vlm", action="store_true",
                     help="label roles and behavior with Gemini: sends whole video frames, faces included, to Google "
                          "(off by default; needs GEMINI_API_KEY)")
    vlm.add_argument("--no-vlm", action="store_true", help="skip Gemini labeling (the default)")
    ap.add_argument("--segmenter", choices=["auto", "sam2", "none"], default=None,
                    help=f"cut each person out with SAM 2 before taking appearance samples (default: {SEGMENTER}; "
                         "auto = only with a GPU)")
    ap.add_argument("--keep-identity-data", action="store_true",
                    help="save detections and clothing embeddings to <out>/cache/<video>_identity_data.npz, for "
                         "--reuse-detections and tools/roster_offline.py (off by default: they describe how each "
                         "person looks)")
    ap.add_argument("--reuse-detections", action="store_true",
                    help="reuse the file saved by an earlier run with --keep-identity-data and the same detection "
                         "settings: skips detection, re-runs the identity step and pass 2 (e.g. after changing "
                         "roster or output settings)")
    ap.add_argument("--siglip", default=None, help=f"SigLIP model id or local dir (default: {SIGLIP_MODEL})")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a tunable constant for this run, e.g. --set MIN_SIM=0.88 (repeatable)")
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        name, _, val = item.partition("=")
        name = name.strip().upper()
        cur = globals().get(name)
        if not name.isupper() or cur is None or name in ("KP", "KP_NAMES", "SKELETON", "CALIB_HELP", "TRACK_COLUMNS") \
                or not isinstance(cur, (bool, int, float, str, tuple)):
            ap.error(f"--set: unknown tunable {name!r}")
        if isinstance(cur, bool):
            new = val.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            new = int(float(val))
        elif isinstance(cur, float):
            new = float(val)
        elif isinstance(cur, tuple):
            new = tuple(type(cur[0])(x) for x in val.split(","))
        else:
            new = val
        globals()[name] = overrides[name] = new
    if overrides:
        log(f"[config] overrides: {overrides}")
    TRACKER = args.tracker or TRACKER
    IDENTITY_MODE = args.identity or IDENTITY_MODE
    SEGMENTER = args.segmenter or SEGMENTER
    SIGLIP_MODEL = args.siglip or SIGLIP_MODEL
    if args.vlm or args.no_vlm:
        VLM_ENABLED = args.vlm
    KEEP_IDENTITY_DATA = KEEP_IDENTITY_DATA or args.keep_identity_data

    video = Path(args.video)
    out_dir = Path(args.out) if args.out else Path("output") / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        log(f"cannot open {video}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(math.ceil(args.max_seconds * fps)) if args.max_seconds else None
    log(f"[video] {video} {W}x{H} @ {fps:.2f} fps, {total} frames"
        + (f"; processing first {args.max_seconds:g}s ({max_frames} frames)" if max_frames else ""))

    ok, first = cap.read()
    if not ok:
        log("empty video")
        return 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    calib_path = Path(args.calib) if args.calib else out_dir / "floor_calib.json"
    calib = load_or_create_calibration(calib_path, first, args.calibrate)
    Hm = homography_from_calib(calib)

    cache_dir = out_dir / "cache"     # intermediate data (not needed to read the results)
    cache_dir.mkdir(exist_ok=True)
    data_path = cache_dir / f"{video.stem}_identity_data.npz"
    signature = detection_signature(video, W, H, fps, max_frames, total)
    p1 = None
    if args.reuse_detections and not data_path.exists():
        log(f"[pass 1/2] {data_path} not found (it is only saved by a run with --keep-identity-data): detecting again")
    if args.reuse_detections and data_path.exists():
        p1 = load_identity_data(data_path, signature)
        if p1 is None:
            log(f"[pass 1/2] {data_path.name} was made with other detection settings: detecting again")
        else:
            cap.release()
            fl = to_floor(Hm, p1["rec"][:, [RC["anchor_x"], RC["anchor_y"]]].astype(np.float64))  # current calibration
            p1["rec"][:, RC["floor_x_raw"]], p1["rec"][:, RC["floor_y_raw"]] = fl[:, 0], fl[:, 1]
            log(f"[pass 1/2] reusing {data_path.name}: {p1['n_frames']} frames, {len(p1['rec'])} detections")
            if p1.get("calibration") not in (None, json.dumps(calib, sort_keys=True)) and IDENTITY_MODE == "online":
                log("[warn] the floor calibration changed since these detections were made: the online IDs (which "
                    "use floor distances) were decided with the old one. Run without --reuse-detections to redo them.")
    if p1 is None:
        p1 = run_pass1(video, cap, fps, W, H, max_frames, Hm, out_dir, cache_dir)
        p1["calibration"] = json.dumps(calib, sort_keys=True)
        if KEEP_IDENTITY_DATA:
            # an interrupted pass 1 is kept for inspection but never reused as if it covered the whole video
            save_identity_data(data_path, p1, signature + ("|interrupted" if p1.get("interrupted") else ""), fps, W, H)
        elif data_path.exists():   # left by an earlier run: it no longer matches this one
            log(f"[privacy] {data_path} (clothing embeddings from an earlier run) is still there; delete it if you "
                "don't need it")
        elif not any(cache_dir.iterdir()):
            cache_dir.rmdir()
    t0 = time.time() if p1.get("reused") else time.time() - p1["pass1_sec"]
    rec, n_frames, online = p1["rec"], p1["n_frames"], p1["online"]
    tracker_desc = p1["tracker_desc"]

    labeler, vlm_status = None, "off (turn on with --vlm)"
    if VLM_ENABLED:
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            log("[privacy] Gemini is on: one whole video frame every "
                f"{VLM_INTERVAL_SEC:g} s, faces included, is sent to Google")
            labeler = GeminiLabeler()
            vlm_status = f"enabled ({GEMINI_MODEL})"
        else:
            vlm_status = "disabled (no GEMINI_API_KEY / GOOGLE_API_KEY in environment)"
    log(f"[vlm] {vlm_status}")
    vlm_dir = None
    if labeler is not None and SAVE_VLM_FRAMES:
        vlm_dir = out_dir / "vlm_keyframes"
        vlm_dir.mkdir(exist_ok=True)

    # ================= identities for the whole video =================
    merged = online["merged"]
    online_final = np.array([resolve_id(merged, int(v)) for v in rec[:, RC["online_id"]]], np.int64)
    tracklet_col = np.full(len(rec), -1, np.int64)
    roster_report, mode_used, extra = None, IDENTITY_MODE, {}
    final = online_final
    if IDENTITY_MODE == "roster":
        try:
            final, tracklets, tr_final, roster_report = build_roster(
                rec, p1["s_frame"], p1["s_raw"], p1["s_emb"].astype(np.float32), p1["s_col"], p1["s_bad"], fps,
                frame_size=(W, H), cover=p1.get("s_cover"))
            for i, tr in enumerate(tracklets):
                tracklet_col[tr.rows] = i
            r = roster_report
            log(f"[roster] {r['tracker_ids']} tracker IDs -> {r['tracklets']} tracklets "
                f"({len(r['swap_cuts'])} cut at a likely ID swap) -> {r['people']} people "
                f"(online mode: {len(set(online_final.tolist()))}); joins {r['joins_by_context']} in {r['seconds']}s")
            for j in r["joins"]:
                log(f"[roster] join at t={j['t']:.2f}s -> #{j['stable_id']} ({j['context']}): "
                    + (f"similarity {j['similarity']:.3f} >= {j['threshold']:.3f}" if j["similarity"] is not None
                       else "no usable look; continues that track"))
            for i in np.unique(final):
                trs = [k for k, g in enumerate(tr_final) if g == i]
                extra[int(i)] = dict(joins=len(trs) - 1, tracklets=len(trs),
                                     online_ids=" ".join(map(str, sorted(set(online_final[final == i].tolist())))))
        except Exception as e:  # never lose a run because of the identity step: fall back to online IDs
            log(f"[roster] failed ({type(e).__name__}: {e}); using the online IDs instead")
            mode_used, final, roster_report = "online (roster failed)", online_final, None
    if roster_report is None:
        for i in np.unique(final):
            extra[int(i)] = dict(joins=sum(resolve_id(merged, e["stable_id"]) == int(i) for e in online["remaps"]))

    # ================= pass 2: final IDs -> radar, motion, hands, Gemini, videos, tables =================
    log("[pass 2/2] drawing the videos and writing the tables with the final IDs")
    cap = cv2.VideoCapture(str(video))
    smoother = FloorSmoother(RADAR_EMA_ALPHA)
    hands = HandRaiseTracker()
    cache = StateCache(STATE_TTL_SEC)
    motion = MotionTracker()
    floor_trails: dict[int, deque] = {}
    img_trails: dict[int, deque] = {}
    idents: dict[int, Identity] = {}
    seen_raw: set[int] = set()
    radar_h = int(round(H * RADAR_HEIGHT_FRAC)) // 2 * 2
    radar = FloorRadar(radar_extent(calib), W, radar_h)
    out_video = out_dir / f"{video.stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H + radar_h))
    skel_video = out_dir / f"{video.stem}_skeletons.mp4"
    skel_writer = cv2.VideoWriter(str(skel_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) \
        if SAVE_SKELETON_VIDEO else None
    tracks_path = out_dir / f"{video.stem}_tracks.csv"
    tracks_csv = open(tracks_path, "w", newline="")
    tw = csv.writer(tracks_csv)
    tw.writerow(TRACK_COLUMNS)
    keyframes: list[dict] = []
    vlm_events: list[dict] = []
    possible_swaps: list[dict] = []
    next_vlm_t = VLM_FIRST_SEC
    rec_frame = rec[:, RC["frame"]].astype(np.int64)
    starts = np.searchsorted(rec_frame, np.arange(n_frames + 1))
    duplicate_ids = 0
    t2 = time.time()
    rendered = 0
    try:
        for frame_idx in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                log(f"[pass 2/2] video ended early at frame {frame_idx} (decoder); outputs stop there")
                break
            t = frame_idx / fps
            lo, hi = int(starts[frame_idx]), int(starts[frame_idx + 1])
            R = rec[lo:hi]
            fids = final[lo:hi]
            xyxy = R[:, RC["x1"]:RC["y2"] + 1].astype(np.float64)
            kp = R[:, RC["kp0_x"]:].reshape(-1, 17, 3).astype(np.float64)
            kp_xy, kp_conf = kp[..., :2], kp[..., 2]
            anchors = R[:, RC["anchor_x"]:RC["anchor_y"] + 1].astype(np.float64)
            floor_raw = R[:, RC["floor_x_raw"]:RC["floor_y_raw"] + 1].astype(np.float64)
            raw_ids = R[:, RC["raw_id"]].astype(np.int64)
            if len(set(fids.tolist())) < len(fids):
                duplicate_ids += 1
            positions: dict[int, np.ndarray] = {}
            moves: dict[int, tuple] = {}
            for i, sid in enumerate(fids):
                sid, raw = int(sid), int(raw_ids[i])
                seen_raw.add(raw)
                ident = idents.get(sid)
                if ident is None:
                    ident = idents[sid] = Identity(sid=sid, first_t=t, last_t=t, last_frame=frame_idx)
                if raw not in ident.raw_ids:
                    ident.raw_ids.append(raw)
                ident.last_t, ident.last_frame = t, frame_idx
                ident.frames_seen += 1
                positions[sid] = smoother.update(sid, floor_raw[i], t)
                track_seat(ident, positions[sid], t)
                moves[sid] = motion.update(sid, positions[sid], t)
                for trails, pt in ((floor_trails, positions[sid]), (img_trails, anchors[i])):
                    trails.setdefault(sid, deque()).append((t, np.asarray(pt, dtype=np.float64).copy()))
            for trails in (floor_trails, img_trails):
                for sid in list(trails):
                    while trails[sid] and t - trails[sid][0][0] > TRAIL_SEC:
                        trails[sid].popleft()
                    if not trails[sid]:
                        del trails[sid]

            # ---------------- raised hands ----------------
            hand_up = {int(sid): hands.update(int(sid), hand_up_pose(kp_xy[i], kp_conf[i]), t, frame_idx)
                       for i, sid in enumerate(fids)}
            hands.expire_missing(set(hand_up), t, frame_idx)

            people = [dict(sid=int(fids[i]), raw=int(raw_ids[i]), box=xyxy[i], kp_xy=kp_xy[i], kp_conf=kp_conf[i])
                      for i in range(len(fids))]

            # ---------------- Gemini keyframe ----------------
            if labeler is not None and t >= next_vlm_t and people:
                next_vlm_t = t + VLM_INTERVAL_SEC
                try:
                    labels, swaps = labeler.label(frame, people, frame_idx, t, vlm_dir)
                    possible_swaps.extend(swaps)
                    for lab in labels:
                        cache.put(lab.id, PersonState(lab.role.value, lab.behavior.value, lab.attuned_to_id,
                                                      lab.appearance, lab.id_mismatch, frame_idx, t), t)
                    keyframes.append(dict(frame=frame_idx, t=round(t, 3), active_ids=sorted(positions), people=[
                        dict(id=lab.id, role=lab.role.value, behavior=lab.behavior.value,
                             attuned_to_id=lab.attuned_to_id, appearance=lab.appearance,
                             id_mismatch=lab.id_mismatch, hand_raised=hand_up.get(lab.id, False),
                             floor_xy=[round(float(v), 3) for v in positions[lab.id]]) for lab in labels]))
                    log(f"[gemini] keyframe {frame_idx} t={t:.2f}s: {len(labels)}/{len(people)} labeled")
                except Exception as e:  # caller logs and continues
                    labeler.failed += 1
                    vlm_events.append(dict(type="vlm_error", frame=frame_idx, t=round(t, 3),
                                           error=f"{type(e).__name__}: {e}"[:500]))
                    log(f"[gemini] keyframe {frame_idx} failed: {type(e).__name__}: {str(e)[:200]}")

            # ---------------- render ----------------
            states = cache.fresh(positions.keys(), t)
            header = (f"t={t:6.2f}s  people={len(people)}  hands={sum(hand_up.values())}  "
                      f"IDs={len(idents)}  tracker IDs={len(seen_raw)}  [{mode_used}]")
            top = draw_annotations(frame, people, states, hand_up, header)
            panel = radar.render(positions, hand_up, states, {k: list(v) for k, v in floor_trails.items()})
            writer.write(np.vstack([top, panel]))
            if skel_writer is not None:
                skel_writer.write(draw_skeleton_frame(frame, people, {k: list(v) for k, v in img_trails.items()}, t))

            for i, p in enumerate(people):
                sid = p["sid"]
                ident = idents[sid]
                fx, fy = positions[sid]
                speed, heading, dist = moves[sid]
                home = ident.home_seat
                st = states.get(sid)
                row = R[i]
                kps = [f"{v:.1f}" if j < 2 else f"{v:.3f}"
                       for k in range(17) for j, v in enumerate((p["kp_xy"][k][0], p["kp_xy"][k][1], p["kp_conf"][k]))]
                tw.writerow([frame_idx, f"{t:.3f}", sid, p["raw"], int(online_final[lo + i]), int(tracklet_col[lo + i]),
                             *(f"{v:.1f}" for v in p["box"]), f"{float(row[RC['conf']]):.3f}",
                             f"{fx:.3f}", f"{fy:.3f}", f"{floor_raw[i][0]:.3f}", f"{floor_raw[i][1]:.3f}",
                             f"{anchors[i][0]:.1f}", f"{anchors[i][1]:.1f}", ANCHOR_MODES[int(row[RC['anchor_mode']])],
                             f"{speed:.3f}", "" if math.isnan(heading) else f"{heading:.0f}", f"{dist:.3f}",
                             int(ident.still_at is not None),
                             f"{np.linalg.norm(positions[sid] - home):.3f}" if home is not None else "",
                             int(hand_up[sid]), f"{float(row[RC['occluded_frac']]):.2f}", int(row[RC["truncated"]]),
                             int(row[RC["provisional"]]),
                             st.role if st else "", st.behavior if st else "",
                             st.attuned_to_id if st and st.attuned_to_id is not None else "",
                             st.appearance if st else "", *kps])
            rendered += 1
            if rendered % 50 == 0 or rendered == n_frames:
                log(f"[render] frame {rendered} t={t:.1f}s  {rendered / (time.time() - t2):.1f} fps")
    finally:
        cap.release()
        writer.release()
        if skel_writer is not None:
            skel_writer.release()
        tracks_csv.close()
        hands.close_all(rendered / fps, rendered)
        if duplicate_ids:
            log(f"[warn] {duplicate_ids} frames showed the same ID on two people")
        with open(tracks_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        memory = labeler.memory if labeler else {}
        id_summary_path = out_dir / f"{video.stem}_id_summary.csv"
        write_id_summary(rows, idents, hands.events, fps, memory, id_summary_path, extra)
        map_paths = write_trajectory_maps(rows, idents, calib, first, out_dir, video.stem) if rows else []

        if roster_report is not None:
            id_events = [dict(type="identity_join", frame=j["frame"], t=j["t"], stable_id=j["stable_id"],
                              context=j["context"], similarity=j["similarity"], threshold=j["threshold"],
                              tracklets=j["tracklets"]) for j in roster_report["joins"]]
            joins_by = roster_report["joins_by_context"]
            n_joins = len(roster_report["joins"])
        else:
            id_events = online["events"]
            joins_by = {r: sum(e.get("rule") == r for e in online["remaps"]) for r in ("short", "long", "seat")}
            n_joins = len(online["remaps"])
        events = sorted(id_events + hands.events + possible_swaps + vlm_events, key=lambda e: (e["frame"], e["type"]))
        n_final = len(idents)
        summary = dict(
            identity_mode=mode_used, frames_processed=rendered, seconds_processed=round(rendered / fps, 3),
            raw_tracker_ids=online["raw_ids"], stable_ids=n_final,
            stable_ids_visible_min=sum(d.frames_seen >= MIN_ID_SEC * fps for d in idents.values()),
            remaps=n_joins, remaps_by_rule=joins_by,
            online_stable_ids=len(set(online_final.tolist())), online_remaps=len(online["remaps"]),
            deferred_remaps=len(merged),
            tracklets=roster_report["tracklets"] if roster_report else None,
            swap_cuts=len(roster_report["swap_cuts"]) if roster_report else None,
            appearance_drift_events=sum(e["type"] == "appearance_drift" for e in online["events"]),
            hand_raise_events=sum(e["type"] == "hand_raise_start" for e in hands.events),
            gemini_status=vlm_status,
            gemini_calls=labeler.calls if labeler else 0,
            gemini_failed=labeler.failed if labeler else 0,
            gemini_id_mismatch_flags=labeler.mismatch_flags if labeler else 0,
            gemini_ignored_ids=labeler.ignored_ids if labeler else 0,
            siglip_forward_passes=online["siglip_forward_passes"], siglip_crops=online["siglip_crops"],
            person_masks=online.get("segmenter", "none"), person_mask_frames=online.get("segmenter_calls", 0),
            person_mask_sec=online.get("segmenter_sec", 0.0),
            pass1_sec=round(p1["pass1_sec"], 1), reused_detections=bool(p1.get("reused")),
            wall_time_sec=round(time.time() - t0, 1),
        )
        doc = dict(
            schema_version=3, video=str(video), fps=fps, frame_size=[W, H], max_seconds=args.max_seconds,
            tracker=tracker_desc, identity_mode=mode_used, config=config_snapshot(), calibration=calib,
            keyframes=keyframes, events=events, possible_swaps=possible_swaps,
            identities={str(sid): dict(first_t=round(d.first_t, 3), last_t=round(d.last_t, 3),
                                       frames_seen=d.frames_seen, raw_ids=d.raw_ids,
                                       home_seat_xy=[round(float(v), 3) for v in d.home_seat]
                                       if d.home_seat is not None else None,
                                       **extra.get(sid, {}),
                                       appearance=labeler.memory.get(sid) if labeler else None)
                        for sid, d in sorted(idents.items())},
            roster=roster_report,
            online_identity=dict(  # frame-by-frame identity layer (pass 1); in roster mode only for comparison
                events=online["events"], remaps=online["remaps"],
                merged_ids={str(k): resolve_id(merged, k) for k in merged},
                stable_ids=len(set(online_final.tolist())), closest_seat_rule_candidates=online["seat_candidates"]),
            summary=summary,
        )
        events_path = out_dir / f"{video.stem}_events.json"
        events_path.write_text(json.dumps(doc, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

        log("")
        log("=" * 64)
        log(f"SUMMARY  ({summary['seconds_processed']:.1f}s, {rendered} frames, {tracker_desc})")
        log(f"  identity mode              : {mode_used}"
            + ("  (whole video: tracklets grouped into people)" if roster_report else ""))
        log(f"  total raw tracker IDs      : {summary['raw_tracker_ids']}")
        if roster_report:
            log(f"  tracklets                  : {roster_report['tracklets']}"
                f"  ({len(roster_report['swap_cuts'])} cut at a likely ID swap)")
        log(f"  total stable IDs           : {summary['stable_ids']}"
            f"  ({summary['stable_ids_visible_min']} visible >= {MIN_ID_SEC:g}s)"
            + (f"  [online mode: {summary['online_stable_ids']}]" if roster_report else ""))
        by_rule = ", ".join(f"{k} {v}" for k, v in joins_by.items() if v)
        log(f"  identity {'joins ' if roster_report else 'remaps'}            : {n_joins}"
            + (f"  ({by_rule})" if by_rule else "")
            + (f"; {summary['deferred_remaps']} temporary IDs merged" if merged and not roster_report else ""))
        if summary["person_masks"] == "sam2":
            log(f"  person masks (SAM 2)       : {summary['person_mask_frames']} sample frames, "
                f"{summary['person_mask_sec']:.0f}s")
        log(f"  Gemini id_mismatch flags   : {summary['gemini_id_mismatch_flags']}")
        log(f"  failed Gemini calls        : {summary['gemini_failed']} / {summary['gemini_calls']} attempted"
            f"  [{vlm_status}]")
        log(f"  outputs: {out_video}, {events_path}, {tracks_path.name}, {id_summary_path.name}"
            + (f", {skel_video.name}" if skel_writer is not None else "")
            + "".join(f", {p.name}" for p in map_paths))
        log("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
