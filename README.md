# classroom-pose-analysis

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eimonamjadi/classroom-pose-analysis/blob/main/cloud/run_on_colab.ipynb)

> **Branch `sam3-rebuild`** (work in progress): the `roster-mode` pipeline with Gemini off by default and no clothing
> embeddings on disk, plus the tools for testing a new tracking engine based on SAM 3. Run it on Colab with
> [this branch's notebook](https://colab.research.google.com/github/eimonamjadi/classroom-pose-analysis/blob/sam3-rebuild/cloud/run_on_colab.ipynb).
> The badge above opens the `main` version.
>
> To test which tracker keeps one number per person on your own videos (current tracker, SAM 2.1 or SAM 3), see
> [docs/COMPARE_ENGINES.md](docs/COMPARE_ENGINES.md).

Offline analysis of fixed-camera classroom video, in a single script (`run_classroom.py`).

```
pass 1  YOLO11 pose (conf=0.1)
          -> tracker: ByteTrack (default) or Ultralytics BoT-SORT + ReID       -> raw tracker IDs
          -> online IdentityManager (SigLIP clothing embedding + floor gating)  -> online stable IDs
          -> appearance samples: SigLIP + clothing colours per tracker ID, every 0.5 s
identity  roster (default): group the tracklets of the WHOLE video into people  -> final stable IDs
          online (--identity online): the online IDs, late merges applied
pass 2  homography floor projection + per-ID EMA smoothing                    -> 2D floor radar
          -> raised-hand detection from pose (must hold HAND_UP_SEC)
          -> every VLM_INTERVAL_SEC: Gemini keyframe labels
               (role, behavior, attention target, appearance, id_mismatch)
          -> annotated video (frame on top, radar underneath) + events JSON + CSVs + maps
```

Everything in pass 2 (labels, radar, Gemini tags, state cache, JSON log, CSVs) uses the **final stable IDs**, so a
person's number in the video is the same from their first frame to their last, also across absences.

**Privacy.** No face recognition, names or biometric identification. Stable IDs are anonymous numbers that
exist only within one video. The appearance embedding uses a body crop that starts at the shoulder line (the head
is excluded). These clothing embeddings stay in memory for the run and are not saved or put in the results zip,
unless you ask with `--keep-identity-data`. Gemini labels are **off by default**, because they send whole video
frames, with faces visible, to Google. When on, Gemini is told not to identify anyone or describe facial features
beyond "glasses yes/no".

## Setup

```bash
pip install -r requirements.txt
```

```bash
export GEMINI_API_KEY=...   # optional; only used when you also pass --vlm
```

The YOLO weights (`yolo11m-pose.pt`) and SigLIP (`google/siglip-base-patch16-224`) download on first run. CUDA is used
automatically when available. To use a local SigLIP copy, set `SIGLIP_MODEL=/path/to/dir` or pass `--siglip`.

## Usage

```bash
python run_classroom.py --video input_videos/class.mp4 --out output/class
```

```bash
python run_classroom.py --video input_videos/class.mp4 --max-seconds 30 --tracker botsort_reid
```

| flag | meaning |
|---|---|
| `--max-seconds N` | process only the first N seconds |
| `--tracker bytetrack\|botsort_reid` | override `TRACKER` |
| `--identity roster\|online` | override `IDENTITY_MODE`: `roster` (default) learns the people from the whole video first; `online` decides frame by frame (the earlier behaviour) |
| `--segmenter auto\|sam2\|none` | cut each person out with SAM 2 before taking appearance samples (`SEGMENTER`; `auto` = only with a GPU) |
| `--keep-identity-data` | save the detections and clothing embeddings to `<out>/cache/<video>_identity_data.npz` for `--reuse-detections` and `tools/roster_offline.py`. Off by default: the embeddings describe how each person looks |
| `--reuse-detections` | reuse the file saved by an earlier run with `--keep-identity-data` and the same detection settings: skips detection and only redoes the identity step and pass 2 (e.g. after changing `ROSTER_*`, output or Gemini settings) |
| `--calib FILE` | floor calibration JSON (default `<out>/floor_calib.json`) |
| `--calibrate` | force interactive floor calibration |
| `--vlm` | label roles and behavior with Gemini (off by default: sends whole frames, faces included, to Google) |
| `--no-vlm` | skip Gemini (the default) |
| `--siglip ID_OR_DIR` | SigLIP model id or local directory |
| `--set NAME=VALUE` | override any tunable constant for this run, e.g. `--set MIN_SIM=0.88 --set SKELETON_BG=faded` (repeatable; constants derived from others, like `STATE_TTL_SEC`, are not recomputed) |

At the end the script prints: identity mode, total raw tracker IDs, tracklets (roster), total stable IDs (and
what online mode would have given), identity joins/remaps, Gemini `id_mismatch` flags, and failed Gemini calls.

### Floor calibration

On first run (or with `--calibrate`) a window opens on the first frame: click 4 floor points that form a rectangle
on the floor (near-left, near-right, far-right, far-left; "near" = closest to the camera), press Enter, then type
the rectangle's width and depth in meters. The result is saved as JSON and reused:

```json
{"image_points": [[x, y], ...4], "floor_points": [[0, 0], [W, 0], [W, D], [0, D]],
 "radar_extent_m": [xmin, ymin, xmax, ymax]}
```

`radar_extent_m` is optional (defaults to the floor rectangle plus 0.5 m). Without a display, a rough default
homography is written instead and a warning is printed. Edit it, because `MAX_DIST` is in meters.

## Outputs (in `--out`)

- `<video>_annotated.mp4`: boxes, skeletons, `#ID role:behavior` labels, `HAND UP` badges; floor radar underneath
  (dot = student, square = teacher, red ring = hand raised, arrow = attending to, thin line = last
  `TRAIL_SEC` of movement).
- `<video>_skeletons.mp4`: skeletons only, with ID labels and fading movement trails, on black (no faces or
  background; `SKELETON_BG = "faded"` shows a dimmed frame behind them).
- `<video>_events.json`:
  - `summary`
  - `keyframes`: per-keyframe Gemini labels with floor position and hand state.
  - `events`: chronological identity events (roster: `identity_join`; online: `identity_new`, `identity_remap`,
    `appearance_drift`), `possible_swap`, `hand_raise_start` / `hand_raise_end`, `vlm_error`.
  - `possible_swaps`
  - `identities`: per stable ID, which raw IDs it absorbed, time span, home seat, number of tracklets/joins,
    online IDs (roster) and last appearance note.
  - `roster`: the roster step's report: every join (time, similarity, threshold, context), swap cuts, the
    similarity statistics of people seen together vs the same tracklet, and `near_misses` (pairs left apart that
    came closest to their threshold) for tuning.
  - `online_identity`: what the frame-by-frame layer decided in pass 1 (remaps, merges, seat-rule candidates).
  - `config`: every tunable, as used for the run.
- `<video>_tracks.csv`: one row per person per frame, with the final stable IDs:

  | columns | meaning |
  |---|---|
  | `frame, t, stable_id, raw_id` | time and identity |
  | `online_id, tracklet` | the frame-by-frame (online) ID for comparison; the roster tracklet index (-1 in online mode) |
  | `x1, y1, x2, y2, conf` | person box (pixels) and detector confidence |
  | `floor_x, floor_y` | smoothed floor position (m); `floor_x_raw, floor_y_raw` unsmoothed |
  | `anchor_x, anchor_y, anchor_mode` | image point used as the ground contact, and how it was estimated (`ankle` / `hip` / `box`) |
  | `speed_mps, heading_deg, dist_cum_m` | speed over the last second, direction of travel (degrees, 0 = +x), distance travelled so far |
  | `still, dist_home_seat_m` | standing/sitting still now (0/1); distance to this ID's home seat |
  | `hand_raised` | raised hand (after the `HAND_UP_SEC` hold) |
  | `occluded_frac, truncated, provisional` | box covered by another detection; cut off by the frame edge; ID still provisional |
  | `role, behavior, attuned_to_id, appearance` | latest Gemini labels if fresher than `STATE_TTL_SEC` |
  | `nose_x, nose_y, nose_conf, ... r_ankle_conf` | all 17 COCO keypoints (pixels + confidence) |

  Distances and speeds are in floor meters, so they are only as good as the floor calibration.
- `<video>_id_summary.csv`: one row per stable ID:
  - time on screen: `first_t`, `last_t`, `visible_sec`, `frames`;
  - identity: absorbed `raw_tracker_ids`, `remaps` (joins that built this ID), `tracklets`, `online_ids`;
  - movement: `total_distance_m`, `mean_speed_mps`, `p95_speed_mps`, `moving_sec`, `still_sec`, mean position;
  - seat: home seat and `sec_at_home_seat`;
  - hands: `hand_raises`, `hand_raised_sec`;
  - Gemini: most common `role`, `top_attention_id`, `appearance`, and seconds spent in each behavior
    (`behavior_sec_*`).
- `<video>_trajectories_floor.png`: every ID's path on the floor plan, with start (o), end (filled) and home seat
  ([]).
- `<video>_trajectories_camera.png`: the same paths drawn over the first frame, in camera view.
- `<video>_heatmap_floor.png`: where people spent their time on the floor.
- `vlm_keyframes/`: the exact tagged JPEGs sent to Gemini, for auditing `id_mismatch` flags.
- `cache/<video>_identity_data.npz`: only with `--keep-identity-data`. Pass 1's detections (boxes, keypoints),
  clothing embeddings and online decisions, for `--reuse-detections` and `tools/roster_offline.py`. It holds numbers
  only, no images, but the embeddings describe how each person looks: delete it when you are done. The web app never
  puts it in the zip.

## Web app: upload a video in the browser

`app.py` is a small web page around `run_classroom.py`:
1. Upload a video.
2. Optionally click the 4 floor corners on the first frame and type the room size, or upload a saved
   `floor_calib.json`.
3. Press **Run analysis**.

Under **Options** you can choose the identity numbering (`roster`, the default, or `online`), the tracker,
Gemini labels (off by default) and tunable overrides. It shows live progress (step 1/2 detecting, step 2/2 drawing), then the
annotated video, the skeleton video, the trajectory maps and the per-ID table, plus
one zip with every output. Jobs run in the background, one at a time. You can close the tab after pressing Run, and
the finished zip appears under **Results from earlier runs** when you come back.

```bash
pip install -r requirements-app.txt
```

```bash
python app.py --password choose-one
```

The page is at http://localhost:7860; log in as `teacher` with your password. Add `--share` for a temporary public
link.

Where to host it:

| option | link | cost | notes |
|---|---|---|---|
| **Google Colab** ([open the notebook](https://colab.research.google.com/github/eimonamjadi/classroom-pose-analysis/blob/main/cloud/run_on_colab.ipynb), Option A cell) | temporary `*.gradio.live` link | free tier or Colab Pro | the Colab tab must stay open (up to about 72 h); results can be saved to Google Drive |
| **Hugging Face Space** | permanent, private page | free on CPU (slow); GPU billed per hour while running | set a sleep timeout so an idle GPU stops billing |
| **Any cloud GPU VM** | your own server | per hour while the VM is on | `python app.py --host 0.0.0.0 --password ...`, behind your own HTTPS / firewall |

Setting up a Hugging Face Space (about 5 minutes):
1. On huggingface.co, create a **New Space**. Choose SDK **Gradio**, visibility **Private**, and GPU hardware (e.g.
   T4).
2. Upload `app.py`, `run_classroom.py` and `requirements.txt`, plus the two files in `cloud/huggingface_space/`:
   `README.md` (replaces the Space's) and `packages.txt` (ffmpeg and OpenCV system libraries).
3. In the Space's **Settings, Secrets**, add `GEMINI_API_KEY` and `APP_PASSWORD`.
4. Open the Space, log in as `teacher`, and upload a video. The app detects that it runs in a Space.

A Space's disk is wiped when it restarts, so download each result zip. If you add persistent storage, also add
the Space variable `CLASSROOM_JOBS_DIR=/data/jobs` so results land on it.

On paid hardware, set the Space's sleep time longer than your longest job. A Space that goes to sleep while nobody
has it open stops the job that was running.

**Privacy:** this footage shows students. Check your institution's rules before uploading it to Colab or Hugging
Face, keep the Space private and password-protected, and delete job folders you no longer need.

## Running in the cloud

The pipeline runs anywhere Python and (ideally) an NVIDIA GPU are available. On a GPU it is many times faster
than on CPU.

- **Google Colab:** [open the notebook](https://colab.research.google.com/github/eimonamjadi/classroom-pose-analysis/blob/main/cloud/run_on_colab.ipynb) and pick a GPU runtime. Option A starts the web app above;
  Option B processes a Google Drive folder of videos. For behavior labels, add the secret `GEMINI_API_KEY` and turn Gemini on. Outputs
  go back to Drive. Colab can't open the click-to-calibrate window, so the notebook
  has a cell to enter the 4 floor points instead.
- **Any cloud GPU VM** (Google Cloud, AWS, Azure, Lambda, RunPod, ...) with a recent NVIDIA driver:

  ```bash
  git clone https://github.com/eimonamjadi/classroom-pose-analysis && cd classroom-pose-analysis
  pip install -r requirements.txt
  export GEMINI_API_KEY=...   # only for --vlm
  python run_classroom.py --video class.mp4 --out output/class --calib floor_calib.json
  ```

  Calibrate once on a machine with a display (`--calibrate`), or write `floor_calib.json` by hand, then copy it to
  the VM.

The script uses CUDA automatically when available, for both YOLO and SigLIP.

## How the roster mode works (default)

The problem with deciding frame by frame: when someone comes back, the online layer only knows the people it saw
*before*, and only compares them near where they vanished or near their seat. Roster mode first goes through the
whole video, then decides who is who with everything known: every time each person was visible, who was visible at
the same time, and where each track ended and the next began.

1. **Tracklets.** Each tracker ID is cut where it disappears for more than `TRACKLET_GAP_SEC` (0.5 s). Each piece
   is a *tracklet*: continuous and, as far as the tracker can tell, one person.
2. **Swap cuts.** A tracklet is also cut where the tracker ID jumped from one person to another (a swap when two
   people cross). The evidence needed: just after the cut, it looks like the person who was right next to it
   (within `SPLIT_NEAR_BODY` body heights) looked just before. It must look more like that person than like itself
   before, and more than it looked like that person before, by `SPLIT_MARGIN`. Turning around or being half hidden
   is not enough. If the neighbour's own track continues, it is cut at the same moment when it now looks like the
   first person. The cut is placed where the track jumps, or where the two were closest.
3. **Appearance per tracklet.** The mean of its SigLIP clothing embeddings (crops from the shoulders down, taken
   every `ROSTER_SAMPLE_SEC`; crops covered by another person or cut off by the frame edge are left out when there
   are enough clean ones). "Covered" means more than `OCCLUDED_FRAC` of the crop lies behind the **body** of
   someone in front (their pose keypoints, widened by about a head, clipped to their box). Box overlap alone is not
   used here: with a low camera, a student close to the lens has a box that also contains everyone visible beside
   and above them.
4. **Grouping.** Tracklets are joined into people, most convincing first. Two groups can only be joined if:
   - they were **never detected in the same frame** (two boxes at once are two people);
   - the move between them is **walkable**: at most `ROSTER_WALK_MPS` plus `ROSTER_WALK_SLACK_M` of slack;
   - their clothing **similarity** clears the threshold for the context:

     | context | threshold |
     |---|---|
     | handoff: B starts <= `HANDOFF_SEC` after A ended, within `HANDOFF_BODY` body heights of where A ended (or the tracker resumed the same ID); the two tracklets that meet there must themselves reach the threshold too | `ROSTER_SIM_HANDOFF` (0.85) |
     | anywhere else, e.g. someone who left the frame and came back elsewhere | `ROSTER_SIM` (0.95) |
     | same, when both were seen next to at least `ROSTER_MIN_CONTEMP` other people | `ROSTER_SIM_INFORMED` (0.92) |

   - outside handoffs, the similarity must also beat by `ROSTER_MARGIN` how alike each of them looks to the most
     similar person **known to be different** from them (seen together for at least `ROSTER_NEG_MIN_SEC`). In a
     room of identical uniforms that raises the bar automatically; with distinct clothing it changes nothing;
   - **no rival:** nobody known to be different from one of the two may match the other nearly as well (within
     `ROSTER_MARGIN`) while also being a real candidate for that join under its own rule. Ambiguous cases stay
     separate, which gives a new number rather than a wrong one.
5. **Pieces without a usable look** (no clean crop: a sliver at the frame edge, or someone seen only behind another
   person, whose crops mix both looks) are placed by time and place instead: they join the tracklet the tracker
   itself continued, else an unambiguous handoff, else the only person last seen (or next seen) within `HIDDEN_SEC`
   (10 s) and `HIDDEN_BODY` (2) body heights of where they appeared. If two people could be it, the piece keeps its
   own number.
6. **Numbering.** Final IDs are 1, 2, 3, ... in order of first appearance.

Pass 2 then draws the videos and writes the tables with these IDs. The online layer still runs in pass 1, so the
tracks CSV has the `online_id` column, and the summary shows how many IDs online mode would have produced. If the
roster step fails for any reason, the run falls back to the online IDs and says so in the log.

What the roster step cannot do:
- tell apart two people whose clothing looks the same to SigLIP and who were never on screen together (it keeps
  them apart only when the margin, rival or never-together rules apply);
- repair a swap between two people who stay half hidden the whole time (no clean crops give evidence; this
  happened in a synthetic test on the aisle clip);
- use faces, by design.

### Person masks (SAM 2)

With `SEGMENTER = "sam2"` (default `auto`: on whenever a GPU is available), pass 1 takes everyone's appearance
sample together every `ROSTER_SAMPLE_SEC` and runs SAM 2 (`SAM_MODEL`, Ultralytics, box prompts from the pose
detections) on those frames only. Each sample crop then keeps only that person's pixels (the rest is painted
`MASK_FILL` grey), so the clothing embedding no longer mixes in the desk, the wall or whoever is in front. The part
of the crop covered by the masks of people in front is stored with the sample and decides whether the crop counts
as hidden. On a T4 GPU this adds roughly a SAM call per half second of video; on CPU about 2-3 s per call.

Measured on the crowded shop-aisle clip (same detections, samples with and without masks):

| | without masks | with SAM 2 masks |
|---|---|---|
| samples usable (not hidden) | 225 of 424 | 286 of 424 |
| a person vs. themselves later in the same track: median / worst 5% | 0.914 / 0.861 | **0.961 / 0.947** |
| two different people seen together: median / highest | 0.871 / 0.910 | **0.842 / 0.906** |

The identical-vest pair (worker zone) also looks less alike with masks (0.935 -> 0.926). On uncrowded clips the
masks change almost nothing. Every test clip gives the same people with and without masks.

## Online identity layer (pass 1, and `--identity online`)

- **Gallery.** Each stable ID keeps one gallery embedding: SigLIP `last_hidden_state` mean, L2-normalized, as in
  roboflow/sports `TeamClassifier`.
  - Updated about once per second with an EMA. It uses a running mean for the first few observations.
  - Not updated from crops that are more than `OCCLUDED_FRAC` covered by another box.
  - Not updated from crops whose similarity to the ID's own gallery drops below `DRIFT_SIM`. That is logged as
    `appearance_drift` (a possible swap), and the gallery stays frozen so it can't absorb the wrong person.
- **New raw tracker IDs** are embedded immediately. All crops in a frame go through one batched forward pass.
  Each new raw ID is compared with stable IDs that are **not visible now** and **vanished before this person
  appeared**, so two people who were ever on screen together are never merged. It reclaims the most similar one
  that passes one of these rules:

  | rule | missing for | similarity | position |
  |---|---|---|---|
  | `short` | `<= REMAP_WINDOW_SEC` (30 s) | `>= MIN_SIM` (0.90) | within `MAX_DIST` of where it was last seen |
  | `long` | `<= LONG_ABSENCE_SEC` (10 min) | `>= LONG_MIN_SIM` (0.93) | appears within `MAX_DIST` of where it vanished (same door or frame edge) |

  Otherwise it gets a new stable ID. Several new raw IDs in one frame are matched jointly (Hungarian).
  Every remap is logged with its rule, frame, raw ID, stable ID, similarity, distance and how long it was missing.
- **Home seats.** Each ID records where it stands or sits still for at least `SEAT_DWELL_SEC` (within
  `SEAT_RADIUS`). The place held longest is its **home seat**.
  - `seat` rule: a newcomer who settles within `SEAT_MATCH_DIST` of a missing ID's home seat, within
    `SEAT_CLAIM_WINDOW_SEC` of appearing, is merged into that ID if their clothing galleries match with similarity
    `>= SEAT_MIN_SIM` (0.95). This bar is higher than `LONG_MIN_SIM` because it compares two averaged galleries,
    which score higher than a single crop for everyone. The closest seat-rule comparison each ID saw is logged as
    `closest_seat_rule_candidate` in the events JSON.
  - This covers a student who leaves through one door, comes back minutes later through another, and sits down
    in their usual seat.
- **Provisional IDs.** A person often comes back half-hidden behind whoever was in front of them, and that first
  crop is too contaminated to match. When the crop is occluded or cut off by the frame edge, the new ID is
  **provisional** for `PENDING_SEC`:
  - It is re-tested every `PENDING_RETEST_SEC` on clean crops, using the same `MIN_SIM` + `MAX_DIST` rule.
  - If it passes, it is merged into the lost ID. That counts as a remap with `deferred: true`.
- **Late merges** (provisional or `seat` rule) are applied before pass 2, so the videos, CSVs and keyframes show
  the final number from the start. They are listed under `online_identity.merged_ids` in the events JSON.
- **Gemini** keeps a short appearance note per stable ID and sees the stored notes in each prompt.
  - When it reports `id_mismatch`, the event is logged as a possible swap and the stored note is **not**
    overwritten.
  - Returned IDs that are not currently active stable IDs are ignored.
  - API errors 429/500/503 are retried with exponential backoff. Other errors fail that keyframe; the run
    continues and counts it as a failed call.

## Tuning guide

All tunables are constants at the top of `run_classroom.py`.

### Roster mode

Start from `roster` in the events JSON (also printed by `tools/roster_offline.py`):
- `joins`: every join with its similarity, the threshold it had to clear and the context (`handoff`, `informed`,
  `return`, or `no-look`: a short piece without a usable crop that joined the track the tracker continued; its
  similarity and threshold are empty).
- `near_misses`: pairs left apart that came closest, with the reason (`below threshold` or `rival matches nearly
  as well`).
- `different_people_similarity` (pairs seen together) vs `same_tracklet_halves_similarity`: how separable the
  people in this video are.

Re-tune without detecting again: run once with `--keep-identity-data`, then either re-run with
`--reuse-detections --set NAME=VALUE`, or, faster:

```bash
python tools/roster_offline.py roster --data output/class/cache/class_identity_data.npz --set ROSTER_SIM=0.93
```

| symptom | change |
|---|---|
| a person who came back still gets a new number; `near_misses` shows them `below threshold` | lower `ROSTER_SIM` (0.95 -> 0.93) or `ROSTER_SIM_INFORMED` (0.92 -> 0.90). Keep `ROSTER_SIM` above the highest `different_people_similarity` you see |
| same, with reason `rival matches nearly as well` | two people look alike; lowering `ROSTER_MARGIN` (0.03 -> 0.02) accepts more ambiguity (risk: a wrong join) |
| new numbers after short occlusions (handoffs) | lower `ROSTER_SIM_HANDOFF`, raise `HANDOFF_SEC` / `HANDOFF_BODY` |
| two different people share a number | find the join that did it in `joins`: for context `handoff` raise `ROSTER_SIM_HANDOFF` (or lower `HANDOFF_SEC` / `HANDOFF_BODY`); for `return` / `informed` raise `ROSTER_SIM` / `ROSTER_SIM_INFORMED` / `ROSTER_MARGIN` |
| a number jumps from one person to another during a crossing | lower `SPLIT_MARGIN` (0.05 -> 0.03) or raise `SPLIT_NEAR_BODY`; check `swap_cuts` |
| a person's number changes right after someone passes in front of them | a false swap cut: raise `SPLIT_MARGIN` |
| joins blocked because floor positions jump (bad calibration) | fix the calibration, or raise `ROSTER_WALK_SLACK_M` |

### Online mode (and pass 1)

Start from the events JSON (`online_identity` in roster mode):

- `identity_new` events carry the **best rejected candidate** (`best_sim`, `best_dist_m`), so you can see
  near-misses.
- `identity_remap`, `appearance_drift` and `possible_swap` events show merges and suspected swaps.

#### Too many new IDs (the same person comes back with a new number)

| symptom in `identity_new` events | change |
|---|---|
| `best_sim` just below `MIN_SIM` | lower `MIN_SIM` in steps of 0.02 (not much below ~0.86 for SigLIP-base; different people commonly score 0.75-0.88) |
| `best_dist_m` just above `MAX_DIST` | fix the floor calibration first, then raise `MAX_DIST` (1.5 -> 2.0 m) |
| gap longer than `REMAP_WINDOW_SEC` | raise `REMAP_WINDOW_SEC` (seated students are safe to keep for 60 s+) |
| person came back partly hidden, crop is a mix of two people | raise `PENDING_SEC` (3 -> 5 s) so the provisional ID gets more time to show a clean crop |
| person left the room and came back much later as a new ID | check `best_missing_sec` / `best_sim` and `closest_seat_rule_candidate`: raise `LONG_ABSENCE_SEC`, or lower `LONG_MIN_SIM` / `SEAT_MIN_SIM` a little (not below `MIN_SIM`); for seated classes check that home-seat positions are stable (calibration) and raise `SEAT_MATCH_DIST` slightly |
| no `best_*` fields (no candidate) | the lost ID was still "active" or had no gallery: raise `LOST_TRACK_BUFFER_SEC` (2 -> 3-4 s) so the tracker bridges the gap itself |

Also worth trying:
- `TRACKER = "botsort_reid"`.
- A lower `TRACK_MIN_IOU` (0.2 -> 0.1) for fast movers.
- `EMBED_CROP = "box"` if most students are hidden behind desks below the shoulders, so body crops get tiny.

#### Wrong merges or swaps (two people share one ID; labels land on the wrong person)

Signs: Gemini `possible_swap` events, `appearance_drift` events, or a remap with low similarity or a large distance.

- Raise `MIN_SIM` in steps of 0.02.
- Lower `MAX_DIST` (1.0 m works when students stay seated).
- Lower `REMAP_WINDOW_SEC`.
- Raise `DRIFT_SIM` (freeze galleries sooner) and/or lower `GALLERY_EMA` (galleries adapt more slowly).
- Lower `PENDING_SEC` (or set it to 0 to disable deferred re-checks) if provisional IDs merge into the wrong person.
- If people who left are later merged with someone else (`rule: long` or `rule: seat` remaps that look wrong in
  `tools/identity_audit.py`): raise `LONG_MIN_SIM` / `SEAT_MIN_SIM`, lower `SEAT_MATCH_DIST`, or shorten `LONG_ABSENCE_SEC` /
  `SEAT_CLAIM_WINDOW_SEC`. Setting `LONG_ABSENCE_SEC = 0` and `SEAT_CLAIM_WINDOW_SEC = 0` turns the
  re-entry rules off.
- Lower `OCCLUDED_FRAC` so crops overlapping a neighbor never update a gallery.
- For swaps between two tracks that never break (no new raw ID, so no remap can fix them):
  - raise `TRACK_ACTIVATION_THRESHOLD` and `TRACK_MIN_IOU`
  - shorten `LOST_TRACK_BUFFER_SEC`
  - try `botsort_reid`

#### Recalibrating `MIN_SIM` for your room

Thresholds depend on the room, the clothing and the camera. To recalibrate:
1. Run 30-60 s without `--vlm`.
2. From `<video>_tracks.csv`, take crops of the same raw track at least 2 s apart, and crops of different
   tracks in the same frame.
3. Embed them and compare the two similarity distributions.
4. Put `MIN_SIM` just above the high tail of the different-person scores, and `DRIFT_SIM` just below the low
   tail of the same-person scores.

## Verification

All runs used CPU only. Gemini was disabled in the test sandbox (no API key, no network route to the API), so the
Gemini numbers below are 0 / 0. The Gemini code path was tested separately with a mocked client:
- retries on 429/500/503 with backoff;
- immediate raise on other errors;
- returned IDs that are not active stable IDs are ignored;
- an `id_mismatch` flag is logged and the stored appearance note is kept.

The test clips come from [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos)
(CC BY 4.0). None of them has ground-truth IDs, so swaps and wrong merges were checked visually with
`tools/id_filmstrips.py` (one row of crops per stable ID) and `tools/identity_audit.py` (each remap and each new
ID next to its best candidate).

### Roster mode (default)

Same clips, plus harder "come back somewhere else" tests. "Full run" = the whole pipeline on the video; the other
rows re-ran the identity step (`tools/roster_offline.py`) on the detections and appearance samples of a full run.
Every result was checked against the people's crops (filmstrips / audit sheets).

| clip | what it tests | people | tracker IDs | online IDs | roster IDs | wrong merges |
|---|---|---|---|---|---|---|
| classroom, first 30 s | reference | 4 | 4 | 4 | 4 | 0 |
| classroom, 3 people hidden 3.5 s (full run) | forced re-acquisition | 4 | 7 | 4 | 4 (3 joins) | 0 |
| shop aisle 14-64 s | overlaps and crossings | 6 | 7 | 6 | 6 (1 handoff) | 0 |
| worker zone (full run) | identical vests side by side | 4 appearances | 4 | 4 | 4 | 0 |
| P1 classroom, student away 50 s (full run) | return to his seat | 4 | 5 | 4 | 4 (sim 0.958) | 0 |
| P2 walk out, 60 s empty room, walk back (full run) | leaving the frame | 1 | 3 | 1 + 1-frame blip | 1 + same blip (sim 0.997) | 0 |
| P3 seat return | stands up, hidden 43 s, sits back down | 4 | 5 | 4 | 4 (sim 0.975) | 0 |
| N1 one-by-one (139 s) | 6 different people at the same table, two look-alike pairs (0.927) | 6 | 6 | 6 | 6 | 0 |
| N2 people-detection (full run) | 7 different people, same doors; one 0.6 s sliver at the frame edge | 7 | 7 | 7 | 7 (sliver joined its track) | 0 |
| P4 = N1 + mirrored N1 (full run) | all 6 come back later, mirrored left-right | 6 | 12 | 6 | 6 | 0 |
| P5 = classroom + 10 s empty + mirrored classroom (full run) | everyone comes back on the other side of the room | 4 | 8 | 6 (two students got new numbers) | **4** | 0 |
| P6 = aisle + 10 s empty + mirrored aisle | same, 6 shoppers who look alike (up to 0.92) | 6 | 14 | not run | 6 | 0 |
| P7 = worker zone + 10 s empty + mirrored | same, identical-vest pair (0.94 to each other) | 4 | 8 | not run | 4 | 0 |
| classroom / P3 with a simulated ID swap between neighbours | swap repair | 4 | 4 / 5 | - | 4 / 4 (both sides cut at the swap frame and rejoined) | 0 |
| aisle with a simulated swap of two people who stay half hidden | swap repair, no clean crops | 6 | 7 | - | 7: not repaired (one ID holds both after the swap) | 1 |

Notes:
- P5 is the case online mode cannot handle: two of the four students return more than `MAX_DIST` from where
  they vanished and nowhere near their home seat, so the online rules never compare them and they get new
  numbers (see `demo/filmstrips_online_vs_roster_classroom_return_elsewhere.jpg`). Roster mode compares every
  tracklet with every earlier one, wherever it appears.
- The mirrored tests (P4-P7) are synthetic: the second half shows the same frames flipped, so the returning
  person's crops are mirror images of the earlier ones. Real returns (new pose, lighting) score lower, around
  0.95-0.97 in P1/P2/P3, which is still above the thresholds. In P4 one return scored 0.952, just above
  `ROSTER_SIM` (0.95): a lower-quality return can stay a new number, which is the intended failure mode.
- In the identical-vest test (P7) the two workers look 0.94 alike to each other, so their returns had to clear
  0.97 instead of 0.95. Both did (mirror crops), and they were not confused.
- Without the 10 s pause in P5/P6 (people "teleport" to the mirrored spot in one frame) the walking-speed rule
  correctly refuses those joins and they keep new numbers.
- The synthetic swap tests replace one tracker ID's detections with its neighbour's from a given frame on. The
  review's adversarial tests (repeated swaps, swaps at the start/end of a track, sparse clean crops, 180
  randomized cases) are all cut and rejoined correctly; a swap during which both people stay more than 30% covered
  is not repaired (no clean crop shows the change).
- The identity step itself is fast: well under a second for these clips, about 20 s for 600 tracklets and under 3
  minutes for 1,800 (a long, very fragmented video) on CPU, compared with hours of detection for such videos.

### Online mode (frame by frame)

| clip | what it tests | people | raw tracker IDs | stable IDs | remaps | swaps | wrong merges |
|---|---|---|---|---|---|---|---|
| `classroom.mp4`, first 30 s (`--max-seconds 30`) | the reference run | 4 | 4 | 4 | 0 | 0 | 0 |
| same, 3 seated people hidden for 3.5 s each (longer than the tracker buffer) | forced re-acquisition | 4 | 7 | 4 | 3 | 0 | 0 |
| `store-aisle-detection.mp4` 14-64 s, ByteTrack | real overlaps and crossings | 6 | 7 | 6 | 1 (deferred) | 0 | 0 |
| same, `--tracker botsort_reid` | same | 6 | 7 | 6 | 1 (deferred) | 0 | 0 |
| `worker-zone-detection.mp4` 14-50 s | two people in identical vests and hard hats side by side; re-entries | 4 appearances | 4 | 4 | 0 | 0 | 0 |

**Leaving the frame and coming back** (long-absence and seat rules):

| clip | what it tests | people | raw tracker IDs | stable IDs | remaps | wrong merges |
|---|---|---|---|---|---|---|
| P1: classroom, one student out of view for 50 s, then back in his seat (frames after the return were never seen before) | return after more than the 30 s window | 4 | 5 | 4 | 1 (`long`, sim 0.939, 0.16 m) | 0 |
| P2: `one-by-one-person-detection.mp4`, a woman walks out of frame, the room is empty for 60 s, she walks back in through the same edge | walk-out / walk-in | 1 | 3 | 1 (+1 one-frame blip) | 1 (`long`, sim 0.974, 0.09 m) | 0 |
| P3: classroom, a student stands up, steps into the aisle and sits back down in his own seat; hidden for 43 s while out of his seat | `seat` rule on real footage | 4 | 5 | 4 | 1 (`seat`, gallery sim 0.968, 0.06 m from his home seat) | 0 |
| N1: `one-by-one-person-detection.mp4` (139 s, unmodified) | 6 **different** people take turns standing still at the same table, 3-54 s apart, two look-alike pairs; also the negative `seat` test (each newcomer settles within 0.15 m of the previous people's home seat) | 6 | 6 | 6 | 0 | 0 |
| N2: `people-detection.mp4` (50 s, unmodified) | 7 different people using the same doors, similar outfits | 7 | 7 | 7 | 0 | 0 |

In P3 the long-absence rule also checked him when he reappeared, but rejected him (0.85 < `LONG_MIN_SIM`; he was
mid-sit). He got a temporary ID, and 5 s after he settled into his home seat the seat rule merged it back. A second
run with the reappearance rules switched off (`--set MAX_DIST=0.01`) gave the same result. His walk, his return
and the frames after it are real footage; only the 43 s absence (his 5.4 s away from the seat, slowed 8x behind a
grey panel) and a looped seated tail are edited.

P1 and P2 are built from real footage; there was no public clip of the same person leaving and returning. P2's
return is the original walk played in reverse with brighter lighting, so its appearance match is easier than in
real life. In N1/N2 the closest different-person similarity was 0.80 for the reappearance rules (well below
`LONG_MIN_SIM` = 0.93).

The seat rule needed its own threshold. In N1, every newcomer settled in the same spot as someone who had left,
and the seat rule compared their averaged clothing galleries:
- most different-person scores were 0.72-0.85;
- one pair of men in black clothes reached 0.928;
- the returning student in P3 scored 0.968.

The original shared threshold (0.93) cleared that black-clothes pair by only 0.002, so the seat rule now uses
`SEAT_MIN_SIM` = 0.95. That doesn't change any test result: P3's merge was logged at 0.968, and every N1 comparison
was at most 0.928. One positive sample is thin evidence, though; check `closest_seat_rule_candidate` on your own
footage.

Reference run summary (classroom, first 30 s): raw tracker IDs 4, stable IDs 4, remaps 0, Gemini `id_mismatch`
flags 0, failed Gemini calls 0 / 0 (disabled).

Notes:
- **Aisle.** A person crouched behind someone, the tracker dropped him, and he came back half-hidden. The right
  lost ID was 0.15-0.5 m away, but his contaminated first crop scored only 0.76 similarity. Before provisional IDs
  existed, that produced a duplicate ID with both trackers. Now the provisional ID is re-tested on a clean crop and
  merged 1.5 s later (similarity 0.91-0.92). BoT-SORT's own ReID did not bridge this gap either; the
  stable-ID layer did.
- **Workers.** The identical-vest pair never physically crossed, so this shows no swaps and no wrong merges with
  identical clothing, not a true crossing. Their SigLIP similarity to the earlier vest-wearing worker was 0.41-0.72,
  well below `MIN_SIM`, and the floor-distance gate (5.9-11 m) also rejected them.
- **Thresholds.** `MIN_SIM = 0.90` and `DRIFT_SIM = 0.80` come from gallery-vs-crop similarities on the classroom
  clip:
  - same person: 1st percentile 0.82, median 0.98;
  - different people: median 0.79, max 0.899.
- **Raised hands.** The pose rule found the one real raised hand in the classroom clip (17.4-19.8 s, after the
  0.5 s hold). In the aisle clip it also fired on someone reaching up to a shelf. The pose rule cannot tell those
  apart; Gemini's behavior labels can.
- **Floor calibration.** The calibrations for these clips were estimated by eye, so radar distances are
  approximate.
