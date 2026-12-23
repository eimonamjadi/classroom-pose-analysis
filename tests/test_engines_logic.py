#!/usr/bin/env python3
"""Tests the parts of sam_tracker/engines.py that need no GPU and no torch. Run: python3 tests/test_engines_logic.py
(pytest works too). The models themselves are NOT tested here: torch and transformers are replaced by small stand-ins
that only copy how the library stores things, to check the order of the steps."""
import contextlib
import subprocess
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from sam_tracker import engines as E  # noqa: E402

RNG = np.random.default_rng(0)


def rect(h, w, x1, y1, x2, y2):
    m = np.zeros((h, w), bool)
    m[y1:y2, x1:x2] = True
    return m


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return str(exc)
    raise AssertionError(f"no {kind.__name__}")


# ---------------------------------------------------------------- arrays
def test_import_needs_no_torch():
    code = ("import sys, sam_tracker.engines; "
            "print([m for m in ('torch', 'transformers', 'ultralytics', 'cv2') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True).stdout.strip() == "[]"


def test_nms():
    iou = np.array([[1, .5, 0], [.5, 1, .5], [0, .5, 1]])
    assert E.greedy_nms(iou, [.9, .8, .7], .1).tolist() == [True, False, True]     # 1 is gone, so it cannot remove 2
    assert E.greedy_nms(iou, [.7, .9, .8], .1).tolist() == [False, True, False]
    assert E.greedy_nms(iou, [.9, .8, .7], .5).tolist() == [True] * 3              # exactly the limit stays
    assert E.greedy_nms(np.zeros((0, 0)), [], .1).tolist() == []


def test_box_iou_and_mask_box():
    assert np.allclose(E.box_iou([[0, 0, 2, 2]], [[1, 0, 3, 2], [5, 5, 6, 6], [0, 0, 2, 2]]), [[1 / 3, 0, 1]])
    assert E.mask_box(rect(10, 12, 3, 2, 7, 9)) == (3, 2, 7, 9) and E.mask_box(np.zeros((4, 4), bool)) is None


def slow_clean(mask, speck):
    """The same rule, pixel by pixel."""
    seen, out, parts = np.zeros_like(mask), np.zeros_like(mask), []
    for y, x in zip(*np.nonzero(mask)):
        if not seen[y, x]:
            seen[y, x], part, k = True, [(y, x)], 0
            while k < len(part):
                a, b = part[k]
                k += 1
                for c in range(max(0, a - 1), min(mask.shape[0], a + 2)):
                    for d in range(max(0, b - 1), min(mask.shape[1], b + 2)):
                        if mask[c, d] and not seen[c, d]:
                            seen[c, d] = True
                            part.append((c, d))
            parts.append(part)
    for part in parts:
        if len(part) >= speck * mask.sum():
            out[tuple(np.array(part).T)] = True
    return out


def test_clean_mask():
    m = rect(60, 40, 5, 5, 20, 40) | rect(60, 40, 5, 45, 20, 58) | rect(60, 40, 30, 2, 32, 4)      # body, legs, a speck
    assert np.array_equal(E.clean_mask(m), m & ~rect(60, 40, 30, 2, 32, 4))
    assert m[2, 30]                                                                 # the input is not changed
    for density in (.05, .3, .5, .7):
        for speck in (.01, .05, .3):
            m = RNG.random((25, 31)) < density
            assert np.array_equal(E.clean_mask(m, speck), slow_clean(m, speck)), (density, speck)
    assert not E.clean_mask(np.zeros((5, 5), bool)).any() and E.clean_mask(np.ones((5, 5), bool)).all()


def test_paint():
    a, b = rect(4, 6, 0, 0, 4, 4), rect(4, 6, 2, 0, 6, 4)
    label = E.paint(np.stack([a * 5., b * np.arange(6)]), np.stack([a, b]), [7, 300])
    assert label.dtype == np.uint16 and label[0].tolist() == [7, 7, 7, 7, 300, 300]
    assert not E.paint(np.zeros((0, 4, 6)), np.zeros((0, 4, 6), bool), []).any()


def logits(sheet, *boxes):
    w, h = sheet.map
    return np.stack([np.where(rect(h, w, *b), 3., -3.) for b in boxes]).astype(np.float32)


def test_sheet():
    s = E.Sheet((1920, 1080), 10)
    assert s.map == (640, 360)
    s.add(0, 5.0, [4, 9], logits(s, (0, 0, 0, 0), (10, 20, 30, 60)), [.1, .9])      # 4 is not visible yet
    s.add(1, 5.1, [4, 9], logits(s, (100, 100, 200, 300), (10, 20, 30, 60)), [.8, .9])
    s.add(2, 5.2, [4, 9], logits(s, (100, 100, 105, 110), (0, 0, 0, 0)), [.8, .1])  # a sliver of 4, 9 is covered
    s.add(10, 6.0, [9], logits(s, (10, 20, 30, 60)), [.9])
    r = s.result({"x": 1})
    assert r.table.columns.tolist() == E.COLUMNS and r.stats == {"x": 1}
    assert r.table[["t", "frame", "id"]].values.tolist() == [[5, 0, 1], [5.1, 1, 2], [5.1, 1, 1], [6, 10, 1]] or \
        r.table[["t", "frame", "id"]].values.tolist() == [[5, 0, 1], [5.1, 1, 1], [5.1, 1, 2], [6, 10, 1]]
    assert r.table.iloc[0][["x1", "y1", "x2", "y2", "score", "area"]].tolist() == [30, 60, 90, 180, .9, 7200]
    assert list(r.labels) == [5.0, 6.0] and r.labels[5.0].shape == (360, 640) and set(np.unique(r.labels[5.0])) == {0, 1}


def test_a_person_who_is_far_away_later_is_not_hidden_for_good():
    s = E.Sheet((1920, 1080), 10)
    close, far, gone = (100, 0, 250, 350), (400, 100, 420, 145), (0, 0, 0, 0)      # far: 1.7 % of the size, 60 x 135 px
    for k in range(120):
        s.add(k, k / 10, [1], logits(s, close if k < 40 else gone if k < 60 else far), [.9])
    frames = s.result({}).table.frame.tolist()
    assert frames[:40] == list(range(40)) and frames[40] > 60 and frames[40:] == list(range(frames[40], 120))
    assert frames[40] < 80 and set(np.unique(s.labels[8.0])) == {0, 1}              # back after less than 2 seconds
    s = E.Sheet((1920, 1080), 10)
    for k in range(60):                                                             # covered for a second: hidden
        s.add(k, k / 10, [1], logits(s, close if not 30 <= k < 40 else (100, 0, 110, 40)), [.9])
    assert s.result({}).table.frame.tolist() == [k for k in range(60) if not 30 <= k < 40]


def test_label_times():
    for fps in (10, 7.5, 29.97, 1, .5, 3):
        s = E.Sheet((90, 160), fps)
        n = int(20 * fps)
        for k in range(n):
            s.add(k, 100 + k / fps, [], [], [])
        t = np.array(list(s.labels)) - 100
        assert len(t) == (20 if fps >= 1 else n) and np.abs(t - np.round(t)).max() <= .5 / fps + 1e-3, fps
        assert s.result({}).table.empty
    assert s.map == (90, 160)                                                       # small and portrait: not enlarged


def test_delay():
    d = E.Delay(3)
    out = [d.push(k, {9} if k == 2 else ()) for k in range(5)]
    assert out == [[], [], [0], [1], [2]] and d.rest() == [3, 4] and d.removed == {9} and d.rest() == []
    assert E.Delay(0).push("a") == ["a"]


def test_feed_side():
    assert E.feed_side(1920, 1080, 1008) == 1792 and E.feed_side(3840, 2160, 1008) == 1792
    assert E.feed_side(1080, 1920, 1008) == 1792 and E.feed_side(1280, 720, 1008) is None
    w, h = E.video_io.fit(3840, 2160, E.feed_side(3840, 2160, 1008))
    assert min(w, h) == 1008


# ---------------------------------------------------------------- new people
def test_uncovered():
    body = rect(100, 100, 20, 20, 40, 80)
    assert E.uncovered([[20, 20, 40, 80], [60, 20, 80, 80]], body[None]) == [1]
    assert E.uncovered([[20, 20, 40, 80], [19, 19, 41, 50]], body[None]) == []      # upper body box on the same person
    # somebody behind, head beside the covering person's head: their own box, nobody's mask on the head
    assert E.uncovered([[20, 20, 40, 80], [30, 5, 50, 60]], body[None]) == [1]
    assert E.uncovered([[20, 20, 40, 80]], np.zeros((0, 100, 100), bool)) == [0]
    assert E.uncovered(np.zeros((0, 4)), body[None]) == []
    assert E.uncovered([[-10, -10, 15, 30], [90, 90, 120, 130], [200, 200, 220, 220]], body[None]) == [0, 1]   # edges
    assert E.uncovered([[20, 20, 40, 80]], np.stack([body & False, body])) == []    # a hidden person's empty mask


def test_same_body():
    body = rect(50, 50, 10, 10, 20, 40)
    assert E.same_body(rect(50, 50, 10, 10, 20, 20), [body]) and E.same_body(rect(50, 50, 0, 0, 50, 50), [body])
    assert not E.same_body(rect(50, 50, 18, 10, 28, 40), [body]) and E.same_body(body & False, [])
    assert not E.same_body(body, [body & False])


def test_new_people_need_two_checks():
    nobody = np.zeros((0, 100, 200), bool)
    rule = E.NewPeople()
    boxes = np.array([[10, 10, 30, 60], [50, 10, 70, 60], [90, 10, 110, 60]])
    assert rule.check(boxes, [.5, .7, .9], nobody) == [2, 1]                        # best first; the unsure one waits
    masks = np.stack([rect(100, 200, 50, 10, 70, 60), rect(100, 200, 90, 10, 110, 60)])
    assert rule.check(boxes, [.5, .7, .9], masks) == [0]                            # second time in a row
    rule = E.NewPeople()
    assert rule.check([], [], nobody) == []
    assert rule.check([[10, 10, 30, 60]], [.9], nobody) == []
    assert rule.check([], [], nobody) == []                                         # gone again: starts over
    assert rule.check([[10, 10, 30, 60]], [.9], nobody) == []
    assert rule.check([[150, 10, 170, 60]], [.9], nobody) == []                     # somewhere else: another person
    assert rule.check([[120, 10, 140, 60]], [.9], nobody) == [0]                    # walked less than a body length
    # a normal walk (1.35 m/s, looked at once per second) behind desks that leave 0.9 m of the person to be seen
    rule = E.NewPeople()
    rule.check([], [], nobody)
    walk = [rule.check([[60 * 1.35 * s, 30, 60 * 1.35 * s + 30, 30 + 60 * .9]], [.9], nobody) for s in (1, 2)]
    assert walk == [[], [0]]


# ---------------------------------------------------------------- what is forgotten
FULL = ("object_pointer", "maskmem_features", "maskmem_pos_enc", "pred_masks", "high_res_masks", "object_score_logits")


def fake_session(people=2):
    s = types.SimpleNamespace(output_dict_per_obj={}, mask_inputs_per_obj={}, point_inputs_per_obj={},
                              frames_tracked_per_obj={}, obj_id_to_tracker_score_frame_wise=defaultdict(dict),
                              suppressed_obj_ids=defaultdict(set), unmatched_frame_inds=defaultdict(list),
                              overlap_pair_to_frame_inds=defaultdict(list))
    for i in range(people):
        s.output_dict_per_obj[i] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        s.mask_inputs_per_obj[i], s.point_inputs_per_obj[i], s.frames_tracked_per_obj[i] = {}, {}, {}
    return s


def reads(store, frame, maskmem, pointers, max_cond):
    """What the library reads on `frame`: a copy of _select_closest_cond_frames, _gather_memory_frame_outputs and
    _get_object_pointers of modeling_sam3_tracker_video.py 5.27.1 (forward, evaluation), noting every value."""
    cond, tracked = store["cond_frame_outputs"], store["non_cond_frame_outputs"]
    if max_cond == -1 or len(cond) <= max_cond:
        chosen, others = cond, {}
    else:
        chosen = {max(t for t in cond if t < frame): None}
        rest = sorted((t for t in cond if t not in chosen), key=lambda x: abs(x - frame))[:max_cond - 1]
        chosen = {t: cond[t] for t in [*chosen, *rest]}
        others = {t: v for t, v in cond.items() if t not in chosen}
    got = [("cond", t, out["maskmem_features"], out["maskmem_pos_enc"]) for t, out in chosen.items()]
    for back in range(maskmem - 1, 0, -1):
        out = tracked.get(frame - back, others.get(frame - back))
        if out is not None:
            got.append(("memory", back, out["maskmem_features"], out["maskmem_pos_enc"]))
    got += [("pointer", t, out["object_pointer"]) for t, out in cond.items() if t <= frame]
    for back in range(1, pointers):
        out = tracked.get(frame - back)
        if out is not None:
            got.append(("pointer", back, out["object_pointer"]))
    return got


def test_forget_never_drops_something_that_is_read():
    for max_cond in (4, -1, 1):
        for maskmem, pointers in ((7, 16), (3, 5), (7, 4)):
            full, small, sizes = fake_session(), fake_session(), []
            for frame in range(120):
                for i in range(2):
                    fresh = frame == 3 * i or frame % 16 == 0 and frame > 3 * i or frame in (50, 51, 52, 53, 54)
                    if frame > 3 * i:
                        a, b = (reads(s.output_dict_per_obj[i], frame, maskmem, pointers, max_cond) for s in (full, small))
                        assert a == b, (frame, i)
                    if frame >= 3 * i:
                        for s in (full, small):
                            s.output_dict_per_obj[i]["cond_frame_outputs" if fresh else "non_cond_frame_outputs"][frame] \
                                = {k: f"{k} {i} {frame}" for k in FULL}
                            s.mask_inputs_per_obj[i][frame] = s.frames_tracked_per_obj[i][frame] = 1
                E.forget(small, frame, maskmem, pointers, max_cond)
                sizes.append(sum(k.startswith("maskmem") for o in small.output_dict_per_obj.values()
                                 for d in o.values() for out in d.values() for k in out))
                assert not any(small.mask_inputs_per_obj[i] or small.frames_tracked_per_obj[i] for i in range(2))
            assert list(small.mask_inputs_per_obj) == [0, 1]                        # remove_object needs the outer keys
            if max_cond > 0:
                assert max(sizes) <= 2 * 2 * (maskmem - 1 + max_cond)               # flat, whatever the length
            kept = {k for o in small.output_dict_per_obj.values() for d in o.values() for out in d.values() for k in out}
            assert kept <= {"object_pointer", "maskmem_features", "maskmem_pos_enc"}


def test_forget_copies_only_kept_slices():
    s, copied = fake_session(1), []
    s.output_dict_per_obj[0]["cond_frame_outputs"][0] = {k: k for k in FULL}
    for frame in range(3):
        E.forget(s, frame, 7, 16, 4, own=lambda x: copied.append(x) or x)
    assert copied == ["maskmem_features", "maskmem_pos_enc"]


def test_trim_notes():
    s = fake_session()
    s.unmatched_frame_inds[1], s.overlap_pair_to_frame_inds[(1, 2)] = list(range(20)), [1, 2]
    s.suppressed_obj_ids[4].add(1)
    E.trim_notes(s, 8, 8)
    assert s.unmatched_frame_inds[1] == list(range(12, 20)) and s.overlap_pair_to_frame_inds[(1, 2)] == [1, 2]
    assert not s.suppressed_obj_ids and s.suppressed_obj_ids[7] == set() and s.obj_id_to_tracker_score_frame_wise[7] == {}


# ---------------------------------------------------------------- messages
def test_messages():
    class GatedRepoError(Exception):
        pass

    class OutOfMemoryError(RuntimeError):
        pass

    wrapped = OSError("You are trying to access a gated repo.")
    wrapped.__cause__ = GatedRepoError("403")
    without, with_token = E.explain(wrapped, "facebook/sam3"), E.explain(wrapped, "facebook/sam3", True)
    assert "no Hugging Face token" in without and "HF_TOKEN" in without and "facebook/sam3" in without
    assert "may not use" in with_token and "Read" in with_token
    assert "did not accept" in E.explain(OSError("401 Client Error: Invalid user token."), "a/b")
    assert "internet" in E.explain(OSError("We couldn't connect to 'https://huggingface.co' to load the files"), "a/b")
    assert "pip install" in E.explain(ModuleNotFoundError("No module named 'transformers'"))
    assert "pip install" in E.explain(AttributeError("module transformers has no attribute Sam3VideoModel"))
    assert "memory" in E.explain(OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert "KeyError: 'x'" in E.explain(KeyError("x")) and "Unexpected" in E.explain(ValueError())
    assert E.is_out_of_memory(RuntimeError("CUDA error: out of memory")) and not E.is_out_of_memory(ValueError("memory"))
    a, b = ValueError("a"), ValueError("b")
    a.__cause__, b.__cause__ = b, a
    assert len(E._chain(a)) == 2                                                    # a loop does not hang


# ---------------------------------------------------------------- current tracker
def test_native_times():
    assert E.native_times("0.5,K__\n0.7,___\n0.6,___\n", .5, 3, 25).round(3).tolist() == [0, .1, .2]     # B-frames
    assert E.native_times("0.0,KD_\n0.5,K__\n0.6,___\n0.7,___,\n", 0, 3, 25).tolist() == [.5, .6, .7]    # not shown
    assert E.native_times("0.5,K__\nN/A,___\n", 0, 3, 10).round(3).tolist() == [0, .1, .2]                # cannot fit


def test_cut_window():
    times = np.array([0, .04, .08, .5, .54, 1.0, 1.04, 1.08])                       # uneven rate
    tracks = pd.DataFrame([dict(frame=f, t=f / 25, stable_id=i, x1=f, y1=1, x2=f + 10, y2=20, conf=.5, nose_x=f + 5,
                                nose_y=2, nose_conf=.9, l_wrist_x=1) for f in range(8) for i in (2, 1) if (f, i) != (3, 1)])
    out = E.cut_window(tracks, times, (2, 1), .5, 1.1, 10)
    assert out.columns.tolist() == E.COLUMNS + ["nose_x", "nose_y", "nose_conf"]
    assert out[out.id == 2].t.tolist() == [.5, .6, .7, .8, .9, 1.0] and out[out.id == 2].frame.tolist() == list(range(6))
    assert (out[out.id == 2].x1 / 2).tolist() == [3, 4, 4, 4, 4, 5] and out.nose_x[0] == 16 and out.area.isna().all()
    assert out[out.id == 1].frame.tolist() == [1, 2, 3, 4, 5]
    assert len(E.cut_window(tracks, times, (1, 1), 5, 6, 10)) == 0
    # a part that reaches the end of a 2 second video: rows as long as there is a picture, and none after it
    for native, fps, last in ((5, 10, 1.9), (5, 25, 1.96), (30, 10, 1.9), (30, 3, 1.667)):
        even = np.arange(2 * native) / native
        still = pd.DataFrame(dict(frame=range(len(even)), stable_id=1, x1=0, y1=0, x2=9, y2=9, conf=.5))
        assert E.cut_window(still, even, (1, 1), 1, 9, fps).t.tolist()[-1] == last, (native, fps)
    empty = pd.read_csv(__import__("io").StringIO(",".join(tracks.columns) + "\n"))
    assert E.cut_window(empty, times, (1, 1), 0, 1, 10).columns.tolist()[:9] == E.COLUMNS


def small_video(folder, seconds=2, fps=10):
    path = Path(folder) / "class 1.mp4"
    E.video_io.write_video(path, (np.full((120, 160, 3), 40, np.uint8) for _ in range(int(seconds * fps))), fps)
    return path, E.video_io.probe(path)


def test_current_tracker_runs_once(code=0):
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp)
        fake = Path(tmp) / "python_stand_in"
        fake.write_text(f"""#!{sys.executable}
import os, sys
out = sys.argv[sys.argv.index('--out') + 1]
assert '--no-vlm' in sys.argv and 'GEMINI_API_KEY' not in os.environ and 'DISPLAY' not in os.environ
open(os.path.join(out, 'calls'), 'a').write('x')
n = 20 if '--max-seconds' not in sys.argv else int(sys.argv[sys.argv.index('--max-seconds') + 1]) * 10
print('[progress] frame 10 t=1.0s'); print(f'[render] frame {{n}} t=2.0s')
if '--fail' in sys.argv: sys.exit('it broke')
with open(os.path.join(out, 'class 1_tracks.csv'), 'w') as f:
    f.write('frame,t,stable_id,x1,y1,x2,y2,conf\\n')
    for k in range(n if n == 20 else n - 2): f.write(f'{{k}},{{k / 10}},1,{{k}},0,50,50,0.9\\n')
""")
        fake.chmod(0o755)
        engine, steps = E.CurrentTracker(Path(tmp) / "out", python=str(fake)), []
        a = engine.run(video, info, 0, 1, 10, on_progress=lambda *x: steps.append(x))
        b = engine.run(video, info, 1, 2, 5)
        assert (Path(tmp) / "out" / "calls").read_text() == "x" and steps == [(10, 40), (40, 40)]
        assert a.table.x1.tolist() == list(range(10)) and b.table.x1.tolist() == [10, 12, 14, 16, 18]
        assert a.stats["frames"] == 20 and a.labels == {} and a.stats["peak_gpu_gb"] is None
        # only the first second is done, with nobody at its end: the speed must count these 10 pictures, not all 20
        first = E.CurrentTracker(Path(tmp) / "out", ["--max-seconds", 1], str(fake)).run(video, info, 0, 1, 10)
        assert first.stats["frames"] == 10 and len(first.table) == 8
        broken = E.CurrentTracker(Path(tmp) / "out", ["--fail"], str(fake))
        assert "it broke" in raises(E.EngineError, lambda: broken.run(video, info, 0, 1))


# ---------------------------------------------------------------- order of the steps, with stand-ins for torch
class Tensor(np.ndarray):
    """numpy with the few torch names engines.py uses. It proves nothing about torch itself."""
    device = "cpu"

    def float(self): return self.astype(np.float32)
    def to(self, *_): return self
    def cpu(self): return self
    def numpy(self): return np.asarray(self)
    def sigmoid(self): return 1 / (1 + np.exp(-self))
    def clamp(self, min): return np.maximum(self, min)
    def flatten(self, start=0): return self.reshape(*self.shape[:start], -1)
    def isfinite(self): return np.isfinite(self)


def tensor(x, dtype=None):
    return np.asarray(x, dtype).view(Tensor)


class OutOfMemoryError(RuntimeError):
    pass


class Dtype:
    def __init__(self, name): self.name = name
    def __repr__(self): return f"torch.{self.name}"


def fake_torch():
    def interpolate(x, size, mode, align_corners):
        ys, xs = (np.arange(n) * m // n for n, m in zip(size, x.shape[2:]))
        return x[:, :, ys][:, :, :, xs]

    t = types.ModuleType("torch")
    t.float16, t.float32, t.bfloat16, t.bool = Dtype("float16"), Dtype("float32"), Dtype("bfloat16"), bool
    t.device = lambda name: types.SimpleNamespace(type=str(name).split(":")[0])
    t.cuda = types.SimpleNamespace(is_available=lambda: False)
    t.inference_mode = contextlib.nullcontext
    t.cat, t.clone, t.isfinite = (lambda xs: np.concatenate(xs).view(Tensor)), np.copy, np.isfinite
    t.nonzero = lambda x: tensor(np.argwhere(x))
    t.from_numpy, t.zeros = tensor, lambda shape, dtype=None, device=None: tensor(np.zeros(shape), dtype)
    t.nn = types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=interpolate))
    return t


@contextlib.contextmanager
def stand_ins(transformers):
    transformers.__version__ = E.TRANSFORMERS
    old = {n: sys.modules.get(n) for n in ("torch", "transformers")}
    sys.modules.update(torch=fake_torch(), transformers=transformers)
    try:
        yield
    finally:
        for n, m in old.items():
            sys.modules.pop(n) if m is None else sys.modules.__setitem__(n, m)


class Model:
    dtypes = []

    @classmethod
    def from_pretrained(cls, model_id, dtype=None, config=None):
        cls.dtypes.append((dtype, getattr(config, "image_size", None)))
        self = cls()
        self.side = getattr(config, "image_size", None)
        return self

    def to(self, device): return self
    def eval(self): return self


class Processor:
    from_pretrained = classmethod(lambda cls, model_id: cls())

    def __call__(self, images, size, device, return_tensors):
        assert size["height"] == size["width"] and images.dtype == np.uint8
        return types.SimpleNamespace(pixel_values=tensor(np.zeros((1, 3, 2, 2))))

    def init_video_session(self, inference_device, dtype):
        s = fake_session(0)
        s.obj_ids, s.cache, s.removed_obj_ids = [], object(), set()
        return s

    def add_text_prompt(self, session, text): session.prompt = text

    def add_inputs_to_inference_session(self, inference_session, frame_idx, obj_ids, input_boxes, original_size):
        inference_session.box, inference_session.size = input_boxes[0][0], original_size
        fake = fake_session(1)
        for name in ("output_dict_per_obj", "mask_inputs_per_obj", "point_inputs_per_obj", "frames_tracked_per_obj"):
            setattr(inference_session, name, getattr(fake, name))


def overflows(broken):
    """Does the loaded model give NaN? `broken` models do so in float16. The library then answers 'cannot be seen': the
    score stays NaN, but NaN > 0 is false, so the mask becomes a clean -1024 (end of _single_frame_forward, 5.27.1)."""
    return broken and Model.dtypes[-1][0].name == "float16"


def sam21_stand_in(show, fail=None, broken=False):
    """show(box, frame) -> is this person visible. Every person is the box they were started from."""
    class Sam2VideoModel(Model):
        num_maskmem, asked = 7, []
        config = types.SimpleNamespace(max_object_pointers_in_encoder=16, max_cond_frame_num=-1)

        def __call__(self, inference_session, frame_idx):
            s = inference_session
            assert list(s.processed_frames) == [frame_idx] and len(s.processed_frames) > 10 ** 6
            if fail and len(Model.dtypes) == 1 and frame_idx == 3:                  # only the first model that is loaded
                raise fail
            self.asked.append((id(s.cache), frame_idx))
            h, w = s.size
            x1, y1, x2, y2 = (np.array(s.box) * np.tile([256 / w, 256 / h], 2)).round().astype(int)
            mask = np.where(rect(256, 256, x1, y1, x2, y2) & show(s.box, frame_idx), 5., -1024.)
            store = s.output_dict_per_obj[0]
            store["non_cond_frame_outputs" if store["cond_frame_outputs"] else "cond_frame_outputs"][frame_idx] = \
                {k: 1 for k in FULL}
            bad = overflows(broken)
            return types.SimpleNamespace(pred_masks=tensor(mask * 0 - 1024 if bad else mask)[None, None],
                                         object_score_logits=tensor([[np.nan if bad else 4.]]))

    Model.dtypes.clear()
    t = types.ModuleType("transformers")
    t.Sam2VideoModel, t.Sam2VideoProcessor = Sam2VideoModel, type("P", (Processor,), {})
    part = types.SimpleNamespace
    t.Sam2VideoConfig = part(from_pretrained=lambda _: part(prompt_encoder_config=part(), vision_config=part(
        backbone_config=part())))
    return t


def test_sam21_steps():
    a, b, late = [10, 10, 40, 100], [60, 10, 90, 100], [110, 20, 150, 110]

    def detector(rgb):
        frame = len(calls) * 10
        calls.append(rgb.shape)
        return np.array([[*a, .9], [*b, .8], [12, 12, 38, 50, .7]] + ([[*late, .5]] if frame >= 10 else []))

    calls, steps = [], []
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp, 4)
        lib = sam21_stand_in(lambda box, frame: box != b or not 5 <= frame < 15)    # b is covered for a second
        with stand_ins(lib):
            engine = E.Sam21Engine("cpu", detector=detector)
            r = engine.run(video, info, 0, 3.5, 10, on_progress=lambda *x: steps.append(x))
            engine.close()
            assert engine.model is None
    assert calls == [(120, 160, 3)] * 4 and steps[-1] == (35, 35) and len(steps) == 35
    assert sorted(r.table.id.unique()) == [1, 2, 3]                                  # the third box is on a's body
    per = r.table.groupby("id").frame.agg(["min", "max", "count"])
    assert per.loc[1].tolist() == [0, 34, 35] and per.loc[2].tolist() == [0, 34, 25]  # covered for 10 frames, same number
    assert per.loc[3].tolist() == [20, 34, 15]                                       # needed the checks at 1 s and 2 s
    assert np.allclose(r.table.iloc[0][["x1", "y1", "x2", "y2"]].astype(float), a, atol=1)
    assert list(r.labels) == [0, 1, 2, 3]
    assert set(np.unique(r.labels[3])) == {0, 1, 2, 3} and set(np.unique(r.labels[1])) == {0, 1}
    assert len({c for c, _ in lib.Sam2VideoModel.asked}) == 1                        # one shared picture cache
    assert r.stats["frames"] == 35 and r.stats["notes"] == [] and r.stats["dtype"] == "float32"


def test_retry_with_smaller_pictures():
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp, 1)
        box = np.array([[10, 10, 40, 100, .9]])
        lib = sam21_stand_in(lambda *_: True, OutOfMemoryError("CUDA out of memory"))
        with stand_ins(lib):
            engine = E.Sam21Engine("cpu", detector=lambda rgb: box)
            r = engine.run(video, info, 0, 1)
            again = engine.run(video, info, 0, 1)
            assert str(Model.dtypes) == "[(torch.float32, None), (torch.float32, 768)]"     # stays small afterwards
        for x in (r, again):
            assert len(x.table) == 10 and len(x.stats["notes"]) == 1 and "768" in x.stats["notes"][0]
        with stand_ins(sam21_stand_in(lambda *_: True, E._BadNumbers("nan"))):
            r = E.Sam21Engine("cpu", "float16", detector=lambda rgb: box).run(video, info, 0, 1)
            assert str(Model.dtypes) == "[(torch.float16, None), (torch.float32, None)]" and r.stats["dtype"] == "float32"
            assert len(r.table) == 10 and "exact one" in r.stats["notes"][0]
        with stand_ins(sam21_stand_in(lambda *_: True, KeyError("odd"))):
            engine = E.Sam21Engine("cpu", detector=lambda rgb: box)
            assert "odd" in raises(E.EngineError, lambda: engine.run(video, info, 0, 1)) and engine.model is None
            assert "T4 GPU" in raises(E.EngineError, lambda: E.Sam21Engine().run(video, info, 0, 1))


def sam3_stand_in(script, broken=False):
    """script(frame) -> (new ids, removed ids). Copies the order of steps of Sam3VideoModel._det_track_one_frame,
    both faults included. Person i is a block at column 40 * i."""
    class Sam3VideoModel(Model):
        hotstart_delay, hotstart_unmatch_thresh, hotstart_dup_thresh = 4, 8, 8
        tracker_model = types.SimpleNamespace(num_maskmem=7, config=types.SimpleNamespace(
            max_object_pointers_in_encoder=16, max_cond_frame_num=4))
        memory_of_7 = []

        def mask(self, i): return tensor(np.where(rect(288, 288, 40 * i, 10, 40 * i + 30, 200), 5., -5.))

        def run_tracker_propagation(self, inference_session, frame_idx, reverse):
            s = inference_session
            for store in s.output_dict_per_obj.values():
                store["non_cond_frame_outputs"][frame_idx] = {**{k: "clean" for k in FULL}}
            masks, scores = tensor([self.mask(i) for i in s.obj_ids]), tensor([float(i) for i in s.obj_ids])
            if overflows(broken):
                masks, scores = masks * 0 - 1024, scores * np.nan
            return masks.reshape(-1, 288, 288), scores

        def _tracker_add_new_objects(self, inference_session, frame_idx, new_obj_ids):
            s = inference_session
            for store in s.output_dict_per_obj.values():
                store["non_cond_frame_outputs"][frame_idx] = {k: "raw" for k in FULL}
            for i in new_obj_ids:
                s.obj_ids.append(i)
                n = len(s.output_dict_per_obj)
                s.output_dict_per_obj[n] = {"cond_frame_outputs": {frame_idx: {k: "new" for k in FULL}},
                                            "non_cond_frame_outputs": {}}

        def build_outputs(self, inference_session, masks, new):
            out = {i: m[None] for i, m in zip(inference_session.obj_ids, masks)}
            return {**out, **{i: self.mask(i)[None] for i in new}}

        def __call__(self, inference_session, frame_idx):
            s, (new, gone) = inference_session, script(frame_idx)
            assert list(s.processed_frames) == [frame_idx] and s.prompt == "person"
            masks, _ = self.run_tracker_propagation(inference_session=s, frame_idx=frame_idx, reverse=False)
            if new:
                self._tracker_add_new_objects(inference_session=s, frame_idx=frame_idx, new_obj_ids=new)
            for i in gone:
                n = s.obj_ids.index(i)
                s.obj_ids = [x for x in s.obj_ids if x != i]
                stores = [v for k, v in s.output_dict_per_obj.items() if k != n]
                s.output_dict_per_obj = dict(enumerate(stores))
                s.removed_obj_ids = s.removed_obj_ids | {i}
            self.memory_of_7.append([v["non_cond_frame_outputs"].get(7, {}).get("maskmem_features")
                                     for v in s.output_dict_per_obj.values()])
            out = self.build_outputs(inference_session=s, masks=masks, new=new)
            return types.SimpleNamespace(obj_id_to_mask=out, obj_id_to_score={i: .75 for i in out},
                                         removed_obj_ids=s.removed_obj_ids)

    t = types.ModuleType("transformers")
    t.Sam3VideoModel, t.Sam3VideoProcessor = Sam3VideoModel, type("P", (Processor,), {})
    module = sys.modules[__name__]
    module._get_connected_components_with_padding = lambda m: (None, np.full(m.shape, m.shape[2] * m.shape[3] + 1))
    return t


def test_sam3_steps():
    # 0, 1, 2 at the start; 1 is a double and is taken back on frame 3; 3 comes in on frame 7
    lib = sam3_stand_in(lambda f: ([0, 1, 2] if f == 0 else [3] if f == 7 else [], [1] if f == 3 else []))
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp, 3)
        with stand_ins(lib):
            r = E.Sam3Engine("cpu", "float32").run(video, info, 0, 2.5, 10)
            assert sys.modules[__name__].nms_masks is E._nms_masks
    table = r.table
    assert table.groupby("id").frame.agg(["min", "count"]).values.tolist() == [[0, 25], [0, 25], [7, 18]]
    # number 2 is the library's person 2: never the picture of the removed person 1, also not on frame 3
    left = {i: 40 * p / 288 * 160 for i, p in ((1, 0), (2, 2), (3, 3))}
    assert all(abs(x - left[i]) <= 1 for i, x in zip(table.id, table.x1)), table
    s = table.set_index(["id", "frame"]).score
    assert s[2, 0] == .75 and np.isclose(s[2, 3], 1 / (1 + np.exp(-2)), atol=1e-3) and s[3, 7] == .75
    assert lib.Sam3VideoModel.memory_of_7[7] == ["clean", "clean", None]             # adding 3 left the others alone
    assert len(r.stats["notes"]) == 2 and "kernels" in r.stats["notes"][0] and "took back 1" in r.stats["notes"][1]


def test_broken_scores_are_not_taken_for_nobody():
    """The masks look fine then, so without a look at the scores SAM 2.1 would say that nobody is there, and SAM 3
    would give everybody a new number on every frame."""
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp, 1)
        with stand_ins(sam21_stand_in(lambda *_: True, broken=True)):
            box = np.array([[10, 10, 40, 100, .9]])
            two = E.Sam21Engine("cpu", "float16", detector=lambda rgb: box).run(video, info, 0, 1)
        Model.dtypes.clear()
        with stand_ins(sam3_stand_in(lambda f: ([0] if f == 0 else [], []), broken=True)):
            three = E.Sam3Engine("cpu", "float16").run(video, info, 0, 1)
    for r in (two, three):
        assert r.stats["dtype"] == "float32" and any("exact one" in n for n in r.stats["notes"])
        assert len(r.table) == 10 and r.table.id.unique().tolist() == [1]


def test_nms_replacement():
    with stand_ins(types.ModuleType("transformers")):
        block = lambda *b: np.where(rect(20, 20, *b), 1., -1.)
        masks = tensor([block(0, 0, 10, 10), block(1, 0, 11, 10), block(12, 0, 20, 10), block(0, 0, 10, 10)])
        keep = E._nms_masks(tensor([.6, .9, .7, .3]), masks, .5, .1)
        assert keep.tolist() == [False, True, True, False]
        assert E._nms_masks(tensor([.1, .2, .3, .3]), masks, .5, .1).tolist() == [False] * 4
        raises(E._BadNumbers, lambda: E._nms_masks(tensor([np.nan, .2, .3, .3]), masks, .5, .1))


def test_detect_people():
    with tempfile.TemporaryDirectory() as tmp:
        video, info = small_video(tmp)
        d = E.detect_people(video, info, 3, detector=lambda rgb: np.array([[1, 2, 30, 40, .5]]))
        assert d.columns.tolist() == ["t", "x1", "y1", "x2", "y2", "score"] and len(d) == 6 and d.t[1] == .333
        assert E.detect_people(video, info, 3, detector=lambda rgb: np.zeros((0, 5))).empty


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok ", name)
    print(f"{len(tests)} tests passed")
