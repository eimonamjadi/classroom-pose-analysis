#!/usr/bin/env python3
"""Tests for sam_tracker (video_io, camera, moments, table, score, report). Needs numpy, pandas, pillow and ffmpeg.

  python3 tests/test_sam_tracker.py            # all tests
  python3 tests/test_sam_tracker.py score      # only tests with "score" in their name
"""
import atexit
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sam_tracker import camera, moments, report, table, video_io  # noqa: E402
from sam_tracker.score import hungarian, score, tidy_text  # noqa: E402
from sam_tracker.table import Labels, load_labels, load_table, merge_duplicates, save_labels, save_table  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="sam_tracker_test_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


# ------------------------------------------------------------------ helpers: marked people and track tables
def person_box(x, y, s=40.0, w=2.5, h=3.5):
    """Box of a seated person whose head (size s) has its middle at x, y."""
    return [x - w * s / 2, y - s / 2, x + w * s / 2, y - s / 2 + h * s]


def marks(rows):
    return pd.DataFrame(rows, columns=["t", "person", "x", "y", "state"])


def tracks(rows):
    """rows: (t, id, box)"""
    return pd.DataFrame([(t, i, *b) for t, i, b in rows], columns=["t", "id", "x1", "y1", "x2", "y2"])


SEAT = {"P1": (200, 200), "P2": (500, 200), "P3": (800, 200), "P4": (1100, 200)}


def seated(numbers, dt=0.0):
    """numbers = {person: [number or None at mark 0, 1, ...]}: people far apart, who keep their seats."""
    n = len(next(iter(numbers.values())))
    truth = marks([(t, p, *SEAT[p], "visible") for t in range(n) for p in numbers])
    return truth, tracks([(t + dt, k, person_box(*SEAT[p])) for p, ks in numbers.items() for t, k in enumerate(ks) if k])


def check(result, **expected):
    o = result["overall"] if "overall" in result else result
    wrong = {k: (o[k], v) for k, v in expected.items() if o[k] != v and not (v is not None and o[k] is not None and
                                                                             abs(o[k] - v) < 6e-5)}
    assert not wrong, f"(got, expected): {wrong}\n{json.dumps(result, indent=1, default=str)[:3000]}"


# ------------------------------------------------------------------ score: answers worked out by hand
def test_hungarian_against_brute_force():
    rng = np.random.default_rng(0)
    for k in range(600):
        n, m = rng.integers(1, 7, 2)
        c = rng.random((n, m)) if k % 3 else rng.integers(-3, 4, (n, m)).astype(float)       # also with ties
        if k % 5 == 0:
            c[rng.random((n, m)) < 0.4] = 1e3
        got = hungarian(c)
        assert len(got) == min(n, m) and len({i for i, _ in got}) == len({j for _, j in got}) == len(got)
        a = c if n <= m else c.T
        best = min(sum(a[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(a.shape[1]), a.shape[0]))
        assert abs(sum(c[i, j] for i, j in got) - best) < 1e-9, (c, got, best)
    assert hungarian(np.zeros((0, 3))) == [] and hungarian(np.zeros((3, 0))) == []


def test_score_perfect():
    r = score(*seated({"P1": [1] * 10, "P2": [2] * 10, "P3": [3] * 10}))
    check(r, people=3, numbers_used=3, extra_numbers=0, swaps=0, new_number=0, takes_other=0, idf1=1.0, seconds_visible=30,
          seconds_visible_without_number=0, double_boxes=0, numbers_on_nobody=0)
    assert r["windows"][0]["per_person"][0]["runs"] == [dict(number=1, start=0.0, end=9.0, marks=10, what="")]


def test_score_one_person_three_numbers():
    # right marks with one number each: 4 of P1 + 10 of P2 = 14 of 20 marks and 20 boxes: 2*14/40
    r = score(*seated({"P1": [1] * 4 + [5] * 3 + [9] * 3, "P2": [2] * 10}))
    check(r, people=2, numbers_used=4, extra_numbers=2, swaps=2, new_number=2, takes_other=0, idf1=0.7)
    # three numbers of one mark each at the end are three new numbers, not "flickers"
    check(score(*seated({"P1": [1] * 4 + [5, 6, 7]})), extra_numbers=3, new_number=3, takes_other=0)


def test_score_clean_swap():
    r = score(*seated({"P1": [1] * 5 + [2] * 5, "P2": [2] * 5 + [1] * 5, "P3": [3] * 10}))
    check(r, people=3, numbers_used=3, extra_numbers=0, swaps=2, new_number=0, takes_other=2, idf1=40 / 60)
    # trading back counts again
    check(score(*seated({"P1": [1] * 3 + [2] * 3 + [1] * 3, "P2": [2] * 3 + [1] * 3 + [2] * 3})), swaps=4, idf1=24 / 36)


def test_score_swap_of_one_mark():
    r = score(*seated({"P1": [1] * 5 + [2] + [1] * 4, "P2": [2] * 5 + [1] + [2] * 4}))
    check(r, extra_numbers=0, swaps=0, own_number_back=0, idf1=0.9)
    # a new number for one mark in between: one number too many, but the person did not change for good
    check(score(*seated({"P1": [1, 1, 7, 1, 1]})), extra_numbers=1, swaps=0)
    # also at the very start or end, where nothing comes before or after
    check(score(*seated({"P1": [2] + [1] * 6, "P2": [1] + [2] * 6})), swaps=0, extra_numbers=0)
    check(score(*seated({"P1": [1] * 6 + [2], "P2": [2] * 6 + [1]})), swaps=0, extra_numbers=0)


def test_score_number_moves_to_somebody_without_a_number():
    # P1 leaves, number 1 goes to P2, who had none so far
    r = score(*seated({"P1": [1] * 4 + [None] * 4, "P2": [None] * 4 + [1] * 4}))
    check(r, swaps=1, takes_other=1, extra_numbers=0, seconds_visible_without_number=8)
    # own old number back, nobody else ever had it: told, but not a wrong change
    check(score(*seated({"P1": [1] * 3 + [7] * 3 + [1] * 3})), new_number=1, takes_other=0, own_number_back=1, extra_numbers=1)


def test_score_double_box():
    truth, pred = seated({"P1": [1] * 10, "P2": [2] * 10})
    x, y = SEAT["P1"]
    for w, h in ((2.4, 3.4), (2.5, 3.5), (2.2, 2.0)):          # nearly the same, the same, upper body only
        extra = tracks([(t, 7, person_box(x, y, w=w, h=h)) for t in range(10)])
        r = score(truth, pd.concat([pred, extra]))
        check(r, numbers_used=3, extra_numbers=0, swaps=0, double_boxes=1, double_box_seconds=10, numbers_on_nobody=0, idf1=0.8)


def test_score_double_box_that_takes_over():
    # 1 and 7 both sit on P1 and wobble; the better one alternates, but P1 did not change number five times
    rng = np.random.default_rng(1)
    truth, _ = seated({"P1": [1] * 10})
    x, y = SEAT["P1"]
    both = [(t, k, person_box(x + rng.normal(0, 6), y + rng.normal(0, 3))) for t in range(10) for k in (1, 7)]
    check(score(truth, tracks(both)), extra_numbers=0, swaps=0, double_boxes=1, idf1=20 / 30)
    # 1 ends half way and 7 was there all the time: 7 is the number of P1, and 1 the double. 10 of 10 marks, 15 boxes
    check(score(truth, tracks([b for b in both if b[1] == 7 or b[0] < 5])), extra_numbers=0, swaps=0, double_boxes=1,
          double_box_seconds=5, idf1=20 / 25)
    # 1 until mark 6, 7 from mark 3: one change, whatever the boxes do in between
    check(score(truth, tracks([b for b in both if (b[0] >= 3 if b[1] == 7 else b[0] <= 6)])), extra_numbers=1, new_number=1,
          swaps=1, double_boxes=1, double_box_seconds=4, idf1=14 / 24)


def test_score_poster():
    truth, pred = seated({"P1": [1] * 10, "P2": [2] * 10})
    poster = tracks([(t, 50, person_box(950, 180)) for t in range(10)])
    check(score(truth, pd.concat([pred, poster])), numbers_used=3, extra_numbers=0, numbers_on_nobody=1, swaps=0, idf1=40 / 50)
    # P1 walks past the poster at mark 5, and has no number of their own just then
    truth.loc[(truth.person == "P1") & (truth.t == 5), ["x", "y"]] = (950, 180)
    r = score(truth, pd.concat([pred[~((pred.id == 1) & (pred.t == 5))], poster]))
    check(r, extra_numbers=0, numbers_on_nobody=1, swaps=0, seconds_visible_without_number=1, idf1=2 * 19 / (20 + 29))


def test_score_number_slides_onto_a_chair():
    """The number leaves the person for a chair and stays there, and the person gets a new one: P1 had two numbers,
    however short the first one was."""
    for first, n in ((1, 12), (2, 30), (5, 60), (4, 12)):
        truth, pred = seated({"P1": [1] * first + [9] * (n - first), "P2": [2] * n})
        chair = tracks([(t, 1, person_box(950, 180)) for t in range(first, n)])
        check(score(truth, pd.concat([pred, chair])), extra_numbers=1, new_number=1, swaps=1, takes_other=0,
              seconds_visible_without_number=0, numbers_on_nobody=0, seconds_on_nobody=n - first)


def test_score_crowded_rows():
    """35 people in 5 rows whose boxes overlap, some with an arm up. It is known here who has which number: in some
    rooms neighbours trade numbers, in others people have no number for 3 marks. Boxes only, so it cannot be perfect."""
    planted = found = invented = wrong = 0
    for seed in range(24):
        rng, trade = np.random.default_rng(seed), seed % 2
        people = [(960 + (c - 3 + 0.5 * (r % 2)) * 126 * 0.8 ** r, 800 - 420 * (1 - 0.8 ** r), 70 * 0.8 ** r)
                  for r in range(5) for c in range(7)]
        numbers = {k: [k + 1] * 12 for k in range(35)}
        for a in rng.choice([k for k in range(0, 34, 2) if k % 7 < 6], 3, replace=False) if trade else ():
            numbers[a][6:], numbers[a + 1][6:] = numbers[a + 1][6:], numbers[a][6:]
            planted += 2
        for a in () if trade else rng.choice(35, 10, replace=False):
            t = int(rng.integers(1, 9))
            numbers[a][t:t + 3] = [None] * 3
        shape = [(rng.uniform(2, 3.2), rng.uniform(2, 3.4), rng.choice([0, 0, 0, 0, 0, 1]) * rng.uniform(0.5, 1.2),
                  rng.normal(0, 0.15)) for _ in people]
        truth, rows = [], []
        for t in range(12):
            for k, (x, y, s) in enumerate(people):
                x, (w, h, arm, side) = x + 0.15 * s * np.sin(t + k), shape[k]
                truth.append((t, f"P{k + 1}", *(np.array([x, y]) + rng.normal(0, 0.12 * s, 2)), "visible"))
                if numbers[k][t]:
                    rows.append((t, numbers[k][t], [x + (side - w / 2) * s, y - (0.6 + arm) * s, x + (side + w / 2) * s,
                                                    y + (h - 0.6) * s]))
        o = score(marks(truth), tracks(rows))["overall"]
        found, invented = found + trade * o["swaps"], invented + (1 - trade) * o["swaps"]
        right = 35 * 12 - (6 * 6 if trade else 10 * 3)
        wrong += abs(o["idf1"] - 2 * right / (35 * 12 + len(rows))) > 0.006
    assert planted == 72 and abs(found - planted) <= 2 and invented <= 6 and wrong <= 4, (planted, found, invented, wrong)


def test_score_hidden_and_away():
    truth, pred = seated({"P1": [1] * 10, "P2": [2] * 10})
    hid = (truth.person == "P1") & truth.t.between(4, 6)
    truth.loc[hid, "state"] = "hidden"
    want = dict(people=2, extra_numbers=0, swaps=0, idf1=1.0, seconds_visible=17, seconds_visible_without_number=0,
                numbers_on_nobody=0, double_boxes=0)
    gone = (pred.id == 1) & pred.t.between(4, 6)
    check(score(truth, pred), **want)                  # the tracker keeps the number on the hidden person
    check(score(truth, pred[~gone]), **want)           # or drops it for a while: both fine
    late = pred.copy()
    late.loc[(late.id == 1) & (late.t > 6), "id"] = 8          # but a new number afterwards is counted
    check(score(truth, late[~gone]), extra_numbers=1, new_number=1, idf1=2 * (4 + 10) / 34)
    truth.loc[hid, ["x", "y"]] = np.nan
    truth.loc[hid, "state"] = "away"
    check(score(truth, pred[~gone]), **want)
    # hidden all the time: not one of the people seen
    truth, pred = seated({"P1": [1] * 5, "P2": [2] * 5})
    truth.loc[truth.person == "P1", "state"] = "hidden"
    check(score(truth, pred), people=1, extra_numbers=0, numbers_on_nobody=0, idf1=1.0)
    # number 1 stays with hidden P1, who sits right behind P2; for one mark P2 has no number and 1 fits P2 as well
    truth.loc[truth.person == "P1", ["x", "y"]] = (SEAT["P2"][0] + 15, SEAT["P2"][1])
    pred.loc[pred.id == 1, ["x1", "y1", "x2", "y2"]] = person_box(SEAT["P2"][0] + 15, SEAT["P2"][1])
    check(score(truth, pred[~((pred.id == 2) & (pred.t == 2))]), extra_numbers=0, swaps=0, seconds_visible_without_number=1)


def test_score_hidden_person_does_not_take_a_number_away():
    # P1 is hidden right behind P2; the box of number 2 fits the guessed place of P1 even a bit better
    truth = marks([(t, p, x, 200, s) for t in range(6) for p, x, s in (("P1", 500, "hidden"), ("P2", 515, "visible"))])
    check(score(truth, tracks([(t, 2, person_box(500, 200)) for t in range(6)])), people=1, idf1=1.0,
          seconds_visible_without_number=0)


def test_score_overlapping_boxes():
    # P2 sits far behind P1: small, and P2's head is inside P1's big box
    near, far = (600, 200, 120), (640, 330, 30)
    truth = marks([(t, p, x, y, "visible") for t in range(10) for p, (x, y, _) in (("P1", near), ("P2", far))])
    pred = tracks([(t, k, person_box(*b)) for t in range(10) for k, b in ((1, near), (2, far))])
    check(score(truth, pred), people=2, extra_numbers=0, swaps=0, double_boxes=0, idf1=1.0)
    # number 2 is lost for three marks: P2 has no number then; number 1 stays with P1
    r = score(truth, pred[~((pred.id == 2) & pred.t.between(4, 6))])
    check(r, extra_numbers=0, swaps=0, seconds_visible_without_number=3, idf1=2 * 17 / (20 + 17))
    # two people of the same size side by side, each head inside both boxes; then the numbers trade places
    a, b = (600, 200, 60), (640, 215, 60)
    truth = marks([(t, p, x, y, "visible") for t in range(10) for p, (x, y, _) in (("P1", a), ("P2", b))])
    for swap_at, n in ((99, 0), (5, 2)):
        pred = tracks([(t, k if t < swap_at else 3 - k, person_box(*c)) for t in range(10) for k, c in ((1, a), (2, b))])
        check(score(truth, pred), swaps=n, takes_other=n, extra_numbers=0, double_boxes=0)


def test_score_leaning_person_and_box_shapes():
    # head in the top corner (leaning), standing body, head-and-shoulders only, tiny and large people
    x, y = 500, 300
    for s in (8, 40, 200):
        for box in ([x - 2.2 * s, y - 0.6 * s, x + 0.5 * s, y + 3 * s], [x - 1.3 * s, y - 0.5 * s, x + 1.3 * s, y + 7 * s],
                    [x - 0.9 * s, y - 0.6 * s, x + 0.9 * s, y + 1.2 * s], [x - 0.5 * s, y - 0.6 * s, x + 0.5 * s, y + 0.6 * s]):
            r = score(marks([(t, "P1", x, y, "visible") for t in range(4)]), tracks([(t, 1, box) for t in range(4)]))
            check(r, idf1=1.0, numbers_on_nobody=0)
        # feet at the head, or a person next to it: not a match
        for box in (person_box(x, y - 3.4 * s, s), person_box(x + 3 * s, y, s), person_box(x, y + 1.7 * s, s)):
            r = score(marks([(t, "P1", x, y, "visible") for t in range(4)]), tracks([(t, 1, box) for t in range(4)]))
            check(r, idf1=0.0, numbers_on_nobody=1)


def test_score_other_sampling_times():
    numbers = {"P1": [1] * 5 + [2] * 5, "P2": [2] * 5 + [1] * 5}
    truth = seated(numbers)[0]
    for fps, shift in ((2, 0.2), (3, 0.1), (10, 0.03), (12.5, 0.0), (29.97, 0.011)):
        rows = []
        for t in np.arange(0, 10 + 1e-9, 1 / fps) + shift:
            for p, ks in numbers.items():
                rows.append((round(t, 3), ks[min(9, int(t + 0.5))], person_box(*SEAT[p])))
        check(score(truth, tracks(rows)), people=2, extra_numbers=0, swaps=2, idf1=0.5, seconds_visible_without_number=0)
    # the tracker stopped after 4 seconds: nothing is guessed for later marks
    truth, pred = seated({"P1": [1] * 10})
    check(score(truth, pred[pred.t < 4]), seconds_visible_without_number=6, idf1=2 * 4 / (10 + 4))
    # marks every half second count for half a second each
    truth["t"] /= 2
    check(score(truth, pred.assign(t=pred.t / 2)), seconds_visible=5, idf1=1.0)


def test_score_nothing_there():
    truth, pred = seated({"P1": [1] * 10, "P2": [2] * 10})
    for none in (None, pd.DataFrame(), pred[:0], table.empty_table()):
        r = score(truth, none)
        check(r, people=2, numbers_used=0, extra_numbers=0, swaps=0, idf1=0.0, seconds_visible_without_number=20,
              people_without_any_number=2)
        assert "P1: never got a number." in tidy_text(r)
    for none in (None, truth[:0]):
        r = score(none, pred, windows=[(0, 5), (5, 10)])
        check(r, people=0, idf1=None, swaps=0, extra_numbers=0)
        assert "nothing to check" in tidy_text(r)
    check(score(None, None), people=0, idf1=None)


def test_score_windows():
    # the tracker starts afresh at 5 s, so the same people have other numbers there: no swap
    truth, pred = seated({"P1": [1] * 5 + [2] * 5, "P2": [2] * 5 + [1] * 5})
    r = score(truth, pred, windows=[(0, 5), (5, 10)])
    check(r, people=2, numbers_used=4, extra_numbers=0, swaps=0, idf1=1.0, marks=10, seconds_visible=20)
    assert [w["marks"] for w in r["windows"]] == [5, 5]
    check(score(truth, pred, windows=[moments.Moment(0, 10, "", 0)]), swaps=2)
    json.dumps(r)                                       # must be plain numbers


def test_score_unmarked_person():
    truth, pred = seated({"P1": [1] * 10, "P2": [2] * 10})
    # forgotten at mark 5: ignored there, and number 1 is not blamed for sitting on nobody
    check(score(truth[~((truth.person == "P1") & (truth.t == 5))], pred), idf1=1.0, seconds_visible=19, seconds_on_nobody=0)
    # never marked: their number shows up as "on nobody you marked", and is no extra number
    check(score(truth[truth.person == "P2"], pred), people=1, extra_numbers=0, numbers_on_nobody=1, idf1=20 / 30)


def test_score_bad_input():
    truth, pred = seated({"P1": [1] * 4})
    for bad in (truth.drop(columns="state"), truth.assign(state="asleep")):
        try:
            score(bad, pred)
        except ValueError:
            continue
        raise AssertionError("should complain")
    # listed twice, empty boxes, spaces and capitals in the state
    pred = pd.concat([pred, pred, tracks([(0, 4, [5, 5, 5, 5]), (1, 5, [np.nan] * 4)])])
    check(score(truth.assign(state=" Visible"), pred), idf1=1.0, numbers_used=1)


def body_map(shapes, size=(640, 360)):
    """Label map with ellipse bodies and round heads: (number, x, y, head size), later ones in front."""
    yy, xx = np.mgrid[:size[1], :size[0]]
    m = np.zeros((size[1], size[0]), np.uint16)
    for k, x, y, s in shapes:
        m[((xx - x) / (s / 2)) ** 2 + ((yy - y) / (s / 2)) ** 2 <= 1] = k
        m[(((xx - x) / (1.2 * s)) ** 2 + ((yy - y - 1.8 * s) / (1.3 * s)) ** 2 <= 1)] = k
    return m


def test_score_with_label_maps():
    # both people have the same box, so only the pixels can tell who is who. Full size = 3 x map size
    a, b, box = (300, 100, 30), (340, 100, 30), [600, 200, 1400, 700]
    truth = marks([(t, p, 3 * x, 3 * y, "visible") for t in range(8) for p, (x, y, _) in (("P1", a), ("P2", b))])
    pred = tracks([(t, k, box) for t in range(8) for k in (1, 2)])
    for swap_at, n in ((99, 0), (4, 2)):
        maps = {float(t): body_map([(1 if t < swap_at else 2, *a), (2 if t < swap_at else 1, *b)]) for t in range(8)}
        check(score(truth, pred, Labels.from_dict(maps, (1920, 1080))), swaps=n, extra_numbers=0, idf1=0.5 if n else 1.0)
        folder = save_labels(TMP / f"maps{n}", maps, (1920, 1080))
        check(score(truth, pred, folder), swaps=n)
    # the head of P2 is on nobody's pixels, although it is inside the box of number 2: no match
    maps = {float(t): body_map([(1, *a), (2, 500, 100, 30)]) for t in range(8)}
    check(score(truth, pred, maps, full_size=(1920, 1080)), seconds_visible_without_number=8, numbers_on_nobody=1)


def test_score_label_maps_of_another_moment():
    # P1 walks 6 heads per second (a normal walk). The marks are 0.2 s after the maps (a part that starts at 10.8 s): use the boxes then
    at = lambda t: (60 + 180 * abs((t + 0.7) % 5 - 2.5), 100, 30)        # to and fro
    truth = marks([(t, "P1", 3 * at(t)[0], 300, "visible") for t in range(11, 20)])
    pred = tracks([(round(t, 1), 1, person_box(3 * at(t)[0], 300, 90)) for t in np.arange(10.8, 20, 0.1)])
    maps = {round(t, 1): body_map([(1, *at(t))]) for t in np.arange(10.8, 20, 1.0)}
    check(score(truth, pred, maps, full_size=(1920, 1080)), idf1=1.0, seconds_visible_without_number=0)


def test_score_run_classroom_table():
    path = ROOT / "demo" / "tracks_sample_classroom.csv"
    pred = load_table(path)
    assert list(pred.columns[:9]) == table.COLUMNS and "nose_x" in pred and pred.score.notna().all()
    face = [k for k in ("nose", "l_eye", "r_eye")]
    seen = pred[np.logical_and.reduce([pred[f"{k}_conf"] > 0.9 for k in face])]
    seen = seen[seen.frame % 6 == 2]
    truth = marks([(r.t, f"P{r.id}", np.mean([getattr(r, f"{k}_x") for k in face]), np.mean([getattr(r, f"{k}_y") for k in face]),
                    "visible") for r in seen.itertuples()])
    n = truth.person.nunique()
    assert n >= 3
    check(score(truth, pred), people=n, extra_numbers=0, swaps=0, double_boxes=0, seconds_visible_without_number=0)
    half = pred.t.median()
    late = pred.assign(id=np.where((pred.t > half) & pred.id.isin([1, 2]), 3 - pred.id, pred.id))
    check(score(truth, late), extra_numbers=0, swaps=2, takes_other=2)


def test_score_random_classrooms_against_a_simple_count():
    # up to 4 people who sit apart, random numbers in stretches of 2 to 5 marks: compare with a direct count
    rng = np.random.default_rng(3)
    for _ in range(60):
        n, length = int(rng.integers(1, 5)), 14
        numbers = {p: [] for p in list(SEAT)[:n]}
        pool = list(range(1, 8))
        while len(numbers["P1"]) < length:                       # all change at the same time, to keep numbers unique
            pick = rng.choice(pool, n, replace=False)
            for p, k in zip(numbers, pick):
                numbers[p] += [None if rng.random() < 0.15 else int(k)] * int(3 if length - len(numbers["P1"]) < 3 else 3)
        r = score(*seated(numbers))
        new = other = 0
        had = {}
        for t in range(len(numbers["P1"])):
            now = [(p, ks[t]) for p, ks in numbers.items() if ks[t]]
            for p, k in now:
                before = [x for x in numbers[p][:t] if x]
                if (before[-1:] or [None])[0] != k:
                    if had.get(k, set()) - {p}:
                        other += 1
                    elif before and k not in before:
                        new += 1
            for p, k in now:
                had.setdefault(k, set()).add(p)
        used = {k for ks in numbers.values() for k in ks if k}
        got = sum(any(ks) for ks in numbers.values())
        ids = sorted(used) + [0] * n
        best = max((sum(sum(x == k for x in ks) for ks, k in zip(numbers.values(), pick) if k)
                    for pick in itertools.permutations(ids, n)), default=0)
        total = sum(len(ks) for ks in numbers.values()) + sum(1 for ks in numbers.values() for k in ks if k)
        check(r, new_number=new, takes_other=other, swaps=new + other, extra_numbers=max(0, len(used) - got),
              numbers_used=len(used), idf1=2 * best / total)


def test_score_text_and_command_line():
    truth, pred = seated({"P1": [1] * 4 + [5] * 3 + [2] * 3, "P2": [2] * 6 + [None] * 4})
    text = tidy_text(score(truth, pred), "Tracker A")
    assert "P1: number 1, from 4 s number 5 (a new number), from 7 s number 2 (somebody else had it before)." in text, text
    assert "Extra numbers: 1" in text and "\u2014" not in text
    truth.to_csv(TMP / "class_truth.csv", index=False)
    save_table(pred, TMP / "one" / "a.csv")
    save_table(pred, TMP / "two" / "b.csv")
    out = subprocess.run([sys.executable, ROOT / "tools" / "score_ids.py", TMP / "class_truth.csv", TMP / "one" / "a.csv",
                          TMP / "two" / "b.csv", "--windows", "0-5,5-10", "--json", TMP / "s.json"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    saved = json.loads((TMP / "s.json").read_text())
    assert set(saved) == {"a", "b"} and saved["a"]["overall"]["windows"] == 2


# ------------------------------------------------------------------ tables, label maps, two numbers on one person
def test_table_round_trip():
    df = tracks([(0.1 * k, i, person_box(100 * i, 100)) for k in range(5) for i in (3, 1)])
    save_table(df, TMP / "t" / "x.csv")
    back = load_table(TMP / "t" / "x.csv")
    assert list(back.columns) == table.COLUMNS and len(back) == 10 and list(back.frame[:3]) == [0, 0, 1]
    assert np.allclose(back[["x1", "y2"]], table.clean_table(df)[["x1", "y2"]], atol=0.06)
    save_table(None, TMP / "t" / "none.csv")
    assert (TMP / "t" / "none.csv").read_text().strip() == "t,frame,id,x1,y1,x2,y2,score,area" and not len(load_table(TMP / "t" / "none.csv"))
    maps = {12.3: body_map([(1, 100, 100, 30)]), 3600.0: body_map([(40000, 200, 100, 30)])}
    save_labels(TMP / "lab", {0.0: maps[12.3]}, (1280, 720))
    save_labels(TMP / "lab", maps, (1280, 720))
    assert sorted(p.name for p in (TMP / "lab").iterdir()) == ["index.json", "t_000012.300.png", "t_003600.000.png"]
    lab = load_labels(TMP / "lab")
    assert lab.full_size == (1280, 720) and lab.at(3600.0).max() == 40000 and (lab.at(12.3) == maps[12.3]).all()
    assert lab.nearest(12.5) == 12.3 and lab.nearest(13.0) is None and lab.scale(12.3) == (0.5, 0.5)
    assert set(np.unique(lab.renamed({40000: 5}).at(3600.0))) == {0, 5}
    assert load_labels(TMP / "t") is None and load_labels(save_labels(TMP / "lab0", {})) is None


T10 = np.round(np.arange(0, 12, 0.1), 3)


def moving(k, path, **shape):
    """A number that follows path(t) -> (x, y, head size) or None."""
    return [(t, k, person_box(*path(t), **shape)) for t in T10 if path(t)]


def test_merge_two_numbers_on_one_person():
    walk = lambda t: (300 + 40 * t, 200, 40)
    late = lambda t: walk(t) if t >= 3 else None
    for shape in (dict(), dict(w=2.4, h=3.3), dict(w=2.1, h=2.2)):              # the same box, a bit smaller, upper body only
        df, info = merge_duplicates(tracks(moving(4, walk) + moving(9, late, **shape) + moving(5, lambda t: (900, 200, 40))))
        assert info["mapping"] == {9: 4} and set(df.id) == {4, 5} and len(df) == 240, (shape, info)
    # number 4 ends, 9 goes on as the same person: still one number
    df, info = merge_duplicates(tracks(moving(4, lambda t: walk(t) if t < 7 else None) + moving(9, late)))
    assert info["mapping"] == {9: 4} and len(df) == 120 and info["merged"][0]["kept"] == 4
    # three numbers on one person
    assert merge_duplicates(tracks([r for k in (3, 8, 2) for r in moving(k, walk)]))[1]["mapping"] == {8: 2, 3: 2}
    assert merge_duplicates(None)[1]["mapping"] == {} and merge_duplicates(tracks(moving(1, walk)))[1]["mapping"] == {}


def test_merge_keeps_people_apart():
    here = lambda t: (500, 300, 60)
    cases = dict(
        # walks up, stands exactly behind for 4 seconds, walks on
        behind=lambda t: (500 + 150 * (t - 4), 300, 55) if t < 4 else (500, 298, 55) if t < 8 else (500 + 150 * (t - 8), 300, 55),
        # the same, but this number is only there while they stand together and one second after
        appears=lambda t: None if t < 4 or t > 9.2 else (500, 298, 55) if t < 7.8 else (500 + 200 * (t - 7.8), 300, 55),
        # a teacher bends over the student the whole time: the boxes are nested, the heads are not in one place
        teacher=lambda t: (520, 215, 62),
        # a small person far behind, inside the big box the whole time
        far=lambda t: (540, 380, 20))
    for name, path in cases.items():
        shape = dict(w=3.2, h=5.5) if name == "teacher" else {}
        df = tracks(moving(1, here) + moving(2, path, **shape))
        got, info = merge_duplicates(df)
        assert not info["mapping"] and len(got) == len(df), (name, info)


def test_merge_with_label_maps():
    size, here = (1920, 1080), (500, 300, 60)
    small = lambda x, y, s: (x / 3, y / 3, s / 3)
    looks = np.arange(0, 12, 1.0)

    def run(other, picture, shape={}, area=None):
        df = tracks(moving(1, lambda t: here) + moving(2, lambda t: other, **shape))
        if area:
            df["area"] = df["id"].map(area)
        return merge_duplicates(df, {t: picture for t in looks}, size)[1]["mapping"]
    # nearly the same mask twice: number 2 was painted last and covers number 1 completely
    assert run(here, body_map([(2, *small(*here))])) == {2: 1}
    assert run(here, body_map([(1, *small(*here))])) == {2: 1}
    # number 2 is only the upper body, painted over number 1. The full mask size shows that they lie on each other
    full = body_map([(1, *small(*here))])
    top = full.copy()
    top[:120][top[:120] > 0] = 2
    area = {1: float((full > 0).sum() * 9), 2: float((top == 2).sum() * 9)}
    assert run(here, top, dict(w=2.4, h=1.6), area) == {2: 1}
    # a far person with the head at the same place in the box, but two bodies with their own pixels
    far = (505, 290, 25)
    two = body_map([(1, *small(*here)), (2, *small(*far))])
    assert run(far, two) == {}
    assert run(far, two, area={1: float((two == 1).sum() * 9), 2: float((two == 2).sum() * 9)}) == {}
    # two students of the same size, one directly behind the other with only a rim showing, all the time
    behind = (512, 292, 60)
    rim = body_map([(2, *small(*behind)), (1, *small(*here))])
    assert run(behind, rim, area={1: float((rim == 1).sum() * 9), 2: float((rim == 2).sum() * 9)}) == {}


# ------------------------------------------------------------------ video in and out
def coded(k, w=640, h=360):
    """A picture that carries its own number k as black and white bars, with a red corner at the top left."""
    img = np.full((h, w, 3), 90, np.uint8)
    for b in range(12):
        img[20:h - 20, b * w // 12 + 4:(b + 1) * w // 12 - 4] = 230 if k >> b & 1 else 20
    img[:14, :w // 4] = (255, 0, 0)
    return img


def decode(img, turned=0):
    img = np.rot90(img, turned)
    h, w = img.shape[:2]
    assert img[2, w // 16, 0] > 150 and img[2, w // 16, 1] < 90, "the picture is upside down or mirrored"
    return sum(int(img[h // 2, int((b + 0.5) * w / 12)].mean() > 128) << b for b in range(12))


def clip(name, *args, source=None):
    path = TMP / name
    if not (TMP / "code.mp4").exists():
        video_io.write_video(TMP / "code.mp4", (coded(k) for k in range(300)), 30)
    if not path.exists():
        ffmpeg(*(args[0] if isinstance(args[0], list) else []), "-i", source or TMP / "code.mp4",
               *(args[1:] if isinstance(args[0], list) else args), path)
    return path


def own_frames(path, turned=0):
    """Every stored picture with its time, read in the plainest way."""
    i = video_io.probe(path)
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
                          path], capture_output=True, text=True, check=True).stdout
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vsync", "0", "-vf", f"scale={i.width}:{i.height}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    pics = np.frombuffer(raw, np.uint8).reshape(-1, i.height, i.width, 3)
    pts = np.sort([float(x.strip(",")) for x in out.split()])
    assert len(pts) == len(pics)
    return pts, [decode(x, turned) for x in pics]


def test_video_times_and_shapes():
    x264 = ["-c:v", "libx264", "-preset", "veryfast"]
    clips = dict(plain=(clip("code.mp4", "-c", "copy"), (640, 360), 0),
                 phone=(clip("rot.mp4", ["-display_rotation:v:0", "90"], "-c", "copy"), (360, 640), 3),
                 phone2=(clip("rot2.mp4", ["-display_rotation:v:0", "180"], "-c", "copy"), (640, 360), 2),
                 variable=(clip("vfr.mp4", "-vf", "select='lt(mod(n,120),60)+not(mod(n,7))'", "-vsync", "vfr", *x264), (640, 360), 0),
                 slow=(clip("fps10.mp4", "-r", "10", *x264), (640, 360), 0),
                 odd=(clip("odd.mp4", "-vf", "scale=641:361", *x264, "-pix_fmt", "yuv444p"), (641, 361), 0),
                 wide_pixels=(clip("sar.mp4", "-vf", "scale=480:360,setsar=4/3", *x264), (640, 360), 0),
                 ntsc=(clip("ntsc.mkv", "-r", "30000/1001", *x264), (640, 360), 0),
                 web=(clip("web.webm", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "2M"), (640, 360), 0))
    rng = np.random.default_rng(0)
    for name, (path, size, turned) in clips.items():
        info = video_io.probe(path)
        assert (info.width, info.height) == size and abs(info.duration - 10) < 0.5, (name, info)
        pts, code = own_frames(path, turned)
        for fps in (0.5, 1, 3, 10, 12.5, 30):
            # never ask right at a border between two pictures, where rounding of stored times decides
            t0 = round(float(rng.uniform(0, 6)), 2) + 0.0071
            got = [(t, decode(img, turned)) for t, img in video_io.iter_frames(path, t0, t0 + 3, fps)]
            want = [code[max(0, np.searchsorted(pts, t, "right") - 1)] for t, _ in got]
            close = [np.abs(pts - t).min() < 0.004 for t, _ in got]
            assert len(got) == int(np.ceil(min(3, info.duration - t0) * fps - 1e-6)), (name, fps, len(got))
            assert np.allclose([t for t, _ in got], t0 + np.arange(len(got)) / fps)
            assert all(g[1] == w or c for g, w, c in zip(got, want, close)), (name, t0, fps, got, want)
    assert clips["wide_pixels"][0] and video_io.probe(clips["wide_pixels"][0]).stored_width == 480
    # past the end, all of it, smaller pictures
    path = TMP / "code.mp4"
    assert 9 <= len(list(video_io.iter_frames(path, 9, 99, 10))) <= 10 and not list(video_io.iter_frames(path, 50, 60, 10))
    img = video_io.read_frame(path, 4.0, max_side=160)
    assert img.shape == (90, 160, 3) and decode(img) == 120 and video_io.read_frame(path, 99) is None
    img[0, 0] = 0                                        # pictures can be drawn on


def test_video_camcorder_files():
    """.mts and .mpg: time stamps do not start at 0, the sound starts before the picture, and there may be 8 seconds
    between two full pictures. A part in the middle must show the same moment as reading from the start."""
    clip("code.mp4", "-c", "copy")
    sound = ["-f", "lavfi", "-i", "sine=duration=11", "-map", "0:v", "-map", "1:a"]
    for name, args in (("cam.mts", ["-g", 30, "-c:v", "libx264", "-c:a", "ac3"]), ("cam2.mts", ["-g", 250, "-c:v", "libx264"]),
                       ("cam3.mts", ["-g", 15, "-c:v", "libx264", "-output_ts_offset", 1300]),      # the camera split a long file
                       ("cam.mpg", ["-g", 12, "-c:v", "mpeg2video", "-q:v", 4])):
        ffmpeg("-i", TMP / "code.mp4", *sound, *args, TMP / name)
        assert video_io.probe(TMP / name).start > 0.4
        for t0 in (0.0, 1.0, 5.02, 8.5):
            got = [(t, decode(img)) for t, img in video_io.iter_frames(TMP / name, t0, t0 + 1.2, 2.5)]
            assert len(got) == 3 and all(abs(k - 30 * t) <= 1.5 for t, k in got), (name, t0, got)


def test_video_without_length_and_bad_files():
    web = clip("web.webm", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "2M")
    with open(TMP / "nolength.webm", "wb") as f:       # written to a pipe, as a browser does: no length in the file
        f.write(subprocess.run(["ffmpeg", "-v", "error", "-i", web, "-c", "copy", "-f", "webm", "-"], capture_output=True, check=True).stdout)
    info = video_io.probe(TMP / "nolength.webm")
    assert abs(info.duration - 10) < 0.1 and abs(info.fps - 30) < 0.5, info
    (TMP / "bad.mp4").write_bytes(b"not a video")
    for path, kind in ((TMP / "bad.mp4", ValueError), (TMP / "nothing.mp4", FileNotFoundError)):
        try:
            video_io.probe(path)
        except kind:
            continue
        raise AssertionError("should complain")
    try:
        video_io.write_video(TMP / "empty.mp4", iter([]), 10)
        raise AssertionError("should complain")
    except ValueError:
        pass


def test_video_write_odd_size_and_stop_early():
    video_io.write_video(TMP / "o.mp4", (coded(k, 641, 361) for k in range(20)), 12.5, (641, 361))
    info = video_io.probe(TMP / "o.mp4")
    assert (info.width, info.height, info.fps) == (642, 362, 12.5) and abs(info.duration - 1.6) < 0.01
    assert [decode(img) for _, img in video_io.iter_frames(TMP / "o.mp4")] == list(range(20))
    before = subprocess.run(["pgrep", "-c", "-f", str(TMP)], capture_output=True, text=True).stdout
    for _ in range(3):
        next(video_io.iter_frames(clip("code.mp4", "-c", "copy"), 0, 9, 30))         # reader dropped half way: ffmpeg must stop too
    after = subprocess.run(["pgrep", "-c", "-f", str(TMP)], capture_output=True, text=True).stdout
    assert before == after, (before, after)


# ------------------------------------------------------------------ camera
def room_video(name, move=lambda t: (0, 0), walker=None, dark=lambda t: 1.0, seconds=14, fps=10, w=640, h=360):
    """A drawn room seen by a camera whose view shifts by move(t) pixels; walker(t) = box of somebody close by."""
    rng = np.random.default_rng(5)
    H, W = h + 240, w + 480
    room = np.asarray(Image.fromarray(rng.uniform(60, 200, (H // 40, W // 40)).astype(np.uint8)).resize((W, H))).astype(float)
    for _ in range(110):
        x, y, a, b = rng.integers(0, W), rng.integers(0, H), rng.integers(8, 90), rng.integers(8, 60)
        room[y:y + b, x:x + a] = rng.uniform(20, 240)
    cloth = np.kron(rng.uniform(30, 220, (60, 60)), np.ones((12, 12)))

    def frames():
        for k in range(int(seconds * fps)):
            t = k / fps
            dx, dy = (int(round(v)) for v in move(t))
            img = room[120 - dy:120 - dy + h, 240 - dx:240 - dx + w].copy()
            if walker and walker(t):
                x1, y1, x2, y2 = (int(v) for v in walker(t))
                a, b = max(0, x1), min(w, x2)
                if b > a:
                    img[max(0, y1):y2, a:b] = cloth[:y2 - max(0, y1), a - x1:b - x1]
            img = img * dark(t) + rng.normal(0, 3, img.shape)
            yield np.repeat(img.clip(0, 255).astype(np.uint8)[..., None], 3, 2)
    return video_io.write_video(TMP / name, frames(), fps)


def test_camera():
    big = lambda t: (-420 + 90 * t, 20, 90 * t, 360)                            # 420 of 640 pixels wide, walks past
    cases = dict(still=(False, {}), somebody_close_by=(False, dict(walker=big)),
                 lights_go_down=(False, dict(dark=lambda t: 1.0 if t < 7 else 0.35)),
                 pan=(True, dict(move=lambda t: (-9 * t, 0))), fast_pan=(True, dict(move=lambda t: (-17 * t, 0), walker=big)),
                 bump=(True, dict(move=lambda t: (0, 0) if t < 8 else (18, -9))),
                 jolt=(True, dict(move=lambda t: (25 * np.sin((t - 6) * 4), 0) if 6 < t < 6.8 else (0, 0))),
                 hand=(True, dict(move=lambda t: (12 * np.sin(1.3 * t) + 5 * np.sin(4 * t), 8 * np.sin(1.1 * t + 1)), walker=big)))
    for name, (moving, args) in cases.items():
        path = room_video(f"cam_{name}.mp4", **args)
        r = camera.camera_motion(path, video_io.probe(path))
        assert r["moving"] == moving and not r["view_changed"], (name, {k: v for k, v in r.items() if k != "per_time"})
        if name == "bump":
            assert abs(r["max_shift_frac"] - np.hypot(18, 9) / 640) < 0.002 and "about 8 s" in r["note"], r["note"]
        if name == "pan":
            ends = [r["per_time"][k]["dx_frac"] for k in (0, -1)]
            assert abs(ends[0] - ends[1] - 9 * 13.75 / 640) < 0.01, ends
        json.dumps(r)
    cut = [img for n in ("still", "pan") for _, img in video_io.iter_frames(TMP / f"cam_{n}.mp4", 0, 7, 5)]
    video_io.write_video(TMP / "cut.mp4", [img if k < 35 else img[::-1, ::-1] for k, img in enumerate(cut)], 5)
    r = camera.camera_motion(TMP / "cut.mp4", video_io.probe(TMP / "cut.mp4"))
    assert r["moving"] and r["view_changed"] and "around 7 s" in r["note"], r["note"]
    ffmpeg("-i", TMP / "cam_still.mp4", "-vf", "zoompan=z='1+0.1*on/140':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=640x360:fps=10",
           TMP / "zoom.mp4")
    r = camera.camera_motion(TMP / "zoom.mp4", video_io.probe(TMP / "zoom.mp4"))
    assert r["moving"] and "bumped" not in r["note"], r["note"]            # a slow zoom is not a bump
    blank = video_io.write_video(TMP / "blank.mp4", [np.full((90, 160, 3), 99, np.uint8)] * 30, 10)
    assert not camera.camera_motion(blank, video_io.probe(blank))["moving"]


# ------------------------------------------------------------------ hard moments
def lesson(seconds, seats, events=(), hz=3.0, scale=1.0, miss=0.03, seed=0):
    """Boxes of a drawn lesson. events: (kind, start, who, other): lean = who leans across to the far side of other;
    hide = somebody stands in front of who for 3 s; group = six people walk to one table for 10 s."""
    rng, rows = np.random.default_rng(seed), []
    pos = [(150 + 230 * (k % 7), 200 + 150 * (k // 7)) for k in range(seats)]
    for t in np.arange(0, seconds, 1 / hz):
        for k, (x, y) in enumerate(pos):
            s = 45 + 6 * (k // 7)
            for kind, t0, who, other in events:
                if kind == "lean" and who == k and 0 <= t - t0 < 4:
                    x += (pos[other][0] - x + 1.0 * s) * np.sin(np.pi * (t - t0) / 4)
                if kind == "hide" and 0 <= t - t0 < 3 and who == k:
                    rows.append((t, x - 60, y - 60, x + 60, y + 260, 0.9))
                    x = None
                    break
                if kind == "group" and 0 <= t - t0 < 10 and k < 6:
                    f = min(1.0, (t - t0) / 2, (t0 + 10 - t) / 2)
                    x, y = x + f * (700 + 45 * k - x), y + f * (450 - y)
            if x is None or rng.random() < miss:
                continue
            j = rng.normal(0, 0.03 * s, 4)
            rows.append((t, x - s + j[0], y + j[1], x + s + j[2], y + 2.4 * s + j[3], rng.uniform(0.5, 0.95)))
    d = pd.DataFrame(rows, columns=["t", "x1", "y1", "x2", "y2", "score"])
    d[["x1", "y1", "x2", "y2"]] *= scale
    return d


def good_windows(ms, duration, length=12.0):
    spans = sorted((m.t0, m.t1) for m in ms)
    assert all(0 <= a < b <= duration + 1e-6 for a, b in spans) and all(b <= c + 1e-6 for (_, b), (c, _) in zip(spans, spans[1:]))
    assert all(abs(m.t1 - m.t0 - length) < 1e-6 for m in ms) and all(m.reason and "—" not in m.reason for m in ms)


def test_moments_finds_planted_events():
    events = [("lean", 60, 8, 9), ("hide", 200, 10, 0), ("hide", 202, 12, 0), ("group", 330, 0, 0)]
    for seats, hz, scale, seed in ((28, 3, 1, 0), (28, 2, 0.3, 1), (15, 5, 2.0, 2)):
        ms = moments.hard_moments(lesson(480, seats, events, hz, scale, seed=seed), 480, n=3)
        good_windows(ms, 480)
        assert len(ms) == 4 and "calm" in ms[-1].reason, ms
        for t in (62, 202.5, 335):                      # each in the inner part of one of the hard windows
            assert any(m.t0 + 1 <= t <= m.t1 - 1 for m in ms[:3]), (t, seats, hz, ms)
        assert not any(ms[-1].t0 < b and a < ms[-1].t1 for a, b in ((60, 64), (200, 205), (330, 340))), ms


def test_moments_any_length():
    d = lesson(40, 10, [("lean", 20, 2, 3)])
    for duration, most in ((4, 1), (12, 1), (14.9, 1), (20, 1), (26, 2), (40, 3)):
        ms = moments.hard_moments(d[d.t < duration], duration)
        assert 1 <= len(ms) <= most, (duration, ms)
        good_windows(ms, duration, duration if duration <= 15 else 12)
    for none in (None, d[:0]):
        good_windows(moments.hard_moments(none, 300), 300)
        assert len(moments.hard_moments(none, 300)) == 5 and len(moments.hard_moments(none, 5)) == 1
    one = d[(d.x1 < 200) & (d.y1 < 300)]                                         # one person who sits still
    ms = moments.hard_moments(one, 40)
    assert len(ms) <= 2 and "One person in view" in ms[0].reason, ms
    assert len(moments.hard_moments(d, 40, include_calm=False, n=1)) == 1
    good_windows(moments.hard_moments(d.drop(columns="score"), 40), 40)
    assert len(moments.hard_moments(lesson(300, 6)[["t", "x1", "y1", "x2", "y2", "score"]].iloc[:30], 300)) >= 1


# ------------------------------------------------------------------ pictures
def test_report():
    path = room_video("report.mp4", seconds=6)
    def person(k, t):
        return person_box(40 + 88 * (k % 7) + 3 * t, 40 + 60 * (k // 7), 16)
    rows = [(round(t, 3), k + 1, person(k, t)) for t in np.arange(0, 6, 0.1) for k in range(35)]
    rows += [(3.4, 99, person(3, 3.4)), (3.5, 99, person(3, 3.5))]             # lives only between two looks
    df = tracks(rows)
    files = report.strips(path, df, TMP / "s.jpg", title="Test")
    assert [f.name for f in files] == ["s.jpg", "s_2.jpg", "s_3.jpg"] and all(f.stat().st_size > 2e4 for f in files)
    again = report.strips(path, df[df.id < 5], TMP / "s.jpg", every=0.05)       # fewer pages: old ones are removed
    assert len(again) == 3 and sorted(TMP.glob("s*.jpg")) == sorted(again)
    assert len(report.strips(path, None, TMP / "s.jpg")) == 1
    maps = {round(t, 3): body_map([(k + 1, *(np.array(person(k, t)[:2]) + (20, 8)), 16) for k in range(35)]) for t in np.arange(0.9, 3.1, 0.1)}
    for m, name in ((None, "a"), (maps, "b"), ({1.0: maps[1.0], 2.0: maps[2.0]}, "c"), (lambda t: None, "d")):
        out = report.overlay_video(path, df, m, TMP / f"{name}.mp4", t0=1, t1=3)
        i = video_io.probe(out)
        assert (i.width, i.height, i.fps) == (640, 360, 10) and abs(i.duration - 2) < 0.01, i
    assert abs(video_io.probe(report.overlay_video(path, None, None, TMP / "e.mp4", max_side=320)).duration - 6) < 0.2


def test_report_back_rows():
    """Rows of very small people (a lecture hall): a number stays with its own person and hides nobody's head."""
    heads = [(200 + 14 * (row % 2) + 34 * k, 200 + 44 * row, 17) for row in range(3) for k in range(12)]    # x, y, width in a 1280x720 picture
    rows = tracks([(0.0, n + 1, person_box(x, y, s)) for n, (x, y, s) in enumerate(heads)])
    where, tag = [], report._tag
    try:
        report._tag = lambda *a, **k: where.append((int(a[3]), tag(*a, **k))) or where[-1][1]
        report._draw_people(np.zeros((720, 1280, 3), np.uint8), rows, None, 1.0)
    finally:
        report._tag = tag
    covered = np.zeros((720, 1280), bool)
    for n, (x1, y1, x2, y2) in where:
        x, y, s = heads[n - 1]
        assert abs((x1 + x2) / 2 - x) < s / 2 and y - 2.5 * s < (y1 + y2) / 2 < y, (n, (x1, y1, x2, y2), (x, y))
        covered[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = True
    hidden = [n + 1 for n, (x, y, s) in enumerate(heads) if covered[int(y - s / 2):int(y + s / 2), int(x - s / 2):int(x + s / 2)].mean() > 0.4]
    assert len(where) == 36 and not hidden, hidden


def main():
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
