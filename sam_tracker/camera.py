"""Is the camera fixed or moving? Compares the background of many moments of the video with one reference picture.

Small tiles of each picture are compared with the same tiles of the reference. A person covers some tiles, and those
fit nowhere; background tiles all agree on one movement (shift, turn or zoom of the whole picture). So people who walk
around, even close to the camera, are not mistaken for a moving camera.
"""
from __future__ import annotations

import numpy as np

from .video_io import clock, iter_frames

SIDE, TILE, HOP = 384, 64, 32      # picture size used for the comparison; tile size and spacing, in its pixels
GOOD_PEAK = 0.20                   # how clearly a tile must match (1 = perfect, unrelated tiles give about 0.1)
NEAR = 1.5                         # tiles agree when their movements differ by less than this many pixels
AGREE_STILL, AGREE_MOVED = 0.2, 0.45   # share of the tiles that must agree to believe "same place" / "moved"
AGREE_CHAIN = 0.6                  # the same for a step from the previous sample instead of the reference
MOVED = 0.01                       # background shift, as a share of the picture width, that counts as "camera moved"
FULL_READ_STEP = 3.0               # seconds between samples up to which the whole video is decoded; above that only
#                                    the full pictures stored every few seconds are read (30 times faster)

_win = np.hanning(TILE + 1)[:TILE]
_win = np.outer(_win, _win).astype(np.float32)
_f = np.hypot(np.fft.fftfreq(TILE)[:, None], np.fft.rfftfreq(TILE)[None])
_band = np.where(_f > 0, np.exp(-(_f / 0.18) ** 2), 0)      # ignore brightness (0) and the finest detail (noise)
_band_sum = np.fft.irfft2(_band, (TILE, TILE)).max()


def _cut(img, corners):
    t = np.stack([img[y:y + TILE, x:x + TILE] for x, y in corners]).astype(np.float32)
    t = (t - t.mean((1, 2), keepdims=True)) * _win
    return t.std((1, 2)), np.fft.rfft2(t)


def _peak(cross):
    """Position (sub-pixel) and height of the best match for every tile."""
    mag = np.abs(cross)
    c = np.fft.irfft2(cross / np.maximum(mag, 1e-6) * _band, (TILE, TILE)) / _band_sum
    k = c.reshape(len(c), -1).argmax(1)
    i, y, x = np.arange(len(c)), k // TILE, k % TILE
    top = c[i, y, x]

    def sub(a, b):      # peak of the parabola through three neighbours
        d = a - 2 * top + b
        return np.where(d < -1e-9, 0.5 * (a - b) / np.minimum(d, -1e-9), 0)
    dx = x + sub(c[i, y, x - 1], c[i, y, (x + 1) % TILE])
    dy = y + sub(c[i, y - 1, x], c[i, (y + 1) % TILE, x])
    return (dx + TILE / 2) % TILE - TILE / 2 + 1j * ((dy + TILE / 2) % TILE - TILE / 2), top


def _coarse_shift(a, b) -> complex:
    """Rough shift of the whole picture, for movements larger than a tile can show."""
    a, b = (x[::2, ::2].astype(np.float32) for x in (a, b))
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    c = np.conj(np.fft.rfft2((a - a.mean()) * w)) * np.fft.rfft2((b - b.mean()) * w)
    c = np.fft.irfft2(c / np.maximum(np.abs(c), 1e-6), a.shape)
    y, x = np.unravel_index(c.argmax(), c.shape)
    return 2 * complex((x + a.shape[1] // 2) % a.shape[1] - a.shape[1] // 2,
                       (y + a.shape[0] // 2) % a.shape[0] - a.shape[0] // 2)


def _fit(p, d, w):
    """The movement most tiles agree on: d = shift + z * p (complex numbers: z holds turn and zoom)."""
    i, j = np.triu_indices(len(p), 1)
    far = np.abs(p[i] - p[j]) > 1.9 * TILE
    i, j = i[far], j[far]
    z = (d[i] - d[j]) / (p[i] - p[j])
    ok = np.abs(z) < 0.15
    z = np.concatenate([np.zeros(len(p) + 1), z[ok]])
    s = np.concatenate([[0], d, d[i[ok]] - z[len(p) + 1:] * p[i[ok]]])
    inl = np.abs(s[:, None] + z[:, None] * p[None] - d[None]) < NEAR
    votes = inl @ w
    votes[:len(p) + 1] *= 1.05         # when in doubt: no turn or zoom; and "nothing moved" first of all
    votes[0] *= 1.1
    m = inl[votes.argmax()]
    if m.sum() < 3:
        return s[votes.argmax()], 0j, m
    q, ww = p[m], w[m] / w[m].sum()
    qc, dc = (ww * q).sum(), (ww * d[m]).sum()
    var = (ww * np.abs(q - qc) ** 2).sum()
    z1 = (ww * np.conj(q - qc) * (d[m] - dc)).sum() / var if var > TILE ** 2 else 0j
    return dc - z1 * qc, z1, m


def _covered(corners, gx, gy, boxes):
    out, c = np.zeros(len(corners), bool), np.array(corners, float) + (gx, gy)
    for x1, y1, x2, y2 in boxes:
        iw = np.minimum(c[:, 0] + TILE, x2) - np.maximum(c[:, 0], x1)
        ih = np.minimum(c[:, 1] + TILE, y2) - np.maximum(c[:, 1], y1)
        out |= iw.clip(0) * ih.clip(0) > TILE * TILE / 3
    return out


def _match(a, b, hide_a=(), hide_b=()):
    """Movement of the background from picture a to b: (shift, z, share of tiles that agree, tiles with texture).
    hide_a, hide_b: boxes of people; tiles they cover for more than a third are left out."""
    h, w = a.shape
    xs, ys = range(0, w - TILE + 1, HOP), range(0, h - TILE + 1, HOP)
    all_corners, best = [(x, y) for y in ys for x in xs], None
    for guess in dict.fromkeys((0j, _coarse_shift(a, b))):
        gx, gy = int(guess.real), int(guess.imag)
        cor = [(x, y) for x, y in all_corners if 0 <= x + gx <= w - TILE and 0 <= y + gy <= h - TILE]
        if len(cor) < 6:
            continue
        ta, fa = _cut(a, cor)
        tb, fb = _cut(b, [(x + gx, y + gy) for x, y in cor])
        tex = (ta > 1.5) & (tb > 1.5) & ~_covered(cor, 0, 0, hide_a) & ~_covered(cor, gx, gy, hide_b)
        if tex.sum() < 6:
            continue
        d, peak = _peak(np.conj(fa) * fb)
        good = tex & (peak > GOOD_PEAK)
        if good.sum() < 4:
            best = best or (None, 0j, 0.0, int(tex.sum()))
            continue
        p = np.array([complex(x + (TILE - w) / 2, y + (TILE - h) / 2) for x, y in cor])
        s, z, inl = _fit(p[good], d[good] + guess, peak[good].astype(float))
        agree = float(inl.sum() / tex.sum())
        if best is None or agree > best[2] * (1.15 if best[0] is not None else 1):
            best = (s, z, agree, int(tex.sum()))
    return best or (None, 0j, 0.0, 0)


def _believe(m, grid, need_moved=AGREE_MOVED):
    s, z, agree = m[:3]
    return s is not None and agree >= (AGREE_STILL if np.abs(s + z * grid).mean() < 2 * NEAR else need_moved)


def _then(first, second):
    """Two movements after each other."""
    (s1, z1), (s2, z2) = first, second
    return s1 + s2 + z2 * s1, z1 + z2 + z1 * z2


def _sample(path, info, n):
    step = max(0.25, info.duration / n)
    fast = step > FULL_READ_STEP
    for keyframes_only in ([True, False] if fast else [False]):
        got = [(t, im[..., 1].copy()) for t, im in iter_frames(path, 0, None, 1 / step, SIDE, keyframes_only)]
        same = sum(np.array_equal(a[1], b[1]) for a, b in zip(got, got[1:]))
        # some files store hardly any full pictures (browser recordings: only the first), then everything is read
        if not keyframes_only or (same <= 0.3 * len(got) and len(got) > 0.9 * info.duration / step - 1):
            break
    return got, step


def _boxes_at(people, times, scale):
    """People boxes at each time (the nearest within a second), in small-picture pixels."""
    if people is None or not len(people):
        return [()] * len(times)
    d = people.sort_values("t")
    t, box, seen = d["t"].to_numpy(float), d[["x1", "y1", "x2", "y2"]].to_numpy(float) * scale, np.unique(d["t"])
    near = [seen[np.abs(seen - x).argmin()] for x in times]
    return [box[np.searchsorted(t, x):np.searchsorted(t, x, "right")] if abs(x - u) <= 1 else ()
            for x, u in zip(near, times)]


def camera_motion(path, info, n: int = 400, people=None) -> dict:
    """Follows the background over the whole video at up to n moments (at most 4 per second).
    people: optional table of person boxes (t, x1, y1, x2, y2), e.g. from detect_people. They are left out of the
    comparison. This helps when a few people fill the picture in front of a plain wall.

    Returns max_shift_frac and median_shift_frac (how far the background is from where it was in the reference
    picture, as a share of the picture width), moving (True / False), per_time (list of t, shift_frac, dx_frac,
    dy_frac, agree; shift_frac is None when no background could be compared), view_changed (the picture became a
    different view and stayed so), step (seconds between samples: a shake shorter than this can be missed) and
    note (plain words). Memory: n small grey pictures, whatever the length of the video."""
    got, step = _sample(path, info, n)
    T, G = [t for t, _ in got], [g for _, g in got]
    if len(G) < 2:
        return dict(max_shift_frac=0.0, median_shift_frac=0.0, moving=False, per_time=[], view_changed=False,
                    step=step, note="The video is too short to tell whether the camera moves.")
    h, w = G[0].shape
    # reference: of a few pictures, the one that fits best with the others (not one with somebody in front of the lens)
    cand = sorted({round(x) for x in np.linspace(0, len(G) - 1, min(len(G), 7))})
    P = _boxes_at(people, T, w / info.width)
    ref = max(cand, key=lambda i: (sum(_match(G[i], G[j], P[i], P[j])[2] for j in cand if j != i), -i))
    gy, gx = np.mgrid[-1:1:5j, -1:1:5j]
    grid = (gx * w + 1j * gy * h).ravel() / 2
    pos, agree, texture = [None] * len(G), [0.0] * len(G), [0] * len(G)
    pos[ref], agree[ref] = (0j, 0j), 1.0
    for order in (range(ref + 1, len(G)), range(ref - 1, -1, -1)):
        last = ref
        for i in order:
            m = _match(G[ref], G[i], P[ref], P[i])
            agree[i], texture[i] = m[2:]
            if _believe(m, grid):
                pos[i] = m[:2]
            elif last != ref:                    # moved out of the reference picture: go on from the last known one
                m = _match(G[last], G[i], P[last], P[i])
                if _believe(m, grid, AGREE_CHAIN):
                    pos[i], agree[i] = _then(pos[last], m[:2]), m[2]
            if pos[i] is not None:
                last = i
    shift = np.array([np.nan if p is None else np.abs(p[0] + p[1] * grid).mean() / w for p in pos])
    known = ~np.isnan(shift)
    # a different view: the start or the end of the video never fits the reference, although there is something to see
    lost = [not k and tex >= 6 for k, tex in zip(known, texture)]
    ends = [next((k for k, x in enumerate(seq) if not x), len(seq)) for seq in (lost, lost[::-1])]
    view_changed = max(ends) >= max(3, 0.02 * len(G)) or sum(lost) > 0.5 * len(G)
    s = shift[known]
    median, far = float(np.median(s)), int((s > MOVED).sum())
    moving = bool(view_changed or far >= 2 or median > MOVED / 2)
    per_time = [dict(t=round(t, 3), shift_frac=None if np.isnan(x) else round(float(x), 5),
                     dx_frac=None if p is None else round(float(p[0].real) / w, 5),
                     dy_frac=None if p is None else round(float(p[0].imag) / w, 5), agree=round(float(a), 2))
                for t, x, p, a in zip(T, shift, pos, agree)]
    i = np.nonzero(known)[0]
    at = np.array([pos[k][0] for k in i]) / w                  # position of the picture's middle
    if view_changed:
        k = ends[0] if ends[0] > ends[1] else len(G) - ends[1] if ends[1] else lost.index(True)
        note = f"The view is different around {clock(T[min(k, len(T) - 1)])}. Was the camera moved, or did the light change?"
    elif moving:
        k = int(np.abs(np.diff(at)).argmax()) + 1
        rest = np.concatenate([np.abs(x - (np.median(x.real) + 1j * np.median(x.imag))) for x in (at[:k], at[k:])])
        if far >= 2 and np.percentile(rest, 95) < MOVED / 2 and np.abs(np.diff(at)).max() > MOVED / 2:
            note = f"The camera was bumped or moved at about {clock(T[i[k]])}. It stays still before and after that."
        else:
            note = (f"The camera moves. The background shifts by up to {100 * s.max():.0f}% of the picture width "
                    f"(most at {clock(T[int(np.nanargmax(shift))])}).")
    elif known.sum() < 0.3 * len(G):
        note = "Too little of the room is visible behind the people to tell whether the camera moves."
    else:
        note = "The camera stays still."
    return dict(max_shift_frac=round(float(s.max()), 5), median_shift_frac=round(median, 5), moving=moving,
                per_time=per_time, view_changed=bool(view_changed), step=step, note=note)
