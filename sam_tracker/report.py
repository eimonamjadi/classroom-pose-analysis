"""Pictures and videos to check a tracker by eye. Everything is written to the user's own disk."""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .table import BOX, Labels, clean_table, head_size
from .video_io import clock, fit, iter_frames, probe, read_frame, write_video

DARK, GREY, WHITE = (24, 26, 30), (60, 63, 70), (240, 240, 240)
TILE_W, TILE_H = 96, 128          # one picture in the strips
COLS, ROWS = 20, 12               # pictures per row and numbers per page
MAX_COLS = 60                     # most pictures per number over the whole video


def color(number: int) -> tuple[int, int, int]:
    """A fixed bright color per number; neighbors in counting order look different."""
    h = (number * 0.61803399 + 0.08) % 1.0
    s, v = ((0.85, 1.0), (0.55, 1.0), (0.95, 0.75))[(number // 3) % 3]
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, s, v))


def _ink(rgb):
    """Black or white text, whichever reads better on this color."""
    return (0, 0, 0) if 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 130 else (255, 255, 255)


def _tag(draw, x, y, text, rgb, font, taken=()):
    """Colored tag with the number, centered above (x, y). Moves aside when it would cover an earlier tag."""
    x0, y0, x1, y1 = font.getbbox(text)
    w, h, W, H = x1 - x0 + 0.7 * font.size, y1 - y0 + 0.5 * font.size, *draw.im.size
    best = None
    for dx, dy in ((0, 0), (0, -1), (.8, 0), (-.8, 0), (0, 1), (.8, -1), (-.8, -1), (0, -2), (1.6, 0), (-1.6, 0), (0, 2)):
        a = min(max(x - w / 2 + dx * w, 0), W - w)
        b = min(max(y - h + dy * (h + 1), 0), H - h)
        r = (a, b, a + w, b + h)
        cover = sum(max(0, min(r[2], q[2]) - max(r[0], q[0])) * max(0, min(r[3], q[3]) - max(r[1], q[1])) for q in taken)
        if best is None or cover < best[0] - 1:
            best = (cover, r)
        if cover == 0:
            break
    r = best[1]
    draw.rounded_rectangle(r, radius=0.3 * h, fill=rgb, outline=(0, 0, 0))
    draw.text(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2), text, fill=_ink(rgb), font=font, anchor="mm")
    return r


def _draw_people(img, rows, m, k):
    """rows: people at this time; m: label map or None; k: drawn pixels per full-size pixel."""
    h, w = img.shape[:2]
    line, unit = max(2, round(max(h, w) / 640)), max(13, round(max(h, w) / 62))
    if m is not None:
        ys, xs = (np.arange(h) * m.shape[0] // h), (np.arange(w) * m.shape[1] // w)
        big = m[ys][:, xs]
        edge = np.zeros((h, w), bool)
        for d in range(1, line + 1):
            down, right = big[d:] != big[:-d], big[:, d:] != big[:, :-d]
            edge[d:] |= down
            edge[:-d] |= down
            edge[:, d:] |= right
            edge[:, :-d] |= right
        edge &= big > 0
        for i in np.unique(big[big > 0]):
            c, at = np.array(color(int(i))), big == i
            img[at] = (0.78 * img[at] + 0.22 * c).astype(np.uint8)
            img[at & edge] = c
    pic = Image.fromarray(img)
    draw, taken = ImageDraw.Draw(pic), []
    b = rows[BOX].to_numpy(float) * k
    if m is None:
        for i, (x1, y1, x2, y2) in zip(rows["id"], b):
            draw.rounded_rectangle((x1, y1, x2, y2), radius=2 * line, outline=color(int(i)), width=line)
    for n in np.argsort(b[:, 3]):                                    # people in front last, so their tag is on top
        x1, y1, x2, y2 = b[n]
        i, size = int(rows["id"].iloc[n]), head_size(x2 - x1, y2 - y1)
        # smaller tags in the back rows: a tag wider than its person hides the neighbors and ends up over somebody else
        least = max(10, 0.7 * unit) if size < 1.25 * unit else unit
        font = ImageFont.load_default(int(np.clip(0.55 * size, least, 2 * unit)))
        taken.append(_tag(draw, (x1 + x2) / 2, y1 + 0.1 * size, str(i), color(i), font, taken))
    return draw, pic, unit


def overlay_video(video, table, labels_or_masks, out_mp4, t0=None, t1=None, fps=None, max_side=1280, title="") -> Path:
    """The video with a colored number on every person. labels_or_masks: Labels, {time: map} or a function
    time -> map or None. An outline is drawn when there is a map for (nearly) every picture; with only one map per
    second, or None, a box is drawn instead. t0, t1: part of the video (default: where the table has rows)."""
    info, df = probe(video), clean_table(table)
    seen = np.unique(df["t"])
    step = float(np.median(np.diff(seen))) if len(seen) > 1 else 0.1
    t0 = float(seen[0] if len(seen) else 0) if t0 is None else float(t0)
    t1 = float(seen[-1] + step if len(seen) else info.duration) if t1 is None else float(t1)
    fps = float(fps or min(30.0, max(1.0, round(1 / step, 1))))
    maps = None
    if callable(labels_or_masks):
        maps = labels_or_masks
    elif labels_or_masks is not None and len(labels_or_masks):
        lab = labels_or_masks if isinstance(labels_or_masks, Labels) else Labels.from_dict(labels_or_masks, (1, 1))
        inside = lab.times[(lab.times >= t0 - step) & (lab.times <= t1 + step)]
        if len(inside) >= 0.8 * (t1 - t0) * min(fps, 1 / step):
            def maps(t):
                k = lab.nearest(t, 0.6 * max(step, 1 / fps))
                return None if k is None else lab.at(k)
    by_time = dict(list(df.groupby("t")))
    k = max(fit(info.width, info.height, max_side)) / max(info.width, info.height)

    def frames():
        for t, img in iter_frames(video, t0, t1, fps, max_side):
            u = float(seen[np.abs(seen - t).argmin()]) if len(seen) else np.inf
            rows = by_time[u] if abs(u - t) <= 0.6 * max(step, 1 / fps) else df[:0]
            draw, pic, unit = _draw_people(img, rows, maps(t) if maps else None, k)
            text = f"{title}  {clock(t) if t >= 100 else f'{t:.1f} s'}".strip()
            font = ImageFont.load_default(round(1.2 * unit))
            box = draw.textbbox((unit / 2, unit / 2), text, font=font)
            draw.rectangle((0, 0, box[2] + unit / 2, box[3] + unit / 2), fill=(0, 0, 0))
            draw.text((unit / 2, unit / 2), text, fill=WHITE, font=font)
            yield np.asarray(pic)
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    return write_video(out_mp4, frames(), fps)


# ------------------------------------------------------------------ strips
def _crop(img, b, rgb):
    """Head and upper body of one person, with some room around it; the person's box is drawn in."""
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    ch = 1.12 * min(h, 1.7 * w)
    cw = max(1.12 * w, ch * TILE_W / TILE_H)
    ch = cw * TILE_H / TILE_W
    left, top = (x1 + x2 - cw) / 2, y1 - 0.06 * ch
    part = Image.fromarray(img).transform((TILE_W, TILE_H), Image.Transform.EXTENT, (left, top, left + cw, top + ch),
                                          Image.Resampling.BICUBIC, fillcolor=DARK) if cw < 1.5 * TILE_W else \
        _shrink(img, left, top, cw, ch)
    s = TILE_W / cw
    ImageDraw.Draw(part).rectangle([(x1 - left) * s, (y1 - top) * s, (x2 - left) * s, (y2 - top) * s], outline=rgb, width=1)
    return np.asarray(part)


def _shrink(img, left, top, cw, ch):
    pad = Image.new("RGB", (max(1, round(cw)), max(1, round(ch))), DARK)
    x0, y0 = max(0, int(left)), max(0, int(top))
    piece = img[y0:max(y0 + 1, int(top + ch)), x0:max(x0 + 1, int(left + cw))]
    pad.paste(Image.fromarray(piece), (x0 - int(left), y0 - int(top)))
    return pad.resize((TILE_W, TILE_H), Image.Resampling.LANCZOS)


def strips(video, table, out_jpg, every: float = 1.0, title: str = "") -> list[Path]:
    """One row per number, one small picture per `every` seconds. A row in which the person changes is a swap; a
    person who shows up in two rows has two numbers. Many numbers or long videos continue on more pages
    (name_2.jpg, ...); above MAX_COLS pictures per number the time between pictures is made longer. Returns the files."""
    out, df = Path(out_jpg), clean_table(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in out.parent.glob(f"{out.stem}_[0-9]*{out.suffix}"):
        old.unlink()
    font, small, tiny = (ImageFont.load_default(k) for k in (22, 14, 12))
    if not len(df):
        page = Image.new("RGB", (700, 60), DARK)
        ImageDraw.Draw(page).text((12, 18), f"{title}  No numbers in this part.".strip(), fill=WHITE, font=font)
        page.save(out, quality=90)
        return [out]
    seen = np.unique(df["t"])
    step = float(np.median(np.diff(seen))) if len(seen) > 1 else 0.1
    t0, t1 = float(seen[0]), float(seen[-1]) + step
    every = max(float(every), (t1 - t0) / MAX_COLS)
    n = max(1, int(np.ceil((t1 - t0) / every - 1e-6)))
    tiles, by_time = {}, dict(list(df.groupby("t")))
    if every < 8:
        looks = iter_frames(video, t0, t1, 1 / every)
    else:                                     # long video: jump from picture to picture instead of reading all of it
        looks = ((t, img) for t in t0 + every * np.arange(n) if (img := read_frame(video, t)) is not None)
    for c, (t, img) in enumerate(looks):
        u = float(seen[np.abs(seen - t).argmin()])
        for r in (by_time[u].itertuples() if abs(u - t) <= max(step, 0.1) else ()):
            tiles[r.id, c] = _crop(img, (r.x1, r.y1, r.x2, r.y2), color(r.id))
    # numbers that lived too briefly to be there at one of those moments: look once in the middle of their life
    span = df.groupby("id")["t"].agg(["min", "max", "count"])
    for i in [i for i in span.index if not any((i, c) in tiles for c in range(n))]:
        mine = df[df["id"] == i]
        r = mine.iloc[len(mine) // 2]
        img = read_frame(video, r["t"])
        if img is not None:
            tiles[i, min(n - 1, int((r["t"] - t0) / every))] = _crop(img, tuple(r[BOX]), color(i))
    pages, left, head = [], 104, 74
    for c0 in range(0, n, COLS):
        cols = range(c0, min(n, c0 + COLS))
        ids = [i for i in span.index if any((i, c) in tiles for c in cols)]
        for k in range(0, len(ids), ROWS):
            pages.append((cols, ids[k:k + ROWS]))
    files = []
    for p, (cols, ids) in enumerate(pages, 1):
        W, H = max(860, left + len(cols) * (TILE_W + 2)), head + len(ids) * (TILE_H + 4)
        page = Image.new("RGB", (W, H), DARK)
        draw = ImageDraw.Draw(page)
        more = f"  Page {p} of {len(pages)}." if len(pages) > 1 else ""
        text = f"{title}: " * bool(title) + f"{len(span)} number" + "s" * (len(span) != 1) + "." + more
        draw.text((10, 6), text, fill=WHITE, font=font)
        draw.text((10, 34), "One row per number. If the person in a row changes, the numbers were swapped. "
                  "The same person in two rows has two numbers.", fill=(190, 190, 190), font=small)
        for x, c in enumerate(cols):
            at = (left + x * (TILE_W + 2) + TILE_W / 2, head - 10)
            draw.text(at, clock(t0 + c * every), fill=WHITE, font=small, anchor="mm")
        for y, i in enumerate(ids):
            top = head + y * (TILE_H + 4)
            draw.rectangle((0, top, 6, top + TILE_H), fill=color(i))
            _tag(draw, left / 2 + 2, top + 58, str(i), color(i), ImageFont.load_default(30))
            a, b, count = span.loc[i, ["min", "max", "count"]]
            when = f"at {clock(a)}" if b - a < 1 else f"{clock(a)} to {clock(b + step)}".replace(" s to", " to")
            draw.text((left / 2 + 2, top + 76), when, fill=(190, 190, 190), font=small, anchor="mm")
            draw.text((left / 2 + 2, top + 94), f"seen {count * step:.1f} s", fill=(150, 150, 150), font=tiny, anchor="mm")
            for x, c in enumerate(cols):
                at = (left + x * (TILE_W + 2), top)
                if (i, c) in tiles:
                    page.paste(Image.fromarray(tiles[i, c]), at)
                else:
                    draw.rectangle((*at, at[0] + TILE_W - 1, top + TILE_H - 1), fill=(34, 36, 41))
        files.append(out if p == 1 else out.with_name(f"{out.stem}_{p}{out.suffix}"))
        page.save(files[-1], quality=88)
    return files
