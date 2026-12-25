#!/usr/bin/env python3
"""Fit the lighting sliders of RAWs shown through a camera profile to
Lightroom's exports, and write src-tauri/src/color_engine/raw_tones_table.rs.

With the profile (camera_profile.rs) an unedited RAW already looks as it does
in Lightroom, so what a slider does can be fitted tone for tone, and photo for
photo. Lightroom's Whites and Highlights depend on the photo far more than one
table with a strength can follow: Whites +100 lifts a midtone 45 L* where the
photo's brightest tones stop at L* 80, and 7 where they reach white. So these
two have a table per kind of photo (NODES), the engine reading between them:
Whites by the photo's brightest tones (99th percentile key), Highlights by its
mean key. Which measure to use was chosen by leaving each photo out of the fit
in turn (docs/tone-zones.md). Shadows, Blacks and Exposure move alike on every
photo and have one table each.

    uv run --with numpy tools/fit_raw_tones.py FOLDER            seed
    uv run --with numpy tools/fit_raw_tones.py FOLDER RENDERS    correct by what
                                                                 our renders miss

FOLDER/lr and FOLDER/RENDERS hold <photo>_<edit>.jpg (sRGB), Lightroom's and
ours. The offsets are kept in FOLDER/raw_tones.json between corrections.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fit_lighting import HERE, KN, L_of_key, key_of, smooth_curve

TABLE = os.path.join(HERE, "..", "src-tauri/src/color_engine/raw_tones_table.rs")
NODES = 9
BINS = np.arange(65) / 64
SLOTS = ("lift", "cut", "lift_half", "cut_half")
CODES = {
    "blacks": ("blp100", "blm100", "blp50", "blm50"),
    "shadows": ("shp100", "shm100", "shp50", "shm50"),
    "highlights": ("hlp100", "hlm100", "hlp50", "hlm50"),
    "whites": ("whp100", "whm100", "whp50", "whm50"),
    "exposure": ("expp25", "expm25", "expp1", "expm1"),
}
# Read by the photo: the measure, and how near a photo must be to count.
ADAPTS = {"whites": ("brightest", 0.035), "highlights": ("mean", 0.035)}
# Rendered photographs show how Lightroom adapts between the RAWs' few
# points, but the RAWs are what this is for.
JPEG_WEIGHT = 0.3


def key(path, size):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"scale={size}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    d = np.frombuffer(raw, np.uint8).reshape(-1, 3) / 255
    lin = np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)
    y = lin @ [0.2126, 0.7152, 0.0722]
    return key_of(116 * np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116) - 16)


def offsets(before, after):
    i = np.clip((before * 64).round().astype(int), 0, 64)
    out = np.full(65, np.nan)
    for j in range(65):
        m = i == j
        if m.sum() >= 40:
            out[j] = np.median(after[m]) - np.median(before[m])
    return out


def measure(folder, name, photos=None):
    d = os.path.join(folder, name)
    photos = photos or sorted({f.rsplit("_", 1)[0] for f in os.listdir(d)})
    photos = [p for p in photos if os.path.exists(f"{d}/{p}_none.jpg")]
    base = {p: key(f"{d}/{p}_none.jpg", "300:200") for p in photos}
    jobs = [(p, c) for p in photos for cs in CODES.values() for c in cs if os.path.exists(f"{d}/{p}_{c}.jpg")]
    with ThreadPoolExecutor(10) as pool:
        got = list(pool.map(lambda j: offsets(base[j[0]], key(f"{d}/{j[0]}_{j[1]}.jpg", "300:200")), jobs))
    return photos, dict(zip(jobs, got))


def photo_tones(folder, photos):
    out = {}
    for p in photos:
        k = key(f"{folder}/lr/{p}_none.jpg", "900:600")
        out[p] = {"brightest": float(np.quantile(k, 0.99)), "mean": float(k.mean())}
    return out


def raws(folder, photos):
    return {p for p in photos if os.path.exists(f"{folder}/raw/{p}.ARW")}


def pooled(rows, weights):
    rows, w = np.array(rows), np.array(weights)[:, None]
    w = w * ~np.isnan(rows)
    s = w.sum(0)
    o = (w * np.nan_to_num(rows)).sum(0) / np.maximum(s, 1e-12)
    ok = s > 1e-7
    return np.interp(BINS, BINS[ok], o[ok]) if ok.any() else np.zeros(65)


def nodes(zone):
    return np.linspace(0.45, 1.0, NODES) if zone == "whites" else np.linspace(0.12, 0.6, NODES)


def fit(measured, tones, raw, leave=None):
    tables = {}
    for zone, codes in CODES.items():
        for slot, code in zip(SLOTS, codes):
            have = [p for p in tones if (p, code) in measured and p != leave]
            rows = [measured[p, code] for p in have]
            w0 = np.array([1.0 if p in raw else JPEG_WEIGHT for p in have])
            if zone in ADAPTS:
                stat, h = ADAPTS[zone]
                x = np.array([tones[p][stat] for p in have])
                tables[zone, slot] = np.array([pooled(rows, w0 * (np.exp(-0.5 * ((x - at) / h) ** 2) + 1e-5)) for at in nodes(zone)])
            else:
                keep = [i for i, p in enumerate(have) if p in raw]
                tables[zone, slot] = np.array([pooled([rows[i] for i in keep], np.ones(len(keep)))])
    return tables


def at_photo(table, zone, tones):
    if zone not in ADAPTS:
        return table[0]
    x = np.interp(tones[ADAPTS[zone][0]], nodes(zone), np.arange(NODES))
    i = min(int(x), NODES - 2)
    return table[i] * (1 - x + i) + table[i + 1] * (x - i)


def finished(table, slot, zone):
    span = (0.1, 8.0) if zone == "exposure" else (0.2, 3.5)
    out = []
    for row in table:
        k = smooth_curve(np.maximum.accumulate(KN + row), span) - KN
        out.append(np.maximum(k, 0) if slot.startswith("lift") else np.minimum(k, 0))
    return np.array(out)


def write(tables):
    done = {k: finished(t, k[1], k[0]) for k, t in tables.items()}
    lines = [
        "//! The lighting sliders of RAWs shown through a camera profile, fitted to",
        "//! Lightroom's exports by tools/fit_raw_tones.py; do not edit.",
        "//!",
        "//! Offsets on the tonal key, as in `tone_zones_table`, per slot [+100, -100,",
        "//! +50, -50] (Exposure: [+2.5, -2.5, +1, -1] stops). Whites and Highlights",
        "//! have a table per kind of photo, evenly spaced over `WHITES_SPAN` (the",
        "//! photo's 99th percentile key) and `HIGHLIGHTS_SPAN` (its mean key).",
        "",
        "use super::tone_zones_table::KNOTS;",
        "",
        f"pub const NODES: usize = {NODES};",
    ]
    for z in ADAPTS:
        n = nodes(z)
        lines.append(f"pub const {z.upper()}_SPAN: [f32; 2] = [{n[0]:.4f}, {n[-1]:.4f}];")
    for zone in CODES:
        many = zone in ADAPTS
        kind = "[[[f32; KNOTS]; NODES]; 4]" if many else "[[f32; KNOTS]; 4]"
        rows = []
        for slot in SLOTS:
            t = done[zone, slot]
            text = ["[" + ", ".join(f"{v:.6f}" for v in r) + "]" for r in t]
            rows.append("[" + ", ".join(text) + "]" if many else text[0])
        lines.append(f"pub const {zone.upper()}: {kind} = [" + ", ".join(rows) + "];")
    open(TABLE, "w").write("\n".join(lines) + "\n")
    subprocess.run(["rustfmt", "--edition", "2024", TABLE], check=True)


def miss(want, got, base_w):
    ok = ~np.isnan(want)
    d = L_of_key(np.clip(BINS + np.nan_to_num(want), 0, 1)) - L_of_key(np.clip(BINS + got, 0, 1))
    return float(np.sqrt((base_w[ok] * d[ok] ** 2).sum() / base_w[ok].sum()))


def main(folder, renders=None):
    photos, lr = measure(folder, "lr")
    tones, raw = photo_tones(folder, photos), raws(folder, photos)
    store = os.path.join(folder, "raw_tones.json")
    if renders is None:
        tables = fit(lr, tones, raw)
        share = {p: np.bincount(np.clip((key(f"{folder}/lr/{p}_none.jpg", "300:200") * 64).round().astype(int), 0, 64), minlength=65) / 60000 for p in raw}
        for zone, codes in CODES.items():
            for slot, code in zip(SLOTS, codes):
                m = [miss(lr[p, code], finished(at_photo(fit(lr, tones, raw, leave=p)[zone, slot], zone, tones[p])[None], slot, zone)[0], share[p]) for p in raw if (p, code) in lr]
                print(f"{zone:10} {code:7} on photos left out: {np.mean(m):.2f} L*, worst {max(m):.2f}")
    else:
        tables = {tuple(k.split("/")): np.array(v) for k, v in json.load(open(store)).items()}
        _, ours = measure(folder, renders, sorted(raw))
        for zone, codes in CODES.items():
            for slot, code in zip(SLOTS, codes):
                have = [p for p in sorted(raw) if (p, code) in ours and (p, code) in lr]
                rows = [lr[p, code] - ours[p, code] for p in have]
                t = tables[zone, slot]
                if zone in ADAPTS:
                    stat, h = ADAPTS[zone]
                    x = np.array([tones[p][stat] for p in have])
                    for n, at in enumerate(nodes(zone)):
                        w = np.exp(-0.5 * ((x - at) / h) ** 2)
                        # A node no RAW is near keeps what it had.
                        t[n] += 0.7 * min(1.0, w.sum()) * pooled(rows, w + 1e-9)
                else:
                    t[0] += 0.7 * pooled(rows, np.ones(len(have)))
    json.dump({"/".join(k): v.tolist() for k, v in tables.items()}, open(store, "w"))
    write(tables)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        main(*sys.argv[1:3])
