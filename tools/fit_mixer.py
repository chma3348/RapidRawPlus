#!/usr/bin/env python3
"""Fit the colour mixer to Lightroom's exports of the chart, and print the
numbers for src-tauri/src/color_engine/mixer.rs and `mixed` in primary.wgsl.

    uv run --with numpy --with scipy --with pillow tools/fit_mixer.py CHART EXPORTS

CHART is Lightroom's export of the chart with no edits, EXPORTS the folder of
its exports with one mixer slider moved, `<colour> <hue|sat|luminance> <value>/
chart-all.tif` each: 16-bit Adobe RGB TIFFs. The model is described in
docs/colour-sliders-calibration.md.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for limit in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(limit, "4")

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

BANDS = ["red", "orange", "yellow", "green", "turqoise", "blue", "purple", "pink"]
SLIDERS = {"hue": 0, "sat": 1, "saturation": 1, "luminance": 2}

ADOBE_TO_XYZ = np.array([[0.6097559, 0.2052401, 0.1492240], [0.3111242, 0.6256560, 0.0632197], [0.0194811, 0.0608902, 0.7448387]])
PROPHOTO_TO_XYZ = np.array([[0.7976749, 0.1351917, 0.0313534], [0.2880402, 0.7118741, 0.0000857], [0, 0, 0.8252100]])
TO_PROPHOTO = np.linalg.inv(PROPHOTO_TO_XYZ) @ ADOBE_TO_XYZ
FROM_PROPHOTO = np.linalg.inv(TO_PROPHOTO)
ADOBE_TO_SRGB = np.array([[1.3983557, -0.3983557, 0], [0, 1, 0], [0, -0.0429290, 1.0429290]])

# Name, first guess, least, most. Per band: its centre, what it turns by at
# -100 and +100, and how strong it is. Then the light the mixer sees, and
# (strength, power, half) of everything that grows with light.
PARTS = [
    ("centres", [0.5, 28.5, 54.2, 97.4, 159.2, 231.6, 272.1, 331.6], -60, 420),
    ("turns", [-29, 29, -27, 27, -33, 41, -38, 54, -56, 67, -61, 37, -39, 52, -50, 31], -90, 90),
    ("darkens", [1.0] * 8, 0.3, 3),
    ("lightens", [1.0] * 8, 0.3, 3),
    ("saturates", [1.0] * 8, 0.3, 3),
    ("light", [0.1, -0.1, 0.28], -6, 6),
    ("darken", [4, 0.9, 0.2], [0.2, 0.3, 0.005], [12, 3, 1.5]),
    ("lighten", [1.8, 1, 0.08], [0.2, 0.3, 0.005], [12, 3, 1.5]),
    ("saturate", [2.3, 1.4, 0.03], [0.2, 0.3, 0.005], [12, 3, 1.5]),
    ("held powers (darken, lighten)", [0.8, 0.7], 0.5, 1.5),
    ("keeps darkening", [1.8, 3, 0.9], [0, 0.5, 0.02], [3, 6, 2]),
    ("keeps lightening", [0.5, 2, 0.4], [0, 0.5, 0.02], [3, 6, 2]),
    ("saturate falls (half, power)", [1.1, 3], [0.3, 1], [4, 10]),
    ("darken falls (half, power)", [1.5, 4], [0.6, 1], [6, 12]),
]


def split(p):
    out, at = {}, 0
    for name, guess, *_ in PARTS:
        out[name] = p[at : at + len(guess)]
        at += len(guess)
    return out


def read(path):
    """An uncompressed 16-bit RGB TIFF, every fourth pixel: linear ProPhoto."""
    image = Image.open(path)
    tags = image.tag_v2
    assert tags.get(259, 1) == 1 and tags[258][0] == 16, f"{path}: not an uncompressed 16-bit TIFF"
    data = Path(path).read_bytes()
    order = "<" if data[:2] == b"II" else ">"
    strips = b"".join(data[o : o + n] for o, n in zip(tags[273], tags[279]))
    pixels = np.frombuffer(strips, order + "u2").reshape(tags[257], tags[256], tags[277])
    return (pixels[1::4, 1::4, :3] / 65535) ** 2.19921875 @ TO_PROPHOTO.T


def seen(prophoto):
    """Oklab times 100 of a colour as an Adobe RGB export holds it."""
    rgb = np.clip(np.clip(prophoto @ FROM_PROPHOTO.T, 0, 1) @ ADOBE_TO_SRGB.T, 0, None)
    lms = np.cbrt(rgb @ np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]]).T)
    return 100 * lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]]).T


def hsv(x):
    top, low = x.max(-1), x.min(-1)
    spread = np.maximum(top - low, 1e-9)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    sector = np.where(top == r, ((g - b) / spread) % 6, np.where(top == g, (b - r) / spread + 2, (r - g) / spread + 4))
    return sector * 60, spread / np.maximum(top, 1e-9), top


def from_hsv(h, s, v):
    def channel(n):
        k = (n + h / 60) % 6
        return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)

    return np.stack([channel(5), channel(3), channel(1)], -1)


def shares(hue, centres):
    out = np.zeros((8,) + hue.shape)
    for i in range(8):
        j = (i + 1) % 8
        span, along = (centres[j] - centres[i]) % 360, (hue - centres[i]) % 360
        inside = along < span
        share = np.sin(np.pi / 2 * along[inside] / span) ** 2
        out[i][inside] += 1 - share
        out[j][inside] += share
    return out


def rise(v, power, half):
    v = np.maximum(v, 1e-6) ** power
    return v / (v + half**power)


def light_for(shown, k):
    return shown * np.exp(shown * (k[0] + shown * (k[1] + shown * k[2])))


STEPS = np.linspace(0, 1, 2049)


def shown_for(light, k):
    table = np.maximum.accumulate(light_for(STEPS, k))
    return np.where(light >= table[-1], 1 + (light - table[-1]) * 0.05, np.interp(light, table, STEPS))


def mixed(shown, p, band, slider, value):
    q = split(p)
    hue, own, top = hsv(light_for(shown, q["light"]))
    amount = value / 100 * shares(hue, q["centres"])[band]
    held = np.clip(own, 0, 1)
    turn = saturation = luminance = np.zeros_like(hue)
    if slider == 0:
        turn = amount * abs(q["turns"][2 * band + (value > 0)])
    elif slider == 1:
        saturation = amount * (q["saturates"][band] if value > 0 else 1)
    else:
        luminance = amount * q["darkens" if value < 0 else "lightens"][band]
    if value > 0 and slider == 1:
        k, falls = q["saturate"], q["saturate falls (half, power)"]
        power = 1 + saturation * k[0] * rise(top, k[1], k[2]) * (1 - rise(top, falls[1], falls[0]))
        own = 1 - (1 - held) ** power
    made = from_hsv(hue + turn, own, top)
    middle = ((made.max(-1) + made.min(-1)) / 2)[..., None]
    made += (middle - made) * np.clip(-saturation, 0, 1)[..., None]
    if slider == 2:
        powers = q["held powers (darken, lighten)"]
        if value < 0:
            k, falls, keeps = q["darken"], q["darken falls (half, power)"], q["keeps darkening"]
            gain = 2 ** (luminance * held ** powers[0] * k[0] * rise(top, k[1], k[2]) * (1 - rise(top, falls[1], falls[0])))
        else:
            k, keeps = q["lighten"], q["keeps lightening"]
            gain = 1 + luminance * held ** powers[1] * k[0] * rise(top, k[1], k[2])
        made *= gain[..., None]
        brightest = made.max(-1)
        has = (brightest - made.min(-1)) / np.maximum(brightest, 1e-9)
        wants = np.clip(has * gain ** -(keeps[0] * rise(top, keeps[1], keeps[2])), 0, np.maximum(1, has))
        richer = np.where(has > 1e-6, wants / np.maximum(has, 1e-6), 1)[..., None]
        made = brightest[..., None] - (brightest[..., None] - made) * richer
    return shown_for(made, q["light"])


def main(chart, exports):
    settings = []
    for folder in sorted(Path(exports).iterdir()):
        words = folder.name.lower().split()
        if len(words) == 3 and words[0] in BANDS and words[1] in SLIDERS:
            settings.append((BANDS.index(words[0]), SLIDERS[words[1]], int(words[2]), folder / "chart-all.tif"))
    plain = read(chart)
    # Flat patches, spread evenly over hue, saturation and light.
    values = (np.clip(plain @ FROM_PROPHOTO.T, 0, 1)) ** (1 / 2.19921875)
    edge = sum(np.abs(np.diff(values, axis=a, append=np.take(values, [-1], a))).max(-1) for a in (0, 1))
    hue, saturation, light = hsv(plain)
    at = np.argwhere((edge < 0.03) & (saturation > 0.03) & (light > 0.002))
    h, s, v = (x[tuple(at.T)] for x in (hue, saturation, light))
    kind = (h // 15).astype(int) * 100 + np.digitize(s, [0.1, 0.2, 0.3, 0.45, 0.65, 0.85]) * 10 + np.digitize(v, [0.05, 0.15, 0.35, 0.6, 0.85])
    rng = np.random.default_rng(1)
    at = at[np.concatenate([rng.permutation(np.flatnonzero(kind == k))[:4] for k in np.unique(kind)])]
    at = tuple(at.T)
    with ThreadPoolExecutor(6) as pool:
        theirs = list(pool.map(lambda s: seen(read(s[3])[at]), settings))
    colours, before = plain[at], seen(plain[at])
    print(len(colours), "colours,", len(settings), "settings", flush=True)

    def miss(p):
        q = split(p)
        # A band's strength and the strength of all would trade places freely.
        level = [100 * (q[n].mean() - 1) for n in ("darkens", "lightens", "saturates")]
        return np.concatenate([(seen(mixed(colours, p, *s[:3])) - t).ravel() for s, t in zip(settings, theirs)] + [level])

    guess = np.concatenate([np.asarray(g, float) for _, g, _, _ in PARTS])
    least, most = (np.concatenate([np.broadcast_to(part[i], len(part[1])) for part in PARTS]).astype(float) for i in (2, 3))
    fit = least_squares(miss, guess, loss="soft_l1", max_nfev=12, x_scale=np.maximum(np.abs(guess), 0.1), bounds=(least, most))
    np.set_printoptions(precision=3, suppress=True)
    for name, numbers in split(fit.x).items():
        print(f"{name}: {numbers}")
    misses = {0: [], 1: [], 2: []}
    for s, t in zip(settings, theirs):
        off = np.linalg.norm(seen(mixed(colours, fit.x, *s[:3])) - t, axis=-1)
        moved = np.linalg.norm(t - before, axis=-1)
        misses[s[1]].append(off[moved > 1.5].mean() / moved[moved > 1.5].mean())
    for name, slider in (("Hue", 0), ("Saturation", 1), ("Luminance", 2)):
        print(f"{name}: misses {np.mean(misses[slider]):.0%} of Lightroom's move")


if __name__ == "__main__":
    main(*sys.argv[1:3])
