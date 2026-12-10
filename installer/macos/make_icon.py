#!/usr/bin/env python3
"""Renders the Fog of War Chess app icon with NumPy (no other dependencies).

    python make_icon.py --png icon.png [--size 512]
    python make_icon.py --iconset AppIcon.iconset     # macOS: then `iconutil -c icns AppIcon.iconset`

The design: a dark slate rounded square, a faint 8x8 board, the GUI's king
silhouette (same path as in fogchess/play/static/index.html) and a band of
fog drifting over its base. PNGs are written with zlib + struct.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

# The king of the GUI's piece set (viewBox 0 0 100 100), without the base.
KING = [
    "M46.5 5H53.5V11H59.5V18H53.5V26H46.5V18H40.5V11H46.5Z",
    "M50 31C56 24 72 25 75 36C78 47 70 55 67 64H33C30 55 22 47 25 36C28 25 44 24 50 31Z",
    "M33 64H67L66 71H34Z",
    "M34 71H66L73 79H27Z",
    "M22 79H78Q82 79 82 83V88H18V83Q18 79 22 79Z",
]

ICONSET = [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)]


def _flatten(path: str, steps: int = 24):
    """Absolute M/L/H/V/C/Q/Z SVG path → list of polygons (list of (x, y))."""
    toks = re.findall(r"[MLHVCQZ]|-?\d*\.?\d+", path)
    polys, cur, x, y, i, cmd = [], [], 0.0, 0.0, 0, None
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd == "Z":
                if cur:
                    polys.append(cur)
                cur = []
                continue
        nums = lambda n: [float(v) for v in toks[i : i + n]]  # noqa: E731
        if cmd == "M":
            x, y = nums(2)
            i += 2
            cur = [(x, y)]
            cmd = "L"
        elif cmd == "L":
            x, y = nums(2)
            i += 2
            cur.append((x, y))
        elif cmd == "H":
            (x,) = nums(1)
            i += 1
            cur.append((x, y))
        elif cmd == "V":
            (y,) = nums(1)
            i += 1
            cur.append((x, y))
        elif cmd in ("C", "Q"):
            n = 6 if cmd == "C" else 4
            pts = nums(n)
            i += n
            p0 = np.array([x, y])
            ctrl = [np.array(pts[k : k + 2]) for k in range(0, n, 2)]
            for s in np.linspace(0, 1, steps)[1:]:
                if cmd == "C":
                    p1, p2, p3 = ctrl
                    q = (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3
                else:
                    p1, p2 = ctrl
                    q = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s**2 * p2
                cur.append((float(q[0]), float(q[1])))
            x, y = cur[-1]
        else:
            raise ValueError(f"unsupported path command {cmd!r}")
    if cur:
        polys.append(cur)
    return polys


def _fill(poly, xs, ys):
    """Even-odd point-in-polygon mask over the pixel-centre grids xs, ys."""
    inside = np.zeros(xs.shape, dtype=bool)
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        if y1 == y2:
            continue
        cond = (ys >= min(y1, y2)) & (ys < max(y1, y2))
        xint = x1 + (ys - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (xs < xint)
    return inside


def _blur(a, r):
    """Box blur (twice, ~Gaussian) with radius r pixels."""
    for _ in range(2):
        for axis in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if ax == axis else (0, 0) for ax in (0, 1)], mode="edge"), axis=axis)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
            a = (hi - lo) / (2 * r + 1)
    return a


def render(size: int = 1024) -> np.ndarray:
    """RGBA uint8 (size, size, 4)."""
    ss = 2  # supersampling
    n = size * ss
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    u, v = xs / n, ys / n  # 0..1
    # Rounded square of the macOS icon grid (824/1024 with ~18.5% corners).
    m, r = 100 / 1024, 185 / 1024
    dx = np.maximum(np.abs(u - 0.5) - (0.5 - m - r), 0)
    dy = np.maximum(np.abs(v - 0.5) - (0.5 - m - r), 0)
    shape = np.hypot(dx, dy) <= r
    top, bottom = np.array([0.20, 0.25, 0.34]), np.array([0.11, 0.13, 0.18])
    t = np.clip((v - m) / (1 - 2 * m), 0, 1)[..., None]
    rgb = top * (1 - t) + bottom * t
    # faint board squares
    fx = np.floor((u - m) / (1 - 2 * m) * 8)
    fy = np.floor((v - m) / (1 - 2 * m) * 8)
    rgb = rgb + (((fx + fy) % 2 == 0)[..., None] * 0.035)
    # the king, centred, with a soft shadow
    scale = (1 - 2 * m) * 0.78 * n / 100.0
    ox, oy = n / 2 - 50 * scale, n * 0.47 - 47 * scale
    king = np.zeros((n, n), dtype=bool)
    for p in KING:
        for poly in _flatten(p):
            king |= _fill([(ox + px * scale, oy + py * scale) for px, py in poly], xs, ys)
    shadow = _blur(np.roll(king.astype(np.float32), (int(0.012 * n), 0), axis=(0, 1)), max(1, int(0.012 * n)))
    rgb = rgb * (1 - 0.45 * shadow[..., None])
    ivory = np.array([0.955, 0.937, 0.902])
    rgb = np.where(king[..., None], ivory * (1 - 0.10 * t), rgb)
    # fog drifting over the lower part
    rng = np.random.default_rng(7)
    noise = sum(_blur(rng.random((n, n)).astype(np.float32), max(1, int(n * s))) * w for s, w in ((0.05, 1.0), (0.02, 0.5)))
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-9)
    band = np.clip((v - 0.56) / 0.16, 0, 1) * (0.55 + 0.45 * noise)
    fog = np.array([0.80, 0.83, 0.88])
    rgb = rgb * (1 - 0.62 * band[..., None]) + fog * (0.62 * band[..., None])
    alpha = shape.astype(np.float32)
    img = np.concatenate([np.clip(rgb, 0, 1), alpha[..., None]], axis=-1)
    img = img.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))  # downsample
    img[..., :3] = np.where(img[..., 3:4] > 0, img[..., :3], 0)  # rgb is straight (not premultiplied) alpha
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def downsample(img: np.ndarray, size: int) -> np.ndarray:
    f = img.shape[0] // size
    assert f * size == img.shape[0], "sizes must divide"
    a = img.astype(np.float32).reshape(size, f, size, f, 4).mean(axis=(1, 3))
    return (a + 0.5).astype(np.uint8)


def write_png(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[row].tobytes() for row in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--png", type=Path, help="write one PNG")
    p.add_argument("--size", type=int, default=512, help="size of --png (a divisor of 1024; default 512)")
    p.add_argument("--iconset", type=Path, help="write a macOS .iconset directory (for iconutil)")
    a = p.parse_args(argv)
    if not a.png and not a.iconset:
        p.error("give --png and/or --iconset")
    big = render(1024)
    if a.png:
        write_png(a.png, big if a.size == 1024 else downsample(big, a.size))
    if a.iconset:
        a.iconset.mkdir(parents=True, exist_ok=True)
        for base, scale in ICONSET:
            px = base * scale
            name = f"icon_{base}x{base}{'@2x' if scale == 2 else ''}.png"
            write_png(a.iconset / name, big if px == 1024 else downsample(big, px))
    return 0


if __name__ == "__main__":
    sys.exit(main())
