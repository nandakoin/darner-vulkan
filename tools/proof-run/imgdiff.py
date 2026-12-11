"""Pixel-compare two captures (e.g. Vulkan vs D3D12 reference).

Prints mean/max absolute error, the percentage of channel values over a
tolerance, and per-region (grid cell) differences so a match/mismatch
can be localized, and writes an amplified (x4) diff PNG.

Usage: imgdiff.py A.png B.png OUT.png [--tol N] [--grid COLSxROWS]
"""
import argparse
import sys

from PIL import Image, ImageChops


def region_stats(diff: Image.Image, box: tuple[int, int, int, int], tol: int) -> tuple[float, float]:
    cell = diff.crop(box)
    hist = cell.histogram()
    total = cell.width * cell.height * 3
    mean = sum(i * (hist[i] + hist[256 + i] + hist[512 + i]) for i in range(256)) / total
    over = sum(sum(hist[ch * 256 + tol + 1: ch * 256 + 256]) for ch in range(3))
    return mean, 100.0 * over / total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("out")
    ap.add_argument("--tol", type=int, default=8, help="per-channel tolerance (default 8)")
    ap.add_argument("--grid", default="4x4", help="region grid COLSxROWS (default 4x4)")
    args = ap.parse_args()

    a = Image.open(args.a).convert("RGB")
    b = Image.open(args.b).convert("RGB")
    w, h = min(a.width, b.width), min(a.height, b.height)
    a = a.crop((0, 0, w, h))
    b = b.crop((0, 0, w, h))
    diff = ImageChops.difference(a, b)
    hist = diff.histogram()
    total = w * h * 3
    mean = sum(i * (hist[i] + hist[256 + i] + hist[512 + i]) for i in range(256)) / total
    peak = 0
    for ch in range(3):
        for i in range(255, -1, -1):
            if hist[ch * 256 + i]:
                peak = max(peak, i)
                break
    over = sum(sum(hist[ch * 256 + args.tol + 1: ch * 256 + 256]) for ch in range(3))
    print(f"a={args.a} ({a.width}x{a.height})")
    print(f"b={args.b} ({b.width}x{b.height})")
    print(f"tol={args.tol} mean_abs_err={mean:.3f} max_err={peak} "
          f"pct_channel_values_over_tol={100.0 * over / total:.3f}%")

    try:
        cols, rows = (int(x) for x in args.grid.lower().split("x"))
    except ValueError:
        print(f"bad --grid {args.grid!r}, expected COLSxROWS", file=sys.stderr)
        return 2
    worst = None
    for r in range(rows):
        cells = []
        for c in range(cols):
            box = (c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows)
            m, pct = region_stats(diff, box, args.tol)
            cells.append(f"c{c}r{r}:mean={m:.2f},over={pct:.1f}%")
            if worst is None or pct > worst[0]:
                worst = (pct, m, c, r)
        print("  " + " ".join(cells))
    if worst:
        print(f"worst_region=c{worst[2]}r{worst[3]} over_tol={worst[0]:.3f}% mean={worst[1]:.3f}")

    amplified = diff.point(lambda v: min(255, v * 4))
    amplified.save(args.out)
    print(f"diff_image={args.out} (amplified x4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
