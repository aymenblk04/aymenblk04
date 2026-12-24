"""Draws the banner: Gaussian noise moved onto a name by optimal transport.

Each point goes from x_i ~ N(0, Sigma) to y_s(i), a point inside the letters.
The assignment s minimises sum_i |x_i - y_s(i)|^2, and the point travels on the
straight line between the two. The 5% of draws farthest from the centre
(Mahalanobis distance) are orange.

Usage: python make_banner.py path/to/bold-font.otf    (numpy, scipy, pillow)"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

W, H, CY, GAP = 1200, 300, 150, 4.7
NAME = "Aymen Belkebir Mekki"
SD = np.array([215.0, 48.0])
rng = np.random.default_rng(4)


def letter_points(font_path):
    """Points inside the letters, at least GAP apart (dart throwing)."""
    size = 60
    while ImageFont.truetype(font_path, size + 1).getlength(NAME) < W - 70:
        size += 1
    font = ImageFont.truetype(font_path, size)
    img = Image.new("L", (W, H))
    ImageDraw.Draw(img).text((W / 2, CY), NAME, font=font, fill=255, anchor="mm")
    ys, xs = np.nonzero(np.asarray(img) > 200)
    cand = np.column_stack([xs, ys]) + rng.random((len(xs), 2))
    rng.shuffle(cand)
    near, alive, keep = cKDTree(cand).query_ball_point(cand, GAP), np.ones(len(cand), bool), []
    for i, nb in enumerate(near):
        if alive[i]:
            keep.append(i)
            alive[nb] = False
    return cand[keep]


def svg(y, d, tail, ink, accent):
    css = f"""circle{{r:2.35px;fill:{ink};animation:t 15s infinite both}}.o circle{{fill:{accent}}}
@keyframes t{{0%,5%{{transform:translate(var(--x),var(--y));animation-timing-function:cubic-bezier(.6,0,.2,1)}}
30%,88%{{transform:none;animation-timing-function:cubic-bezier(.6,0,.4,1)}}100%{{transform:translate(var(--x),var(--y))}}}}
@media (prefers-reduced-motion:reduce){{circle{{animation:none}}}}"""
    dot = lambda i: (f'<circle cx="{y[i,0]:.1f}" cy="{y[i,1]:.1f}" r="2.35" '
                     f'style="--x:{d[i,0]:.0f}px;--y:{d[i,1]:.0f}px"/>')
    group = lambda m: "".join(dot(i) for i in np.flatnonzero(m))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{NAME}">'
            f"<style>{css}</style><g>{group(~tail)}</g><g class=\"o\">{group(tail)}</g></svg>\n")


if __name__ == "__main__":
    y = letter_points(sys.argv[1])
    z = rng.standard_normal((len(y), 2))
    x = z * SD + [W / 2, CY]
    cost = ((x[:, None] - y[None]) ** 2).sum(-1)
    _, s = linear_sum_assignment(cost)
    y = y[s]
    r = np.linalg.norm(z, axis=1)
    tail = r > np.quantile(r, 0.95)
    out = Path(__file__).parent
    (out / "banner-light.svg").write_text(svg(y, x - y, tail, "#16202b", "#e0521b"))
    (out / "banner-dark.svg").write_text(svg(y, x - y, tail, "#e6edf3", "#ff8a4c"))
    print(len(y), "points,", tail.sum(), "in the tail")
