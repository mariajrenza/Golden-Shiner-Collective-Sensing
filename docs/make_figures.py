"""Draw the two explanatory figures of the main README.

    python docs/make_figures.py

Figure 1 (zones.png): the three interaction zones around one fish, drawn to scale.
Figure 2 (light_field.png): the striped light field of the final experiment and the speed it gives.
The light values are read from the final model, so the figure cannot drift away from the code.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parent.parent
FIGURES = Path(__file__).resolve().parent / "figures"
sys.path.insert(0, str(ROOT / "3_final_experiment"))
from shiner_model import field  # the light field of the final model

INK = "#191919"        # text
MUTED = "#666666"      # secondary text, axes
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # repulsion, orientation, attraction
R_REPULSION, R_ORIENTATION, R_ATTRACTION = 0.5, 3.0, 5.5
MIN_SPEED, MAX_SPEED = 0.2, 1.0

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


def fish(ax, x, y, angle, color, size=0.34):
    """A small fish seen from above: a triangle pointing in its heading."""
    shape = np.array([[1.0, 0.0], [-0.7, 0.45], [-0.7, -0.45]]) * size
    c, s = np.cos(angle), np.sin(angle)
    rotated = shape @ np.array([[c, s], [-s, c]])
    ax.add_patch(Polygon(rotated + [x, y], closed=True, facecolor=color, edgecolor="white", linewidth=0.8, zorder=5))


def draw_zones():
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for radius, color, alpha in [(R_ATTRACTION, AQUA, 0.13), (R_ORIENTATION, ORANGE, 0.16), (R_REPULSION, BLUE, 0.45)]:
        ax.add_patch(Circle((0, 0), radius, facecolor=color, alpha=alpha, edgecolor="none"))
        ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=color, linewidth=1.6))

    fish(ax, 0, 0, 0, INK, size=0.42)                      # the fish that decides
    # neighbours, coloured by the zone they are in
    for x, y, degrees in [(1.9, 1.5, 55), (-1.6, -1.9, 20), (0.6, -2.2, 35)]:
        fish(ax, x, y, np.deg2rad(degrees), ORANGE)
    for x, y, degrees in [(-3.3, 2.9, -30), (3.9, -2.6, 160), (-4.4, -1.2, 10)]:
        fish(ax, x, y, np.deg2rad(degrees), AQUA)

    # the size of each zone, written on its own ring
    for radius, color in [(R_REPULSION, BLUE), (R_ORIENTATION, ORANGE), (R_ATTRACTION, AQUA)]:
        ax.text(0, radius + 0.12, f"{radius:g} BL", ha="center", va="bottom", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    # what the fish does in each zone
    rows = [
        (BLUE, "Repulsion zone (closer than 0.5 BL)", "swim away from these neighbours; this rule comes first"),
        (ORANGE, "Orientation zone (0.5 to 3 BL)", "copy the heading of these neighbours"),
        (AQUA, "Attraction zone (3 to 5.5 BL)", "swim towards these neighbours"),
    ]
    for row, (color, title, action) in enumerate(rows):
        y = 3.2 - 2.1 * row
        ax.add_patch(Circle((6.7, y), 0.26, facecolor=color, edgecolor="none"))
        ax.text(7.25, y + 0.02, title, ha="left", va="center", fontsize=10.5, color=INK)
        ax.text(7.25, y - 0.72, action, ha="left", va="center", fontsize=9.5, color=MUTED)
    ax.text(6.45, -4.3, "BL = body length, about 5 cm. Drawn to scale.\nThe dark fish in the middle is the one deciding.",
            ha="left", va="center", fontsize=9, color=MUTED)

    ax.set_xlim(-5.9, 17.2)
    ax.set_ylim(-5.9, 6.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(FIGURES / "zones.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_light_field():
    height = float(field.y[-1])
    y = np.linspace(0, height, 801)
    brightness = field.brightness(y)
    speed = MIN_SPEED + brightness * (MAX_SPEED - MIN_SPEED)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.38})

    # left: the arena seen from above, shaded like the 3D view (white = bright, dark grey = dark)
    shade = np.tile(brightness[:, None], (1, 2))
    left.imshow(shade, origin="lower", extent=[0, height, 0, height], cmap="gray", vmin=-0.35, vmax=1.0, aspect="equal")
    for y_mid, text, color in [(2, "bright  (light = 1)", INK), (10, "middle  (light = 0.4)", INK), (18, "dark  (light = 0)", "white")]:
        left.text(height / 2, y_mid, text, ha="center", va="center", fontsize=10, color=color)
    left.set_xlabel("x (BL)")
    left.set_ylabel("height y (BL)")
    left.set_xticks([0, 10, 20])
    left.set_yticks([0, 4, 8, 12, 16, 20])
    left.set_title("The arena from above", fontsize=11, loc="left", color=INK)

    # right: the speed a fish gets at each height (one measure, one axis)
    right.plot(speed, y, color=BLUE, linewidth=2)
    for y_mid, value in [(2, 1.0), (10, 0.52), (18, 0.2)]:
        right.text(value + 0.04, y_mid, f"{value:g} BL/s", ha="left", va="center", fontsize=10)
    right.set_xlim(0, 1.32)
    right.set_ylim(0, height)
    right.set_yticks([0, 4, 8, 12, 16, 20])
    right.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    right.set_xlabel("swimming speed (BL/s)")
    right.set_ylabel("height y (BL)")
    right.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    right.set_axisbelow(True)
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    right.set_title("Speed = 0.2 + light × 0.8", fontsize=11, loc="left", color=INK)

    fig.savefig(FIGURES / "light_field.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_zones()
    draw_light_field()
    print("Saved zones.png and light_field.png in", FIGURES)
