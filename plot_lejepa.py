"""Run with uv run --with pillow python plot_lejepa.py using the Lato font family."""

from PIL import Image, ImageDraw, ImageFont

from lejepa_report import STEPS, average, load

rows = load(["results/lejepa.csv"])

im = Image.new("RGB", (1600, 900), "#FAF9F5")
draw = ImageDraw.Draw(im)
ink, muted, teal, red = "#102942", "#495D70", "#006E67", "#BA3F24"


def label(x, y, text, size, color=ink, weight="Regular", anchor="lm"):
    font = ImageFont.truetype(f"Lato-{weight}.ttf", size)
    draw.text((x, y), text, color, font, anchor=anchor)


label(82, 76, "Watermark collapse with LeJEPA loss", 70, weight="Black")
label(
    84,
    151,
    "Digit accuracy on a frozen encoder   /   397 held-out images   /   Mean of 3 seeds",
    34,
    muted,
)
X = lambda step: 188 + (step / 12000) * 1010
Y = lambda acc: 750 - acc * 518
for tick in (0, 0.25, 0.50, 0.75, 1):
    draw.line((X(0), Y(tick), X(12000), Y(tick)), "#D5D9D8", 2)
    label(157, Y(tick), f"{tick:.0%}", 29, muted, anchor="rm")
for step in range(0, 12001, 3000):
    label(X(step), 793, f"{step:,}", 28, muted, anchor="mm")
for x in range(188, 1198, 19):
    draw.line((x, Y(0.1), x + 10, Y(0.1)), muted, 2)
label(210, Y(0.1) - 26, "10% chance", 26, muted)
for mode, name, color, offset in (
    ("fresh", "New per view", teal, -8),
    ("repeat", "Fixed per image", red, -21),
):
    steps = STEPS
    points = [(X(s), Y(average(rows, mode, s)[3])) for s in steps]
    draw.line(points, color, 8, joint="curve")
    for x, y in points:
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), color)
    label(
        1240,
        y + offset - 13,
        f"{average(rows, mode, 12000)[3]:.1%}",
        56,
        color,
        "Black",
    )
    label(1240, y + offset + 40, name, 34, color, "Bold")
label(695, 855, "Training steps", 30, ink, "Bold", "mm")
im.save("results/lejepa.png")
