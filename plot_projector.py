"""Plot each seed separately, using the Lato font family and Pillow."""

from PIL import Image, ImageDraw, ImageFont

from projector_report import layers, load, steps, values

rows = load()
im = Image.new("RGB", (1740, 880), "#FAF9F5")
draw = ImageDraw.Draw(im)
ink, muted, teal, red = "#102942", "#495D70", "#006E67", "#BA3F24"


def text(x, y, s, size, color=ink, style="Regular", anchor="lm"):
    font = ImageFont.truetype(f"Lato-{style}.ttf", size)
    draw.text((x, y), s, color, font, anchor=anchor)


text(68, 72, "Can the backbone still read the digit?", 60, style="Black")
text(
    70,
    145,
    "Frozen features   /   397 test digits   /   Each line is one training seed",
    32,
    muted,
)
for x, lab, col in [(1060, "Fresh per view", teal), (1370, "Fixed per image", red)]:
    draw.line((x, 144, x + 45, 144), col, 7)
    text(x + 58, 144, lab, 28, col, "Bold")


def Y(a):
    return 728 - 454 * a


for idx, (layer, name) in enumerate(
    zip(layers, ("Conv features · 192", "Backbone · 16", "Projector · 16"))
):
    left = 150 + idx * 530

    def X(step, left=left):
        return left + 450 * step / 12000

    text(left + 225, 220, name, 34, ink, "Black", "mm")
    for tick in (0, 0.25, 0.5, 0.75, 1):
        draw.line((left, Y(tick), left + 450, Y(tick)), "#D0D8D8", 2)
        if idx == 0:
            text(left - 20, Y(tick), f"{tick:.0%}", 26, muted, anchor="rm")
    for i in range(left, left + 450, 16):
        draw.line((i, Y(0.1), i + 8, Y(0.1)), muted, 2)
    for s in [0, 3000, 6000, 9000, 12000]:
        text(X(s), 765, f"{s // 1000}k" if s else "0", 25, muted, anchor="mm")
    for m, col in [("fresh", teal), ("repeat", red)]:
        for i in range(3):
            points = [(X(s), Y(values(rows, m, s, layer)[i])) for s in steps]
            draw.line(points, col, 4, joint="curve")
            x, y = points[-1]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), col)
text(
    895,
    830,
    "Training steps    /    Dashed line marks 10% chance accuracy",
    29,
    muted,
    anchor="mm",
)
im.save("results/projector.png")
