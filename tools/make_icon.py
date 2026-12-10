"""Draw tools/study_hub.ico: a 3x3 grid of commit squares on a dark tile (the app's streak grid).

    D:/ml-env/Scripts/python.exe tools/make_icon.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

INK = (31, 35, 40)
SHADES = [(155, 233, 168), (64, 196, 99), (48, 161, 78), (33, 110, 57), (60, 66, 74)]
# which shade each cell gets: a streak that grows toward the bottom right, one day still empty
PATTERN = [[4, 0, 1],
           [0, 1, 2],
           [1, 2, 3]]


def draw(size):
    big = size * 8  # draw large, then shrink for smooth edges
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, big - 1, big - 1], radius=big * 0.22, fill=INK)
    pad, gap = big * 0.17, big * 0.06
    cell = (big - 2 * pad - 2 * gap) / 3
    for r in range(3):
        for c in range(3):
            x, y = pad + c * (cell + gap), pad + r * (cell + gap)
            d.rounded_rectangle([x, y, x + cell, y + cell], radius=cell * 0.22, fill=SHADES[PATTERN[r][c]])
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    out = Path(__file__).with_name("study_hub.ico")
    sizes = [16, 24, 32, 48, 64, 128, 256]
    draw(256).save(out, sizes=[(s, s) for s in sizes], append_images=[draw(s) for s in sizes[:-1]])
    draw(256).save(out.with_suffix(".png"))
    print(out)
