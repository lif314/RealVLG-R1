"""Draw predictions at the original image resolution, including on headless machines."""

import math

import numpy as np
from PIL import Image, ImageDraw


TEAL = "#26F1C6"
GOLD = "#FFD15B"
INK = "#101B2E"


def render(image_path, task, prediction, mask=None):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if mask is not None:
        if mask.shape != (image.height, image.width):
            raise ValueError("Mask and image sizes differ")
        alpha = Image.fromarray(np.asarray(mask, dtype=bool).astype(np.uint8) * 110)
        image.paste(TEAL, (0, 0, image.width, image.height), alpha)

    draw = ImageDraw.Draw(image)
    stroke = max(2, round(min(image.size) / 240))

    def line(points, color=TEAL, width=stroke):
        draw.line(points, fill=INK, width=width + 2, joint="curve")
        draw.line(points, fill=color, width=width, joint="curve")

    def dot(point, color):
        x, y = point
        r = stroke * 2 + 1
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=INK, width=2)

    x, y, a, b = prediction
    if task in ("bbox", "sam"):
        line([(x, y), (a, y), (a, b), (x, b), (x, y)])
    elif task == "contact":
        line([(x, y), (a, b)], "white")
        dot((x, y), TEAL)
        dot((a, b), GOLD)
    elif task == "grasp":
        radians = math.radians(a)
        dx, dy = math.cos(radians), math.sin(radians)

        # Same 40-pixel jaw depth and image-space angle as the evaluator.
        def point(u, v):
            return x + u * dx - v * dy, y + u * dy + v * dx

        left, right = -b / 2, b / 2
        for v in (-20, 20):
            line([point(left, v), point(right, v)], TEAL)
        for u in (left, right):
            line([point(u, -20), point(u, 20)], GOLD, stroke * 2)
        dot((x, y), "white")
    else:
        raise ValueError(task)
    return image


def save_preview(row, task, prediction, mask, path, show=False):
    image = render(row["image_path"], task, prediction, mask)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)
    if show:
        image.show(title=row["description"])
    return str(path)
