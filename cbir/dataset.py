"""Jeu de démonstration synthétique, déterministe, sans image sous copyright.

Six classes procédurales (formes / couleurs / textures), générées avec une
graine fixe : positions, tailles, nuances et bruit varient d'un exemplaire à
l'autre, mais deux générations avec la même graine produisent exactement les
mêmes fichiers. Sortie : ``<output>/<classe>/<classe>_NNN.ppm``.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from .image_io import Image, save_image

CLASSES = (
    "red_circles",
    "blue_squares",
    "green_triangles",
    "yellow_stripes",
    "purple_checker",
    "orange_dots",
)

_BACKGROUNDS = [(235, 235, 235), (220, 225, 230), (240, 238, 230), (225, 230, 225)]


def _jitter(rng: random.Random, rgb: tuple[int, int, int],
            amount: int = 25) -> tuple[int, int, int]:
    return tuple(max(0, min(255, c + rng.randint(-amount, amount))) for c in rgb)


def _noise(rng: random.Random, img: Image, amount: int = 8) -> None:
    img.data = bytearray(max(0, min(255, v + rng.randint(-amount, amount)))
                         for v in img.data)


def _disc(img: Image, cx: float, cy: float, r: float, rgb) -> None:
    for y in range(img.height):
        for x in range(img.width):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                img.set_pixel(x, y, rgb)


def _rect(img: Image, x0: int, y0: int, w: int, h: int, rgb) -> None:
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            img.set_pixel(x, y, rgb)


def _triangle(img: Image, cx: float, cy: float, r: float, rgb) -> None:
    # Triangle isocèle pointe en haut : demi-largeur proportionnelle à y.
    for y in range(img.height):
        t = (y - (cy - r)) / (2 * r)
        if 0.0 <= t <= 1.0:
            half = r * t
            for x in range(img.width):
                if abs(x - cx) <= half:
                    img.set_pixel(x, y, rgb)


def make_image(label: str, rng: random.Random, size: int = 64) -> Image:
    img = Image.solid(size, size, rng.choice(_BACKGROUNDS))
    c = size / 2
    if label == "red_circles":
        for _ in range(rng.randint(1, 3)):
            _disc(img, c + rng.uniform(-size / 5, size / 5),
                  c + rng.uniform(-size / 5, size / 5),
                  rng.uniform(size / 6, size / 3.2),
                  _jitter(rng, (205, 35, 35)))
    elif label == "blue_squares":
        for _ in range(rng.randint(1, 2)):
            side = rng.randint(size // 3, size // 2)
            _rect(img, rng.randint(2, size - side - 2),
                  rng.randint(2, size - side - 2), side, side,
                  _jitter(rng, (35, 70, 205)))
    elif label == "green_triangles":
        _triangle(img, c + rng.uniform(-6, 6), c + rng.uniform(-6, 6),
                  rng.uniform(size / 3.4, size / 2.4),
                  _jitter(rng, (35, 165, 60)))
    elif label == "yellow_stripes":
        period = rng.choice([8, 10, 12, 16])
        horizontal = rng.random() < 0.5
        color = _jitter(rng, (235, 200, 30))
        for y in range(size):
            for x in range(size):
                if ((y if horizontal else x) // (period // 2)) % 2 == 0:
                    img.set_pixel(x, y, color)
    elif label == "purple_checker":
        cell = rng.choice([8, 16])
        color = _jitter(rng, (140, 60, 180))
        for y in range(size):
            for x in range(size):
                if (x // cell + y // cell) % 2 == 0:
                    img.set_pixel(x, y, color)
    elif label == "orange_dots":
        step = rng.choice([12, 16])
        color = _jitter(rng, (240, 130, 25))
        offset = rng.randint(0, step - 1)
        for gy in range(offset, size, step):
            for gx in range(offset, size, step):
                _disc(img, gx, gy, rng.uniform(2.5, 4.5), color)
    else:
        raise ValueError(f"classe inconnue : {label!r}")
    _noise(rng, img)
    return img


def generate_dataset(output: str | Path, per_class: int = 20, size: int = 64,
                     seed: int = 42) -> dict[str, int]:
    """Génère le dataset ; retourne le nombre d'images par classe."""
    output = Path(output)
    rng = random.Random(seed)
    counts: dict[str, int] = {}
    for label in CLASSES:
        for i in range(per_class):
            img = make_image(label, rng, size)
            save_image(img, output / label / f"{label}_{i:03d}.ppm")
        counts[label] = per_class
    return counts
