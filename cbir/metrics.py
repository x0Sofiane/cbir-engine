"""Métriques de similarité/distance et fusion pondérée des descripteurs.

Quatre métriques, toutes ramenées à une *distance* (plus petit = plus proche)
pour que le tri top-k soit uniforme :

- ``intersection`` : 1 - sum(min(a_i, b_i))          (histogrammes)
- ``chi_square``   : 0.5 * sum((a_i-b_i)^2/(a_i+b_i)) (histogrammes)
- ``euclidean``    : sqrt(sum((a_i-b_i)^2))
- ``cosine``       : 1 - (a.b)/(||a|| ||b||)

Fusion : chaque descripteur est d'abord normalisé, puis multiplié par la
racine de son poids et concaténé.

- Pour ``euclidean``/``cosine`` : chaque bloc est normalisé L2 (les
  histogrammes passent d'abord par une racine carrée, qui atténue les cases
  dominantes) ; tous les descripteurs participent.
- Pour ``intersection``/``chi_square`` : seuls les descripteurs histogrammes
  (valeurs >= 0) participent ; chaque bloc est normalisé L1 puis pondéré de
  sorte que le vecteur fusionné somme à 1, condition d'interprétation de
  ces deux métriques. Les blocs GLCM/Hu, à valeurs signées et échelles
  hétérogènes, en sont exclus — c'est un choix documenté, pas un oubli.
"""
from __future__ import annotations

import math

from .descriptors import ALL_DESCRIPTORS, DEFAULT_WEIGHTS, HISTOGRAM_DESCRIPTORS

METRICS = ("intersection", "chi_square", "euclidean", "cosine")
_HISTOGRAM_METRICS = ("intersection", "chi_square")


def _check(a: list[float], b: list[float]) -> None:
    if len(a) != len(b):
        raise ValueError(f"dimensions incompatibles : {len(a)} vs {len(b)}")


def histogram_intersection(a: list[float], b: list[float]) -> float:
    """Similarité dans [0, 1] pour des histogrammes normalisés L1."""
    _check(a, b)
    return sum(min(x, y) for x, y in zip(a, b))


def chi_square(a: list[float], b: list[float]) -> float:
    _check(a, b)
    return 0.5 * sum((x - y) ** 2 / (x + y)
                     for x, y in zip(a, b) if x + y > 0)


def euclidean(a: list[float], b: list[float]) -> float:
    _check(a, b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    _check(a, b)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def distance(a: list[float], b: list[float], metric: str) -> float:
    if metric == "intersection":
        return 1.0 - histogram_intersection(a, b)
    if metric == "chi_square":
        return chi_square(a, b)
    if metric == "euclidean":
        return euclidean(a, b)
    if metric == "cosine":
        return 1.0 - cosine_similarity(a, b)
    raise ValueError(f"métrique inconnue : {metric!r} (choix : {METRICS})")


def _scale_features(name: str, block: list[float]) -> list[float]:
    """Ramène GLCM/Hu à des échelles comparables avant normalisation L2.

    Sans cela, le contraste GLCM (0..~50) écraserait énergie/homogénéité
    (0..1) dans la direction du vecteur. Transformations bornées :
    contraste et dissimilarité en log/rapport au maximum théorique
    (16 niveaux -> contraste max 225, dissimilarité max 15), corrélation
    [-1, 1] -> [0, 1], moments de Hu (déjà en -log10) divisés par 5.
    """
    if name == "glcm":
        contrast, energy, homogeneity, correlation, dissimilarity = block
        return [
            math.log1p(max(0.0, contrast)) / math.log1p(225.0),
            energy,
            homogeneity,
            (max(-1.0, min(1.0, correlation)) + 1.0) / 2.0,
            max(0.0, dissimilarity) / 15.0,
        ]
    if name == "hu":
        return [v / 5.0 for v in block]
    return block


def fuse(descriptors: dict[str, list[float]], metric: str = "chi_square",
         weights: dict[str, float] | None = None) -> list[float]:
    """Concatène les descripteurs pondérés en un vecteur comparable.

    ``weights`` fusionne avec :data:`DEFAULT_WEIGHTS` (un poids à 0 désactive
    un descripteur).
    """
    if metric not in METRICS:
        raise ValueError(f"métrique inconnue : {metric!r} (choix : {METRICS})")
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        unknown = set(weights) - set(ALL_DESCRIPTORS)
        if unknown:
            raise ValueError(f"descripteurs inconnus : {sorted(unknown)}")
        w.update(weights)

    if metric in _HISTOGRAM_METRICS:
        names = [n for n in HISTOGRAM_DESCRIPTORS if w.get(n, 0) > 0]
        # Un bloc vide (ex. aucun contour dans une image unie) ne porte pas
        # d'information : son poids est redistribué sur les blocs présents,
        # pour que le vecteur fusionné somme toujours à 1.
        present = [n for n in names if sum(descriptors[n]) > 0]
        total_weight = sum(w[n] for n in present)
        if total_weight <= 0:
            raise ValueError("tous les poids des histogrammes sont nuls")
        fused: list[float] = []
        for name in names:
            block = descriptors[name]
            s = sum(block)
            scale = (w[name] / total_weight) / s if s > 0 else 0.0
            fused.extend(v * scale for v in block)
        return fused

    fused = []
    for name in ALL_DESCRIPTORS:
        if w.get(name, 0) <= 0:
            continue
        block = list(descriptors[name])
        if name in HISTOGRAM_DESCRIPTORS:
            block = [math.sqrt(max(0.0, v)) for v in block]
        else:
            block = _scale_features(name, block)
        norm = math.sqrt(sum(v * v for v in block))
        scale = math.sqrt(w[name]) / norm if norm > 0 else 0.0
        fused.extend(v * scale for v in block)
    return fused
