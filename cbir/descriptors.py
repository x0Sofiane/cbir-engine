"""Descripteurs visuels classiques, implémentés from scratch (stdlib seule).

Chaque descripteur est un vecteur de flottants. Deux familles :

- **histogrammes** (valeurs >= 0, normalisés L1, somme = 1) :
  ``color_rgb``, ``color_hsv``, ``lbp``, ``edge_orientation`` ;
- **vecteurs de caractéristiques** (échelles hétérogènes) :
  ``glcm`` (texture), ``hu`` (forme).

La fusion pondérée (voir :mod:`cbir.metrics`) traite les deux familles
différemment selon la métrique choisie.
"""
from __future__ import annotations

import colorsys
import math

from .image_io import Image

HISTOGRAM_DESCRIPTORS = ("color_rgb", "color_hsv", "lbp", "edge_orientation")
FEATURE_DESCRIPTORS = ("glcm", "hu")
ALL_DESCRIPTORS = HISTOGRAM_DESCRIPTORS + FEATURE_DESCRIPTORS

DEFAULT_WEIGHTS: dict[str, float] = {
    "color_rgb": 1.0,
    "color_hsv": 0.7,
    "lbp": 1.0,
    "edge_orientation": 0.5,
    "glcm": 0.5,
    "hu": 0.3,
}


def _l1_normalize(vec: list[float]) -> list[float]:
    total = sum(vec)
    if total <= 0:
        return [0.0] * len(vec)
    return [v / total for v in vec]


# ------------------------------------------------------------- couleur RGB

def color_histogram_rgb(img: Image, bins_per_channel: int = 4) -> list[float]:
    """Histogramme couleur RGB quantifié : ``bins**3`` cases (64 par défaut).

    Chaque canal est quantifié sur ``bins_per_channel`` intervalles égaux de
    [0, 255] ; l'indice de case est ``(r * B + g) * B + b``. Normalisé L1.
    """
    img = img.to_rgb()
    b = bins_per_channel
    hist = [0.0] * (b ** 3)
    shift = 256 // b
    d = img.data
    for i in range(0, len(d), 3):
        r = min(b - 1, d[i] // shift)
        g = min(b - 1, d[i + 1] // shift)
        bl = min(b - 1, d[i + 2] // shift)
        hist[(r * b + g) * b + bl] += 1.0
    return _l1_normalize(hist)


def color_histogram_hsv(img: Image, h_bins: int = 12, s_bins: int = 4,
                        v_bins: int = 4) -> list[float]:
    """Histogramme HSV quantifié (12*4*4 = 192 cases par défaut), normalisé L1.

    La teinte (H) sépare mieux les couleurs « perçues » que RGB ; S et V
    distinguent les teintes ternes/claires des teintes saturées/sombres.
    """
    img = img.to_rgb()
    hist = [0.0] * (h_bins * s_bins * v_bins)
    d = img.data
    for i in range(0, len(d), 3):
        h, s, v = colorsys.rgb_to_hsv(d[i] / 255, d[i + 1] / 255, d[i + 2] / 255)
        hi = min(h_bins - 1, int(h * h_bins))
        si = min(s_bins - 1, int(s * s_bins))
        vi = min(v_bins - 1, int(v * v_bins))
        hist[(hi * s_bins + si) * v_bins + vi] += 1.0
    return _l1_normalize(hist)


# --------------------------------------------------------------------- LBP

# Voisins dans le sens horaire en partant du haut-gauche.
_LBP_OFFSETS = [(-1, -1), (0, -1), (1, -1), (1, 0),
                (1, 1), (0, 1), (-1, 1), (-1, 0)]


def _uniform_bin(code: int) -> int:
    """Motifs « uniformes » LBP : <= 2 transitions 0/1 circulaires.

    Un motif uniforme est rangé selon son nombre de bits à 1 (0..8) ; tous
    les motifs non uniformes partagent la case 9. Total : 10 cases.
    """
    bits = [(code >> i) & 1 for i in range(8)]
    transitions = sum(1 for i in range(8) if bits[i] != bits[(i + 1) % 8])
    return sum(bits) if transitions <= 2 else 9


_UNIFORM_TABLE = [_uniform_bin(c) for c in range(256)]


def lbp_histogram(img: Image) -> list[float]:
    """Histogramme LBP uniforme (10 cases), normalisé L1.

    Pour chaque pixel intérieur, on compare ses 8 voisins au pixel central :
    bit = 1 si voisin >= centre. Le code 8 bits décrit la micro-texture
    locale ; il est invariant aux changements monotones d'éclairage.
    """
    gray = img.grayscale()
    w, h = img.width, img.height
    hist = [0.0] * 10
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            centre = gray[y * w + x]
            code = 0
            for bit, (dx, dy) in enumerate(_LBP_OFFSETS):
                if gray[(y + dy) * w + (x + dx)] >= centre:
                    code |= 1 << bit
            hist[_UNIFORM_TABLE[code]] += 1.0
    return _l1_normalize(hist)


# -------------------------------------------------------------------- GLCM

def glcm_matrix(img: Image, levels: int = 16, offset: tuple[int, int] = (1, 0)
                ) -> list[list[float]]:
    """Matrice de co-occurrence normalisée (symétrique) pour un décalage.

    ``P[i][j]`` = probabilité qu'un pixel de niveau quantifié ``i`` ait un
    voisin, au décalage ``offset``, de niveau ``j``. La symétrisation
    (on compte aussi le couple inverse) rend la matrice indépendante du
    sens du décalage.
    """
    gray = img.grayscale()
    w, h = img.width, img.height
    dx, dy = offset
    step = 256 // levels
    q = [min(levels - 1, v // step) for v in gray]
    mat = [[0.0] * levels for _ in range(levels)]
    total = 0
    for y in range(h):
        for x in range(w):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                a, b = q[y * w + x], q[ny * w + nx]
                mat[a][b] += 1.0
                mat[b][a] += 1.0
                total += 2
    if total:
        mat = [[v / total for v in row] for row in mat]
    return mat


def glcm_features_from_matrix(p: list[list[float]]) -> list[float]:
    """[contraste, énergie, homogénéité, corrélation, dissimilarité].

    - contraste      = sum (i-j)^2 * P[i][j]
    - énergie        = sum P[i][j]^2          (uniformité de la texture)
    - homogénéité    = sum P[i][j] / (1+|i-j|)
    - corrélation    = sum (i-mu_i)(j-mu_j) P[i][j] / (sigma_i sigma_j)
    - dissimilarité  = sum |i-j| * P[i][j]
    """
    levels = len(p)
    contrast = energy = homogeneity = dissimilarity = 0.0
    mu_i = mu_j = 0.0
    for i in range(levels):
        for j in range(levels):
            v = p[i][j]
            if v == 0.0:
                continue
            d = i - j
            contrast += d * d * v
            energy += v * v
            homogeneity += v / (1 + abs(d))
            dissimilarity += abs(d) * v
            mu_i += i * v
            mu_j += j * v
    var_i = var_j = cov = 0.0
    for i in range(levels):
        for j in range(levels):
            v = p[i][j]
            if v == 0.0:
                continue
            var_i += (i - mu_i) ** 2 * v
            var_j += (j - mu_j) ** 2 * v
            cov += (i - mu_i) * (j - mu_j) * v
    denom = math.sqrt(var_i * var_j)
    correlation = cov / denom if denom > 0 else 1.0
    return [contrast, energy, homogeneity, correlation, dissimilarity]


def glcm_descriptor(img: Image, levels: int = 16) -> list[float]:
    """Caractéristiques GLCM moyennées sur 4 directions (0°, 45°, 90°, 135°).

    La moyenne sur les directions donne une invariance approximative à la
    rotation de la texture. Vecteur de 5 valeurs.
    """
    offsets = [(1, 0), (1, 1), (0, 1), (-1, 1)]
    feats = [glcm_features_from_matrix(glcm_matrix(img, levels, off))
             for off in offsets]
    return [sum(f[k] for f in feats) / len(feats) for k in range(5)]


# --------------------------------------------------------- moments de Hu

def hu_moments(img: Image) -> list[float]:
    """7 moments de Hu (forme), transformés en ``-signe(h)*log10(|h|)``.

    Invariants (en théorie) à la translation, à l'échelle et à la rotation.
    Calculés sur l'intensité en niveaux de gris. La transformée log
    ramène des valeurs minuscules (1e-5..1e-12) à une échelle comparable
    aux autres descripteurs.
    """
    gray = img.grayscale()
    w, h = img.width, img.height

    def raw_moment(p: int, q: int) -> float:
        return sum((x ** p) * (y ** q) * gray[y * w + x]
                   for y in range(h) for x in range(w))

    m00 = raw_moment(0, 0)
    if m00 == 0:
        return [0.0] * 7
    x_bar = raw_moment(1, 0) / m00
    y_bar = raw_moment(0, 1) / m00

    def central(p: int, q: int) -> float:
        return sum(((x - x_bar) ** p) * ((y - y_bar) ** q) * gray[y * w + x]
                   for y in range(h) for x in range(w))

    def eta(p: int, q: int) -> float:  # moment central normalisé (échelle)
        return central(p, q) / (m00 ** (1 + (p + q) / 2))

    e20, e02, e11 = eta(2, 0), eta(0, 2), eta(1, 1)
    e30, e12, e21, e03 = eta(3, 0), eta(1, 2), eta(2, 1), eta(0, 3)
    hu = [
        e20 + e02,
        (e20 - e02) ** 2 + 4 * e11 ** 2,
        (e30 - 3 * e12) ** 2 + (3 * e21 - e03) ** 2,
        (e30 + e12) ** 2 + (e21 + e03) ** 2,
        (e30 - 3 * e12) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2)
        + (3 * e21 - e03) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2),
        (e20 - e02) * ((e30 + e12) ** 2 - (e21 + e03) ** 2)
        + 4 * e11 * (e30 + e12) * (e21 + e03),
        (3 * e21 - e03) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2)
        - (e30 - 3 * e12) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2),
    ]
    return [-math.copysign(math.log10(abs(v)), v) if v != 0 else 0.0 for v in hu]


# ------------------------------------------------- orientation des contours

def edge_orientation_histogram(img: Image, bins: int = 8) -> list[float]:
    """Histogramme des orientations de gradient (Sobel), pondéré par magnitude.

    L'orientation est prise modulo pi (un contour n'a pas de sens), découpée
    en ``bins`` secteurs. Normalisé L1.
    """
    gray = img.grayscale()
    w, h = img.width, img.height
    hist = [0.0] * bins
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx = (gray[(y - 1) * w + x + 1] + 2 * gray[y * w + x + 1]
                  + gray[(y + 1) * w + x + 1]
                  - gray[(y - 1) * w + x - 1] - 2 * gray[y * w + x - 1]
                  - gray[(y + 1) * w + x - 1])
            gy = (gray[(y + 1) * w + x - 1] + 2 * gray[(y + 1) * w + x]
                  + gray[(y + 1) * w + x + 1]
                  - gray[(y - 1) * w + x - 1] - 2 * gray[(y - 1) * w + x]
                  - gray[(y - 1) * w + x + 1])
            magnitude = math.hypot(gx, gy)
            if magnitude == 0:
                continue
            angle = math.atan2(gy, gx) % math.pi
            hist[min(bins - 1, int(angle / math.pi * bins))] += magnitude
    return _l1_normalize(hist)


# ------------------------------------------------------------------- façade

def extract_descriptors(img: Image) -> dict[str, list[float]]:
    """Tous les descripteurs d'une image, sous forme de dict nom -> vecteur."""
    return {
        "color_rgb": color_histogram_rgb(img),
        "color_hsv": color_histogram_hsv(img),
        "lbp": lbp_histogram(img),
        "edge_orientation": edge_orientation_histogram(img),
        "glcm": glcm_descriptor(img),
        "hu": hu_moments(img),
    }
