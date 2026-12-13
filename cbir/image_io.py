"""Lecture/écriture d'images sans dépendance externe.

Formats pris en charge :
- PPM (P6 binaire, P3 texte) et PGM (P5 binaire, P2 texte), maxval <= 255 ;
- PNG 8 bits, non entrelacé, types couleur 0 (gris), 2 (RGB), 3 (palette),
  4 (gris+alpha) et 6 (RGBA), via ``zlib``/``struct`` de la bibliothèque
  standard. L'alpha est ignoré (pas de composition sur fond).

Une image est représentée par la classe :class:`Image` : dimensions, nombre
de canaux (1 ou 3) et pixels aplatis ligne par ligne dans un ``bytearray``.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Image:
    width: int
    height: int
    channels: int  # 1 (gris) ou 3 (RGB)
    data: bytearray  # longueur width * height * channels, valeurs 0..255

    def __post_init__(self) -> None:
        if self.channels not in (1, 3):
            raise ValueError("channels doit valoir 1 ou 3")
        expected = self.width * self.height * self.channels
        if len(self.data) != expected:
            raise ValueError(f"data: {len(self.data)} octets, {expected} attendus")

    @classmethod
    def solid(cls, width: int, height: int, rgb: tuple[int, int, int]) -> "Image":
        return cls(width, height, 3, bytearray(bytes(rgb) * (width * height)))

    def pixel(self, x: int, y: int) -> tuple[int, ...]:
        i = (y * self.width + x) * self.channels
        return tuple(self.data[i:i + self.channels])

    def set_pixel(self, x: int, y: int, rgb: tuple[int, ...]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * self.channels
            self.data[i:i + self.channels] = bytes(
                max(0, min(255, int(v))) for v in rgb[:self.channels])

    def grayscale(self) -> list[int]:
        """Niveaux de gris (luminance Rec. 601), liste aplatie de longueur w*h."""
        if self.channels == 1:
            return list(self.data)
        d = self.data
        return [(299 * d[i] + 587 * d[i + 1] + 114 * d[i + 2]) // 1000
                for i in range(0, len(d), 3)]

    def to_rgb(self) -> "Image":
        if self.channels == 3:
            return Image(self.width, self.height, 3, bytearray(self.data))
        out = bytearray(self.width * self.height * 3)
        for i, v in enumerate(self.data):
            out[3 * i:3 * i + 3] = bytes((v, v, v))
        return Image(self.width, self.height, 3, out)


# ---------------------------------------------------------------- PPM / PGM

def _pnm_tokens(raw: bytes):
    """Itère sur les jetons d'un en-tête PNM en sautant les commentaires #."""
    i, n = 0, len(raw)
    while i < n:
        c = raw[i:i + 1]
        if c == b"#":
            while i < n and raw[i:i + 1] not in (b"\n", b"\r"):
                i += 1
        elif c.isspace():
            i += 1
        else:
            j = i
            while j < n and not raw[j:j + 1].isspace() and raw[j:j + 1] != b"#":
                j += 1
            yield raw[i:j], j
            i = j


def decode_pnm(raw: bytes) -> Image:
    tokens = _pnm_tokens(raw)
    magic, pos = next(tokens)
    if magic not in (b"P2", b"P3", b"P5", b"P6"):
        raise ValueError(f"magic PNM non pris en charge : {magic!r}")
    width_t, _ = next(tokens)
    height_t, _ = next(tokens)
    maxval_t, pos = next(tokens)
    width, height, maxval = int(width_t), int(height_t), int(maxval_t)
    if not (0 < maxval <= 255):
        raise ValueError("maxval > 255 non pris en charge")
    channels = 3 if magic in (b"P3", b"P6") else 1
    count = width * height * channels
    if magic in (b"P5", b"P6"):  # binaire : un unique blanc après maxval
        body = raw[pos + 1:pos + 1 + count]
        if len(body) < count:
            raise ValueError("fichier PNM tronqué")
        data = bytearray(body)
    else:  # texte
        values = [int(t) for t, _ in tokens]
        if len(values) < count:
            raise ValueError("fichier PNM tronqué")
        data = bytearray(values[:count])
    if maxval != 255:
        data = bytearray(v * 255 // maxval for v in data)
    return Image(width, height, channels, data)


def encode_pnm(img: Image) -> bytes:
    magic = b"P6" if img.channels == 3 else b"P5"
    header = magic + f"\n{img.width} {img.height}\n255\n".encode()
    return header + bytes(img.data)


# --------------------------------------------------------------------- PNG

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def encode_png(img: Image) -> bytes:
    color_type = 2 if img.channels == 3 else 0
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, color_type, 0, 0, 0)
    stride = img.width * img.channels
    raw = b"".join(b"\x00" + bytes(img.data[y * stride:(y + 1) * stride])
                   for y in range(img.height))
    return (_PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(raw, 6))
            + _png_chunk(b"IEND", b""))


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    """Inverse les filtres PNG (None/Sub/Up/Average/Paeth), ligne par ligne."""
    stride = width * bpp
    out = bytearray(height * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        line = bytearray(raw[pos + 1:pos + 1 + stride])
        pos += 1 + stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + (left + prev[i]) // 2) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif ftype != 0:
            raise ValueError(f"filtre PNG inconnu : {ftype}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return out


def decode_png(raw: bytes) -> Image:
    if not raw.startswith(_PNG_SIGNATURE):
        raise ValueError("signature PNG absente")
    pos = len(_PNG_SIGNATURE)
    width = height = color_type = None
    palette: bytes = b""
    idat = bytearray()
    while pos + 8 <= len(raw):
        (length,) = struct.unpack(">I", raw[pos:pos + 4])
        kind = raw[pos + 4:pos + 8]
        payload = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", payload)
            if depth != 8:
                raise ValueError(f"profondeur PNG {depth} non prise en charge (8 attendu)")
            if interlace != 0:
                raise ValueError("PNG entrelacé (Adam7) non pris en charge")
            if color_type not in _PNG_CHANNELS:
                raise ValueError(f"type couleur PNG {color_type} non pris en charge")
        elif kind == b"PLTE":
            palette = payload
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            break
    if width is None:
        raise ValueError("chunk IHDR absent")
    src_channels = _PNG_CHANNELS[color_type]
    pixels = _unfilter(zlib.decompress(bytes(idat)), width, height, src_channels)
    if color_type == 0:
        return Image(width, height, 1, pixels)
    if color_type == 2:
        return Image(width, height, 3, pixels)
    out = bytearray(width * height * 3)
    for i in range(width * height):
        if color_type == 3:  # palette
            idx = pixels[i] * 3
            out[3 * i:3 * i + 3] = palette[idx:idx + 3].ljust(3, b"\x00")
        elif color_type == 4:  # gris + alpha -> gris répété
            v = pixels[2 * i]
            out[3 * i:3 * i + 3] = bytes((v, v, v))
        else:  # RGBA -> RGB (alpha ignoré)
            out[3 * i:3 * i + 3] = pixels[4 * i:4 * i + 3]
    return Image(width, height, 3, out)


# ------------------------------------------------------------------ façade

def decode_image(raw: bytes) -> Image:
    if raw.startswith(_PNG_SIGNATURE):
        return decode_png(raw)
    if raw[:2] in (b"P2", b"P3", b"P5", b"P6"):
        return decode_pnm(raw)
    raise ValueError("format non reconnu (PNG ou PPM/PGM attendu)")


def load_image(path: str | Path) -> Image:
    return decode_image(Path(path).read_bytes())


def save_image(img: Image, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode_png(img) if path.suffix.lower() == ".png" else encode_pnm(img)
    path.write_bytes(data)
