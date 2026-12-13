"""Index persistant (JSON) et recherche top-k par similarité.

L'index stocke, pour chaque image, son identifiant, son chemin, son étiquette
(classe, déduite du dossier parent lors de l'indexation d'un répertoire) et
ses descripteurs bruts. La fusion pondérée est recalculée à la requête, ce
qui permet de changer poids/métrique sans réindexer. La recherche est un
balayage linéaire exact : adapté à quelques milliers d'images, pas à un
catalogue web (voir « Limites » du README).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .descriptors import extract_descriptors
from .image_io import Image, load_image
from .metrics import distance, fuse

INDEX_VERSION = 1
IMAGE_SUFFIXES = (".ppm", ".pgm", ".png")


@dataclass
class Entry:
    id: str
    path: str
    label: str
    descriptors: dict[str, list[float]]


@dataclass
class SearchResult:
    id: str
    path: str
    label: str
    distance: float

    @property
    def score(self) -> float:
        """Score de similarité borné pour l'affichage : 1 / (1 + distance)."""
        return 1.0 / (1.0 + self.distance)


@dataclass
class Index:
    entries: list[Entry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def add_image(self, img: Image, entry_id: str, path: str = "",
                  label: str = "") -> Entry:
        entry = Entry(entry_id, path, label, extract_descriptors(img))
        self.entries = [e for e in self.entries if e.id != entry_id]
        self.entries.append(entry)
        return entry

    def add_file(self, path: str | Path, label: str | None = None,
                 root: str | Path | None = None) -> Entry:
        path = Path(path)
        entry_id = str(path.relative_to(root)) if root else path.name
        if label is None:
            label = path.parent.name
        return self.add_image(load_image(path), entry_id, str(path), label)

    def get(self, entry_id: str) -> Entry:
        for entry in self.entries:
            if entry.id == entry_id:
                return entry
        raise KeyError(f"identifiant absent de l'index : {entry_id!r}")

    def labels(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.label] = counts.get(entry.label, 0) + 1
        return dict(sorted(counts.items()))

    def search(self, query_descriptors: dict[str, list[float]], k: int = 10,
               metric: str = "chi_square",
               weights: dict[str, float] | None = None,
               exclude_id: str | None = None) -> list[SearchResult]:
        """Top-k plus proches voisins (distance croissante)."""
        query_vec = fuse(query_descriptors, metric, weights)
        scored = []
        for entry in self.entries:
            if entry.id == exclude_id:
                continue
            vec = fuse(entry.descriptors, metric, weights)
            scored.append(SearchResult(entry.id, entry.path, entry.label,
                                       distance(query_vec, vec, metric)))
        scored.sort(key=lambda r: (r.distance, r.id))
        return scored[:k] if k > 0 else scored

    def search_image(self, img: Image, **kwargs) -> list[SearchResult]:
        return self.search(extract_descriptors(img), **kwargs)

    # ---------------------------------------------------------- persistance

    def save(self, path: str | Path) -> None:
        payload = {
            "version": INDEX_VERSION,
            "created_unix": int(time.time()),
            "entries": [
                {"id": e.id, "path": e.path, "label": e.label,
                 "descriptors": e.descriptors}
                for e in self.entries
            ],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Index":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION:
            raise ValueError(f"version d'index non prise en charge : "
                             f"{payload.get('version')!r}")
        return cls([Entry(e["id"], e["path"], e["label"], e["descriptors"])
                    for e in payload["entries"]])


def build_index(directory: str | Path) -> Index:
    """Indexe récursivement les images d'un répertoire.

    L'étiquette d'une image est le nom de son dossier parent (convention
    ``dataset/<classe>/<image>.ppm``) ; l'identifiant est le chemin relatif.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(str(directory))
    index = Index()
    files = sorted(p for p in directory.rglob("*")
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    for path in files:
        index.add_file(path, root=directory)
    return index
