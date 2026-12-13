"""cbir-engine — recherche d'images par le contenu, descripteurs classiques.

Auteur : Sofiane (étudiant en licence informatique, Université Paris Cité).
Bibliothèque standard Python uniquement.
"""
from .descriptors import extract_descriptors
from .image_io import Image, load_image, save_image
from .index import Index, build_index

__version__ = "1.0.0"
__all__ = ["Image", "Index", "build_index", "extract_descriptors",
           "load_image", "save_image", "__version__"]
