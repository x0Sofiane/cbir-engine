"""Interface en ligne de commande.

Exemples :
    python -m cbir generate-dataset --output dataset --per-class 20
    python -m cbir index --input dataset --output index.json
    python -m cbir query --index index.json --image dataset/red_circles/red_circles_000.ppm
    python -m cbir query --index index.json --id red_circles/red_circles_000.ppm --metric cosine
    python -m cbir benchmark --dataset dataset --output benchmark.json
    python -m cbir serve --index index.json --port 8000
    python -m cbir describe --image photo.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import serve
from .benchmark import format_report, run_benchmark
from .dataset import generate_dataset
from .descriptors import extract_descriptors
from .image_io import load_image
from .index import Index, build_index
from .metrics import METRICS


def _parse_weights(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    weights = json.loads(text)
    if not isinstance(weights, dict):
        raise ValueError("--weights doit être un objet JSON, ex. '{\"lbp\": 2}'")
    return {k: float(v) for k, v in weights.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbir",
        description="Moteur de recherche d'images par le contenu (CBIR), "
                    "descripteurs classiques, stdlib Python uniquement.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-dataset", help="génère le dataset synthétique")
    p.add_argument("--output", default="dataset")
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("index", help="indexe un répertoire d'images")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="index.json")

    p = sub.add_parser("query", help="recherche les images les plus proches")
    p.add_argument("--index", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="image d'exemple (PNG/PPM/PGM)")
    group.add_argument("--id", help="identifiant d'une image déjà indexée")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--metric", choices=METRICS, default="chi_square")
    p.add_argument("--weights", help='poids JSON, ex. \'{"lbp": 2, "hu": 0}\'')
    p.add_argument("--json", action="store_true", help="sortie JSON")

    p = sub.add_parser("benchmark", help="précision@k / MAP en leave-one-out")
    p.add_argument("--dataset", default="dataset")
    p.add_argument("--output", help="écrit aussi le rapport JSON dans ce fichier")
    p.add_argument("--weights")

    p = sub.add_parser("serve", help="lance l'API web et la page de démo")
    p.add_argument("--index", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("describe", help="affiche les descripteurs d'une image")
    p.add_argument("--image", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate-dataset":
            counts = generate_dataset(args.output, args.per_class,
                                      args.size, args.seed)
            total = sum(counts.values())
            print(f"{total} images générées dans {args.output}/ "
                  f"({len(counts)} classes, graine {args.seed})")
        elif args.command == "index":
            index = build_index(args.input)
            index.save(args.output)
            print(f"{len(index)} images indexées -> {args.output} "
                  f"(classes : {index.labels()})")
        elif args.command == "query":
            index = Index.load(args.index)
            weights = _parse_weights(args.weights)
            if args.image:
                results = index.search_image(
                    load_image(args.image), k=args.k, metric=args.metric,
                    weights=weights)
            else:
                entry = index.get(args.id)
                results = index.search(
                    entry.descriptors, k=args.k, metric=args.metric,
                    weights=weights, exclude_id=entry.id)
            if args.json:
                print(json.dumps(
                    [{"id": r.id, "label": r.label,
                      "distance": round(r.distance, 6),
                      "score": round(r.score, 6)} for r in results],
                    ensure_ascii=False, indent=2))
            else:
                for rank, r in enumerate(results, start=1):
                    print(f"{rank:>3}. {r.id:<45} {r.label:<20} "
                          f"distance={r.distance:.4f}")
        elif args.command == "benchmark":
            if not Path(args.dataset).is_dir():
                print(f"Dataset absent, génération dans {args.dataset}/ …")
                generate_dataset(args.dataset)
            report = run_benchmark(args.dataset,
                                   weights=_parse_weights(args.weights))
            print(format_report(report))
            if args.output:
                Path(args.output).write_text(
                    json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                print(f"\nRapport JSON : {args.output}")
        elif args.command == "serve":
            serve(Index.load(args.index), args.host, args.port)
        elif args.command == "describe":
            descriptors = extract_descriptors(load_image(args.image))
            for name, vec in descriptors.items():
                preview = ", ".join(f"{v:.4f}" for v in vec[:6])
                print(f"{name:<18} dim={len(vec):<4} [{preview}, …]")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
