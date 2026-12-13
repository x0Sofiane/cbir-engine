"""Benchmark reproductible : précision@k, MAP et temps, en leave-one-out.

Chaque image du dataset sert de requête contre toutes les autres (elle-même
exclue) ; un résultat est pertinent s'il partage l'étiquette de la requête.

- précision@k : fraction de pertinents parmi les k premiers, moyennée ;
- MAP : moyenne des précisions moyennes (AP) par requête, où
  AP = (somme des précisions aux rangs pertinents) / (nombre de pertinents).
"""
from __future__ import annotations

import time
from pathlib import Path

from .index import Index, build_index
from .metrics import METRICS


def precision_at_k(ranked_labels: list[str], query_label: str, k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for label in ranked_labels[:k] if label == query_label)
    return hits / k


def average_precision(ranked_labels: list[str], query_label: str) -> float:
    relevant_total = sum(1 for label in ranked_labels if label == query_label)
    if relevant_total == 0:
        return 0.0
    hits = 0
    total = 0.0
    for rank, label in enumerate(ranked_labels, start=1):
        if label == query_label:
            hits += 1
            total += hits / rank
    return total / relevant_total


def run_benchmark(dataset_dir: str | Path, ks: tuple[int, ...] = (1, 5, 10),
                  metrics: tuple[str, ...] = METRICS,
                  weights: dict[str, float] | None = None) -> dict:
    start = time.perf_counter()
    index: Index = build_index(dataset_dir)
    index_seconds = time.perf_counter() - start
    if len(index) < 2:
        raise ValueError("dataset trop petit pour un benchmark (2 images min)")

    report: dict = {
        "dataset": str(dataset_dir),
        "images": len(index),
        "classes": index.labels(),
        "index_seconds": round(index_seconds, 4),
        "index_ms_per_image": round(1000 * index_seconds / len(index), 3),
        "metrics": {},
    }
    for metric in metrics:
        precisions = {k: [] for k in ks}
        aps: list[float] = []
        per_class_p: dict[str, list[float]] = {}
        query_start = time.perf_counter()
        for entry in index.entries:
            results = index.search(entry.descriptors, k=0, metric=metric,
                                   weights=weights, exclude_id=entry.id)
            ranked = [r.label for r in results]
            for k in ks:
                precisions[k].append(precision_at_k(ranked, entry.label, k))
            aps.append(average_precision(ranked, entry.label))
            per_class_p.setdefault(entry.label, []).append(
                precision_at_k(ranked, entry.label, 5))
        query_seconds = time.perf_counter() - query_start
        report["metrics"][metric] = {
            **{f"precision@{k}": round(sum(v) / len(v), 4)
               for k, v in precisions.items()},
            "map": round(sum(aps) / len(aps), 4),
            "query_ms_mean": round(1000 * query_seconds / len(index), 3),
            "precision@5_by_class": {
                label: round(sum(v) / len(v), 4)
                for label, v in sorted(per_class_p.items())},
        }
    return report


def format_report(report: dict) -> str:
    lines = [
        f"Dataset : {report['dataset']} "
        f"({report['images']} images, {len(report['classes'])} classes)",
        f"Indexation : {report['index_seconds']} s "
        f"({report['index_ms_per_image']} ms/image)",
        "",
        f"{'métrique':<14}{'P@1':>7}{'P@5':>7}{'P@10':>7}{'MAP':>8}"
        f"{'requête (ms)':>14}",
    ]
    for metric, m in report["metrics"].items():
        lines.append(
            f"{metric:<14}{m['precision@1']:>7.4f}{m['precision@5']:>7.4f}"
            f"{m['precision@10']:>7.4f}{m['map']:>8.4f}"
            f"{m['query_ms_mean']:>14.3f}")
    lines.append("")
    lines.append("Précision@5 par classe (métrique chi_square) :")
    ref = report["metrics"].get("chi_square") or next(
        iter(report["metrics"].values()))
    for label, value in ref["precision@5_by_class"].items():
        lines.append(f"  {label:<20}{value:.4f}")
    return "\n".join(lines)
