import tempfile
import unittest
from pathlib import Path

from cbir.benchmark import average_precision, precision_at_k
from cbir.dataset import generate_dataset
from cbir.descriptors import extract_descriptors
from cbir.image_io import Image
from cbir.index import Index, build_index
from cbir.metrics import (chi_square, cosine_similarity, distance, euclidean,
                          fuse, histogram_intersection)


class TestMetrics(unittest.TestCase):
    def test_intersection(self):
        self.assertAlmostEqual(
            histogram_intersection([0.5, 0.5], [0.5, 0.5]), 1.0)
        self.assertAlmostEqual(
            histogram_intersection([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertAlmostEqual(
            histogram_intersection([0.5, 0.5], [1.0, 0.0]), 0.5)

    def test_chi_square(self):
        self.assertAlmostEqual(chi_square([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertAlmostEqual(chi_square([1.0, 0.0], [0.0, 1.0]), 1.0)

    def test_euclidean_and_cosine(self):
        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([2, 0], [5, 0]), 1.0)
        self.assertAlmostEqual(distance([1, 0], [1, 0], "cosine"), 0.0)

    def test_unknown_metric(self):
        with self.assertRaises(ValueError):
            distance([1.0], [1.0], "manhattan")

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            euclidean([1.0], [1.0, 2.0])


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.desc = extract_descriptors(Image.solid(16, 16, (200, 30, 30)))

    def test_histogram_fusion_sums_to_one(self):
        for metric in ("intersection", "chi_square"):
            self.assertAlmostEqual(sum(fuse(self.desc, metric)), 1.0)

    def test_euclidean_fusion_includes_features(self):
        vec = fuse(self.desc, "euclidean")
        # 64 + 192 + 10 + 8 (histogrammes) + 5 (GLCM) + 7 (Hu)
        self.assertEqual(len(vec), 286)

    def test_zero_weight_disables(self):
        vec = fuse(self.desc, "euclidean", {"color_hsv": 0, "hu": 0})
        self.assertEqual(len(vec), 286 - 192 - 7)

    def test_unknown_descriptor_weight(self):
        with self.assertRaises(ValueError):
            fuse(self.desc, "euclidean", {"sift": 1.0})

    def test_self_distance_zero_all_metrics(self):
        for metric in ("intersection", "chi_square", "euclidean", "cosine"):
            vec = fuse(self.desc, metric)
            self.assertAlmostEqual(distance(vec, vec, metric), 0.0, places=9)


class TestIndex(unittest.TestCase):
    def _index(self):
        index = Index()
        index.add_image(Image.solid(16, 16, (220, 30, 30)), "rouge1", label="rouge")
        index.add_image(Image.solid(16, 16, (200, 40, 40)), "rouge2", label="rouge")
        index.add_image(Image.solid(16, 16, (30, 30, 220)), "bleu1", label="bleu")
        return index

    def test_search_nearest_same_color(self):
        results = self._index().search_image(
            Image.solid(16, 16, (215, 35, 35)), k=2)
        self.assertEqual([r.label for r in results], ["rouge", "rouge"])
        self.assertLessEqual(results[0].distance, results[1].distance)

    def test_exclude_self(self):
        index = self._index()
        results = index.search(index.get("rouge1").descriptors, k=0,
                               exclude_id="rouge1")
        self.assertNotIn("rouge1", [r.id for r in results])

    def test_save_load_roundtrip(self):
        index = self._index()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            index.save(path)
            loaded = Index.load(path)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded.labels(), {"bleu": 1, "rouge": 2})
        results = loaded.search_image(Image.solid(16, 16, (220, 30, 30)), k=1)
        self.assertEqual(results[0].id, "rouge1")

    def test_dataset_deterministic_and_indexable(self):
        with tempfile.TemporaryDirectory() as tmp:
            counts = generate_dataset(Path(tmp) / "ds", per_class=3, size=32)
            self.assertEqual(sum(counts.values()), 18)
            first = (Path(tmp) / "ds" / "red_circles"
                     / "red_circles_000.ppm").read_bytes()
            generate_dataset(Path(tmp) / "ds2", per_class=3, size=32)
            second = (Path(tmp) / "ds2" / "red_circles"
                      / "red_circles_000.ppm").read_bytes()
            self.assertEqual(first, second)  # même graine -> mêmes octets
            index = build_index(Path(tmp) / "ds")
            self.assertEqual(len(index), 18)
            self.assertEqual(len(index.labels()), 6)


class TestBenchmarkMath(unittest.TestCase):
    def test_precision_at_k(self):
        ranked = ["a", "b", "a", "a", "b"]
        self.assertAlmostEqual(precision_at_k(ranked, "a", 1), 1.0)
        self.assertAlmostEqual(precision_at_k(ranked, "a", 5), 0.6)

    def test_average_precision(self):
        # Pertinents aux rangs 1 et 3, 2 pertinents au total :
        # AP = (1/1 + 2/3) / 2
        self.assertAlmostEqual(
            average_precision(["a", "b", "a"], "a"), (1 + 2 / 3) / 2)
        self.assertAlmostEqual(average_precision(["b", "b"], "a"), 0.0)


if __name__ == "__main__":
    unittest.main()
