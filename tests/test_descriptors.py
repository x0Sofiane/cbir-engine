import unittest

from cbir.descriptors import (color_histogram_hsv, color_histogram_rgb,
                              edge_orientation_histogram, extract_descriptors,
                              glcm_descriptor, glcm_features_from_matrix,
                              glcm_matrix, hu_moments, lbp_histogram)
from cbir.image_io import Image, decode_image, encode_png, encode_pnm


def checker(size=16, cell=4):
    img = Image.solid(size, size, (255, 255, 255))
    for y in range(size):
        for x in range(size):
            if (x // cell + y // cell) % 2:
                img.set_pixel(x, y, (0, 0, 0))
    return img


class TestImageIO(unittest.TestCase):
    def test_ppm_roundtrip(self):
        img = checker()
        self.assertEqual(decode_image(encode_pnm(img)).data, img.data)

    def test_png_roundtrip(self):
        img = checker()
        back = decode_image(encode_png(img))
        self.assertEqual((back.width, back.height, back.channels), (16, 16, 3))
        self.assertEqual(back.data, img.data)

    def test_pgm_text(self):
        img = decode_image(b"P2\n2 2\n255\n0 128 200 255\n")
        self.assertEqual(list(img.data), [0, 128, 200, 255])

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            decode_image(b"GIF89a....")


class TestColorHistograms(unittest.TestCase):
    def test_solid_red_single_bin(self):
        hist = color_histogram_rgb(Image.solid(8, 8, (255, 0, 0)))
        self.assertEqual(len(hist), 64)
        self.assertAlmostEqual(sum(hist), 1.0)
        self.assertAlmostEqual(max(hist), 1.0)
        # r=3, g=0, b=0 -> indice (3*4+0)*4+0 = 48
        self.assertAlmostEqual(hist[48], 1.0)

    def test_half_half(self):
        img = Image.solid(8, 8, (255, 0, 0))
        for y in range(8):
            for x in range(4, 8):
                img.set_pixel(x, y, (0, 0, 255))
        hist = color_histogram_rgb(img)
        self.assertAlmostEqual(hist[48], 0.5)
        self.assertAlmostEqual(hist[3], 0.5)  # bleu pur : (0*4+0)*4+3

    def test_hsv_normalized(self):
        hist = color_histogram_hsv(Image.solid(8, 8, (0, 200, 0)))
        self.assertEqual(len(hist), 192)
        self.assertAlmostEqual(sum(hist), 1.0)
        self.assertAlmostEqual(max(hist), 1.0)


class TestLBP(unittest.TestCase):
    def test_uniform_image_all_ones_code(self):
        # Image constante : tous les voisins >= centre -> code 255,
        # motif uniforme à 8 bits -> case 8.
        hist = lbp_histogram(Image.solid(10, 10, (128, 128, 128)))
        self.assertAlmostEqual(hist[8], 1.0)

    def test_checkerboard_has_texture(self):
        hist = lbp_histogram(checker(16, 1))
        self.assertAlmostEqual(sum(hist), 1.0)
        self.assertLess(hist[8], 1.0)


class TestGLCM(unittest.TestCase):
    def test_uniform_image(self):
        feats = glcm_descriptor(Image.solid(10, 10, (100, 100, 100)))
        contrast, energy, homogeneity, correlation, dissimilarity = feats
        self.assertAlmostEqual(contrast, 0.0)
        self.assertAlmostEqual(energy, 1.0)
        self.assertAlmostEqual(homogeneity, 1.0)
        self.assertAlmostEqual(dissimilarity, 0.0)

    def test_checkerboard_contrast_positive(self):
        feats = glcm_descriptor(checker(16, 1))
        self.assertGreater(feats[0], 0.0)   # contraste
        self.assertLess(feats[1], 1.0)      # énergie

    def test_matrix_sums_to_one_and_symmetric(self):
        mat = glcm_matrix(checker(), levels=4, offset=(1, 0))
        self.assertAlmostEqual(sum(sum(r) for r in mat), 1.0)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(mat[i][j], mat[j][i])

    def test_features_identity_matrix(self):
        p = [[0.5, 0.0], [0.0, 0.5]]
        contrast, energy, homogeneity, correlation, _ = \
            glcm_features_from_matrix(p)
        self.assertAlmostEqual(contrast, 0.0)
        self.assertAlmostEqual(energy, 0.5)
        self.assertAlmostEqual(homogeneity, 1.0)
        self.assertAlmostEqual(correlation, 1.0)


class TestHuAndEdges(unittest.TestCase):
    def test_hu_translation_invariance(self):
        a = Image.solid(32, 32, (0, 0, 0))
        b = Image.solid(32, 32, (0, 0, 0))
        for y in range(4, 12):
            for x in range(4, 12):
                a.set_pixel(x, y, (255, 255, 255))
        for y in range(16, 24):
            for x in range(18, 26):
                b.set_pixel(x, y, (255, 255, 255))
        for va, vb in zip(hu_moments(a), hu_moments(b)):
            self.assertAlmostEqual(va, vb, places=5)

    def test_hu_black_image(self):
        self.assertEqual(hu_moments(Image.solid(8, 8, (0, 0, 0))), [0.0] * 7)

    def test_vertical_stripes_orientation(self):
        img = Image.solid(16, 16, (255, 255, 255))
        for y in range(16):
            for x in range(16):
                if (x // 4) % 2:
                    img.set_pixel(x, y, (0, 0, 0))
        hist = edge_orientation_histogram(img)
        self.assertAlmostEqual(sum(hist), 1.0)
        # Gradients horizontaux -> angle 0 (mod pi) -> première case.
        self.assertGreater(hist[0], 0.9)

    def test_extract_all(self):
        desc = extract_descriptors(checker())
        self.assertEqual(set(desc), {"color_rgb", "color_hsv", "lbp",
                                     "edge_orientation", "glcm", "hu"})
        self.assertEqual(len(desc["glcm"]), 5)
        self.assertEqual(len(desc["hu"]), 7)


if __name__ == "__main__":
    unittest.main()
