"""Test for Q08: the small drinks table in V3 was too small for CLIP."""
import unittest

import numpy as np
from PIL import Image

import main

# Approximate position of the drinks table in a 1920x1080 V3 frame.
TABLE = (375, 532, 540, 690)


class SmallObjectTest(unittest.TestCase):
    def test_a_tile_holds_the_whole_table(self):
        frame = Image.new("RGB", (1920, 1080))
        frame.paste((255, 255, 255), TABLE)
        area = (TABLE[2] - TABLE[0]) * (TABLE[3] - TABLE[1])
        tiles = main.views(frame)[1:]
        whole = [t for t in tiles
                 if np.count_nonzero(np.array(t)[:, :, 0]) == area]
        self.assertTrue(whole, "no tile contains the whole table")
        self.assertLess(whole[0].height, frame.height)

    def test_best_view_decides_the_frame_score(self):
        vectors = np.array([[[1.0, 0.0], [0.0, 1.0]],
                            [[0.6, 0.8], [0.6, 0.8]]])
        scores = main.frame_scores(vectors, np.array([0.0, 1.0]))
        np.testing.assert_allclose(scores, [1.0, 0.8])


if __name__ == "__main__":
    unittest.main()
