# Author: Banoth Anusha <banoth.anusha.22031@gmail.com>
import unittest

import numpy as np

import reject


class RejectionTest(unittest.TestCase):
    def test_wrong_colour_is_rejected(self):
        frame = np.array([[1.0, 0.0]])

        def encode(text):
            return np.array([0.9 if "white" in text else 0.5, 0.0])

        gap = reject.colour_gap(encode, frame, "a yellow bus")
        self.assertFalse(reject.decide(0.5, gap, 0.0, 0.01))

    def test_query_without_colour_is_kept(self):
        frame = np.array([[1.0, 0.0]])
        gap = reject.colour_gap(lambda t: np.array([0.5, 0.0]), frame, "a bus")
        self.assertTrue(reject.decide(0.5, gap, 0.0, 0.01))


if __name__ == "__main__":
    unittest.main()
