import unittest
import numpy as np
import order

def run(frames, table, text):
    vectors = np.array(frames, float)[:, None, :]
    many = lambda ts: np.array([table[t] for t in ts], float)
    return order.pick(vectors, np.array(["V"] * len(frames)),
                      np.arange(len(frames)), many, text)[0]

class OrderTest(unittest.TestCase):
    def test_before(self):
        q = "Show the bus, before the cyclist appears"
        table = {q: [1, 0], "Show the bus": [1, 0], "the cyclist appears": [0, 1]}
        self.assertEqual(run([[.5, 0], [.8, 0], [0, 1], [1, 0]], table, q), 1)

    def test_after_both_gone(self):
        q = "Show a walker after the bus and bicycle are gone"
        table = {q: [1, 0, 0], "Show a walker": [1, 0, 0],
                 "the bus": [0, 1, 0], "bicycle": [0, 0, 1]}
        frames = [[0, 1, 0], [.9, 1, 0], [0, 0, 1], [.5, 0, 0]]
        self.assertEqual(run(frames, table, q), 3)

if __name__ == "__main__":
    unittest.main()
