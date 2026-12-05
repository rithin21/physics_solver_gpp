import unittest
from calcmate.wl import wl_histogram, wl_kernel

class TestWL(unittest.TestCase):
    def test_same_structure_different_ids(self):
        # v = u + at, solved two different ways of naming the nodes
        g1_nodes = {"a": "velocity", "b": "acceleration", "c": "time", "eq": "SUVAT-1", "d": "velocity"}
        g1_edges = [("a", "eq", "input_of"), ("b", "eq", "input_of"),
                    ("c", "eq", "input_of"), ("eq", "d", "produces")]

        g2_nodes = {"x": "velocity", "y": "acceleration", "z": "time", "law": "SUVAT-1", "w": "velocity"}
        g2_edges = [("x", "law", "input_of"), ("y", "law", "input_of"),
                    ("z", "law", "input_of"), ("law", "w", "produces")]

        self.assertAlmostEqual(
            wl_kernel(wl_histogram(g1_nodes, g1_edges), wl_histogram(g2_nodes, g2_edges)), 1.0)

    def test_different_law_scores_lower(self):
        g1 = ({"a": "velocity", "b": "time", "eq": "SUVAT-1", "d": "velocity"},
              [("a", "eq", "input_of"), ("b", "eq", "input_of"), ("eq", "d", "produces")])
        g2 = ({"a": "velocity", "b": "distance", "eq": "SUVAT-3", "d": "velocity"},
              [("a", "eq", "input_of"), ("b", "eq", "input_of"), ("eq", "d", "produces")])
        self.assertLess(wl_kernel(wl_histogram(*g1), wl_histogram(*g2)), 1.0)

if __name__ == "__main__":
    unittest.main()