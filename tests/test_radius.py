import unittest

import torch

from GNN_Joint_Train.bugloc_radius import radius_neighborhoods


class RadiusTests(unittest.TestCase):
    def test_depth_direction_and_type_filter(self):
        # 0 -> 1 -> 2 -> 3 -> 4. Inferer traversal may pass through type 1.
        edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        types = torch.tensor([3, 4, 1, 3, 3])
        empty = torch.empty(0, dtype=torch.long)
        seeds = torch.tensor([3, 3, -1, 9])
        for hops in range(4):
            _, _, nodes = radius_neighborhoods(seeds, empty, edges, types, 5, hops, 10)
            self.assertEqual(nodes.tolist(), list(range(3 - hops, 4)))
            _, inf, nodes = radius_neighborhoods(empty, seeds, edges, types, 5, hops, 10)
            self.assertEqual(nodes.tolist(), [n for n in range(3 - hops, 4) if n != 2])
            self.assertTrue(torch.equal(inf, nodes))

    def test_shared_cap_preserves_nearest_nodes(self):
        edges = torch.tensor([[0, 2, 1, 3], [1, 4, 5, 4]])
        types = torch.full((6,), 3)
        for hops in (1, 2, 3):
            for order in (edges, edges.flip(1)):
                ext, inf, nodes = radius_neighborhoods(
                    torch.tensor([5]), torch.tensor([4]), order, types, 6, hops, 3)
                self.assertEqual(nodes.tolist(), [1, 4, 5])
                self.assertEqual(ext.tolist(), [1, 5])
                self.assertEqual(inf.tolist(), [4])
