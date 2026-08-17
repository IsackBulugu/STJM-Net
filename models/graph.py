import numpy as np
import torch


class HandGraph:
    """
    22-joint hand graph reconstructed from the manuscript's Figure 3.

    Joint numbering in the figure is 1..22. Internally we use 0..21.

    Bones:
      palm center(1) -> fingers and wrist chain
      index: 1-2-3-4-5
      middle: 1-6-7-8-9
      ring: 1-10-11-12-13
      little: 1-14-15-16-17
      wrist/thumb chain: 1-18-19-20-21-22

    This matches the visible 22-joint topology in the manuscript figure.
    """

    def __init__(self, num_nodes=22, center=0):
        if num_nodes != 22:
            raise ValueError("The manuscript topology uses 22 joints.")
        self.num_nodes = num_nodes
        self.center = center

        # directed outward from center, converted from manuscript's 1-based labels
        outward_1based = [
            (1, 2), (2, 3), (3, 4), (4, 5),
            (1, 6), (6, 7), (7, 8), (8, 9),
            (1, 10), (10, 11), (11, 12), (12, 13),
            (1, 14), (14, 15), (15, 16), (16, 17),
            (1, 18), (18, 19), (19, 20), (20, 21), (21, 22),
        ]
        self.outward = [(i - 1, j - 1) for i, j in outward_1based]
        self.inward = [(j, i) for i, j in self.outward]
        self.self_links = [(i, i) for i in range(num_nodes)]

    @staticmethod
    def _edge2mat(edges, n):
        A = np.zeros((n, n), dtype=np.float32)
        # A[target, source] so X @ A aggregates source features into target
        for source, target in edges:
            A[target, source] = 1.0
        return A

    @staticmethod
    def normalize_digraph(A, eps=1e-6):
        # column normalization consistent with graph aggregation X @ A
        degree = A.sum(axis=0)
        inv = np.zeros_like(degree)
        nz = degree > eps
        inv[nz] = 1.0 / degree[nz]
        return A @ np.diag(inv)

    def partition_adjacency(self, normalized=True):
        """
        K=3 spatial configuration partition used in the manuscript:
        self, inward, outward.
        Returns [3, V, V].
        """
        mats = [
            self._edge2mat(self.self_links, self.num_nodes),
            self._edge2mat(self.inward, self.num_nodes),
            self._edge2mat(self.outward, self.num_nodes),
        ]
        if normalized:
            mats = [self.normalize_digraph(a) for a in mats]
        return np.stack(mats, axis=0)

    def higher_order(self, order, normalized=True, binary=True):
        """
        Eq. (9): N-Order(A[k]) = (A[k])^n.
        Applied independently to each partition matrix.
        """
        if order < 1:
            raise ValueError("order must be >= 1")
        base = self.partition_adjacency(normalized=False)
        out = []
        for A in base:
            H = np.linalg.matrix_power(A, order).astype(np.float32)
            if binary:
                H = (H > 0).astype(np.float32)
            if normalized:
                H = self.normalize_digraph(H)
            out.append(H)
        return np.stack(out, axis=0)

    def torch_adjacency(self, order=1, device=None):
        A = self.higher_order(order=order, normalized=True)
        return torch.tensor(A, dtype=torch.float32, device=device)
