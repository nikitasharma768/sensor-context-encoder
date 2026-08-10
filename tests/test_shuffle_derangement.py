import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from scripts.eval_shuffle import global_derangement


def test_global_derangement_no_fixed_points_across_seeds_and_sizes():
    for n in [2, 3, 5, 8, 23, 100]:
        for seed in range(10):
            g = torch.Generator().manual_seed(seed)
            perm = global_derangement(n, g)
            assert perm.shape == (n,)
            assert sorted(perm.tolist()) == list(range(n)), "not a valid permutation"
            assert (perm == torch.arange(n)).sum().item() == 0, f"fixed point found (n={n}, seed={seed})"


def test_global_derangement_degenerate_sizes_terminate():
    # n <= 1 can't have a true derangement; this must return promptly
    # (regression test for a prior infinite-loop bug at n=1) rather than
    # hang forever trying to eliminate an unavoidable fixed point.
    for n in [0, 1]:
        g = torch.Generator().manual_seed(0)
        perm = global_derangement(n, g)
        assert sorted(perm.tolist()) == list(range(n))
