import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from roshei_tevot.steps.mining import cluster_surface  # noqa: E402


def test_two_separate_clouds_become_two_clusters_and_one_cloud_stays_one():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(64, generator=g), torch.randn(64, generator=g)
    two = torch.cat([a + 0.1 * torch.randn(200, 64, generator=g), b + 0.1 * torch.randn(100, 64, generator=g)])
    labels, C, k, sil = cluster_surface(torch.nn.functional.normalize(two, dim=1), 6, 5, 0.15)
    assert k == 2 and sorted(torch.bincount(labels).tolist()) == [100, 200] and sil > 0.5
    one = torch.nn.functional.normalize(a + 0.5 * torch.randn(300, 64, generator=g), dim=1)
    labels, C, k, sil = cluster_surface(one, 6, 5, 0.15)
    assert k == 1 and C.shape == (1, 64)
