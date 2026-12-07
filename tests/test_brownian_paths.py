"""Tests for physverify.order.brownian_paths (issue #147)."""

import numpy as np
import pytest

import physverify
from physverify import brownian_paths, check_order_mc
from physverify.references import geometric_brownian_motion


def test_brownian_paths_exported_at_top_level():
    assert physverify.brownian_paths is brownian_paths


def test_brownian_paths_mean_variance_and_endpoint():
    ns = (8, 16, 32)
    t_end = 2.0
    paths = 8000
    ref_factor = 8
    batches = brownian_paths(
        ns, t_end=t_end, paths=paths, ref_factor=ref_factor, rng=42
    )
    assert len(batches) == len(ns)

    for n, batch in zip(ns, batches):
        h = t_end / n
        assert batch.coarse.shape == (paths, n)
        assert batch.fine.shape == (paths, n * ref_factor)

        # Coarse increments are independent N(0, h)
        mean = float(batch.coarse.mean())
        var = float(batch.coarse.var(ddof=1))
        se_mean = np.sqrt(h / (paths * n))
        assert abs(mean) < 5.0 * se_mean
        assert var == pytest.approx(h, rel=0.05)

        # Each coarse increment equals the block sum of fine increments over the same interval
        np.testing.assert_allclose(
            batch.coarse,
            batch.fine.reshape(paths, n, ref_factor).sum(axis=2),
            rtol=1e-13,
            atol=1e-13,
        )


def test_brownian_paths_differ_between_step_sizes():
    batches = brownian_paths((16, 32, 16), t_end=1.0, paths=512, ref_factor=4, rng=7)
    w_endpoints = [b.coarse.sum(axis=1) for b in batches]
    for i in range(len(w_endpoints)):
        for j in range(i + 1, len(w_endpoints)):
            assert not np.allclose(w_endpoints[i], w_endpoints[j])
            corr = float(np.corrcoef(w_endpoints[i], w_endpoints[j])[0, 1])
            assert abs(corr) < 0.2


def test_brownian_paths_accepts_generator_seed_and_dim():
    ns = (4, 8)
    b1 = brownian_paths(ns, t_end=1.5, paths=20, ref_factor=4, dim=3, rng=123)
    b2 = brownian_paths(
        ns, t_end=1.5, paths=20, ref_factor=4, dim=3, rng=np.random.default_rng(123)
    )
    for n, p1, p2 in zip(ns, b1, b2):
        assert p1.coarse.shape[-1] == 3
        assert p1.fine.shape[-1] == 3
        np.testing.assert_array_equal(p1.coarse, p2.coarse)
        np.testing.assert_array_equal(p1.fine, p2.fine)
        np.testing.assert_allclose(
            p1.coarse.sum(axis=1), p1.fine.sum(axis=1), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            p1.coarse,
            p1.fine.reshape(20, n, 4, 3).sum(axis=2),
            rtol=1e-13,
            atol=1e-13,
        )


def test_brownian_paths_with_euler_maruyama_strong_order():
    ns = (16, 32, 64, 128)
    t_end = 1.0
    paths = 2000
    x0, mu, sigma = 1.0, 0.2, 0.4
    hs, errs, stderrs = [], [], []
    for n, (dw_coarse, dw_fine) in zip(
        ns, brownian_paths(ns, t_end=t_end, paths=paths, ref_factor=8, rng=0)
    ):
        h = t_end / n
        x = np.full(paths, x0, dtype=float)
        for k in range(n):
            x += mu * x * h + sigma * x * dw_coarse[:, k]
        exact = geometric_brownian_motion(
            t_end, dw_fine.sum(axis=1), x0=x0, mu=mu, sigma=sigma
        )
        diff = np.abs(x - exact)
        hs.append(h)
        errs.append(float(diff.mean()))
        stderrs.append(float(diff.std(ddof=1) / np.sqrt(paths)))
    assert check_order_mc(hs, errs, stderrs, expected=0.5).ok


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"ns": [0]},
        {"ns": [True]},
        {"t_end": 0.0},
        {"t_end": float("nan")},
        {"paths": 0},
        {"ref_factor": 0},
        {"dim": 0},
    ],
)
def test_brownian_paths_rejects_invalid_inputs(bad_kw):
    kwargs = {"ns": (4, 8), "t_end": 1.0, "paths": 10, "ref_factor": 2, **bad_kw}
    with pytest.raises(ValueError):
        brownian_paths(**kwargs)
