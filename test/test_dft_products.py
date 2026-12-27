import numpy as np
import pytest

from sfft.sfftcore.SFFTSubtract import DFTProducts


@pytest.mark.parametrize("w0, w1", [(0, 0), (2, 2), (3, 1)])
def test_matches_the_full_transform_at_every_shift(w0, w1):
    rng = np.random.default_rng(1)
    N0, N1, scale = 24, 20, 0.5
    left, right = (rng.normal(size=(n, N0, N1)) + 1j * rng.normal(size=(n, N0, N1)) for n in (3, 2))

    patch = DFTProducts(np, np.fft.fft2, left, right, w0, w1, scale)

    assert patch.shape == (6, 4 * w0 + 1, 4 * w1 + 1)
    for k, (i, j) in enumerate(np.ndindex(3, 2)):
        full = scale * np.fft.fft2(left[i] * right[j].conj()).real
        for s0 in range(-2 * w0, 2 * w0 + 1):
            for s1 in range(-2 * w1, 2 * w1 + 1):
                assert patch[k, s0, s1] == pytest.approx(full[s0, s1])
