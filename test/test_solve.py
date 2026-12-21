"""The romanL2 kernel fit (sfft.spaceflow.subtract.solve): SFFT's masked-image fit less the pixels whose kernel footprint holds a masked
pixel. It is the core's solve when nothing is masked, and masked pixels inside sources leave the flux scale and the kernel exact (small
synthetic images, CPU backend). Run from the repository root: python -m pytest test"""
import numpy as np
import pytest
from scipy import ndimage

from sfft.spaceflow.subtract import solve
from sfft.spaceflow.subtract.core.engine_cpu import SFFTEngine
from sfft.spaceflow.subtract.core.spec import BackgroundSpec, KernelSpec, PolynomialBasis, SFFTSpec

N_PIXELS = 256
GKERHW = 2
FLUX_SCALE = 0.96


def star_field(rng, n_stars=80, sigma=1.3):
    y, x = np.mgrid[:N_PIXELS, :N_PIXELS]
    img = np.zeros((N_PIXELS, N_PIXELS))
    for _ in range(n_stars):
        x0, y0 = rng.uniform(8, N_PIXELS - 8, 2)
        img += 10 ** rng.uniform(1, 3) * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))
    return img


def blur_kernel(sigma=0.45):
    y, x = np.mgrid[-GKERHW:GKERHW + 1, -GKERHW:GKERHW + 1]
    k = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def spec_for(kernel_degree, bg_degree, scaling="SEPARATE-CONSTANT"):
    return SFFTSpec(shape=solve.guard_band_shape((N_PIXELS, N_PIXELS), GKERHW), kernel=KernelSpec(hw=GKERHW, basis=PolynomialBasis(kernel_degree)),
                    background=BackgroundSpec(basis=PolynomialBasis(bg_degree)), scaling=scaling)


def noisy_pair(seed):
    """A star field and a shifted, scaled, sloped copy of it, each with noise, and a fit mask around the stars."""
    rng = np.random.default_rng(seed)
    ref = star_field(rng)
    y, x = np.mgrid[:N_PIXELS, :N_PIXELS]
    sci = 0.9 * ndimage.shift(ref, (0.1, -0.2), order=3) + 0.05 * x / N_PIXELS + rng.normal(0, 0.3, ref.shape)
    return sci, ref + rng.normal(0, 0.3, ref.shape), ndimage.binary_dilation(ref > 3, iterations=3), rng


@pytest.fixture
def noise_free_pair():
    """A reference, a science image that is FLUX_SCALE times the reference blurred by blur_kernel(), masked pixels (NaN in both) at the
    centres of the brightest stars and at random, and a fit mask around the stars."""
    rng = np.random.default_rng(1)
    ref = star_field(rng)
    sci = FLUX_SCALE * ndimage.convolve(ref, blur_kernel(), mode="constant")
    hole = rng.random(ref.shape) < 0.02
    peaks = (ref == ndimage.maximum_filter(ref, size=5)) & (ref > 100)
    hole |= ndimage.binary_dilation(peaks, iterations=1)
    fit = ndimage.binary_dilation(ref > 1.0, iterations=3)
    return np.where(hole, np.nan, sci), np.where(hole, np.nan, ref), fit, hole


def test_fit_rows_leave_out_the_footprints_of_masked_pixels_on_the_periodic_grid():
    masked = np.zeros((40, 40), bool)
    masked[20, 28] = masked[0, 0] = True
    rows = solve.fit_rows(masked, (48, 45), GKERHW)
    assert rows.shape == (45, 48)
    assert not rows[18:23, 26:31].any() and rows[18:23, 31].all() and rows[18:23, 25].all()
    assert not rows[-GKERHW:, -GKERHW:].any() and not rows[:GKERHW + 1, :GKERHW + 1].any() and rows[GKERHW + 1, 0]
    assert rows.sum() == 45 * 48 - 2 * 25
    assert solve.near_masked(masked, GKERHW)[22, 30] and not solve.near_masked(masked, GKERHW)[22, 31]


def test_with_every_pixel_in_the_sum_solve_on_pixels_is_the_cores_solve():
    sci, ref, fit, _ = noisy_pair(4)
    spec = spec_for(2, 1)
    mref, msci = (solve.on_grid(np.where(fit, a, 0.0), spec.shape) for a in (ref, sci))
    ours = solve.solve_on_pixels(spec, mref, msci, np.ones_like(mref, bool))
    core = SFFTEngine(spec, threads=4).solve(np.ascontiguousarray(mref.T), np.ascontiguousarray(msci.T))
    np.testing.assert_allclose(ours.a_ijab, core.a_ijab, rtol=0, atol=1e-7 * np.abs(core.a_ijab).max())
    np.testing.assert_allclose(ours.b_pq, core.b_pq, rtol=0, atol=1e-7 * np.abs(core.b_pq).max())


@pytest.mark.parametrize("scaling, kernel_degree, bg_degree", [("SEPARATE-CONSTANT", 0, 0), ("SEPARATE-CONSTANT", 2, 1),
                                                               ("ENTANGLED", 2, 0)])
def test_solve_on_pixels_is_the_cores_solve_weighted_by_the_rows(scaling, kernel_degree, bg_degree):
    sci, ref, fit, rng = noisy_pair(2)
    hole = rng.random(ref.shape) < 0.02
    spec = spec_for(kernel_degree, bg_degree, scaling)
    mref, msci = (solve.on_grid(np.where(fit & ~hole, a, 0.0), spec.shape) for a in (ref, sci))
    rows = solve.fit_rows(hole, spec.shape, GKERHW)
    ours = solve.solve_on_pixels(spec, mref, msci, rows)
    core = SFFTEngine(spec, threads=4).solve_weighted(np.ascontiguousarray(mref.T), np.ascontiguousarray(msci.T),
                                                      np.ascontiguousarray(rows.T.astype(float)), tol=1e-13, maxit=2000)
    np.testing.assert_allclose(ours.a_ijab, core.a_ijab, rtol=0, atol=1e-6 * np.abs(core.a_ijab).max())
    np.testing.assert_allclose(ours.b_pq, core.b_pq, rtol=0, atol=1e-6 * max(np.abs(core.b_pq).max(), 1e-12))


def test_without_masked_pixels_subtract_fits_as_the_core_does():
    sci, ref, fit, _ = noisy_pair(3)
    r = solve.subtract(sci, ref, fit, gker_hw=GKERHW, kernel_degree=2, bg_degree=0, backend="cpu", threads=4)
    spec = spec_for(2, 0)
    mref, msci = (np.ascontiguousarray(solve.on_grid(np.where(fit, a, 0.0), spec.shape).T) for a in (ref, sci))
    core = SFFTEngine(spec, threads=4).solve(mref, msci)
    np.testing.assert_allclose(r["solution"], np.asarray(core.full), rtol=0, atol=1e-7 * np.abs(core.full).max())
    assert r["fit_pixels"] == fit.sum()


@pytest.mark.parametrize("kernel_degree", [0, 2])
def test_masked_pixels_inside_sources_leave_the_flux_scale_and_kernel_exact(noise_free_pair, kernel_degree):
    sci, ref, fit, hole = noise_free_pair
    r = solve.subtract(sci, ref, fit, gker_hw=GKERHW, kernel_degree=kernel_degree, bg_degree=0, backend="cpu", threads=4)
    assert r["fscal"] == pytest.approx(FLUX_SCALE, abs=1e-5)
    np.testing.assert_allclose(r["kernel_center"] / r["fscal"], blur_kernel(), atol=1e-4)
    used = fit & ~hole & ~solve.near_masked(hole, GKERHW)
    assert r["fit_pixels"] == used.sum()
    assert np.abs(r["diff"][used]).max() < 1e-4 * np.nanmax(ref)


def test_guarded_counts_the_pixels_the_fit_uses(noise_free_pair):
    sci, ref, fit, hole = noise_free_pair
    free = np.isfinite(sci) & ~ndimage.binary_dilation(fit, iterations=4)
    r = solve.guarded(sci, ref, fit, free, gker_hw=GKERHW, kernel_degree=0, bg_degree=0, backend="cpu", threads=4)
    assert r["used"] and r["problem"] is None
    assert r["fit_pixels"] == (fit & ~hole & ~solve.near_masked(hole, GKERHW)).sum()
    assert r["fscal"] == pytest.approx(FLUX_SCALE, abs=1e-5)
