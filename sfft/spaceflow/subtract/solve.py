"""SFFT on a matched pair with a user-supplied fit mask, with the checks that keep a poorly constrained fit out of the product.

The pair is solved by SFFT's refactored core (subtract.core: the streaming CPU engine, whose peak memory is a few image planes, or its CuPy
twin) with polynomial kernel and background bases, after both images are placed at the origin of a zero-filled array larger by at least twice
the kernel half-width on each axis: SFFT's convolutions are circular, and without that guard band the convolved reference wraps around the
borders. The kernel is fitted as SFFT fits it, by least squares on the masked images (zero outside the fit pixels) summed over that array,
except that a pixel whose kernel footprint holds a masked pixel (no value in either image) leaves the sum (fit_rows, solve_on_pixels): a masked
pixel inside a source would otherwise enter the fit as a zero and pull the kernel toward a delta function and its sum low. With no masked
pixels the fit is the core's own, which the legacy packets (Customized_Packet, PureCupy_Customized_Packet) also solve; they are not used here.
The reference's masked pixels are filled from their neighbours before it is convolved, so that the pixels beside them are not modelled from
zeros. The reference is convolved, so the difference is science minus convolved reference. The flux scale is one constant over the field by
default (const_phot_ratio).

guarded() lowers the kernel's polynomial degree to what the fit mask can constrain and refuses a result that is not sane (a kernel centre far
from a delta function, a raised noise level, a singular fit); the matched difference is then the product. Any other error in the solve (a
fault in the code or the installation, a GPU out of memory) is raised: it says nothing about the data.
"""
import time
from copy import deepcopy

import numpy as np

from . import crossconv as cc

MIN_PIXELS_PER_UNKNOWN = 20
KERNEL_CENTRE_RANGE = (0.5, 1.4)
MAX_NOISE_RATIO = 1.15


def _kernels_from_solution(XY_q, Solution, N0, N1, L0, L1, DK, Fpq):
    """SFFT's matching kernels at the positions XY_q (FortranCoor, [(x, y), ...]) from a solution vector in the legacy layout, as an array
    [n, L0, L1]. The arithmetic of sfft/legacy/utils/SFFTSolutionReader.py (Read_SFFTSolution.FromArray, SVKDict_SFFT2ST.convert and
    Realize_MatchingKernel.FromArray), copied unchanged so that the workflow does not import the legacy package."""
    DKx, DKy = DK, DK
    sXY_q = XY_q.astype(float)          # FortranCoor -> ScaledFortranCoor
    sXY_q[:, 0] /= N0
    sXY_q[:, 1] /= N1
    # Read_SFFTSolution.FromArray: the SFFT dictionary
    w0 = int((L0 - 1) / 2)
    w1 = int((L1 - 1) / 2)
    REF_ij = np.array([(i, j) for i in range(DKx + 1) for j in range(DKy + 1 - i)]).astype(int)
    REF_ab = np.array([(a_pos - w0, b_pos - w1) for a_pos in range(L0) for b_pos in range(L1)]).astype(int)
    SREF_ijab = np.array([(ij, ab) for ij in range(REF_ij.shape[0]) for ab in range(REF_ab.shape[0])]).astype(int)
    Fijab = SREF_ijab.shape[0]
    Sfft_dict = {}
    for i in range(DKx + 1):
        for j in range(DKy + 1 - i):
            Sfft_dict[(i, j)] = np.zeros((L0, L1)).astype(float)
    a_ijab = Solution[:-Fpq]            # drop the differential background
    ac_ijab = a_ijab / (N0 * N1)
    for idx in range(Fijab):
        ij, ab = SREF_ijab[idx]
        a, b = REF_ab[ab]
        i, j = REF_ij[ij]
        Sfft_dict[(i, j)][a + w0, b + w1] = ac_ijab[idx]
    # SVKDict_SFFT2ST.convert: the standard dictionary
    Standard_dict = deepcopy(Sfft_dict)
    for i in range(DKx + 1):
        for j in range(DKy + 1 - i):
            Standard_dict[(i, j)][0 + w0, 0 + w1] = 2 * Sfft_dict[(i, j)][0 + w0, 0 + w1] - np.sum(Sfft_dict[(i, j)])
    # Realize_MatchingKernel.FromArray: the kernels at the positions
    B = np.array([sXY_q[:, 0] ** i * sXY_q[:, 1] ** j for i in range(DKx + 1) for j in range(DKy + 1 - i)])
    SSS = np.array([Standard_dict[(i, j)] for i in range(DKx + 1) for j in range(DKy + 1 - i)])
    return np.tensordot(B, SSS, (0, 0))


def choose_degree(fit_mask, wanted, gker_hw, cells=4, min_cell=50):
    """The highest polynomial degree <= wanted that the fit mask constrains: at least MIN_PIXELS_PER_UNKNOWN fit pixels per unknown, spread
    over at least as many of cells x cells parts of the field (each holding min_cell fit pixels or more) as the polynomial has terms. None
    when even a constant kernel is not constrained."""
    n = int(fit_mask.sum())
    ny, nx = fit_mask.shape
    ey, ex = np.linspace(0, ny, cells + 1).astype(int), np.linspace(0, nx, cells + 1).astype(int)
    occupied = sum(int(fit_mask[ey[j]:ey[j + 1], ex[i]:ex[i + 1]].sum() >= min_cell) for j in range(cells) for i in range(cells))
    for d in range(int(wanted), -1, -1):
        terms = (d + 1) * (d + 2) // 2
        if n >= MIN_PIXELS_PER_UNKNOWN * (2 * gker_hw + 1) ** 2 * terms and occupied >= terms:
            return d
    return None


def guard_band_shape(shape_xy, gker_hw):
    """The solve grid (x, y) for an image of shape_xy: each axis at least the image plus twice the kernel half-width, rounded up to a size the
    FFT handles fast."""
    from scipy.fft import next_fast_len
    return next_fast_len(int(shape_xy[0]) + 2 * int(gker_hw)), next_fast_len(int(shape_xy[1]) + 2 * int(gker_hw))


def on_grid(a, shape_xy):
    """a ([y, x]) at the origin of a zero-filled [y, x] array over the solve grid of shape_xy (x, y)."""
    out = np.zeros((int(shape_xy[1]), int(shape_xy[0])), dtype=np.asarray(a).dtype)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def near_masked(masked, gker_hw, wrap=False):
    """True within the kernel footprint (2 gker_hw + 1 pixels square) of a masked pixel; wrap: the array is periodic, as the solve grid is."""
    from scipy import ndimage
    L = 2 * int(gker_hw) + 1
    return ndimage.maximum_filter(np.asarray(masked, np.uint8), size=L, mode="wrap" if wrap else "constant", cval=0).astype(bool)


def fit_rows(masked, shape_xy, gker_hw):
    """The pixels of the solve grid (shape_xy (x, y), the image at its origin) that enter SFFT's sum, as a [y, x] mask over the grid: all
    but those within the kernel footprint of a masked pixel."""
    return ~near_masked(on_grid(masked, shape_xy), gker_hw, wrap=True)


def solve_on_pixels(spec, ref, sci, rows, chunk=65536):
    """SFFT's least-squares kernel and background, with the sum over the solve grid taken over the pixels `rows` alone, as the core's
    SFFTSolution (which engine.subtract and the readers in subtract.core.solution take). With every pixel in rows it is the core's solve().

    ref, sci, rows: [y, x] arrays over the solve grid spec.shape (x, y), periodic as the core's convolutions are. Each term of the model is the
    core's: the reference times the polynomial term at (1 + x) / N0, (1 + y) / N1, shifted by a kernel offset (a along x, b along y), minus
    the unshifted product for every offset but the centre, over N0 * N1. Polynomial bases with scaling 'SEPARATE-CONSTANT' (only the constant
    term has a centre coefficient) or 'ENTANGLED'. A row whose reference footprint and science pixel are zero adds only the background
    terms, summed here as polynomial moments. Raises np.linalg.LinAlgError when the system is singular."""
    from .core.engine_cpu import SFFTSolution
    if spec.scaling not in ("SEPARATE-CONSTANT", "ENTANGLED"):
        raise ValueError(f"solve_on_pixels: scaling {spec.scaling!r} is not supported")
    N0, N1 = spec.shape
    if np.shape(ref) != (N1, N0) or np.shape(sci) != (N1, N0) or np.shape(rows) != (N1, N0):
        raise ValueError(f"solve_on_pixels: ref, sci and rows must be [y, x] arrays over the solve grid, shape {(N1, N0)}")
    hw, L1, Fab = spec.kernel.hw, spec.kernel.L1, spec.Fab
    centre = hw * L1 + hw
    kdeg, bdeg = spec.kernel.basis.degree, spec.background.basis.degree
    k_pairs = [(i, j) for i in range(kdeg + 1) for j in range(kdeg + 1 - i)]
    b_pairs = [(p, q) for p in range(bdeg + 1) for q in range(bdeg + 1 - p)]
    off_x = np.repeat(np.arange(-hw, hw + 1), L1)               # the core's offset order: x outer, y inner
    off_y = np.tile(np.arange(-hw, hw + 1), spec.kernel.L0)
    all_centres = spec.scaling == "ENTANGLED"
    kept = [k * Fab + ab for k in range(len(k_pairs)) for ab in range(Fab) if ab != centre or k == 0 or all_centres]
    n_k = len(kept)
    n = n_k + len(b_pairs)
    AtA, Atb = np.zeros((n, n)), np.zeros(n)
    rows = np.asarray(rows, bool)
    signal = near_masked(ref != 0, hw, wrap=True) | (sci != 0)
    empty = (rows & ~signal).astype(np.float64)
    cxp = ((1.0 + np.arange(N0)) / N0)[None, :] ** np.arange(2 * bdeg + 1)[:, None]
    cyp = ((1.0 + np.arange(N1)) / N1)[None, :] ** np.arange(2 * bdeg + 1)[:, None]
    moment = cyp @ empty @ cxp.T                                # [b, a]: the sum over the empty rows of cx^a cy^b
    for c, (p, q) in enumerate(b_pairs):
        for c2, (p2, q2) in enumerate(b_pairs):
            AtA[n_k + c, n_k + c2] = moment[q + q2, p + p2]
    ys, xs = np.nonzero(rows & signal)
    for s in range(0, ys.size, int(chunk)):
        y, x = ys[s:s + chunk], xs[s:s + chunk]
        yy, xx = (y[:, None] - off_y[None, :]) % N1, (x[:, None] - off_x[None, :]) % N0
        r, cx, cy = ref[yy, xx], (1.0 + xx) / N0, (1.0 + yy) / N1
        A = np.empty((y.size, n))
        blocks = []
        for i, j in k_pairs:
            m = r * cx ** i * cy ** j
            d = m - m[:, centre:centre + 1]
            d[:, centre] = m[:, centre]
            blocks.append(d)
        A[:, :n_k] = np.concatenate(blocks, axis=1)[:, kept]
        for c, (p, q) in enumerate(b_pairs):
            A[:, n_k + c] = ((1.0 + x) / N0) ** p * ((1.0 + y) / N1) ** q
        AtA += A.T @ A
        Atb += A.T @ sci[y, x]
    coef = np.linalg.solve(AtA, Atb)
    a_ijab = np.zeros(spec.Fijab)
    a_ijab[kept] = coef[:n_k] * (N0 * N1)
    return SFFTSolution(spec=spec, a_ijab=a_ijab, b_pq=coef[n_k:])


def subtract(sci_w, ref_w, fit_mask, gker_hw=2, kernel_degree=2, bg_degree=0, const_phot_ratio=True, backend="gpu", device=0, threads=8,
             numba_cache=True):
    """SFFT difference of a matched pair ([y, x] arrays; NaN where an image has no value). fit_mask: True where the fit may use the pixel.
    Returns dict(diff, solution, solve_shape, fscal, kernel_center, runtime, fit_pixels): diff is NaN where either image is NaN; solution is
    the solver's coefficient vector (kernel terms, then background terms) for the solve grid of shape solve_shape (x, y; guard_band_shape),
    the image at its origin; kernel_center is the matching kernel at the solve grid's centre in the solver's (x, y) orientation, with its
    physical normalisation (its sum is the flux scale fscal); fit_pixels counts the pixels of fit_mask that stay in the fit.

    The fit is SFFT's on the masked images (fit_rows, solve_on_pixels; on the CPU); the difference is subtract.core with the reference
    convolved: SFFTEngine on the CPU (threads), CuPySFFTEngine on the GPU (device). The flux scale is one constant over the field
    (const_phot_ratio=True: scaling 'SEPARATE-CONSTANT') or follows the kernel's spatial variation (False: 'ENTANGLED'). numba_cache is
    accepted for compatibility: the core's compiled loops are always cached."""
    from .core.spec import BackgroundSpec, KernelSpec, PolynomialBasis, SFFTSpec
    nan = ~np.isfinite(sci_w) | ~np.isfinite(ref_w)
    fit = np.asarray(fit_mask, bool) & ~nan
    ref_img = cc.inpaint_holes(np.where(nan, np.nan, ref_w))
    sci_img = np.where(nan, 0.0, sci_w)
    N0, N1 = ref_img.shape[1], ref_img.shape[0]
    hw, dk, db = int(gker_hw), int(kernel_degree), int(bg_degree)
    P0, P1 = guard_band_shape((N0, N1), hw)

    def embed(a):
        out = np.zeros((P0, P1))
        out[:N0, :N1] = a.T
        return out

    spec = SFFTSpec(shape=(P0, P1), kernel=KernelSpec(hw=hw, basis=PolynomialBasis(dk)), background=BackgroundSpec(basis=PolynomialBasis(db)),
                    scaling="SEPARATE-CONSTANT" if const_phot_ratio else "ENTANGLED")
    t0 = time.time()
    if backend == "gpu":
        import cupy as cp
        cp.cuda.Device(int(device)).use()
        from .core.engine_gpu import CuPySFFTEngine
        engine = CuPySFFTEngine(spec)
    else:
        from .core.engine_cpu import SFFTEngine
        engine = SFFTEngine(spec, threads=int(threads))
    solution = solve_on_pixels(spec, on_grid(np.where(fit, ref_img, 0.0), (P0, P1)), on_grid(np.where(fit, sci_img, 0.0), (P0, P1)),
                               fit_rows(nan, (P0, P1), hw))
    diff = engine.subtract(embed(ref_img), embed(sci_img), solution)
    runtime = time.time() - t0
    diff = diff.get() if hasattr(diff, "get") else diff
    d = np.array(np.asarray(diff)[:N0, :N1].T, dtype=np.float64)
    d[nan] = np.nan
    sol = solution.full
    sol = np.asarray(sol.get() if hasattr(sol, "get") else sol, dtype=np.float64)
    L = 2 * hw + 1
    kernel = _kernels_from_solution(np.array([[P0 / 2.0, P1 / 2.0]]), sol, P0, P1, L, L, dk, (db + 1) * (db + 2) // 2)[0]
    return dict(diff=d, solution=sol, solve_shape=(P0, P1), fscal=float(np.sum(kernel)), kernel_center=np.asarray(kernel),
                runtime=float(runtime), fit_pixels=int((fit & ~near_masked(nan, hw)).sum()))


def guarded(sci_w, ref_w, fit_mask, free, gker_hw=2, kernel_degree=2, bg_degree=0, const_phot_ratio=True, backend="gpu", device=0, threads=8,
            numba_cache=True):
    """SFFT with its checks: dict(diff, used, problem, fscal, kernel_centre, kernel, kernel_physical, solution, solve_shape, degree, fit_pixels,
    runtime, sigma_before, sigma_after). free: the source-free pixels on which the noise is measured. When the fit is not possible (too few fit
    pixels, a singular linear system) or its result is not sane, diff is the matched difference sci_w - ref_w, used is False and problem says
    why; any other error in the solve is raised. kernel is the kernel divided by the flux scale; kernel_physical the kernel itself, in the
    solver's (x, y) orientation."""
    matched = sci_w - ref_w
    sigma_before = cc.robust_sigma(matched[free])
    use = np.asarray(fit_mask, bool) & np.isfinite(matched) & ~near_masked(~np.isfinite(matched), gker_hw)
    info = dict(diff=matched, used=False, problem=None, fscal=None, kernel_centre=None, kernel=None, kernel_physical=None, solution=None,
                solve_shape=None, degree=None,
                fit_pixels=int(use.sum()), runtime=0.0, sigma_before=float(sigma_before), sigma_after=float(sigma_before))
    degree = choose_degree(use, kernel_degree, gker_hw)
    if degree is None:
        info["problem"] = f"only {info['fit_pixels']} fit pixels, or too few parts of the field hold any: SFFT skipped"
        return info
    info["degree"] = degree
    try:
        r = subtract(sci_w, ref_w, fit_mask, gker_hw=gker_hw, kernel_degree=degree, bg_degree=bg_degree, const_phot_ratio=const_phot_ratio,
                     backend=backend, device=device, threads=threads, numba_cache=numba_cache)
    except np.linalg.LinAlgError as e:      # a singular linear system: the fit mask cannot constrain the kernel (any other error is raised)
        info["problem"] = f"SFFT's linear system is singular ({str(e)[:120]}): SFFT skipped"
        return info
    fscal = float(r["fscal"])
    k = np.asarray(r["kernel_center"], float) / (fscal if np.isfinite(fscal) and fscal != 0 else 1.0)
    centre = float(k[k.shape[0] // 2, k.shape[1] // 2])
    sigma_after = cc.robust_sigma(r["diff"][free])
    info.update(fscal=fscal if np.isfinite(fscal) else None, kernel_centre=centre if np.isfinite(centre) else None,
                kernel=k.tolist() if np.isfinite(k).all() else None, kernel_physical=np.asarray(r["kernel_center"], float), solution=r["solution"], solve_shape=r["solve_shape"],
                runtime=float(r["runtime"]), sigma_after=float(sigma_after))
    if not (np.isfinite(fscal) and fscal > 0 and np.isfinite(centre) and np.isfinite(sigma_after)):
        info["problem"] = "SFFT returned NaN (a singular fit): SFFT result not used"
    elif not KERNEL_CENTRE_RANGE[0] <= centre <= KERNEL_CENTRE_RANGE[1]:
        info["problem"] = (f"kernel centre {centre:.3f} is outside {KERNEL_CENTRE_RANGE}: SFFT result not used. Check the inputs: cosmic rays or "
                           "hot pixels in the images, or a wrong PSF")
    elif sigma_after > MAX_NOISE_RATIO * sigma_before and sigma_after > 1e-6:
        info["problem"] = f"SFFT raised the noise of the difference from {sigma_before:.4f} to {sigma_after:.4f}: SFFT result not used"
    if info["problem"] is None:
        info.update(diff=r["diff"], used=True)
    else:
        info["sigma_after"] = float(sigma_before)
    return info


def kernels_at(solution, solve_shape, positions, degree, bg_degree, gker_hw):
    """SFFT's matching kernel at 0-based image positions [(x, y), ...] (the image at the origin of the solve grid of shape solve_shape, as
    subtract() places it), each a [y, x] array with its physical normalisation (its sum is the flux scale there)."""
    P0, P1 = solve_shape
    L = 2 * int(gker_hw) + 1
    xy = np.array([[float(x) + 1.0, float(y) + 1.0] for x, y in positions])
    K = _kernels_from_solution(xy, np.asarray(solution), int(P0), int(P1), L, L, int(degree), (int(bg_degree) + 1) * (int(bg_degree) + 2) // 2)
    return [np.ascontiguousarray(np.asarray(k).T) for k in K]
