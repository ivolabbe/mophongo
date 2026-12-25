import numpy as np
import pytest
from astropy.nddata import block_reduce
from scipy.ndimage import shift as nd_shift

from mophongo.templates import Template, Templates, _shift_stamp
from mophongo.utils import fftconvolve


def test_resampling_preserves_ee_metadata():
    """ee_psf_lo/ee_tmpl must survive projection and downsampling: they feed
    the per-source flux_<i>_total correction, and losing them silently reverts
    every source to the filter-mean fallback (2026-08-10 audit)."""
    parent = np.zeros((40, 40), dtype=np.float32)
    tmpl = Template(parent, (20.0, 20.0), (8, 8), label=7)
    tmpl.data = np.ones((8, 8), dtype=np.float32)
    tmpl.ee_psf_lo = 0.917
    tmpl.ee_tmpl = 0.88
    tmpl.template_norm = 123.0
    tmpl.id_scene = 3

    proj = tmpl.project_to_block_replicated_grid(
        2, parent_image=np.zeros((20, 20), np.byte)
    )
    low = tmpl.downsample(2)
    for out in (proj, low):
        assert out.ee_psf_lo == 0.917
        assert out.ee_tmpl == 0.88
        assert out.template_norm == 123.0
        assert out.id_scene == 3
        assert out.id_parent == 7
        # the full metadata contract, not a hand-picked subset
        for attr in Template._META_ATTRS:
            if hasattr(tmpl, attr):
                assert getattr(out, attr) == getattr(tmpl, attr), attr


def test_region_by_region_equals_one_template_at_a_time():
    """Kernel regions, stamp sizes and an identity kernel in mixed order: same pixels, same list order."""
    import geopandas as gpd
    from shapely.geometry import box

    from mophongo.psf_map import PSFRegionMap

    dtype = np.float32
    rng = np.random.default_rng(4)
    regions = gpd.GeoDataFrame({"psf_key": range(3)}, geometry=[box(100 * k, 0, 100 * (k + 1), 100) for k in range(3)])
    kernels = rng.random((3, 14, 15))
    kernels[1] = 0
    kernels[1, 7, 7] = 1  # identity
    kmap = PSFRegionMap(regions=regions, psfs=kernels)
    parent, tmpls = np.zeros((100, 300), dtype), Templates()
    for i, x in enumerate((250, 40, 150, 260, 60, 30, 240)):  # no WCS: positions are looked up as they are
        tmpls._templates.append(Template(parent, (x, 50), (20 + 6 * (i % 3), 24), label=i))
        tmpls._templates[-1].data = rng.random(tmpls._templates[-1].data.shape).astype(dtype)

    want = [t.data if t.position_original[0] == 150 else
            fftconvolve(t.data, kmap.get_psf(*t.position_original).astype(dtype)) for t in tmpls]
    for got in (tmpls.convolve_templates(kmap), tmpls.convolve_templates(kmap, inplace=True)):
        assert [t.id for t in got] == list(range(7))
        for g, w in zip(got, want):
            assert g.data.dtype == dtype and np.array_equal(g.data, w)
            assert g.data.base is None  # not a view that keeps the full convolution


def _paste_template(tmpl: Template, shape: tuple[int, int]) -> np.ndarray:
    image = np.zeros(shape, dtype=float)
    image[tmpl.slices_original] += tmpl.data[tmpl.slices_cutout]
    return image


def _wing_test_template(parent: np.ndarray) -> Template:
    tmpl = Template(parent, (40.0, 40.0), (8, 8), label=7)
    data = np.zeros_like(tmpl.data, dtype=float)
    data[3, 3] = 0.45
    data[3, 4] = 0.25
    data[4, 3] = 0.20
    data[4, 4] = 0.10
    tmpl.data = data
    return tmpl


def _asymmetric_template(parent: np.ndarray, position: tuple[float, float], size: tuple[int, int]) -> Template:
    tmpl = Template(parent, position, size, label=1)
    data = np.zeros_like(tmpl.data, dtype=float)
    cy, cx = np.array(data.shape) // 2
    data[cy, cx] = 1.0
    data[min(data.shape[0] - 1, cy + 1), max(0, cx - 2)] = 0.3
    tmpl.data = data
    return tmpl


def test_template_convolve_cutout_matches_global_convolution_for_odd_template_even_kernel():
    parent = np.zeros((80, 80), dtype=float)
    kernel = np.zeros((4, 4), dtype=float)
    kernel[2, 2] = 1.0
    kernel[1, 3] = 0.2
    tmpl = _asymmetric_template(parent, (20.0, 22.3), (9, 9))

    convolved = tmpl.convolve_cutout(kernel, parent_image=parent, preserve_dtype=False)
    local_model = _paste_template(convolved, parent.shape)
    global_model = fftconvolve(_paste_template(tmpl, parent.shape), kernel, mode="same")

    np.testing.assert_allclose(local_model, global_model, rtol=0, atol=1e-12)


def test_template_convolve_cutout_matches_global_convolution_for_all_parities():
    parent = np.zeros((80, 80), dtype=float)
    positions = [(20.0, 22.3), (20.25, 22.3), (20.5, 22.3), (20.75, 22.3)]
    template_sizes = [(8, 8), (9, 9), (8, 9), (9, 8)]
    kernel_sizes = [(4, 4), (5, 5)]

    for position in positions:
        for template_size in template_sizes:
            for kernel_size in kernel_sizes:
                kernel = np.zeros(kernel_size, dtype=float)
                kernel[kernel_size[0] // 2, kernel_size[1] // 2] = 1.0
                kernel[max(0, kernel_size[0] // 2 - 1), min(kernel_size[1] - 1, kernel_size[1] // 2 + 1)] = 0.2
                tmpl = _asymmetric_template(parent, position, template_size)

                convolved = tmpl.convolve_cutout(kernel, parent_image=parent, preserve_dtype=False)
                local_model = _paste_template(convolved, parent.shape)
                global_model = fftconvolve(_paste_template(tmpl, parent.shape), kernel, mode="same")

                np.testing.assert_allclose(local_model, global_model, rtol=0, atol=1e-12)


def test_template_block_projection_matches_global_native_pixel_basis():
    parent = np.zeros((80, 80), dtype=float)
    positions = [(20.0, 22.3), (20.25, 22.3), (20.5, 22.3), (20.75, 22.3)]
    template_sizes = [(8, 8), (9, 9), (8, 9), (9, 8)]
    factor = 2

    for position in positions:
        for template_size in template_sizes:
            tmpl = _asymmetric_template(parent, position, template_size)
            projected = tmpl.project_to_block_replicated_grid(
                factor,
                parent_image=parent,
                preserve_dtype=False,
            )

            local_model = _paste_template(projected, parent.shape)
            full_model = _paste_template(tmpl, parent.shape)
            native = block_reduce(full_model, (factor, factor), func=np.sum)
            expected = np.kron(native, np.ones((factor, factor), dtype=float) / factor**2)

            np.testing.assert_allclose(local_model, expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(local_model.sum(), full_model.sum(), rtol=0, atol=1e-12)


def test_psf_wing_completion_fills_zero_pixels_from_unit_psf_shape_convolution():
    parent = np.zeros((96, 96), dtype=float)
    psf = np.array(
        [
            [0.00, 0.08, 0.00, 0.02, 0.00],
            [0.04, 0.20, 0.35, 0.14, 0.03],
            [0.02, 0.44, 1.10, 0.30, 0.05],
            [0.01, 0.10, 0.26, 0.08, 0.01],
            [0.00, 0.02, 0.04, 0.01, 0.00],
        ],
        dtype=float,
    )
    tmpl = _wing_test_template(parent)
    templates = Templates()
    templates._templates = [tmpl]

    [completed] = templates.extend_with_psf(psf, inplace=False)
    model = _paste_template(completed, parent.shape)

    core = _paste_template(tmpl, parent.shape)
    psf_shape = psf / psf.sum()
    smeared = fftconvolve(core, psf_shape, mode="same")
    expected = core.copy()
    expected[core == 0.0] = smeared[core == 0.0]
    expected /= expected.sum()

    np.testing.assert_allclose(model, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.sum(), 1.0, rtol=0, atol=1e-12)
    assert completed.extension_mode == "psf_convolution"
    np.testing.assert_allclose(completed.extension_psf_sum, 1.0, rtol=0, atol=1e-12)
    assert completed.extension_psf_throughput == psf.sum()


def test_psf_wing_completion_uses_psf_shape_not_native_throughput():
    parent = np.zeros((96, 96), dtype=float)
    psf = np.zeros((5, 5), dtype=float)
    psf[2, 2] = 1.0
    psf[1, 2] = 0.2
    psf[2, 1] = 0.1

    tmpl_a = _wing_test_template(parent)
    tmpl_b = _wing_test_template(parent)
    tmpls_a = Templates()
    tmpls_b = Templates()
    tmpls_a._templates = [tmpl_a]
    tmpls_b._templates = [tmpl_b]

    [completed_a] = tmpls_a.extend_with_psf(psf, inplace=False)
    [completed_b] = tmpls_b.extend_with_psf(2.0 * psf, inplace=False)

    model_a = _paste_template(completed_a, parent.shape)
    model_b = _paste_template(completed_b, parent.shape)
    core = _paste_template(tmpl_a, parent.shape) != 0.0

    np.testing.assert_allclose(completed_a.extension_psf_sum, 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(completed_b.extension_psf_sum, 1.0, rtol=0, atol=1e-12)
    assert completed_b.extension_psf_throughput == 2.0 * completed_a.extension_psf_throughput
    np.testing.assert_allclose(model_b[core].sum(), model_a[core].sum(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(model_a, model_b, rtol=0, atol=1e-12)


def test_psf_wing_completion_extends_deblended_templates_by_default():
    parent = np.zeros((96, 96), dtype=float)
    psf = np.zeros((5, 5), dtype=float)
    psf[2, 2] = 1.0
    psf[1, 2] = 0.25
    tmpl = _wing_test_template(parent)
    tmpl.is_deblended = True
    tmpl.deblend_parent_label = 99
    tmpl.deblend_nchildren = 3
    before = tmpl.data.copy()
    tmpls = Templates()
    tmpls._templates = [tmpl]

    [completed] = tmpls.extend_with_psf(psf, inplace=False)

    assert completed.is_deblended
    assert completed.flag & Template.FLAG_DEBLENDED
    assert completed.deblend_parent_label == 99
    assert completed.deblend_nchildren == 3
    assert completed.extension_mode == "psf_convolution"
    assert completed.extension_skip_reason == ""
    assert completed.data.shape != before.shape or not np.array_equal(completed.data, before)


def test_psf_wing_completion_can_skip_deblended_templates():
    parent = np.zeros((96, 96), dtype=float)
    psf = np.zeros((5, 5), dtype=float)
    psf[2, 2] = 1.0
    psf[1, 2] = 0.25
    tmpl = _wing_test_template(parent)
    tmpl.is_deblended = True
    tmpl.deblend_parent_label = 99
    tmpl.deblend_nchildren = 3
    before = tmpl.data.copy()
    tmpls = Templates()
    tmpls._templates = [tmpl]

    [completed] = tmpls.extend_with_psf(psf, skip_deblended=True, inplace=False)

    np.testing.assert_allclose(completed.data, before, rtol=0, atol=0)
    assert completed.is_deblended
    assert completed.flag & Template.FLAG_DEBLENDED
    assert completed.deblend_parent_label == 99
    assert completed.deblend_nchildren == 3
    assert completed.extension_mode == "none"
    assert completed.extension_skip_reason == "is_deblended"


def test_convolved_template_projection_matches_global_projected_convolution():
    parent = np.zeros((80, 80), dtype=float)
    kernel = np.zeros((4, 4), dtype=float)
    kernel[2, 2] = 1.0
    kernel[1, 3] = 0.2
    factor = 2
    tmpl = _asymmetric_template(parent, (20.25, 22.75), (9, 8))

    convolved = tmpl.convolve_cutout(kernel, parent_image=parent, preserve_dtype=False)
    projected = convolved.project_to_block_replicated_grid(
        factor,
        parent_image=parent,
        preserve_dtype=False,
    )
    local_model = _paste_template(projected, parent.shape)

    global_convolved = fftconvolve(_paste_template(tmpl, parent.shape), kernel, mode="same")
    native = block_reduce(global_convolved, (factor, factor), func=np.sum)
    expected = np.kron(native, np.ones((factor, factor), dtype=float) / factor**2)

    np.testing.assert_allclose(local_model, expected, rtol=0, atol=1e-12)


def test_extract_templates_then_convolve_matches_global_convolution_for_origin_parities():
    """Exercise the production Template.extract_templates + convolve_templates path."""
    parent = np.zeros((96, 96), dtype=float)
    segmap = np.zeros(parent.shape, dtype=np.int32)
    positions = []
    flux_by_id = {}

    label = 1
    for ycen in (16, 29, 42, 55):
        for xcen in (15, 28, 43, 58):
            yy, xx = np.mgrid[-2:3, -3:4]
            mask = (yy * yy / 4.0 + xx * xx / 9.0) <= 1.0
            values = (1.0 + 0.2 * xx + 0.1 * yy)[mask]
            values = values - values.min() + 0.1
            ys = ycen + yy[mask]
            xs = xcen + xx[mask]
            parent[ys, xs] = values * label
            segmap[ys, xs] = label
            positions.append((xcen + 0.25, ycen + 0.75))
            flux_by_id[label] = float(parent[ys, xs].sum())
            label += 1

    kernel = np.zeros((10, 8), dtype=float)
    kernel[5, 4] = 0.7
    kernel[4, 6] = 0.2
    kernel[7, 3] = 0.1

    tmpls = Templates()
    extracted = tmpls.extract_templates(parent, segmap, positions, dilate_segmap=0)
    origin_parities = {
        (int(t._origin_original_true[0]) % 2, int(t._origin_original_true[1]) % 2)
        for t in extracted
    }
    assert origin_parities == {(0, 0), (0, 1), (1, 0), (1, 1)}

    convolved = tmpls.convolve_templates(kernel, inplace=False)
    local_model = np.zeros_like(parent)
    for tmpl in convolved:
        local_model[tmpl.slices_original] += (
            tmpl.data[tmpl.slices_cutout] * flux_by_id[int(tmpl.id)]
        )

    # Convolution is truncated to each stamp (mode="same") and rescaled to
    # the pre-convolution sum, so the local model matches the global one only
    # where the stamp captured the kernel's reach: compare on each source's
    # own interior and allow the rescale factor.
    global_model = fftconvolve(parent, kernel, mode="same")
    for tmpl in convolved:
        so = tmpl.slices_original
        inner = (slice(so[0].start + 5, so[0].stop - 5),
                 slice(so[1].start + 4, so[1].stop - 4))
        if inner[0].start >= inner[0].stop or inner[1].start >= inner[1].stop:
            continue
        got = local_model[inner]
        want = global_model[inner]
        m = want > 1e-3 * want.max()
        if not m.any():
            continue
        ratio = got[m] / want[m]
        # alignment errors would scatter the ratio; truncation+rescale only
        # scales it by one number per source
        assert ratio.std() / abs(ratio.mean()) < 1e-6, (
            f"template {tmpl.id}: misaligned convolution"
        )


def test_psf_wing_completion_background_only_blocks_neighbor_segments():
    """Wing fill must not write into pixels owned by another segment."""
    image = np.zeros((96, 96), dtype=float)
    segmap = np.zeros((96, 96), dtype=np.int32)
    # source segment 1 around (40, 40), neighbor segment 2 directly east
    segmap[37:44, 37:44] = 1
    segmap[37:44, 45:52] = 2
    image[40, 40] = 1.0
    image[40, 46] = 0.5

    psf = np.zeros((19, 19), dtype=float)
    psf[9, 9] = 1.0
    psf += 0.05  # broad wings so the fill reaches the neighbor segment

    templates = Templates()
    templates.extract_templates(image, segmap, [(40.0, 40.0)], dilate_segmap=0)
    assert templates.segmap is not None

    [blocked] = templates.extend_with_psf(psf, background_only=True, inplace=False)
    [filled] = templates.extend_with_psf(psf, background_only=False, inplace=False)

    model_blocked = _paste_template(blocked, image.shape)
    model_filled = _paste_template(filled, image.shape)

    neighbor = segmap == 2
    background = segmap == 0
    assert model_blocked[neighbor].sum() == 0.0
    assert model_filled[neighbor].sum() > 0.0
    assert model_blocked[background].sum() > 0.0
    np.testing.assert_allclose(model_blocked.sum(), 1.0, rtol=0, atol=1e-12)
    assert blocked.extension_blocked_sum > 0.0


def test_convolve_templates_keeps_preconvolution_footprint():
    """Band convolution happens on the stamp (mode="same"), not 2x support.

    The truncation and the rescale back to the pre-convolution sum happen
    inside the convolution step: totals mean "flux within the stamp box" and
    the finite-support EE carries the rest, matching the PSF-throughput
    convention.
    """
    import numpy as np
    from scipy.signal import fftconvolve
    from mophongo.templates import Templates

    size = 121
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.exp(-0.5 * (((xx - 60) / 2.5) ** 2 + ((yy - 60) / 2.5) ** 2)).astype(float)
    segmap = np.zeros((size, size), dtype=np.int32)
    segmap[img > 0.01 * img.max()] = 1

    tmpls = Templates()
    tmpls.extract_templates(img, segmap, [(60.0, 60.0)])
    pre = tmpls.templates[0]
    pre_slices, pre_shape, pre_sum = pre.slices_original, pre.data.shape, float(pre.data.sum())
    ref = fftconvolve(pre.data.astype(float), None, mode="same") if False else None

    k = 15
    ky, kx_ = np.mgrid[0:k, 0:k]
    kern = np.exp(-0.5 * (((kx_ - k // 2) / 2.0) ** 2 + ((ky - k // 2) / 2.0) ** 2))
    kern /= kern.sum()
    expected = fftconvolve(pre.data.astype(float), kern, mode="same")

    conv = tmpls.convolve_templates(kern, inplace=False)[0]

    assert conv.slices_original == pre_slices        # footprint unchanged
    assert conv.data.shape == pre_shape
    # the truncated sum is kept as-is: no renormalisation hides the boundary
    np.testing.assert_allclose(float(conv.data.sum()), float(expected.sum()), rtol=1e-6)
    np.testing.assert_allclose(conv.data, expected, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 4), (2, 3), (12, 9), (61, 100)])
@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.3, -0.7), (1.0, -2.0), (2.5, 3.5), (-40.2, 11.1)])
def test_shift_stamp_equals_scipy_shift(shape, shift):
    """One matrix per axis gives the cubic shift of scipy, up to the edges."""
    stamp = np.random.default_rng(8).normal(size=shape)
    expected = nd_shift(stamp, shift[::-1], order=3, mode="constant", cval=0.0)
    np.testing.assert_allclose(_shift_stamp(stamp, shift), expected, rtol=0, atol=1e-13)
    assert _shift_stamp(stamp.astype(np.float32), shift).dtype == np.float32
