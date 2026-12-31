""".. _example_fill_undef:

Filling Undefined Values
========================

An interpolation returns NaN as soon as one of the grid points that it uses is
undefined, which happens along the coasts and around the gaps of a grid. The
module :py:mod:`pyinterp.fill` replaces these values beforehand. This example
fills the coasts of a grid, then compares the methods on larger gaps.
"""

# %%
import time

import cartopy.crs
import matplotlib.pyplot
import numpy
import pyinterp.backends.xarray
import pyinterp.fill
import pyinterp.tests


# %%
# The problem
# -----------
# The mean sea surface is undefined on land. A point at sea, but close to the
# coast, cannot be interpolated: some of the grid points around it are on land.
mss = pyinterp.tests.load_grid2d().mss
grid = pyinterp.backends.xarray.Grid2D(mss)

lon, lat = numpy.meshgrid(
    numpy.arange(94.05, 125, 0.1), numpy.arange(-11.95, 9, 0.1), indexing="ij"
)
coords = {"lon": lon.ravel(), "lat": lat.ravel()}
before = grid.bivariate(coords).reshape(lon.shape)

# %%
# Filling the coasts
# ------------------
# :py:func:`~pyinterp.fill.loess` calculates each undefined value from the
# defined ones in a window around it. A single iteration only fills the points
# with a defined value in their window: it extends the grid over the land by a
# few points, which is enough to interpolate along the coasts.
filled = pyinterp.fill.loess(
    grid.array,
    nx=3,
    ny=3,
    value_type="undefined",
    max_iterations=1,
    is_periodic=True,
)
after = pyinterp.bivariate(
    pyinterp.Grid(grid.x, grid.y, filled), lon.ravel(), lat.ravel()
).reshape(lon.shape)

fig, axes = matplotlib.pyplot.subplots(
    1,
    2,
    figsize=(10, 4),
    layout="constrained",
    subplot_kw={"projection": cartopy.crs.PlateCarree()},
)
for ax, title, values in zip(
    axes, ("Before", "After"), (before, after), strict=True
):
    mesh = ax.pcolormesh(
        lon, lat, values, vmin=-0.08, vmax=0.08, cmap="RdBu_r"
    )
    ax.set_facecolor("0.8")
    ax.coastlines("50m")
    ax.set_title(title)
fig.colorbar(mesh, ax=axes, label="Mean sea surface (m)", shrink=0.8)
matplotlib.pyplot.show()

# %%
# Filling larger gaps
# -------------------
# Four methods fill all the gaps, whatever their size. The first three modify
# the array in place:
#
# - :py:func:`~pyinterp.fill.gauss_seidel` and
#   :py:func:`~pyinterp.fill.multigrid` both solve the Laplace equation, which
#   gives the smoothest surface that joins the edges of the gap;
# - :py:func:`~pyinterp.fill.fft_inpaint` smooths the gaps repeatedly with a
#   Gaussian filter, whose width is set by ``sigma``;
# - :py:func:`~pyinterp.fill.loess` needs several iterations, and returns a new
#   array.
#
# To compare them, we remove four discs from a known field.
x, y = numpy.meshgrid(
    numpy.linspace(0, 12, 720), numpy.linspace(0, 6, 360), indexing="ij"
)
truth = numpy.sin(x) * numpy.cos(y) + 0.3 * numpy.cos(2 * x + y)
gaps = numpy.zeros(truth.shape, dtype=bool)
for x0, y0, radius in ((3, 3, 0.8), (8, 2, 1.2), (10, 5, 0.6), (6, 5, 0.4)):
    gaps |= numpy.hypot(x - x0, y - y0) < radius
field = numpy.where(gaps, numpy.nan, truth)

methods = {
    "Gauss-Seidel": (pyinterp.fill.gauss_seidel, {}),
    "Multigrid": (pyinterp.fill.multigrid, {}),
    "FFT": (pyinterp.fill.fft_inpaint, {"sigma": 10}),
    "LOESS": (
        pyinterp.fill.loess,
        {"nx": 10, "ny": 10, "max_iterations": 100},
    ),
}
results = {"With gaps": field}
for name, (function, options) in methods.items():
    data = field.copy()
    start = time.perf_counter()
    output = function(data, epsilon=1e-4, is_periodic=False, **options)
    elapsed = time.perf_counter() - start
    if name == "LOESS":  # returns a new array
        data = output
    else:
        name += f", {output[0]} iterations"
    error = numpy.sqrt(numpy.mean((data - truth)[gaps] ** 2))
    results[name] = data
    print(f"{name}: error {error:.2f}, {elapsed * 1e3:.0f} ms")

# %%
# The multigrid method is the most accurate here, and a good first choice.
# Gauss-Seidel solves the same equation, but converges slowly on a large grid:
# it stopped at the limit of 2,000 iterations. The FFT is the quickest, and its
# result depends on ``sigma``. No method recovers what was in the middle of a
# wide gap.

# %%
fig, axes = matplotlib.pyplot.subplots(
    2, 3, figsize=(10, 4.5), sharex=True, sharey=True, layout="constrained"
)
for ax, (title, data) in zip(
    axes.flat, {"Truth": truth, **results}.items(), strict=True
):
    ax.pcolormesh(x, y, data, vmin=-1.3, vmax=1.3, cmap="RdBu_r")
    ax.set_facecolor("0.8")
    ax.contour(x, y, gaps, levels=[0.5], colors="black", linewidths=0.5)
    ax.set_title(title.replace(", ", "\n"))
matplotlib.pyplot.show()
