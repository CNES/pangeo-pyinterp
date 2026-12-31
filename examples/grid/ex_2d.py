""".. _example_2d_interpolation:

2D Interpolation
================

This example interpolates a global map, the mean sea surface (MSS), with the
:py:meth:`bivariate <pyinterp.backends.xarray.Grid2D.bivariate>` method, and
shows what the choice of the interpolator changes.
"""

import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy

import pyinterp.backends.xarray
import pyinterp.tests

# %%
# Building the Interpolator
# -------------------------
#
# The longitude and latitude axes are recognized from the ``units`` attribute
# of the coordinates: ``degrees_east`` and ``degrees_north``. The longitude
# axis is periodic: the grid is stored in [0, 360), and can be interpolated in
# [-180, 180) without any conversion.
ds = pyinterp.tests.load_grid2d()
interpolator = pyinterp.backends.xarray.Grid2D(ds.mss)
print(interpolator)

# %%
# Interpolating a Global Map
# --------------------------
#
# We interpolate the 0.25° grid on a 1° grid, shifted so as not to fall on the
# points of the original one. The coordinates can be arrays of any shape: the
# result has the same.
lon, lat = numpy.meshgrid(
    numpy.arange(-180, 180) + 1 / 3,
    numpy.arange(-89, 89) + 1 / 3,
    indexing="ij",
)
mss = interpolator.bivariate({"lon": lon, "lat": lat})

fig, ax = matplotlib.pyplot.subplots(
    figsize=(9, 4.5),
    layout="constrained",
    subplot_kw={"projection": cartopy.crs.PlateCarree()},
)
pcm = ax.pcolormesh(lon, lat, mss, cmap="RdBu_r", vmin=-0.1, vmax=0.1)
ax.add_feature(cartopy.feature.LAND, facecolor="0.85")
ax.coastlines(linewidth=0.5)
ax.set_title("Mean sea surface, bilinear interpolation")
_ = fig.colorbar(pcm, ax=ax, shrink=0.8, label="m")

# %%
# Choosing the Method
# -------------------
#
# The default method, ``bilinear``, uses the four points around the position to
# interpolate, as do ``nearest`` and ``idw`` (inverse distance weighting). The
# last two compute distances on the sphere, with the `haversine formula
# <https://en.wikipedia.org/wiki/Haversine_formula>`_.
#
# The windowed methods, ``bicubic``, ``akima``, ``c_spline``, ``steffen`` and
# others, fit a smooth function to a window of points. Their options are the
# size of the window, ``half_window_size_x`` and ``half_window_size_y``, and
# ``boundary_mode``: near the edges of the grid, ``"undef"`` (the default)
# gives NaN when the window does not fit in the grid, ``"shrink"`` reduces the
# window to the points available.
#
# To see the difference, we zoom in on the Kuril Trench, east of Japan.
lon, lat = numpy.meshgrid(
    numpy.arange(146.0, 150.0, 0.02),
    numpy.arange(41.0, 44.0, 0.02),
    indexing="ij",
)
coords = {"lon": lon, "lat": lat}
bilinear = interpolator.bivariate(coords, method="bilinear")
bicubic = interpolator.bivariate(
    coords, method="bicubic", half_window_size_x=3, half_window_size_y=3
)

fig, axes = matplotlib.pyplot.subplots(
    1, 3, figsize=(11, 3.6), sharey=True, layout="constrained"
)
levels = numpy.linspace(numpy.nanmin(bilinear), numpy.nanmax(bilinear), 13)
for ax, values, title in zip(
    axes, (bilinear, bicubic), ("Bilinear", "Bicubic"), strict=False
):
    pcm = ax.pcolormesh(
        lon, lat, values, cmap="viridis", vmin=levels[0], vmax=levels[-1]
    )
    ax.contour(lon, lat, values, levels, colors="white", linewidths=0.7)
    ax.set_title(title)
fig.colorbar(pcm, ax=axes[:2], label="m")
pcm = axes[2].pcolormesh(
    lon, lat, 1e3 * (bicubic - bilinear), cmap="RdBu_r", vmin=-1, vmax=1
)
axes[2].set_title("Bicubic minus bilinear")
fig.colorbar(pcm, ax=axes[2], label="mm")
for ax in axes:
    ax.set_facecolor("0.85")
    ax.set_xlabel("Longitude (°)")
_ = axes[0].set_ylabel("Latitude (°)")

# %%
# The contours of the bilinear interpolation have kinks on the lines of the
# grid, where its slope changes abruptly; those of the bicubic one are smooth.
#
# Undefined Values
# ----------------
#
# A window that holds a single NaN gives NaN. The windowed methods therefore
# lose more points along the coasts than the bilinear interpolation. Fill the
# undefined values first to avoid it: see :ref:`example_fill_undef`.
print(f"undefined: bilinear {numpy.isnan(bilinear).mean():.1%}")
print(f"undefined: bicubic  {numpy.isnan(bicubic).mean():.1%}")
