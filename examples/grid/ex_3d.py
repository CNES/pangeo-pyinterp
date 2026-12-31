""".. _example_3d_interpolation:

3D Interpolation
================

This example interpolates a series of maps, the total column water vapor, in
space and time with the
:py:meth:`trivariate <pyinterp.backends.xarray.Grid3D.trivariate>` method. The
third axis of the grid can be a date, as here, or any other coordinate, such as
a depth.
"""

import cartopy.crs
import matplotlib.pyplot
import numpy

import pyinterp.backends.xarray
import pyinterp.tests

# %%
# Building the Interpolator
# -------------------------
#
# The variable is stored as (time, latitude, longitude). The interpolator
# orders its axes as longitude, latitude, time, and recognizes the dates from
# their type.
ds = pyinterp.tests.load_grid3d()
interpolator = pyinterp.backends.xarray.Grid3D(ds.tcw)
print(interpolator)

# %%
# Interpolating a Map at a Given Date
# -----------------------------------
#
# The maps are daily, at noon: we interpolate the grid at 21:00, over the
# Indian Ocean and Australia. The coordinates are broadcast against each
# other, so a single date is enough for the whole map.
#
# The default method, ``bilinear``, is bilinear in space and linear in time.
# ``bicubic`` and the other windowed methods replace the bilinear
# interpolation in space by a smooth one. They remain linear along the third
# axis, unless ``third_axis="nearest"`` is given.
lon, lat = numpy.meshgrid(
    numpy.arange(80, 170, 0.25), numpy.arange(-45, 30, 0.25), indexing="ij"
)
coords = {
    "longitude": lon,
    "latitude": lat,
    "time": numpy.datetime64("2002-07-02T21:00"),
}
bilinear = interpolator.trivariate(coords)
bicubic = interpolator.trivariate(
    coords, method="bicubic", half_window_size_x=3, half_window_size_y=3
)

# %%
# The two results are close. Their difference shows the grid, whose step is
# 2.5°: it is zero at the points of the grid, and largest between them, where
# the field is the most curved.
fig, axes = matplotlib.pyplot.subplots(
    1,
    3,
    figsize=(12, 4),
    layout="constrained",
    subplot_kw={"projection": cartopy.crs.PlateCarree()},
)
for ax, values, title in zip(
    axes, (bilinear, bicubic), ("Bilinear", "Bicubic"), strict=False
):
    pcm = ax.pcolormesh(lon, lat, values, cmap="viridis", vmin=0, vmax=70)
    ax.set_title(title)
fig.colorbar(
    pcm, ax=axes[:2], orientation="horizontal", shrink=0.5, label="kg/m²"
)
pcm = axes[2].pcolormesh(
    lon, lat, bicubic - bilinear, cmap="RdBu_r", vmin=-5, vmax=5
)
axes[2].set_title("Bicubic minus bilinear")
fig.colorbar(pcm, ax=axes[2], orientation="horizontal", label="kg/m²")
for ax in axes:
    ax.coastlines(linewidth=0.7)

# %%
# Interpolating Along a Track
# ---------------------------
#
# Each point can have its own date. Here a platform crosses the Indian Ocean in
# four days; its positions and dates are arrays of the same size.
dates = numpy.arange(
    numpy.datetime64("2002-07-05T00:00"),
    numpy.datetime64("2002-07-09T00:00"),
    numpy.timedelta64(30, "m"),
)
track = {
    "longitude": numpy.linspace(80, 110, dates.size),
    "latitude": numpy.linspace(-35, 5, dates.size),
    "time": dates,
}

fig, ax = matplotlib.pyplot.subplots(figsize=(8, 3.5), layout="constrained")
for third_axis in ("linear", "nearest"):
    ax.plot(
        dates,
        interpolator.trivariate(
            track, method="bicubic", third_axis=third_axis
        ),
        label=f'third_axis="{third_axis}"',
    )
ax.set_ylabel("Water vapor (kg/m²)")
ax.set_title("Water vapor along the track")
_ = ax.legend()

# %%
# With ``third_axis="nearest"`` the curve jumps at midnight, halfway between two
# maps: each date reads the nearest one.
