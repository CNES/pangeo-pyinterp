""".. _example_4d_interpolation:

4D Interpolation
================

This example interpolates a variable that depends on the longitude, the
latitude, the time and a vertical level, with the
:py:meth:`quadrivariate <pyinterp.backends.xarray.Grid4D.quadrivariate>`
method.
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
# The test grid is small: a pressure over North America, every 5°, at two dates
# and two levels. It is stored as (time, level, latitude, longitude); the
# interpolator orders its axes as longitude, latitude, time, level.
ds = pyinterp.tests.load_grid4d()
interpolator = pyinterp.backends.xarray.Grid4D(ds.pressure)
print(interpolator)

# %%
# Interpolating
# -------------
#
# We interpolate a map halfway between the two dates and the two levels. The
# coordinates are broadcast against each other: the date and the level are
# given once for the whole map.
#
# The default method is bilinear in space, then linear along the third and the
# fourth axes. The windowed methods, such as ``steffen``, are smooth in space;
# ``third_axis="nearest"`` and ``fourth_axis="nearest"`` select the nearest
# date and level instead of interpolating between them.
#
# On such a small grid, the window of a windowed method exceeds the edges
# almost everywhere: ``boundary_mode="shrink"`` reduces it to the points
# available, where the default would give NaN.
lon, lat = numpy.meshgrid(
    numpy.arange(-125, -69.9, 0.25), numpy.arange(25, 50.1, 0.25), indexing="ij"
)
coords = {
    "longitude": lon,
    "latitude": lat,
    "time": numpy.datetime64("2000-01-01T12:00"),
    "level": 0.5,
}
bilinear = interpolator.quadrivariate(coords)
steffen = interpolator.quadrivariate(
    coords,
    method="steffen",
    half_window_size_x=2,
    half_window_size_y=2,
    boundary_mode="shrink",
)

# %%
# This pressure field is almost a plane, so the two methods agree. They differ
# where the slope of a field changes, as in :ref:`example_2d_interpolation`.
print(f"largest difference: {numpy.nanmax(abs(steffen - bilinear)):.1e} hPa")

# %%
# Interpolating a Profile
# -----------------------
#
# Here we interpolate the pressure at one position and date, along the fourth
# axis, linearly then with the nearest level.
levels = numpy.linspace(0.0, 1.0, 101)
position = {
    "longitude": -100.0,
    "latitude": 38.0,
    "time": numpy.datetime64("2000-01-01T12:00"),
    "level": levels,
}
profiles = {
    fourth_axis: interpolator.quadrivariate(
        position,
        method="bilinear",
        fourth_axis=fourth_axis,
        boundary_mode="shrink",
    )
    for fourth_axis in ("linear", "nearest")
}

# %%
# The left panel is the map interpolated above, with the position of the
# profiles shown on the right.
fig = matplotlib.pyplot.figure(figsize=(11, 3.8), layout="constrained")
ax1 = fig.add_subplot(1, 2, 1, projection=cartopy.crs.PlateCarree())
pcm = ax1.pcolormesh(lon, lat, bilinear, cmap="viridis")
ax1.coastlines(linewidth=0.7)
ax1.plot(-100.0, 38.0, "o", color="white", markeredgecolor="black")
ax1.set_title("2000-01-01 12:00, level 0.5")
fig.colorbar(pcm, ax=ax1, label="hPa", shrink=0.8)
ax2 = fig.add_subplot(1, 2, 2)
for fourth_axis, values in profiles.items():
    ax2.plot(levels, values, label=f'fourth_axis="{fourth_axis}"')
ax2.set_xlabel("Level")
ax2.set_ylabel("Pressure (hPa)")
ax2.set_title("100°W, 38°N")
_ = ax2.legend()
