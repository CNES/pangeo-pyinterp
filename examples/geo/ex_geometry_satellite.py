""".. _example_geometry_satellite:

Satellite-Specific Geometric Operations
=======================================

The module :py:mod:`pyinterp.geometry.satellite` handles the ground tracks of
satellites. This example finds the crossovers of ascending and descending
passes, builds the swath seen around a track, and splits a track into segments.
"""

# %%
import itertools

import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy
import pyinterp
from pyinterp.geometry import satellite
from pyinterp.geometry.geographic import LineString, MultiPoint


# %%
# The tracks are simplified: circular orbits inclined by 66°, seen from the
# rotating Earth.
def ground_track(
    lon0: float, *, ascending: bool, size: int = 400
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Calculate a half-orbit crossing the equator at the given longitude."""
    inclination = numpy.radians(66)
    phase = numpy.linspace(-numpy.pi / 2, numpy.pi / 2, size)[1:-1]
    lat = numpy.arcsin(numpy.sin(inclination) * numpy.sin(phase))
    lon = numpy.arctan2(
        numpy.cos(inclination) * numpy.sin(phase), numpy.cos(phase)
    )
    # The Earth turns by about 14° during a half-orbit of 56 minutes
    lon = numpy.degrees(lon) - 14 * phase / numpy.pi
    lat = numpy.degrees(lat)
    return lon0 + lon, lat if ascending else -lat


# %%
# Crossovers
# ----------
# :py:func:`~pyinterp.geometry.satellite.find_crossovers` returns the points
# where two half-orbits cross each other, with the indices of the nearest
# measurement on each track. ``predicate`` is the greatest distance accepted
# between the crossover and this measurement, in meters.
ascending = [ground_track(lon0, ascending=True) for lon0 in (-60, -40, -20)]
descending = [ground_track(lon0, ascending=False) for lon0 in (-50, -30, -10)]

crossovers = [
    crossover
    for (lon1, lat1), (lon2, lat2) in itertools.product(ascending, descending)
    for crossover in satellite.find_crossovers(
        lon1, lat1, lon2, lat2, predicate=50_000
    )
]
first = crossovers[0]
print(f"{len(crossovers)} crossovers")
print(
    f"First one at {first.point}, near the measurements {first.index1} and "
    f"{first.index2}"
)

# %%
fig = matplotlib.pyplot.figure(figsize=(9, 6), layout="constrained")
ax = fig.add_subplot(
    projection=cartopy.crs.Orthographic(central_longitude=-35)
)
ax.set_global()
ax.add_feature(cartopy.feature.LAND)
ax.gridlines(alpha=0.4)
for tracks, color in ((ascending, "tab:blue"), (descending, "tab:orange")):
    pyinterp.geometry.plot(
        *(LineString(lon, lat) for lon, lat in tracks), ax=ax, color=color
    )
MultiPoint([item.point for item in crossovers]).plot(
    ax, color="black", zorder=5, label="Crossovers"
)
ax.legend(loc="lower left")
matplotlib.pyplot.show()

# %%
# By default, all the measurements are examined to find the nearest ones. For
# clean half-orbits, ``assume_unimodal=True`` replaces this scan with a faster
# bisection search. Do not use it on tracks holding duplicated measurements or
# covering more than a half-orbit.

# %%
# Swath
# -----
# :py:func:`~pyinterp.geometry.satellite.calculate_swath` calculates the
# position of the pixels on both sides of the nadir: here 30 pixels on each
# side, 2 km apart, the first one at 10 km from the nadir.
lon_nadir, lat_nadir = (values[190:215:2] for values in ascending[1])
lon_swath, lat_swath = satellite.calculate_swath(
    lon_nadir, lat_nadir, delta_ac=2_000, half_gap=10_000, half_swath=30
)
print(lon_swath.shape)

fig, ax = matplotlib.pyplot.subplots(figsize=(6, 6.5), layout="constrained")
ax.scatter(lon_swath, lat_swath, s=3, color="tab:blue", label="Pixels")
ax.plot(lon_nadir, lat_nadir, color="black", label="Nadir")
ax.set(xlabel="Longitude", ylabel="Latitude", aspect="equal")
ax.legend(loc="upper left")
matplotlib.pyplot.show()

# %%
# Track decomposition
# -------------------
# :py:func:`~pyinterp.geometry.satellite.decompose_track` splits a track into
# segments with a tight bounding box, for instance to load only the part of a
# grid that a track crosses. The options add the width of the swath to the
# boxes.
options = satellite.DecompositionOptions().with_swath_width_km(120)
lon, lat = ascending[1]
segments = satellite.decompose_track(
    lon, lat, strategy="latitude_bands", opts=options
)
for segment in segments:
    print(segment.zone, segment.first_index, segment.last_index)

# %%
fig = matplotlib.pyplot.figure(figsize=(9, 5.5), layout="constrained")
ax = fig.add_subplot(projection=cartopy.crs.PlateCarree())
ax.set_extent([-150, 70, -80, 80])
ax.add_feature(cartopy.feature.LAND)
pyinterp.geometry.plot(*(item.bbox for item in segments), ax=ax, alpha=0.3)
LineString(lon, lat).plot(ax, color="black")
ax.gridlines(draw_labels=["left", "bottom"], alpha=0.3)
matplotlib.pyplot.show()
