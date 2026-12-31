""".. _example_geohash:

Geohash
=======

A geohash is a short text that names a rectangular cell of the Earth's surface.
Each additional character divides the cell into 32 smaller ones: the longer the
code, the more precise the location. The class
:py:class:`~pyinterp.geohash.GeoHash` handles one code, and the functions of
:py:mod:`pyinterp.geohash` handle arrays of codes.
"""

# %%
import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy
from pyinterp import geohash
from pyinterp.geometry.geographic import Polygon


# %%
# One geohash
# -----------
# A code is calculated from a position, or read from a text.
code = geohash.GeoHash(-67.5, 22.5, precision=4)
print("Code:", code)
print("Center:", code.center())
print(f"Area: {code.area() / 1e6:.0f} km²")
print("First neighbors:", *code.neighbors()[:3])

# %%
# The cells
# ---------
# :py:func:`~pyinterp.geohash.bounding_boxes` lists the codes of an area. The
# cell ``d`` of the first map is divided into 32 cells on the second one, all of
# which start with ``d``.


def plot_cells(ax, codes, fontsize=10):
    """Draw the cells, with their code in the center."""
    ax.add_feature(cartopy.feature.LAND)
    for item in codes:
        cell = geohash.GeoHash.from_string(item.decode())
        center = cell.center()
        cell.bounding_box().plot(ax, color="tab:blue", alpha=0.2)
        ax.text(
            center.lon,
            center.lat,
            item.decode(),
            fontsize=fontsize,
            ha="center",
            va="center",
        )


area = geohash.GeoHash.from_string("d").bounding_box()
fig, axes = matplotlib.pyplot.subplots(
    1,
    2,
    figsize=(10, 4),
    width_ratios=(2, 1),
    layout="constrained",
    subplot_kw={"projection": cartopy.crs.PlateCarree()},
)
plot_cells(axes[0], geohash.bounding_boxes(precision=1))
plot_cells(axes[1], geohash.bounding_boxes(area, precision=2))
axes[0].set_title("One character")
axes[1].set_title("Two characters, in the cell d")
matplotlib.pyplot.show()

# %%
# The area can also be a polygon: here, a rough outline of the Mediterranean
# Sea. All the cells that it touches are listed.
mediterranean = Polygon(
    [
        (-5.5, 35.8),
        (-2, 35),
        (3, 36.8),
        (10, 37),
        (10.5, 33.8),
        (20, 30.3),
        (34, 31),
        (36.2, 36.8),
        (28, 36.8),
        (26.5, 40.5),
        (22.8, 40.5),
        (19, 42),
        (13, 45.8),
        (8.8, 44.5),
        (3.5, 43.5),
        (0, 39.5),
        (-2, 36.8),
    ]
)
codes = geohash.bounding_boxes(mediterranean, precision=3)

fig = matplotlib.pyplot.figure(figsize=(9, 4.5), layout="constrained")
ax = fig.add_subplot(projection=cartopy.crs.PlateCarree())
plot_cells(ax, codes, fontsize=6)
mediterranean.plot(ax, facecolor="none", edgecolor="tab:red")
ax.set_title(f"{len(codes)} cells of three characters")
matplotlib.pyplot.show()

# %%
# Many positions
# --------------
# :py:func:`~pyinterp.geohash.encode` calculates the code of each position, and
# :py:func:`~pyinterp.geohash.decode` returns the centers of the cells. The
# codes are arrays of bytes, compact and quick to compare.
generator = numpy.random.default_rng(0)
lon = generator.uniform(-180, 180, 1_000_000)
lat = generator.uniform(-80, 80, 1_000_000)

codes = geohash.encode(lon, lat, precision=3)
print("Codes:", codes[:3])
print("Longitudes of the centers:", geohash.decode(codes[:3])[0])

# %%
# :py:func:`~pyinterp.geohash.transform` changes the precision. With fewer
# characters, it returns the cells that contain the codes, each of them once.
# With more, it returns all the cells inside them.
print(geohash.transform(codes[:3], precision=1))
print(len(geohash.transform(codes[:1], precision=4)), "cells")

# %%
# Density of the observations
# ---------------------------
# To group observations by cell, count the identical codes.
# :py:func:`~pyinterp.geohash.to_xarray` then places the values on a grid. The
# positions are drawn uniformly in longitude and latitude, and the cells get
# smaller towards the poles: the density increases there.
cells, count = numpy.unique(codes, return_counts=True)
density = geohash.to_xarray(cells, count / (geohash.area(cells) / 1e6))

fig = matplotlib.pyplot.figure(figsize=(9, 4.5), layout="constrained")
ax = fig.add_subplot(projection=cartopy.crs.PlateCarree())
density.where(density > 0).plot(
    ax=ax, robust=True, cbar_kwargs={"label": "Observations per km²"}
)
ax.coastlines()
ax.set_title("Density of the observations")
matplotlib.pyplot.show()
