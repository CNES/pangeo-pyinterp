""".. _example_geodetic:

Geometry Module Overview
========================

The module :py:mod:`pyinterp.geometry` handles points, lines and polygons on the
Earth's surface or in a plane. This example selects the part of a satellite
track that crosses a basin, measures it and draws the result. The next ones
detail each step:

- :ref:`example_geometry_primitives`: build and read the geometries;
- :ref:`example_geometry_spatial_predicates`: compare them;
- :ref:`example_geometry_operations`: combine and transform them;
- :ref:`example_geometry_advanced`: geodesics, spatial index and coordinates;
- :ref:`example_geometry_satellite`: crossovers and swaths.
"""

# %%
import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import pyinterp
from pyinterp.geometry.geographic import Box, LineString, Point, Polygon


# %%
# Building the geometries
# -----------------------
# The lines and the polygons are built from pairs of coordinates, or from one
# array per coordinate.
basin = Polygon([(-60, 20), (-20, 15), (-10, 45), (-50, 50)])
track = LineString([(-70, 5), (-40, 35), (0, 55)])
box = Box((-45, 25), (-25, 60))

# %%
# Comparing them
# --------------
# The predicates return ``True`` or ``False``.
print("The basin contains the point:", basin.contains(Point(-40, 30)))
print("The track crosses the basin:", track.crosses(basin))

# %%
# Measuring them
# --------------
# The calculations are made on the WGS84 spheroid: distances are in meters, areas
# in square meters.
dakar = Point(-17.4, 14.7)
print(f"Basin: {basin.area() / 1e12:.1f} million km²")
print(f"Dakar is {dakar.distance(basin) / 1000:.0f} km away from it")

# %%
# Combining them
# --------------
# The set operations are also written ``&``, ``|``, ``-`` and ``^``. They return
# geometries, so that calls can be chained.
inside = track.intersection(basin)
print(f"{inside.simplify(1000).length() / 1000:.0f} km of track in the basin")

selection = basin - box
print(f"{selection.area() / basin.area():.0%} of the basin is out of the box")

# %%
# In a notebook, the geometry returned by the last line of a cell is drawn. This
# page only shows its text.
basin.difference(box)

# %%
# Drawing them
# ------------
# The edges are drawn along the geodesics, except those of the boxes, which
# follow the parallels and the meridians.
fig = matplotlib.pyplot.figure(figsize=(9, 6), layout="constrained")
ax = fig.add_subplot(
    projection=cartopy.crs.Orthographic(
        central_longitude=-35, central_latitude=35
    )
)
ax.set_extent([-80, 10, 0, 65])
ax.add_feature(cartopy.feature.LAND)
ax.gridlines()

pyinterp.geometry.plot(selection, box, ax=ax, alpha=0.3)
track.plot(ax, color="gray", linestyle="--", label="Track")
inside.plot(ax, color="black", linewidth=3, label="Track in the basin")
dakar.plot(ax, color="tab:red", label="Dakar")
ax.legend(loc="lower left")
matplotlib.pyplot.show()
