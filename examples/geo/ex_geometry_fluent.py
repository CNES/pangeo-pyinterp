""".. _example_geometry_fluent:

Fluent Geometries
=================

The algorithms of :py:mod:`pyinterp.geometry` are also methods of the
geometries, whose calls can be chained. This example selects the part of a
satellite track that crosses a basin, measures it and draws the result.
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
# The lines and the polygons are built from pairs of coordinates (or from one
# array per coordinate). The orientation of the rings does not matter. In a
# notebook, evaluating a geometry draws it.
basin = Polygon([(-60, 20), (-20, 15), (-10, 45), (-50, 50)])
track = LineString([(-70, 5), (-40, 35), (0, 55)])
box = Box((-45, 25), (-25, 60))
basin

# %%
# Predicates
# ----------
print(basin.contains(Point(-40, 30)))
print(track.crosses(basin))
print(basin.relation(box))

# %%
# Chaining the operations
# -----------------------
# The set operations return collections. They are also written with the
# operators ``&``, ``|``, ``-`` and ``^``.
inside = track.intersection(basin)
print(repr(inside))
print(f"{inside.simplify(1000).length() / 1000:.0f} km in the basin")

selection = basin - box
print(f"{selection.area() / basin.area():.0%} of the basin is selected")

# %%
# Drawing
# -------
# The edges are drawn along the geodesics, except those of the boxes, which
# follow the parallels and the meridians.
fig = matplotlib.pyplot.figure(figsize=(10, 6))
ax = fig.add_subplot(
    projection=cartopy.crs.Orthographic(central_longitude=-35, central_latitude=35)
)
ax.set_extent([-80, 10, 0, 65])
ax.add_feature(cartopy.feature.LAND)
ax.gridlines()

pyinterp.geometry.plot(selection, box, ax=ax, alpha=0.3)
track.plot(ax, color="gray", linestyle="--", label="Track")
inside.plot(ax, color="black", linewidth=3, label="Track in the basin")
ax.legend()
