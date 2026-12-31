""".. _example_geometry_spatial_predicates:

Spatial Predicates and Relationships
====================================

A predicate compares two geometries and returns ``True`` or ``False``. This
example draws what each one means, then selects observations in an area.
"""

# %%
import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy
from pyinterp.geometry.geographic import (
    LineString,
    MultiPoint,
    Point,
    Polygon,
    algorithms,
)


# %%
# The predicates
# --------------
# Each panel compares the blue geometry (``a``) with the orange one (``b``),
# and lists the predicates that are true.
square = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
pairs = {
    "Apart": (square, Polygon([(5, 1), (7, 1), (7, 3), (5, 3)])),
    "Side by side": (square, Polygon([(4, 0), (7, 0), (7, 4), (4, 4)])),
    "Partly shared": (square, Polygon([(2, 1), (6, 1), (6, 3), (2, 3)])),
    "One in the other": (square, Polygon([(1, 1), (3, 1), (3, 3), (1, 3)])),
    "Line through": (square, LineString([(-1, 1), (6, 3)])),
    "Point on the edge": (square, Point(4, 2)),
}
names = (
    "intersects",
    "disjoint",
    "contains",
    "covers",
    "touches",
    "crosses",
    "overlaps",
)

fig, axes = matplotlib.pyplot.subplots(
    2, 3, figsize=(9, 6.4), sharex=True, sharey=True, layout="constrained"
)
for ax, (title, (a, b)) in zip(axes.flat, pairs.items(), strict=True):
    a.plot(ax, color="tab:blue", alpha=0.4)
    b.plot(ax, color="tab:orange", alpha=0.7)
    true = [name for name in names if getattr(a, name)(b)]
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("\n".join([", ".join(true[:2]), ", ".join(true[2:])]))
    ax.set(xticks=[], yticks=[], xlim=(-1.5, 7.5), ylim=(-1, 5))
matplotlib.pyplot.show()

# %%
# ``within`` and ``covered_by`` are ``contains`` and ``covers`` with the
# operands swapped. They differ on the boundary: the point on the edge of the
# square is covered by it, but is not within it.
edge = Point(4, 2)
print("within:", edge.within(square), "- covered_by:", edge.covered_by(square))

# %%
# ``equals`` compares the shapes, not the lists of points.
print(square.equals(Polygon([(4, 4), (0, 4), (0, 0), (4, 0)])))

# %%
# The DE-9IM matrix
# -----------------
# :py:meth:`~pyinterp.geometry.geographic.Polygon.relation` gives the dimension
# of the intersections between the interiors, boundaries and exteriors of the
# geometries. :py:meth:`~pyinterp.geometry.geographic.Polygon.relate` compares
# it with a mask, for the relations that have no predicate: here, two polygons
# sharing an edge and not only a corner.
neighbour = Polygon([(4, 0), (7, 0), (7, 4), (4, 4)])
print(square.relation(neighbour))
print(square.relate(neighbour, "F***1****"))

# %%
# Many points at once
# -------------------
# The functions ``for_each_point_*`` compare every point of a geometry with an
# area, and return an array. They select here the observations made in the Gulf
# of Mexico, and measure the distance from the other ones to the area.
gulf = Polygon(
    [(-97.5, 20), (-90, 17.5), (-82.5, 20), (-82.5, 30), (-97.5, 30)]
)
lon, lat = numpy.meshgrid(
    numpy.arange(-105, -74, 1.5), numpy.arange(12, 37, 1.5)
)
lon, lat = lon.ravel(), lat.ravel()
observations = MultiPoint(lon, lat)

inside = algorithms.for_each_point_covered_by(observations, gulf)
distance = algorithms.for_each_point_distance(observations, gulf)
print(f"{inside.sum()} observations in the area, out of {len(observations)}")

# %%
fig = matplotlib.pyplot.figure(figsize=(9, 5.5), layout="constrained")
ax = fig.add_subplot(projection=cartopy.crs.PlateCarree())
ax.add_feature(cartopy.feature.LAND)
ax.add_feature(cartopy.feature.COASTLINE, linewidth=0.5)
gulf.plot(ax, color="tab:orange", alpha=0.3)
points = ax.scatter(
    lon[~inside],
    lat[~inside],
    c=distance[~inside] / 1000,
    s=14,
    cmap="Blues_r",
)
ax.scatter(
    lon[inside], lat[inside], color="tab:red", s=18, label="In the area"
)
fig.colorbar(points, ax=ax, label="Distance to the area (km)", shrink=0.8)
ax.legend(loc="lower left")
ax.gridlines(draw_labels=["left", "bottom"], alpha=0.3)
matplotlib.pyplot.show()
