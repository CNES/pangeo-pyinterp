""".. _example_geometry_primitives:

Basic Geometric Primitives
==========================

The module :py:mod:`pyinterp.geometry` handles points, lines and polygons, on
the Earth's surface (:py:mod:`pyinterp.geometry.geographic`) or in a plane
(:py:mod:`pyinterp.geometry.cartesian`). This example builds each type of
geometry, reads its content and writes it in the usual text formats.
"""

# %%
import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy
import pyinterp
from pyinterp.geometry import cartesian, geographic
from pyinterp.geometry.geographic import (
    Box,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    Ring,
    Segment,
)


# %%
# Points, segments and boxes
# --------------------------
# The geographic coordinates are a longitude and a latitude, in degrees. A
# :py:class:`~pyinterp.geometry.geographic.Segment` joins two points along a
# geodesic; the edges of a :py:class:`~pyinterp.geometry.geographic.Box` follow
# the meridians and the parallels.
paris = Point(2.35, 48.85)
new_york = Point(-73.94, 40.66)
flight = Segment((2.35, 48.85), (-73.94, 40.66))
box = Box((-60, 25), (-20, 45))

print(paris.lon, paris.lat)
print(f"{flight.length() / 1000:.0f} km from Paris to New York")
print(box.min_corner, box.max_corner)

# %%
# Lines
# -----
# A :py:class:`~pyinterp.geometry.geographic.LineString` is built from pairs of
# coordinates, or from one array per coordinate. It behaves like a sequence of
# points.
route = LineString([(-60, 5), (-40, 20), (-35, 38), (-10, 50)])
lon = numpy.linspace(-70, 0, 50)
wave = LineString(lon, 10 + 5 * numpy.sin(numpy.radians(lon * 10)))

print(len(route), route[0], route[-1])
print([point.lat for point in route])

# %%
# :py:meth:`~pyinterp.geometry.geographic.LineString.to_arrays` gives the
# coordinates back.
route.to_arrays()

# %%
# Polygons
# --------
# A :py:class:`~pyinterp.geometry.geographic.Polygon` has an exterior ring and
# any number of holes. The points can be given in any order: the polygon closes
# and orients its rings.
hole = [(-45, 28), (-35, 28), (-35, 36), (-45, 36)]
basin = Polygon([(-65, 15), (-20, 12), (-15, 42), (-55, 48)], [hole])

print(
    len(basin.outer), "points in the exterior ring,", len(basin.inners), "hole"
)
print(f"{basin.area() / 1e12:.1f} million km²")

# %%
# A bare :py:class:`~pyinterp.geometry.geographic.Ring` is stored as given: it
# is valid only if it is closed and clockwise.
# :py:meth:`~pyinterp.geometry.geographic.Ring.corrected` takes care of both.
ring = Ring(hole)
print(ring.is_valid(return_reason=True))
print(ring.corrected().is_valid(return_reason=True))

# %%
# Collections
# -----------
# The collections hold geometries of the same type, and are also sequences.
cities = MultiPoint([paris, new_york, Point(-9.14, 38.72)])
tracks = MultiLineString([route, wave])
areas = MultiPolygon([basin, Polygon([(-10, 0), (5, 0), (5, 10), (-10, 10)])])

print(repr(cities), repr(tracks), repr(areas))

# %%
# Drawing
# -------
# Every geometry has a ``plot`` method, and :py:func:`pyinterp.geometry.plot`
# draws several of them. On the maps of cartopy, the edges follow the
# geodesics.
fig = matplotlib.pyplot.figure(figsize=(9, 6), layout="constrained")
ax = fig.add_subplot(
    projection=cartopy.crs.Orthographic(
        central_longitude=-35, central_latitude=30
    )
)
ax.set_extent([-80, 10, 0, 60])
ax.add_feature(cartopy.feature.LAND)
ax.gridlines()

areas.plot(ax, color="tab:blue", alpha=0.3, label="MultiPolygon")
pyinterp.geometry.plot(box, ax=ax, color="tab:green", alpha=0.3, label="Box")
tracks.plot(ax, color="tab:orange", label="MultiLineString")
flight.plot(ax, color="black", linestyle="--", label="Segment")
cities.plot(ax, color="tab:red", label="MultiPoint")
ax.legend(loc="lower left")
matplotlib.pyplot.show()

# %%
# In a notebook, the geometry returned by the last line of a cell is drawn, in
# red if it is not valid, like this polygon whose edges cross. This page only
# shows its text.
Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])

# %%
# Text formats
# ------------
# The geometries are written in Well-Known Text and in GeoJSON, and read with
# the functions of the ``algorithms`` module.
print(route.to_wkt())
print(paris.to_geojson())

copy = geographic.algorithms.from_wkt(route.to_wkt())
print(copy == route)

# %%
# Cartesian geometries
# --------------------
# The classes of :py:mod:`pyinterp.geometry.cartesian` are the same, with ``x``
# and ``y`` coordinates in any unit.
triangle = cartesian.Polygon([(0, 0), (4, 0), (0, 3)])
print(triangle.area(), triangle.perimeter())
