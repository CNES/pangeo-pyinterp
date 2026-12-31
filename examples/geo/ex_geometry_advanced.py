""".. _example_geometry_advanced:

Advanced Geometric Features
===========================

This example covers what is specific to the Earth's surface: following a
geodesic, crossing the antimeridian, choosing the formula of the geodesics,
searching the nearest observations and converting the coordinates.
"""

# %%
import timeit

import cartopy.crs
import cartopy.feature
import matplotlib.pyplot
import numpy
from pyinterp.core import config
from pyinterp.geometry.geographic import (
    Box,
    Coordinates,
    LineString,
    Point,
    RTree,
    Spheroid,
    algorithms,
)


# %%
# Following a geodesic
# --------------------
# :py:func:`~pyinterp.geometry.geographic.algorithms.line_interpolate` gives
# the point at a distance from the start of a line, and
# :py:func:`~pyinterp.geometry.geographic.algorithms.azimuth` the direction of
# a point seen from another one, in radians clockwise from the north.
paris = Point(2.35, 48.85)
new_york = Point(-73.94, 40.66)
path = LineString([paris, new_york])
length = path.length()
stops = [
    algorithms.line_interpolate(path, distance)
    for distance in numpy.arange(0, length, 1_000_000)
]

azimuth = numpy.degrees(algorithms.azimuth(paris, new_york))
print(f"{length / 1000:.0f} km, leaving Paris towards {azimuth % 360:.0f}°")

# %%
fig = matplotlib.pyplot.figure(figsize=(9, 5), layout="constrained")
ax = fig.add_subplot(projection=cartopy.crs.PlateCarree())
ax.set_extent([-85, 15, 30, 65])
ax.add_feature(cartopy.feature.LAND)
ax.add_feature(cartopy.feature.COASTLINE, linewidth=0.5)
path.plot(ax, color="tab:blue", label="Geodesic")
for index, stop in enumerate(stops):
    stop.plot(ax, color="tab:orange")
    ax.annotate(
        f"{index},000 km" if index else "Paris",
        (stop.lon, stop.lat),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.8, "linewidth": 0, "pad": 1},
    )
ax.legend(loc="lower center")
matplotlib.pyplot.show()

# %%
# :py:func:`~pyinterp.geometry.geographic.algorithms.curvilinear_distance`
# gives the distance of each point of a line from its start.
line = LineString([(0, 0), (1, 1), (2, 0.5), (3, 1.5)])
numpy.round(algorithms.curvilinear_distance(line) / 1000, 1)

# %%
# Crossing the antimeridian
# -------------------------
# The longitudes are periodic: a box from 170°E to 170°W is 20° wide, and a
# point can be given at 180° or at -180°.
box = Box((170, -30), (-170, 30))
for lon in (160, 175, 180, -180, -175, -160):
    print(f"{lon:5d}° {Point(lon, 0).within(box)}")

# %%
# The maximum longitude of the bounds is then greater than 180°, so that the
# bounds are always increasing.
box.bounds()

# %%
# Choosing a strategy
# -------------------
# Four formulas calculate the geodesics. The default one, ``ANDOYER``, is the
# fastest; ``KARNEY`` is accurate everywhere, and is the reference here.
reference = paris.distance(new_york, strategy=algorithms.KARNEY)
for name in ("ANDOYER", "THOMAS", "VINCENTY", "KARNEY"):
    strategy = getattr(algorithms, name)
    error = paris.distance(new_york, strategy=strategy) - reference
    seconds = min(
        timeit.repeat(
            lambda strategy=strategy: algorithms.distance(
                paris, new_york, strategy=strategy
            ),
            number=1000,
        )
    )
    print(f"{name:<9} error {error:9.5f} m, {seconds * 1000:5.2f} µs per call")

# %%
# Searching the nearest observations
# ----------------------------------
# An :py:class:`~pyinterp.geometry.geographic.RTree` indexes scattered points
# with their values. A query returns the distances, in meters, and the values
# of the nearest observations.
generator = numpy.random.default_rng(0)
lon = generator.uniform(-30, 30, 2000)
lat = generator.uniform(-20, 20, 2000)
index = RTree()
index.insert(
    numpy.column_stack([lon, lat]), numpy.arange(lon.size, dtype=float)
)

target = numpy.array([[-15.0, 5.0], [12.0, -8.0]])
distances, values = index.query(target, config.rtree.Query().with_k(20))
print(f"The 20 neighbours are within {distances.max(axis=1) / 1000} km")

# %%
# The values indexed are here the positions of the observations in the arrays.
nearest = values.astype(int)

fig, ax = matplotlib.pyplot.subplots(figsize=(9, 5.5), layout="constrained")
ax.scatter(lon, lat, s=4, color="lightgray", label="Observations")
ax.scatter(lon[nearest], lat[nearest], s=14, color="tab:blue", label="Nearest")
ax.scatter(*target.T, marker="*", s=120, color="tab:orange", label="Targets")
ax.set(xlabel="Longitude", ylabel="Latitude", aspect="equal")
ax.legend(loc="upper right")
matplotlib.pyplot.show()

# %%
# Spheroids and Earth-centered coordinates
# ----------------------------------------
# A :py:class:`~pyinterp.geometry.geographic.Spheroid` is WGS84 unless its
# semi-major axis and its flattening are given.
wgs84 = Spheroid()
sphere = Spheroid(wgs84.mean_radius(), 0.0)
for name, spheroid in (("WGS84", wgs84), ("Sphere", sphere)):
    distance = paris.distance(new_york, spheroid=spheroid)
    print(f"{name:<6} {distance / 1000:.1f} km")

# %%
# :py:class:`~pyinterp.geometry.geographic.Coordinates` converts longitudes,
# latitudes and altitudes into Earth-centered, Earth-fixed coordinates (ECEF),
# and back.
coordinates = Coordinates(wgs84)
altitude = numpy.zeros_like(lon)
x, y, z = coordinates.lla_to_ecef(lon, lat, altitude)
lon2, lat2, altitude2 = coordinates.ecef_to_lla(x, y, z)
print(
    f"Largest error after the round trip: "
    f"{numpy.abs(lon - lon2).max():.0e}°, {numpy.abs(altitude2).max():.0e} m"
)
