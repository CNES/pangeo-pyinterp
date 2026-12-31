""".. _example_geometry_operations:

Geometric Operations
====================

The operations build new geometries: combine two areas, simplify a line, draw a
buffer around a coast. This example shows the main ones, then how to repair a
geometry that is not valid.
"""

# %%
import matplotlib.pyplot
import numpy
import pyinterp
from pyinterp.geometry import cartesian
from pyinterp.geometry.geographic import LineString, MultiPoint, Polygon


# %%
# Set operations
# --------------
# The four set operations are methods, also written with the operators ``&``,
# ``|``, ``-`` and ``^``. They return a collection of polygons.
a = Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])
b = Polygon([(3, 2), (8, 2), (8, 7), (3, 7)])
results = {
    "a & b, intersection": a & b,
    "a | b, union": a | b,
    "a - b, difference": a - b,
    "a ^ b, symmetric difference": a ^ b,
}

fig, axes = matplotlib.pyplot.subplots(
    2, 2, figsize=(8, 7), sharex=True, sharey=True, layout="constrained"
)
for ax, (title, result) in zip(axes.flat, results.items(), strict=True):
    result.plot(ax, color="tab:blue", alpha=0.5)
    pyinterp.geometry.plot(
        a, b, ax=ax, facecolor="none", edgecolor="black", linewidth=1
    )
    ax.set_title(f"{title}\n{result.area() / 1e9:.0f} thousand km²")
matplotlib.pyplot.show()

# %%
# A line is cut by a polygon in the same way.
track = LineString([(-2, -1), (9, 8)])
print(f"{(track & a).length() / 1000:.0f} km in a")
print(f"{(track - (a | b)).length() / 1000:.0f} km out of both")

# %%
# Changing the number of points
# -----------------------------
# :py:meth:`~pyinterp.geometry.geographic.LineString.simplify` removes the
# points closer to the line than a distance, in meters.
# :py:meth:`~pyinterp.geometry.geographic.LineString.densify` adds points, so
# that no edge is longer than a distance.
lon = numpy.linspace(0, 10, 100)
line = LineString(lon, 45 + numpy.sin(lon))
simplified = line.simplify(20_000)
densified = LineString([(0, 43), (10, 43)]).densify(100_000)

fig, ax = matplotlib.pyplot.subplots(figsize=(8, 4), layout="constrained")
line.plot(
    ax, color="lightgray", linewidth=6, label=f"Line, {len(line)} points"
)
simplified.plot(
    ax,
    color="tab:blue",
    marker="o",
    label=f"Simplified to 20 km, {len(simplified)} points",
)
densified.plot(
    ax,
    color="tab:orange",
    marker="o",
    label=f"Edge densified every 100 km, {len(densified)} points",
)
ax.legend(loc="upper right")
ax.set_ylim(42.5, 47.5)
matplotlib.pyplot.show()

# %%
# Shapes around a geometry
# ------------------------
# The envelope is the smallest box holding the geometry, the convex hull the
# smallest convex polygon. ``closest_points`` is the shortest segment joining
# two geometries.
generator = numpy.random.default_rng(0)
cloud = MultiPoint(generator.normal(3, 1, 40), generator.normal(3, 1, 40))
island = Polygon([(8, 1), (10, 2), (9, 4), (8, 3)])
hull = cloud.convex_hull()
link = hull.closest_points(island)

fig, ax = matplotlib.pyplot.subplots(figsize=(8, 5), layout="constrained")
cloud.envelope().plot(ax, color="gray", alpha=0.15, label="Envelope")
hull.plot(ax, color="tab:blue", alpha=0.3, label="Convex hull")
cloud.plot(ax, color="tab:blue", label="Points")
island.plot(ax, color="tab:green", alpha=0.4, label="Island")
link.plot(
    ax,
    color="tab:red",
    label=f"Closest points, {link.length() / 1000:.0f} km",
)
ax.legend(loc="upper right")
ax.set_xlim(0, 14)
matplotlib.pyplot.show()

# %%
# Buffers
# -------
# :py:meth:`~pyinterp.geometry.cartesian.LineString.buffer` gives the area
# within a distance of a geometry. It only exists in Cartesian coordinates, and
# the distance is in the unit of the coordinates.
coast = cartesian.LineString([(0, 0), (2, 2), (4, 1), (6, 3)])
algorithms = cartesian.algorithms

fig, axes = matplotlib.pyplot.subplots(
    1, 2, figsize=(9, 3.8), sharey=True, layout="constrained"
)
for ax, title, buffer in (
    (axes[0], "Default: round", coast.buffer(0.6)),
    (
        axes[1],
        "JoinMiter, EndFlat",
        coast.buffer(
            0.6, join=algorithms.JoinMiter(), end=algorithms.EndFlat()
        ),
    ),
):
    buffer.plot(ax, color="tab:blue", alpha=0.3)
    coast.plot(ax, color="black")
    ax.set_title(title)
matplotlib.pyplot.show()

# %%
# Validity
# --------
# The operations expect valid geometries.
# :py:meth:`~pyinterp.geometry.geographic.Polygon.is_valid` tells what is wrong
# with the other ones, such as this polygon whose edges cross each other.
bow_tie = Polygon([(0, 0), (3, 3), (3, 0), (0, 2)])
print(bow_tie.is_valid(return_reason=True))

# %%
# ``corrected`` closes and orients the rings, and ``without_duplicates``
# removes the repeated points. They return a copy, and cannot repair edges that
# cross each other.
print(bow_tie.corrected().is_valid())

repeated = LineString([(0, 0), (1, 1), (1, 1), (2, 2), (2, 2)])
print(len(repeated), "points, then", len(repeated.without_duplicates()))
