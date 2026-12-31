""".. _example_axis:

Manipulating Axes
=================

An axis holds the coordinates of one dimension of a grid, and finds where a
value lies among them. :py:class:`pyinterp.Axis` handles numbers, and
:py:class:`pyinterp.TemporalAxis` handles dates and durations. This example
builds the usual ones: latitudes, longitudes and dates.
"""

# %%
import matplotlib.pyplot
import numpy
import pyinterp


# %%
# Regular axis
# ------------
# The step between the values is constant. The axis detects it.
latitudes = pyinterp.Axis(numpy.arange(-90, 90.25, 0.25))
latitudes

# %%
# :py:meth:`~pyinterp.Axis.find_index` returns the index of the closest value.
# Out of the axis, it is the index of the nearest end, or -1 with
# ``bounded=False``.
values = numpy.array([0.1, 0.2, 95])
print(latitudes.find_index(values))
print(latitudes.find_index(values, bounded=False))

# %%
# :py:meth:`~pyinterp.Axis.find_indexes` returns the indexes of the two values
# around each one, which are those used by an interpolation, or -1 out of the
# axis.
print(latitudes.find_indexes(values))

# %%
# Irregular axis
# --------------
# The step varies, as for the latitudes of a Mercator grid. The axis is used in
# the same way, but the search is slower: the index is no longer calculated from
# the step.
mercator = pyinterp.Axis(
    numpy.degrees(numpy.arctan(numpy.sinh(numpy.linspace(-3, 3, 61))))
)
print(mercator)
print("Regular:", mercator.is_regular())
print(mercator.find_index(values))

# %%
fig, ax = matplotlib.pyplot.subplots(figsize=(8, 2.5), layout="constrained")
for y, axis in enumerate((mercator, latitudes)):
    points = axis[:] if axis is mercator else axis[::12]
    ax.plot(points, numpy.full(len(points), y), "|", markersize=20)
ax.set(
    yticks=[0, 1],
    yticklabels=["Mercator", "Regular\n(one in 12)"],
    ylim=(-0.5, 1.5),
    xlabel="Latitude",
)
matplotlib.pyplot.show()

# %%
# Longitudes
# ----------
# With a ``period``, the axis is a circle: 361° is the same as 1°, and the
# values around 359.5° are the last and the first ones. Without it, the
# interpolation would leave a gap between 359° and 360°.
longitudes = pyinterp.Axis(numpy.arange(360.0), period=360)
print(longitudes)
print(longitudes.find_index(numpy.array([361.0, -1.0])))
print(longitudes.find_indexes(numpy.array([359.5])))

# %%
# Dates
# -----
# A temporal axis keeps the integers of numpy dates, without rounding. The dates
# searched can have another unit than the axis.
dates = numpy.arange("2020-01-01", "2020-02-01", 6, dtype="datetime64[h]")
times = pyinterp.TemporalAxis(dates)
print(times)
print(times.find_index(numpy.array(["2020-01-01T07:10"], "datetime64[m]")))

# %%
# It also accepts durations.
pyinterp.TemporalAxis(dates - dates[0])
