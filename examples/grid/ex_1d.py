""".. _example_1d_interpolation:

1D Interpolation
================

:py:func:`pyinterp.univariate` interpolates a series of values known at the
points of an axis, and :py:func:`pyinterp.univariate_derivative` computes the
derivative of the interpolated curve. This example compares the methods they
provide, then shows how to handle the ends of the axis and periodic series.
"""

import matplotlib.pyplot
import numpy

import pyinterp

# %%
# Creating the Grid
# -----------------
#
# We sample a front, a step smoothed over a short distance, with few points:
# the methods differ where a function varies quickly.


def front(x):
    """A step of unit height centered on zero."""
    return 0.5 * (1.0 + numpy.tanh(10.0 * x))


x_grid = numpy.linspace(-3.0, 3.0, 16)
grid = pyinterp.Grid(pyinterp.Axis(x_grid), front(x_grid))

# %%
# Choosing the Method
# -------------------
#
# The ``method`` argument selects the interpolator:
#
# * ``linear``: straight lines between the points (default);
# * ``polynomial``: a polynomial through the points of the window;
# * ``c_spline``: natural cubic spline, the smoothest curve, which oscillates
#   next to a sharp variation;
# * ``c_spline_not_a_knot``: cubic spline with not-a-knot end conditions;
# * ``akima``: a spline less sensitive to local variations;
# * ``steffen``: a monotonic spline, which never exceeds the values of the
#   points it joins;
# * ``c_spline_periodic`` and ``akima_periodic``: the same splines with
#   periodic end conditions.
#
# All of them work on a window centered on the point to interpolate, whose
# size is set by ``half_window_size`` (3 points on each side by default).
x = numpy.linspace(-2.0, 2.0, 401)
colors = {
    "linear": "tab:gray",
    "c_spline": "tab:red",
    "akima": "tab:orange",
    "steffen": "tab:blue",
}

fig, ax = matplotlib.pyplot.subplots(figsize=(8, 4.5), layout="constrained")
for method, color in colors.items():
    ax.plot(
        x, pyinterp.univariate(grid, x, method), color=color, label=method
    )
ax.plot(x, front(x), "k--", linewidth=1, label="true function")
ax.plot(x_grid, front(x_grid), "ko", label="grid points")
ax.set_xlim(-1.5, 1.5)
ax.set_xlabel("x")
ax.legend()
_ = ax.set_title("A front interpolated with four methods")

# %%
# The cubic spline goes below 0 and above 1 on both sides of the front, by the
# amounts printed here. Prefer ``steffen`` when such values would be
# meaningless, for a concentration or a precipitation for instance.
for method in colors:
    y = pyinterp.univariate(grid, x, method)
    print(f"{method:>8}: values in [{y.min():+.3f}, {y.max():+.3f}]")

# %%
# Near the Ends of the Axis
# -------------------------
#
# By default (``boundary_mode="undef"``) the whole window must fit in the
# grid: a point too close to an end gets NaN, whatever the method. With
# ``boundary_mode="shrink"`` the window shrinks to the points available.
x_edge = numpy.array([-2.9, -2.5, -2.0, 0.0, 2.0, 2.5, 2.9])
for mode in ("undef", "shrink"):
    y = pyinterp.univariate(grid, x_edge, "c_spline", boundary_mode=mode)
    print(f"{mode:>6}: {numpy.array2string(y, precision=3)}")

# %%
# Points outside the axis are always undefined. Set ``bounds_error=True`` to
# raise an exception instead.
print(pyinterp.univariate(grid, numpy.array([3.5]), boundary_mode="shrink"))

# %%
# Periodic Series
# ---------------
#
# An axis created with a ``period`` has no end: the window wraps around, and
# any coordinate is brought back into the period. Here the points cover
# :math:`[0, 2\pi)`, and we interpolate over two periods.
x_period = numpy.linspace(0.0, 2.0 * numpy.pi, 10, endpoint=False)
periodic = pyinterp.Grid(
    pyinterp.Axis(x_period, period=2.0 * numpy.pi), numpy.sin(x_period)
)
x = numpy.linspace(-numpy.pi, 3.0 * numpy.pi, 400)
values = pyinterp.univariate(periodic, x, "c_spline")

# %%
# Derivatives
# -----------
#
# :py:func:`pyinterp.univariate_derivative` takes the same arguments. The
# derivative of a cubic spline is smooth, that of the linear interpolation is
# constant between two points.
derivatives = {
    method: pyinterp.univariate_derivative(periodic, x, method)
    for method in ("linear", "c_spline")
}

fig, (ax1, ax2) = matplotlib.pyplot.subplots(
    2, 1, figsize=(8, 6), sharex=True, layout="constrained"
)
ax1.plot(x, values, color="tab:red", label="c_spline")
ax1.plot(x_period, numpy.sin(x_period), "ko", label="grid points")
ax1.set_title("Periodic interpolation")
for method, values in derivatives.items():
    ax2.plot(x, values, color=colors[method], label=method)
ax2.plot(x, numpy.cos(x), "k--", linewidth=1, label="true derivative")
ax2.set_title("Derivative")
ax2.set_xlabel("x")
for ax in (ax1, ax2):
    ax.axvspan(0.0, 2.0 * numpy.pi, color="0.93", zorder=0)
    ax.legend(loc="upper right")
