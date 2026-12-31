"""Orbit Interpolation
*******************

This example demonstrates how to use ``pyinterp`` to interpolate satellite
orbits. The library can propagate orbit ephemerides from a template file that
contains satellite positions for a single orbit cycle. This is useful for
simulations and other applications that require accurate orbit propagation over
time.

To begin, we will load the orbit ephemeris from a test file.
"""

import pathlib

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pyinterp.orbit
import pyinterp.tests


def load_test_ephemeris(
    filename: pathlib.Path,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.timedelta64]:
    """Loads the ephemeris from a text file.

    Args:
        filename: Name of the file to be loaded.

    Returns:
        A tuple containing the height of the orbit, the longitudes, the
        latitudes and the times of the ephemeris, and the duration of the
        cycle.

    """
    with open(filename, encoding="utf-8") as stream:
        lines = stream.readlines()

    def to_dict(comments) -> dict[str, float]:
        """Returns a dictionary describing the parameters of the orbit."""
        result = {}
        for item in comments:
            if not item.startswith("#"):
                raise ValueError("Comments must start with #")
            key, value = item[1:].split("=")
            result[key.strip()] = float(value)
        return result

    # The first two lines are the header and contain the height and the
    # duration of the cycle in fractional days.
    settings = to_dict(lines[:2])
    del lines[:2]

    # The rest of the lines are the ephemeris.
    ephemeris = np.loadtxt(
        lines,
        delimiter=" ",
        dtype={
            "names": ("time", "longitude", "latitude", "height"),
            "formats": ("f8", "f8", "f8", "f8"),
        },
    )

    return (
        settings["height"],
        ephemeris["longitude"],
        ephemeris["latitude"],
        ephemeris["time"].astype("timedelta64[s]"),
        np.timedelta64(int(settings["cycle_duration"] * 86400.0 * 1e9), "ns"),
    )


# %%
# Loading the Ephemeris
# =====================
# First, we set the path to the test file and load the ephemeris data.
ephemeris_path = pyinterp.tests.ephemeris_path()
ephemeris = load_test_ephemeris(ephemeris_path)

# %%
# Calculating Orbit Properties
# ============================
# With the ephemeris loaded, we can compute the orbit properties using the
# :py:func:`pyinterp.orbit.calculate_orbit` function.
orbit = pyinterp.orbit.calculate_orbit(*ephemeris)

# %%
# The resulting :py:class:`pyinterp.orbit.Orbit` object provides methods to access
# various orbit properties. For example, you can get the number of passes per
# cycle:
print(f"Passes per cycle: {orbit.passes_per_cycle()}")

# %%
# You can also get the cycle duration and the orbit duration:
print(f"Cycle duration: {orbit.cycle_duration().astype('m8[ms]').item()}")
print(f"Orbit duration: {orbit.orbit_duration().astype('m8[ms]').item()}")

# %%
# The duration of a specific pass can also be retrieved:
print(f"Pass 2 duration: {orbit.pass_duration(2).astype('m8[ms]').item()}")

# %%
# Encoding and Decoding Pass Numbers
# ==================================
# A utility function is provided to compute an absolute pass number from a
# relative pass number and a cycle number. This is useful for storing pass
# information in a database or for indexing passes in a file.
absolute_pass_number = orbit.encode_absolute_pass_number(
    cycle_number=11, pass_number=2
)
print(f"Absolute pass number: {absolute_pass_number}")

# %%
# You can decode the absolute pass number to get the cycle and pass numbers:
cycle_number, pass_number = orbit.decode_absolute_pass_number(
    absolute_pass_number
)
print(f"Cycle: {cycle_number}, Pass: {pass_number}")

# %%
# Interpolating the Orbit
# =======================
# The next step is to interpolate the orbit ephemerides over time to get the
# satellite positions for a given relative pass number.
#
# .. note::
#
#     You can iterate over the relative pass numbers for a given time period
#     using the :py:meth:`pyinterp.orbit.Orbit.iterate` method.
#
#     .. code-block:: python
#
#         for cycle_number, pass_number, first_location_date in orbit.iterate(
#                 start_date, end_date):
#             ...
#
pass_ = pyinterp.orbit.calculate_pass(2, orbit)
assert pass_ is not None
pd.DataFrame(
    {
        "time": pass_.time,
        "lon_nadir": pass_.lon_nadir,
        "lat_nadir": pass_.lat_nadir,
    }
)

# %%
# The :py:class:`pyinterp.orbit.Pass` object contains the satellite's nadir positions
# for the given pass, including:
#
# *   Nadir longitude (in degrees)
# *   Nadir latitude (in degrees)
# *   Time of each position since the start of the orbit (``numpy.timedelta64``)
# *   Along-track distance (in meters)
#
# It also provides the coordinates of the satellite at the equator:
print(f"Equator coordinates: {pass_.equator_coordinates}")

# %%
# .. note::
#
#     The ``pass_`` variable will be ``None`` if the pass does not cross the
#     bounding box passed to :py:func:`pyinterp.orbit.calculate_pass` with the
#     ``bbox`` argument.
#
# Calculating the Swath
# =====================
# Finally, we can calculate the positions of the pixels measured on both sides
# of the track, the swath, for a given pass.
swath = pyinterp.orbit.calculate_swath(pass_)

# %%
# The :py:class:`pyinterp.orbit.Swath` object contains the properties of the
# pass, similar to the :py:class:`pyinterp.orbit.Pass` object. Additionally, it
# includes the coordinates of the pixels of the swath for each location on the
# nadir track.
pd.DataFrame(
    {
        "time": swath.time,
        "lon_nadir": swath.lon_nadir,
        "lat_nadir": swath.lat_nadir,
    }
)

# %%
# The following DataFrame shows the longitudes and latitudes of the pixels of
# the first two lines of the swath. The index ``x_ac`` represents
# the across-track distance in meters.
df = pd.DataFrame(
    {
        "lon_0": swath.lon[0, :],
        "lon_1": swath.lon[1, :],
        "lat_0": swath.lat[0, :],
        "lat_1": swath.lat[1, :],
    },
    index=swath.x_ac[0, :],
)
df.index.name = "x_ac"
df

# %%
# Visualizing the Swath
# =====================
# We can now plot the pixels of the swath (blue) and the nadir track (red).
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10, 6), subplot_kw={"projection": ccrs.PlateCarree()}
)
fig.subplots_adjust(left=0.07, right=0.93, top=0.93, bottom=0.07, wspace=0.25)

# Zoomed plot
ax1.set_extent([58, 70, 12, 32], crs=ccrs.PlateCarree())
ax1.plot(
    swath.lon[::4, ::4].ravel(),
    swath.lat[::4, ::4].ravel(),
    "b.",
    markersize=1,
)
ax1.plot(swath.lon_nadir, swath.lat_nadir, "r.", markersize=0.5)
ax1.set_title("Swath - Zoomed")
ax1.coastlines()
ax1.gridlines(draw_labels=True)

# Full swath plot
ax2.plot(swath.lon.ravel(), swath.lat.ravel(), "b.", markersize=1)
ax2.plot(swath.lon_nadir, swath.lat_nadir, "r.", markersize=0.5)
ax2.set_title("Swath - Full pass")
ax2.coastlines()
ax2.gridlines(draw_labels=True)
ax1.set_aspect("auto")
ax2.set_aspect("auto")
