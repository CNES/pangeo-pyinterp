Satellite Tracks
================
Functions for the ground tracks of satellites: find where two passes cross each
other, build the swath seen around a track, and split a track into segments with
tight bounding boxes. See :ref:`example_geometry_satellite` for an example.

.. module:: pyinterp.geometry.satellite

Crossovers
----------
Find the points where two half-orbits cross each other.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   find_crossovers
   CrossoverResult

Swath
-----
Calculate the position of the pixels on both sides of the nadir.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   calculate_swath

Track decomposition
-------------------
Split a track, for instance to load only the data that it crosses.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   decompose_track
   filter_by_extent
   infer_orbit_direction
   DecompositionOptions
   TrackSegment
   LatitudeZone
   OrbitDirection
