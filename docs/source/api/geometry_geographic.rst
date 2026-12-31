Geographic Geometries
=====================
Geometries on the Earth's surface, with longitudes and latitudes in degrees. The
calculations follow the geodesics of a spheroid, WGS84 by default. See
:doc:`geometry` for an introduction.

.. module:: pyinterp.geometry.geographic

Geometries
----------
The page of each class lists its methods, grouped by purpose.

.. autosummary::
   :toctree: _generated/
   :nosignatures:
   :template: autosummary/geometry.rst

   Point
   Segment
   LineString
   Ring
   Box
   Polygon
   MultiPoint
   MultiLineString
   MultiPolygon

Spheroid and coordinates
------------------------
Define the shape of the Earth and convert the coordinates.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   Spheroid
   Coordinates

Spatial index
-------------
Search and interpolate scattered points.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   RTree

Algorithms
----------
Functions of ``pyinterp.geometry.geographic.algorithms``. Most of them are also
methods of the geometries.

Predicates
^^^^^^^^^^
Compare two geometries. The methods of the geometries also accept the pairs
that these functions do not handle.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.intersects
   algorithms.disjoint
   algorithms.within
   algorithms.covered_by
   algorithms.touches
   algorithms.crosses
   algorithms.overlaps
   algorithms.equals
   algorithms.relation
   algorithms.relate

Measures
^^^^^^^^
Lengths are in meters, areas in square meters and azimuths in radians.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.area
   algorithms.length
   algorithms.perimeter
   algorithms.distance
   algorithms.azimuth
   algorithms.curvilinear_distance

Set operations
^^^^^^^^^^^^^^
Combine two geometries. The functions return a list of geometries, the methods
a single collection.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.intersection
   algorithms.union
   algorithms.difference
   algorithms.symmetric_difference

Derived geometries
^^^^^^^^^^^^^^^^^^
Build a new geometry from another one.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.envelope
   algorithms.centroid
   algorithms.convex_hull
   algorithms.closest_points
   algorithms.line_interpolate
   algorithms.simplify
   algorithms.densify

State and size
^^^^^^^^^^^^^^
Check a geometry or count its parts.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.is_empty
   algorithms.is_valid
   algorithms.is_simple
   algorithms.num_geometries
   algorithms.num_interior_rings
   algorithms.num_points
   algorithms.num_segments

Modification in place
^^^^^^^^^^^^^^^^^^^^^
Change the geometry given to the function.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.correct
   algorithms.reverse
   algorithms.unique
   algorithms.clear

Many points at once
^^^^^^^^^^^^^^^^^^^
Compare every point of a geometry with another geometry, on several threads.
These functions return arrays.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.for_each_point_within
   algorithms.for_each_point_covered_by
   algorithms.for_each_point_distance
   algorithms.for_each_point_pairwise_distance

Text formats
^^^^^^^^^^^^
Read and write Well-Known Text and GeoJSON.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.from_wkt
   algorithms.to_wkt
   algorithms.from_geojson
   algorithms.to_geojson

Conversion
^^^^^^^^^^
Change the coordinate system or the type of a geometry, keeping its coordinates.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.convert_to_cartesian
   algorithms.transform_to_point
   algorithms.transform_to_segment
   algorithms.transform_to_box
   algorithms.transform_to_linestring
   algorithms.transform_to_ring
   algorithms.transform_to_polygon
   algorithms.transform_to_multipoint
   algorithms.transform_to_multilinestring
   algorithms.transform_to_multipolygon

Geodesic strategies
^^^^^^^^^^^^^^^^^^^
Formulas calculating the geodesics, given as the ``strategy`` argument. See
:ref:`geometry_strategies` to choose one.

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   algorithms.Strategy
   algorithms.ANDOYER
   algorithms.THOMAS
   algorithms.VINCENTY
   algorithms.KARNEY
