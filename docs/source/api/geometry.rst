Geometric Primitives
====================
Geometric primitives and spatial algorithms.

.. module:: pyinterp.geometry

This module provides a comprehensive set of geometric primitives (points,
lines, polygons) and spatial algorithms. It is built on the Boost.Geometry
library and organized into two namespaces based on the coordinate system:

* **Geographic**: For coordinates on the Earth's surface (Long/Lat).
  Calculations account for the Earth's curvature (ellipsoid/sphere).
* **Cartesian**: For planar coordinates (X/Y). Calculations use Euclidean
  geometry.

.. note::
   The API is symmetrical: both namespaces provide the same classes
   (e.g., ``Point``, ``Polygon``) and algorithms (e.g., ``intersection``,
   ``distance``), but their internal implementation differs to suit the
   coordinate system.

Fluent Methods
--------------
Most algorithms are also methods of the geometries, named after them, so that
calls can be chained:

.. code-block:: python

    from pyinterp.geometry.geographic import LineString, Point, Polygon

    basin = Polygon([(0, 40), (10, 40), (10, 45), (0, 45)])
    track = LineString([(-5, 38), (5, 43), (15, 48)])

    basin.contains(Point(5, 42))
    track.intersection(basin).simplify(1000).length()

The methods and the functions of ``algorithms`` differ on a few points:

* the methods accept every pair of geometries: segments are handled as
  linestrings, rings and boxes as polygons when no specific algorithm exists;
* ``intersection``, ``union``, ``difference`` and ``symmetric_difference``,
  also written ``&``, ``|``, ``-`` and ``^``, return a ``MultiPoint``, a
  ``MultiLineString`` or a ``MultiPolygon`` instead of a list. The intersection
  of two lines only holds points. The union of a line and a polygon, which no
  geometry can hold, raises a ``TypeError``;
* the methods never modify the object: ``reversed``, ``corrected`` and
  ``without_duplicates`` return a copy, where ``algorithms.reverse``,
  ``algorithms.correct`` and ``algorithms.unique`` modify their argument;
* the orientation of the ``Ring`` objects does not matter. The polygons orient
  their rings when they are built; one whose rings were modified in place, or a
  ``reversed`` one, must be ``corrected`` before it is compared.

``contains`` and ``covers`` are the converse of ``within`` and ``covered_by``.
Geographic calculations accept the ``spheroid`` and ``strategy`` arguments.
``to_cartesian`` and ``to_geographic`` convert between the two systems without
changing the coordinates, and ``buffer`` exists in Cartesian coordinates only.
Other libraries, such as shapely, read the geometries through
``__geo_interface__``.

.. note::
   The edges of a geographic ``Box`` follow the parallels, those of a
   ``Polygon`` follow the geodesics.

.. warning::
   Boost.Geometry handles a hole surrounding a pole the wrong way round: the
   predicates consider that the hole belongs to the polygon and that the rest
   does not, and so do the overlays with a geometry that does not cross the
   rings. The area and the drawing are right. Test the exterior and the hole
   separately, as two polygons.

Display
-------
The notebooks draw the geometries, in red if they are not valid. The ``plot``
method of the geometries, and the function below for several geometries, draw
them with matplotlib (``pip install pyinterp[plot]``), on ordinary axes or on
the maps of cartopy.

.. autosummary::
   :toctree: _generated/

   plot

Geographic System
-----------------
Geographic (spherical/ellipsoidal) geometry.

.. module:: pyinterp.geometry.geographic

Primitives
^^^^^^^^^^
Data structures for representing spatial features defined by Longitude and Latitude.

.. autosummary::
   :toctree: _generated/

   Point
   Segment
   LineString
   Ring
   Box
   Polygon
   MultiPoint
   MultiLineString
   MultiPolygon

Coordinate Reference Systems
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Classes for managing coordinate conversions and defining the Earth's shape.

.. autosummary::
   :toctree: _generated/

   Coordinates
   Spheroid

Spatial Indexing
^^^^^^^^^^^^^^^^
R-Tree spatial index implementation for geographic coordinates.

.. autosummary::
   :toctree: _generated/

   RTree

Algorithms
^^^^^^^^^^
Spatial operations and predicates.

.. autosummary::
   :toctree: _generated/

   algorithms.area
   algorithms.azimuth
   algorithms.centroid
   algorithms.clear
   algorithms.closest_points
   algorithms.convert_to_cartesian
   algorithms.convex_hull
   algorithms.correct
   algorithms.covered_by
   algorithms.crosses
   algorithms.curvilinear_distance
   algorithms.densify
   algorithms.difference
   algorithms.disjoint
   algorithms.distance
   algorithms.envelope
   algorithms.equals
   algorithms.from_geojson
   algorithms.from_wkt
   algorithms.intersection
   algorithms.intersects
   algorithms.is_empty
   algorithms.is_simple
   algorithms.is_valid
   algorithms.length
   algorithms.line_interpolate
   algorithms.num_geometries
   algorithms.num_interior_rings
   algorithms.num_points
   algorithms.num_segments
   algorithms.overlaps
   algorithms.perimeter
   algorithms.relate
   algorithms.relation
   algorithms.reverse
   algorithms.simplify
   algorithms.symmetric_difference
   algorithms.to_geojson
   algorithms.to_wkt
   algorithms.touches
   algorithms.transform_to_box
   algorithms.transform_to_linestring
   algorithms.transform_to_multilinestring
   algorithms.transform_to_multipoint
   algorithms.transform_to_multipolygon
   algorithms.transform_to_point
   algorithms.transform_to_polygon
   algorithms.transform_to_ring
   algorithms.transform_to_segment
   algorithms.union
   algorithms.unique
   algorithms.within

Vectorized Predicates
^^^^^^^^^^^^^^^^^^^^^
Vectorized spatial predicates for geographic geometries.

.. autosummary::
   :toctree: _generated/

   algorithms.for_each_point_within
   algorithms.for_each_point_covered_by
   algorithms.for_each_point_distance
   algorithms.for_each_point_pairwise_distance

Distance Strategies
^^^^^^^^^^^^^^^^^^^
Strategies for computing geodesic distances on the Earth's surface.

.. autosummary::
   :toctree: _generated/

   algorithms.Strategy
   algorithms.ANDOYER
   algorithms.KARNEY
   algorithms.THOMAS
   algorithms.VINCENTY

Cartesian System
----------------
Cartesian (planar) geometry.

.. module:: pyinterp.geometry.cartesian

Primitives
^^^^^^^^^^
Data structures for representing spatial features defined by X and Y coordinates.

.. autosummary::
   :toctree: _generated/

   Point
   Segment
   LineString
   Ring
   Box
   Polygon
   MultiPoint
   MultiLineString
   MultiPolygon

Algorithms
^^^^^^^^^^
Spatial operations and predicates in Euclidean space.

.. autosummary::
   :toctree: _generated/

   algorithms.area
   algorithms.azimuth
   algorithms.buffer
   algorithms.centroid
   algorithms.clear
   algorithms.closest_points
   algorithms.convert_to_geographic
   algorithms.convex_hull
   algorithms.correct
   algorithms.covered_by
   algorithms.crosses
   algorithms.densify
   algorithms.difference
   algorithms.disjoint
   algorithms.distance
   algorithms.envelope
   algorithms.equals
   algorithms.from_geojson
   algorithms.from_wkt
   algorithms.intersection
   algorithms.intersects
   algorithms.is_empty
   algorithms.is_simple
   algorithms.is_valid
   algorithms.length
   algorithms.line_interpolate
   algorithms.num_geometries
   algorithms.num_interior_rings
   algorithms.num_points
   algorithms.num_segments
   algorithms.overlaps
   algorithms.perimeter
   algorithms.relate
   algorithms.relation
   algorithms.reverse
   algorithms.simplify
   algorithms.symmetric_difference
   algorithms.to_geojson
   algorithms.to_wkt
   algorithms.touches
   algorithms.transform_to_box
   algorithms.transform_to_linestring
   algorithms.transform_to_multilinestring
   algorithms.transform_to_multipoint
   algorithms.transform_to_multipolygon
   algorithms.transform_to_point
   algorithms.transform_to_polygon
   algorithms.transform_to_ring
   algorithms.transform_to_segment
   algorithms.union
   algorithms.unique
   algorithms.within

Vectorized Predicates
^^^^^^^^^^^^^^^^^^^^^
Vectorized spatial predicates for Cartesian geometries.

.. autosummary::
   :toctree: _generated/

   algorithms.for_each_point_within
   algorithms.for_each_point_covered_by
   algorithms.for_each_point_distance
   algorithms.for_each_point_pairwise_distance

Buffer Strategies
^^^^^^^^^^^^^^^^^
Configuration for the buffering algorithm (Cartesian only).

.. autosummary::
   :toctree: _generated/

   algorithms.DistanceAsymmetric
   algorithms.DistanceSymmetric
   algorithms.EndFlat
   algorithms.EndRound
   algorithms.JoinMiter
   algorithms.JoinRound
   algorithms.PointCircle
   algorithms.PointSquare
   algorithms.SideStraight


Satellite-Specific
------------------
Satellite-specific geometric operations such as swath calculation, crossover
finding and track decomposition.

.. module:: pyinterp.geometry.satellite

Functions
^^^^^^^^^

.. autosummary::
   :toctree: _generated/

   calculate_swath
   decompose_track
   filter_by_extent
   find_crossovers
   infer_orbit_direction

Classes
^^^^^^^

.. autosummary::
   :toctree: _generated/

   CrossoverResult
   DecompositionOptions
   LatitudeZone
   OrbitDirection
   TrackSegment
