Geometry
========

.. module:: pyinterp.geometry

Points, lines and polygons, and the operations on them: compare, measure,
intersect, simplify, draw. The geometries behave like those of `shapely
<https://shapely.readthedocs.io>`_, but those on the Earth's surface are
calculated on the spheroid, without any projection.

.. code-block:: python

    from pyinterp.geometry.geographic import LineString, Point, Polygon

    basin = Polygon([(0, 40), (10, 40), (10, 45), (0, 45)])
    track = LineString([(-5, 38), (5, 43), (15, 48)])

    basin.contains(Point(5, 42))             # True
    basin.area()                             # in square meters
    (track & basin).length()                 # meters of track in the basin
    basin.plot()                             # drawn with matplotlib

Reference
---------

.. list-table::
   :widths: 30 70

   * - :doc:`Geographic <geometry_geographic>`
     - Longitudes and latitudes on a spheroid. Distances are in meters.
   * - :doc:`Cartesian <geometry_cartesian>`
     - ``x`` and ``y`` in a plane, in any unit. Adds the buffers.
   * - :doc:`Satellite tracks <geometry_satellite>`
     - Crossovers, swaths and track decomposition.

.. toctree::
   :hidden:

   geometry_geographic
   geometry_cartesian
   geometry_satellite

The geographic and Cartesian modules hold the same classes, with the same
methods. The rest of this page uses the geographic ones.

.. currentmodule:: pyinterp.geometry.geographic

Building geometries
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Class
     - Example
   * - :class:`Point`
     - ``Point(2.35, 48.85)``
   * - :class:`Segment`
     - ``Segment((0, 40), (10, 45))``
   * - :class:`Box`
     - ``Box((0, 40), (10, 45))``, from the lower left to the upper right corner
   * - :class:`LineString`
     - ``LineString([(0, 40), (5, 43), (10, 45)])``
   * - :class:`Ring`
     - ``Ring([(0, 40), (0, 45), (10, 45), (0, 40)])``, clockwise and closed
   * - :class:`Polygon`
     - ``Polygon(exterior, [hole, ...])``, with rings in any orientation
   * - :class:`MultiPoint`, :class:`MultiLineString`, :class:`MultiPolygon`
     - ``MultiPoint([(0, 40), (5, 43)])``

The points of the lines, the rings and the polygons are also read from two
arrays: ``LineString(lon, lat)``. The functions
:func:`~algorithms.from_wkt` and :func:`~algorithms.from_geojson` read the text
formats.

.. note::
   The edges of a geographic ``Box`` follow the parallels, those of a
   ``Polygon`` follow the geodesics: a box and the polygon with the same corners
   do not cover the same area.

Comparing geometries
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Method
     - True if
   * - :meth:`~Polygon.intersects`
     - the geometries have a point in common
   * - :meth:`~Polygon.disjoint`
     - they have none
   * - :meth:`~Polygon.contains`
     - the other geometry is inside this one, not only on its boundary
   * - :meth:`~Polygon.covers`
     - no point of the other geometry is outside this one
   * - :meth:`~Polygon.within`, :meth:`~Polygon.covered_by`
     - the same, the other way round
   * - :meth:`~Polygon.touches`
     - only their boundaries meet
   * - :meth:`~Polygon.crosses`
     - a line goes through the other geometry
   * - :meth:`~Polygon.overlaps`
     - they share a part, and each one has a part of its own
   * - :meth:`~Polygon.equals`
     - they cover the same points

:meth:`~Polygon.relation` returns the full DE-9IM matrix, and
:meth:`~Polygon.relate` compares it with a mask. To test many points, use
:func:`~algorithms.for_each_point_within` and the functions of its family.

Combining and measuring
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Method
     - Operator
     - Result
   * - :meth:`~Polygon.intersection`
     - ``a & b``
     - what they share
   * - :meth:`~Polygon.union`
     - ``a | b``
     - everything
   * - :meth:`~Polygon.difference`
     - ``a - b``
     - ``a`` without ``b``
   * - :meth:`~Polygon.symmetric_difference`
     - ``a ^ b``
     - everything but what they share

The result is always a single collection: a ``MultiPoint``, a
``MultiLineString`` or a ``MultiPolygon``, empty if there is nothing to return.
The intersection of two lines only holds points. The union of a line and a
polygon, which no geometry can hold, raises a ``TypeError``.

:meth:`~Polygon.area`, :meth:`~Polygon.length`, :meth:`~Polygon.perimeter` and
:meth:`~Polygon.distance` return numbers. :meth:`~Polygon.envelope`,
:meth:`~Polygon.convex_hull`, :meth:`~Polygon.simplify` and
:meth:`~Polygon.densify` return new geometries, so that calls can be chained::

    track.intersection(basin).simplify(1000).length()

.. _geometry_strategies:

Choosing a geodesic strategy
----------------------------

The geographic calculations accept a ``spheroid`` (WGS84 by default) and a
``strategy``, the formula calculating the geodesics:

.. list-table::
   :header-rows: 1
   :widths: 25 25 20 30

   * - Strategy
     - Error, Paris to New York
     - Time
     - Use
   * - ``ANDOYER`` (default)
     - 7 m
     - 1
     - Most calculations
   * - ``THOMAS``
     - 2 mm
     - 1.3
     - Better accuracy at almost the same price
   * - ``VINCENTY``
     - less than 0.1 mm
     - 3
     - Accurate, except between almost opposite points
   * - ``KARNEY``
     - reference
     - 25
     - Accurate everywhere

.. code-block:: python

    from pyinterp.geometry.geographic import algorithms

    paris = Point(2.35, 48.85)
    paris.distance(Point(-73.94, 40.66), strategy=algorithms.THOMAS)

Drawing
-------

Notebooks draw a geometry when it is the result of a cell, in red if it is not
valid. The ``plot`` method, and :func:`pyinterp.geometry.plot` for several
geometries, draw on the axes of matplotlib or on the maps of cartopy. They need
matplotlib: ``pip install pyinterp[plot]``.

.. currentmodule:: pyinterp.geometry

.. autosummary::
   :toctree: _generated/
   :nosignatures:

   plot

.. currentmodule:: pyinterp.geometry.geographic

Methods or functions?
---------------------

Most methods call the function of the same name in the ``algorithms`` module.
Prefer the methods, which are easier to use:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Methods
     - Functions
   * - Accept every pair of geometries
     - Accept the pairs listed on their page
   * - Return a single collection from the set operations
     - Return a list of geometries
   * - Never change the geometry: ``corrected``, ``reversed`` and
       ``without_duplicates`` return a copy
     - ``correct``, ``reverse`` and ``unique`` change their argument

A polygon orients its rings when it is built. If they are changed afterwards,
through ``outer`` or ``inners``, or by ``reversed``, call
:meth:`~Polygon.corrected` before comparing it.

Working with other libraries
----------------------------

shapely, geopandas and the libraries reading ``__geo_interface__`` accept the
geometries directly, for instance ``shapely.geometry.shape(basin)``.
:meth:`~Polygon.to_wkt` and :meth:`~Polygon.to_geojson` write the text formats.
:meth:`~Polygon.to_cartesian` gives the Cartesian geometry with the same
coordinates; it is not a projection.

Examples
--------

.. minigallery::

   ../../examples/geo/ex_geodetic.py
   ../../examples/geo/ex_geometry_*.py
