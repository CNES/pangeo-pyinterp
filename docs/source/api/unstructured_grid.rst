Interpolation on Unstructured Grids
===================================

Interpolation of scattered points. Build a spatial index with
:py:func:`RTree3D() <pyinterp.RTree3D>`, load the observations with its
``packing`` or ``insert`` methods, then interpolate with the functions of
``pyinterp.rtree`` listed below (inverse distance weighting, radial basis
functions, kriging or window functions).

.. currentmodule:: pyinterp

Spatial Index (R-Tree)
----------------------

:py:func:`RTree3D() <pyinterp.RTree3D>` creates the index in the precision
asked for, an instance of one of the two classes below. The signatures of the
functions of ``pyinterp.rtree`` name ``RTree3DHolder`` either of them.

.. autosummary::
   :toctree: _generated/

   RTree3D
   RTree3DFloat32
   RTree3DFloat64

.. module:: pyinterp.rtree

Algorithms
----------
Interpolation algorithms for unstructured data.

.. autosummary::
   :toctree: _generated/

   inverse_distance_weighting
   radial_basis_function
   kriging
   window_function
   query

Geographic R-Tree
-----------------

Specialized R-Tree implementation for geographic (spherical/ellipsoidal)
coordinates: :py:class:`pyinterp.geometry.geographic.RTree`, documented with
the :doc:`geometric primitives <geometry>`.

Choosing between the two indexes
--------------------------------

Both accept longitude/latitude points. They differ by the distance they
measure and by their speed:

* :py:func:`RTree3D(spheroid) <pyinterp.RTree3D>`, created with a spheroid
  (without one, the coordinates are taken as Cartesian), converts the points
  to ECEF and searches them with straight-line (chord) distances. It is the
  fastest index, 10 to 20 times faster to query than the geographic one (the
  gap grows with the size of the tree), and also supports altitudes, any
  spheroid and single precision.
* ``RTree3D(spheroid, distance="geodesic")`` keeps the ECEF search but ranks
  the neighbors by geodesic distance on the spheroid, and returns geodesic
  distances: the same results as the geographic index, 5 to 10 times faster.
  The points must have no altitude. Radial basis functions and kriging keep
  straight-line distances between the neighbors in their kernels.
* :py:class:`geographic.RTree <pyinterp.geometry.geographic.RTree>`
  uses geodesic distances on the WGS84 ellipsoid, and evaluates them to
  search its nodes, which makes it the slowest.

The chord is shorter than the geodesic by about 0.001% at 100 km, 0.1% at
1,000 km and 2.6% at 5,000 km: at short range, the default ``RTree3D`` finds
the same neighbors as the geodesic searches, except for near-ties. Use
``distance="geodesic"`` when the distances, or the weights derived from them,
must be geodesic over long ranges.
