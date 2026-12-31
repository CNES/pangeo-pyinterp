# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Fluent methods of the geometric objects.

The classes of :py:mod:`pyinterp.geometry.geographic` and
:py:mod:`pyinterp.geometry.cartesian` are defined by the C++ extension, as are
the functions of their ``algorithms`` modules. :py:func:`install` adds to these
classes the methods of :py:class:`GeometryMethods`, which forward the calls to
these functions, so that ``algorithms.within(point, polygon)`` can also be
written ``point.within(polygon)``.

The methods differ from the functions on three points: they accept all the
pairs of geometries, they return a single geometry where the functions return a
list, and they never modify the object.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from . import _geometry_display
from .core import geometry


if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterable

    from ._geometry_display import Axes

#: Geometric object of the C++ extension: the methods are not known statically.
Geometry: TypeAlias = Any

#: Names of the classes that receive the methods.
CLASSES = (
    "Box",
    "LineString",
    "MultiLineString",
    "MultiPoint",
    "MultiPolygon",
    "Point",
    "Polygon",
    "Ring",
    "Segment",
)

#: Topological dimension of the geometries, once converted by
#: :py:func:`_simple`.
_DIMENSIONS = {
    "Point": 0,
    "MultiPoint": 0,
    "LineString": 1,
    "MultiLineString": 1,
    "Polygon": 2,
    "MultiPolygon": 2,
}

#: Longitude step, in degrees, of the vertices added along the parallels when a
#: geographic box is converted to a polygon. The geodesic joining two of these
#: vertices is less than 10 m away from the parallel at a latitude of 45
#: degrees.
_PARALLEL_STEP = 0.25

#: Longitudes of a full circle, in degrees.
_FULL_CIRCLE = 360.0

#: Latitude, in degrees, that stands for the pole: 1 m away.
_NEAR_POLE = 90.0 - 1e-5

#: Topological dimension of the areas.
_AREA = 2


@dataclasses.dataclass(frozen=True, slots=True)
class System:
    """Coordinate system of a family of geometric objects."""

    #: Name of the coordinate system.
    name: str
    #: Module defining the classes.
    module: types.ModuleType
    #: Names of the attributes holding the coordinates of a point.
    axes: tuple[str, str]

    @property
    def algorithms(self) -> types.ModuleType:
        """Module defining the algorithms."""
        return self.module.algorithms

    @property
    def is_geographic(self) -> bool:
        """Whether the coordinates are longitudes and latitudes."""
        return self.name == "geographic"

    def xy(self, point: Geometry) -> tuple[float, float]:
        """Get the coordinates of a point."""
        return getattr(point, self.axes[0]), getattr(point, self.axes[1])


_GEOGRAPHIC = System("geographic", geometry.geographic, ("lon", "lat"))
_CARTESIAN = System("cartesian", geometry.cartesian, ("x", "y"))


def _is_compatible(geom: Geometry, other: object) -> bool:
    """Tell whether two objects are geometries of the same system."""
    return getattr(other, "_system", None) is geom._system


def _check(geom: Geometry, other: Geometry) -> None:
    """Check that an operand is a geometry of the same system."""
    if not _is_compatible(geom, other):
        system = getattr(other, "_system", None)
        given = "" if system is None else f"{system.name} "
        raise TypeError(
            f"expected a {geom._system.name} geometry, got "
            f"{given}{type(other).__name__}"
        )


def _check_options(system: System, options: dict[str, Any]) -> None:
    """Check the options of an algorithm.

    The functions check them too, but some methods can give their result without
    calling a function.
    """
    module = system.module
    types = (
        {
            "spheroid": module.Spheroid | None,
            "strategy": module.algorithms.Strategy,
        }
        if system.is_geographic
        else {}
    )
    for name, value in options.items():
        if name not in types:
            raise TypeError(
                f"{name!r} is not an option of the {system.name} algorithms"
            )
        if not isinstance(value, types[name]):
            raise TypeError(f"invalid {name}: {value!r}")


def _box_to_polygon(box: Geometry) -> Geometry:
    """Convert a box to a polygon.

    The edges of a geographic box follow the parallels, those of a polygon are
    geodesics: vertices are added along the parallels.
    """
    system = box._system
    x0, y0 = system.xy(box.min_corner)
    x1, y1 = system.xy(box.max_corner)
    if not system.is_geographic:
        return system.module.Polygon([(x0, y0), (x0, y1), (x1, y1), (x1, y0)])
    if x1 - x0 >= _FULL_CIRCLE:
        raise ValueError(
            "a box covering all the longitudes cannot be converted to a "
            "polygon: split it along a meridian"
        )
    # Boost.Geometry miscalculates the polygons with a vertex at a pole
    y0, y1 = np.clip((y0, y1), -_NEAR_POLE, _NEAR_POLE)
    lon = np.linspace(
        x0, x1, max(2, math.ceil((x1 - x0) / _PARALLEL_STEP) + 1)
    )
    return system.module.Polygon(
        np.concatenate((lon, lon[::-1])),
        np.repeat((y1, y0), lon.size),
    )


def _simple(geom: Geometry) -> Geometry:
    """Convert the segments, rings and boxes to linestrings and polygons."""
    module = geom._system.module
    if isinstance(geom, module.Segment):
        return module.LineString(*geom.to_arrays())
    if isinstance(geom, module.Ring):
        return module.Polygon(geom)
    if isinstance(geom, module.Box):
        return _box_to_polygon(geom)
    return geom


def _dimension(geom: Geometry) -> int:
    """Get the topological dimension of a simple geometry."""
    return next(
        dimension
        for name, dimension in _DIMENSIONS.items()
        if isinstance(geom, getattr(geom._system.module, name))
    )


def _parts(geom: Geometry) -> list[Geometry]:
    """Get the non-empty parts of a simple geometry."""
    module = geom._system.module
    if isinstance(
        geom, module.MultiPoint | module.MultiLineString | module.MultiPolygon
    ):
        return [
            part for part in geom if not geom._system.algorithms.is_empty(part)
        ]
    return [] if geom._system.algorithms.is_empty(geom) else [geom]


def _collect(
    system: System, dimension: int, parts: Iterable[Geometry]
) -> Geometry:
    """Gather parts of the same dimension in a collection."""
    name = ("MultiPoint", "MultiLineString", "MultiPolygon")[dimension]
    return getattr(system.module, name)(list(parts))


def _collection(geom: Geometry, dimension: int) -> Geometry:
    """Copy a simple geometry to a collection ready for an overlay.

    Boost.Geometry can silently return wrong results if a ring is not well
    oriented or if vertices are repeated.
    """
    algorithms = geom._system.algorithms
    result = _collect(geom._system, dimension, _parts(geom))
    if dimension > 0:
        algorithms.unique(result)
    if dimension == _AREA:
        algorithms.correct(result)
    return result


def _relation_with_empty(geom: Geometry, other: Geometry) -> str:
    """Get the DE-9IM matrix of two geometries, one of them being empty."""
    is_empty = geom._system.algorithms.is_empty
    if not is_empty(geom):
        matrix = _relation_with_empty(other, geom)
        return "".join(matrix[ix::3] for ix in range(3))
    if is_empty(other):
        return "FFFFFFFF2"
    # The other geometry is entirely in the exterior of the empty one
    itself = geom._system.algorithms.relation(_simple(other), _simple(other))
    return f"FFFFFF{itself[0]}{itself[4]}2"


def _compare_with_empty(
    name: str, geom: Geometry, other: Geometry, *args: object
) -> object:
    """Compare two geometries, one of them being empty.

    Boost.Geometry gives inconsistent answers for the empty geometries.
    """
    if name == "distance":
        return math.nan
    if name == "relation":
        return _relation_with_empty(geom, other)
    if name == "relate":
        (mask,) = args
        # Raise the error of Boost.Geometry if the mask is invalid
        point = geom._system.module.Point()
        geom._system.algorithms.relate(point, point, mask)
        # The end of the mask can be omitted
        return all(
            expected in {"*", item} or (expected == "T" and item != "F")
            for item, expected in zip(
                _relation_with_empty(geom, other), str(mask), strict=False
            )
        )
    if name == "equals":
        return geom.is_empty() and other.is_empty()
    return name == "disjoint"


def _binary(
    name: str,
    geom: Geometry,
    other: Geometry,
    *args: object,
    **options: object,
) -> Geometry:
    """Call an algorithm comparing two geometries of any type."""
    _check(geom, other)
    system = geom._system
    _check_options(system, options)
    is_empty = system.algorithms.is_empty
    if is_empty(geom) or is_empty(other):
        return _compare_with_empty(name, geom, other, *args)
    function = getattr(system.algorithms, name)
    module = system.module
    special = (module.Segment, module.Box)
    # A ring is always converted, because its orientation is not checked.
    if (
        isinstance(geom, special) or isinstance(other, special)
    ) and not isinstance(geom, module.Ring) | isinstance(other, module.Ring):
        try:
            return function(geom, other, *args, **options)
        except TypeError:
            # This pair is not handled by Boost.Geometry
            pass
    return function(_simple(geom), _simple(other), *args, **options)


def _unique_points(system: System, points: Iterable[Geometry]) -> Geometry:
    """Gather points, without the duplicates."""
    return _collect(system, 0, dict.fromkeys(points))


def _overlay_points(name: str, geom: Geometry, other: Geometry) -> Geometry:
    """Compute an overlay whose first operand is a set of points."""
    system = geom._system
    points = _parts(geom)
    other = _collection(other, _dimension(other))
    if name == "intersection":
        return _unique_points(
            system, (p for p in points if _binary("covered_by", p, other))
        )
    outside = [p for p in points if not _binary("covered_by", p, other)]
    if name == "difference":
        return _unique_points(system, outside)
    if name == "union":
        return _unique_points(system, points + _parts(other))
    return _unique_points(
        system,
        outside
        + [p for p in _parts(other) if not _binary("covered_by", p, geom)],
    )


def _overlay(
    name: str, geom: Geometry, other: Geometry, options: dict[str, Any]
) -> Geometry:
    """Compute an overlay of two geometries."""
    _check(geom, other)
    system = geom._system
    _check_options(system, options)
    geom, other = _simple(geom), _simple(other)
    dim1, dim2 = _dimension(geom), _dimension(other)
    if name == "intersection" and dim1 > dim2:
        geom, other, dim1, dim2 = other, geom, dim2, dim1
    if name in {"union", "symmetric_difference"} and dim1 != dim2:
        raise TypeError(
            f"the {name.replace('_', ' ')} of a {type(geom).__name__} and a "
            f"{type(other).__name__} would mix points, lines or areas, which "
            "no geometry can hold"
        )
    if dim1 == 0:
        return _overlay_points(name, geom, other)
    if dim1 > dim2:
        # Removing points from a line, or lines from an area, changes nothing
        return _collection(geom, dim1)
    first, second = _collection(geom, dim1), _collection(other, dim2)
    result = getattr(system.algorithms, name)(first, second, **options)
    if name == "intersection" and dim2 == 1:
        return _unique_points(system, result)
    return _collect(system, dim1, result)


class GeometryMethods:
    """Methods added to the geometric objects.

    The methods depending on the shape of the Earth accept, in geographic
    coordinates only, the ``spheroid`` (WGS84 by default) and the ``strategy``
    of the function of the same name of the ``algorithms`` module.
    """

    #: Coordinate system of the class, set by :py:func:`install`.
    _system: System

    # -- Predicates ----------------------------------------------------------

    def intersects(self, other: Geometry) -> bool:
        """Tell whether the geometries have at least one point in common."""
        return _binary("intersects", self, other)

    def disjoint(self, other: Geometry) -> bool:
        """Tell whether the geometries have no point in common."""
        return _binary("disjoint", self, other)

    def within(self, other: Geometry) -> bool:
        """Tell whether this geometry is inside the other one.

        The interiors must have a point in common: a point on the boundary of a
        polygon is not within it, see :py:meth:`covered_by`.
        """
        return _binary("within", self, other)

    def contains(self, other: Geometry) -> bool:
        """Tell whether the other geometry is within this one."""
        _check(self, other)
        return _binary("within", other, self)

    def covered_by(self, other: Geometry) -> bool:
        """Tell whether no point of this geometry is outside the other one."""
        return _binary("covered_by", self, other)

    def covers(self, other: Geometry) -> bool:
        """Tell whether no point of the other geometry is outside this one."""
        _check(self, other)
        return _binary("covered_by", other, self)

    def touches(self, other: Geometry) -> bool:
        """Tell whether only the boundaries have points in common."""
        return _binary("touches", self, other)

    def crosses(self, other: Geometry) -> bool:
        """Tell whether the geometries cross each other."""
        return _binary("crosses", self, other)

    def overlaps(self, other: Geometry) -> bool:
        """Tell whether the geometries partly overlap."""
        return _binary("overlaps", self, other)

    def equals(self, other: Geometry) -> bool:
        """Tell whether the geometries hold the same set of points."""
        return _binary("equals", self, other)

    def relation(self, other: Geometry) -> str:
        """Get the DE-9IM matrix of the geometries."""
        return _binary("relation", self, other)

    def relate(self, other: Geometry, mask: str) -> bool:
        """Tell whether the geometries satisfy a DE-9IM mask."""
        if not isinstance(mask, str):
            raise TypeError(f"the mask must be a string, got {mask!r}")
        return _binary("relate", self, other, mask)

    def is_empty(self) -> bool:
        """Tell whether the geometry has no point."""
        return self._system.algorithms.is_empty(self)

    def is_simple(self) -> bool:
        """Tell whether the geometry has no self-intersection."""
        return self._system.algorithms.is_simple(self)

    def is_valid(
        self, *, return_reason: bool = False
    ) -> bool | tuple[bool, str]:
        """Tell whether the geometry is valid, and optionally why it is not."""
        if return_reason:
            return self._system.algorithms.is_valid(self, return_reason=True)
        return self._system.algorithms.is_valid(self)

    # -- Measures ------------------------------------------------------------

    def area(self, **options: object) -> float:
        """Get the area, zero for points and lines."""
        system = self._system
        module = system.module
        if isinstance(
            self, module.Ring | module.Polygon | module.MultiPolygon
        ):
            # The sign of the area depends on the orientation of the rings
            return system.algorithms.area(
                _collection(_simple(self), 2), **options
            )
        return system.algorithms.area(self, **options)

    def length(self, **options: object) -> float:
        """Get the length of the lines, zero for points and areas."""
        return self._system.algorithms.length(self, **options)

    def perimeter(self, **options: object) -> float:
        """Get the perimeter of the areas, zero for points and lines."""
        _check_options(self._system, options)
        geom = _simple(self)
        if _dimension(geom) != _AREA:
            return 0.0
        return self._system.algorithms.perimeter(geom, **options)

    def distance(self, other: Geometry, **options: object) -> float:
        """Get the shortest distance to the other geometry.

        The distance to an empty geometry is undefined (NaN).
        """
        return _binary("distance", self, other, **options)

    def bounds(self) -> tuple[float, float, float, float]:
        """Get the bounds ``(min x, min y, max x, max y)``.

        In geographic coordinates, the maximum longitude is greater than 180
        degrees if the geometry crosses the antimeridian. The bounds of an
        empty geometry are undefined (NaN).
        """
        if self.is_empty():
            return (math.nan, math.nan, math.nan, math.nan)
        box = self.envelope()
        xy = self._system.xy
        return (*xy(box.min_corner), *xy(box.max_corner))

    # -- New geometries ------------------------------------------------------

    def envelope(self) -> Geometry:
        """Get the smallest box holding the geometry."""
        return self._system.algorithms.envelope(self)

    def centroid(self) -> Geometry:
        """Get the center of mass of the geometry."""
        return self._system.algorithms.centroid(self)

    def convex_hull(self, **options: object) -> Geometry:
        """Get the smallest convex polygon holding the geometry."""
        return self._system.algorithms.convex_hull(self, **options)

    def closest_points(self, other: Geometry, **options: object) -> Geometry:
        """Get the shortest segment from this geometry to the other one.

        Raises:
            ValueError: If one of the geometries is empty.

        """
        _check(self, other)
        if self.is_empty() or other.is_empty():
            raise ValueError("an empty geometry has no closest point")
        module = self._system.module
        # Boost.Geometry handles sets of points, not single points
        operands = (
            module.MultiPoint([geom])
            if isinstance(geom, module.Point)
            else geom
            for geom in (_simple(self), _simple(other))
        )
        return self._system.algorithms.closest_points(*operands, **options)

    def simplify(self, max_distance: float, **options: object) -> Geometry:
        """Get the geometry without the vertices closer than a distance.

        Segments, boxes and points are returned unchanged.
        """
        return _resample("simplify", self, max_distance, options)

    def densify(self, max_distance: float, **options: object) -> Geometry:
        """Get the geometry with vertices no further apart than a distance.

        Points are returned unchanged; a segment becomes a linestring and a box
        a polygon.
        """
        return _resample("densify", self, max_distance, options)

    def reversed(self) -> Geometry:
        """Get a copy of the geometry with its points in reverse order.

        The rings of a reversed polygon are badly oriented: the polygon is not
        valid and must be :py:meth:`corrected` before it is compared.
        """
        return _modified_copy("reverse", self)

    def corrected(self) -> Geometry:
        """Get a copy with closed and correctly oriented rings."""
        return _modified_copy("correct", self)

    def without_duplicates(self) -> Geometry:
        """Get a copy without the consecutive duplicate points."""
        return _modified_copy("unique", self)

    # -- Set operations ------------------------------------------------------

    def intersection(self, other: Geometry, **options: object) -> Geometry:
        """Get the part shared by the geometries.

        The result is a collection: ``MultiPolygon`` for two areas,
        ``MultiLineString`` for a line and an area, ``MultiPoint`` otherwise.
        The intersection of two lines only holds points: where the lines run
        together, these are the ends of the shared part.
        """
        return _overlay("intersection", self, other, options)

    def union(self, other: Geometry, **options: object) -> Geometry:
        """Get the collection of the points of either geometry.

        Raises:
            TypeError: If the geometries do not have the same dimension.

        """
        return _overlay("union", self, other, options)

    def difference(self, other: Geometry, **options: object) -> Geometry:
        """Get the collection of the points that are not in the other."""
        return _overlay("difference", self, other, options)

    def symmetric_difference(
        self, other: Geometry, **options: object
    ) -> Geometry:
        """Get the collection of the points of only one of the geometries.

        Raises:
            TypeError: If the geometries do not have the same dimension.

        """
        return _overlay("symmetric_difference", self, other, options)

    def __and__(self, other: Geometry) -> Geometry:
        """Get the intersection of the geometries."""
        if not _is_compatible(self, other):
            return NotImplemented
        return _overlay("intersection", self, other, {})

    def __or__(self, other: Geometry) -> Geometry:
        """Get the union of the geometries."""
        if not _is_compatible(self, other):
            return NotImplemented
        return _overlay("union", self, other, {})

    def __sub__(self, other: Geometry) -> Geometry:
        """Get the difference of the geometries."""
        if not _is_compatible(self, other):
            return NotImplemented
        return _overlay("difference", self, other, {})

    def __xor__(self, other: Geometry) -> Geometry:
        """Get the symmetric difference of the geometries."""
        if not _is_compatible(self, other):
            return NotImplemented
        return _overlay("symmetric_difference", self, other, {})

    # -- Serialization -------------------------------------------------------

    def to_wkt(self) -> str:
        """Get the Well-Known Text of the geometry."""
        return self._system.algorithms.to_wkt(self)

    def to_geojson(self) -> str:
        """Get the GeoJSON text of the geometry.

        A segment is written as a linestring, a box or a ring as a polygon.
        """
        algorithms = self._system.algorithms
        module = self._system.module
        if isinstance(self, module.Segment | module.Ring):
            return algorithms.to_geojson(_simple(self))
        if isinstance(self, module.Box):
            return algorithms.to_geojson(algorithms.transform_to_polygon(self))
        return algorithms.to_geojson(self)

    @property
    def __geo_interface__(self) -> dict[str, Any]:
        """Mapping read by shapely, geopandas and other libraries."""
        return json.loads(self.to_geojson())

    # -- Display -------------------------------------------------------------

    def _repr_svg_(self) -> str:
        """Draw the geometry in a notebook."""
        return _geometry_display.to_svg(self)

    def plot(self, ax: Axes = None, **style: object) -> Axes:
        """Draw the geometry with matplotlib.

        Args:
            ax: Axes on which to draw, new ones by default. Axes of cartopy are
                also accepted for the geographic geometries.
            style: Properties given to the matplotlib artist: ``color``,
                ``alpha``, ``label``, ``linewidth``...

        Returns:
            The axes.

        """
        return _geometry_display.plot(self, ax=ax, **style)


class GeographicMethods:
    """Methods added to the geographic objects only."""

    def to_cartesian(self) -> Geometry:
        """Get the Cartesian geometry with the same coordinates."""
        return _GEOGRAPHIC.algorithms.convert_to_cartesian(self)


class CartesianMethods:
    """Methods added to the Cartesian objects only."""

    def to_geographic(self) -> Geometry:
        """Get the geographic geometry with the same coordinates."""
        return _CARTESIAN.algorithms.convert_to_geographic(self)

    def buffer(
        self,
        distance: float,
        *,
        join: object = None,
        end: object = None,
        point: object = None,
    ) -> Geometry:
        """Get the area within a distance of the geometry.

        Args:
            distance: Distance to the geometry; negative values shrink areas.
            join: Shape of the corners, ``JoinRound()`` by default.
            end: Shape of the ends of the lines, ``EndRound()`` by default.
            point: Shape drawn around the points, ``PointCircle()`` by default.

        """
        algorithms = _CARTESIAN.algorithms
        return algorithms.buffer(
            _simple(self),
            algorithms.DistanceSymmetric(distance),
            algorithms.JoinRound() if join is None else join,
            algorithms.EndRound() if end is None else end,
            algorithms.PointCircle() if point is None else point,
        )


def _resample(
    name: str,
    geom: Geometry,
    max_distance: float,
    options: dict[str, Any],
) -> Geometry:
    """Remove or add vertices to a geometry."""
    system = geom._system
    _check_options(system, options)
    module = system.module
    unchanged = isinstance(geom, module.Point | module.MultiPoint) or (
        name == "simplify" and isinstance(geom, module.Segment | module.Box)
    )
    if unchanged:
        return _copy(geom)
    if isinstance(geom, module.Segment | module.Box):
        geom = _simple(geom)
    return getattr(system.algorithms, name)(geom, max_distance, **options)


def _copy(geom: Geometry) -> Geometry:
    """Copy a geometry."""
    name = next(
        name
        for name in CLASSES
        if isinstance(geom, getattr(geom._system.module, name))
    )
    function = f"transform_to_{name.lower()}"
    return getattr(geom._system.algorithms, function)(geom)


def _modified_copy(name: str, geom: Geometry) -> Geometry:
    """Apply to a copy an algorithm that modifies its argument."""
    result = _copy(geom)
    getattr(geom._system.algorithms, name)(result)
    return result


def _methods(owner: type) -> dict[str, Callable[..., Any] | property]:
    """Get the public methods, the operators and the display hooks."""
    return {
        name: value
        for name, value in vars(owner).items()
        if callable(value) or isinstance(value, property)
    }


def install() -> None:
    """Add the methods to the classes of the C++ extension."""
    for system, specific in (
        (_GEOGRAPHIC, GeographicMethods),
        (_CARTESIAN, CartesianMethods),
    ):
        methods = _methods(GeometryMethods) | _methods(specific)
        for class_name in CLASSES:
            cls = getattr(system.module, class_name)
            cls._system = system
            for name, method in methods.items():
                if name == "centroid" and (
                    # Defined by the C++ class
                    name in vars(cls)
                    # Boost.Geometry only knows the center of these objects
                    or (
                        system.is_geographic
                        and class_name not in {"Box", "Segment"}
                    )
                ):
                    continue
                setattr(cls, name, method)
    geometry.plot = _geometry_display.plot
