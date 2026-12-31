# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Tests of the fluent methods of the geometries."""

from __future__ import annotations

import itertools
import json
import math
import operator
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ....core.geometry import cartesian, geographic


if TYPE_CHECKING:
    import types

SYSTEMS = pytest.mark.parametrize(
    "system", [cartesian, geographic], ids=["cartesian", "geographic"]
)

SQUARE = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]

NAMES = (
    "Point",
    "MultiPoint",
    "Segment",
    "LineString",
    "MultiLineString",
    "Box",
    "Ring",
    "Polygon",
    "MultiPolygon",
)

PREDICATES = (
    "intersects",
    "disjoint",
    "within",
    "covered_by",
    "touches",
    "crosses",
    "overlaps",
    "equals",
)


def shift(points: list[tuple[float, float]], dx: float) -> list[Any]:
    """Shift points along the X axis."""
    return [(x + dx, y) for x, y in points]


def sample(system: types.ModuleType) -> dict[str, Any]:
    """Build a geometry of each type, all holding the point (5, 5)."""
    polygon = system.Polygon(SQUARE)
    line = system.LineString([(-5, 5), (5, 5), (5, 20)])
    return {
        "Point": system.Point(5, 5),
        "MultiPoint": system.MultiPoint([(5, 5), (30, 30)]),
        "Segment": system.Segment((5, -5), (5, 15)),
        "LineString": line,
        "MultiLineString": system.MultiLineString([line]),
        "Box": system.Box((5, 5), (15, 15)),
        "Ring": system.Ring(SQUARE),
        "Polygon": polygon,
        "MultiPolygon": system.MultiPolygon([polygon]),
    }


@SYSTEMS
@pytest.mark.parametrize("pair", list(itertools.product(NAMES, NAMES)))
def test_all_pairs(system: types.ModuleType, pair: tuple[str, str]) -> None:
    """Every pair of geometries is accepted, with consistent results."""
    geoms = sample(system)
    a, b = geoms[pair[0]], geoms[pair[1]]
    for name in PREDICATES:
        assert isinstance(getattr(a, name)(b), bool)
    assert a.intersects(b)
    assert not a.disjoint(b)
    # The geodesic distance of identical points is rounded on some platforms
    assert a.distance(b) == pytest.approx(0, abs=1e-9)
    assert a.contains(b) == b.within(a)
    assert a.covers(b) == b.covered_by(a)
    matrix = a.relation(b)
    assert len(matrix) == 9
    assert a.relate(b, matrix)
    # Transposing the matrix swaps the geometries
    assert b.relation(a) == "".join(matrix[i::3] for i in range(3))
    assert a.crosses(b) == b.crosses(a)
    assert a.touches(b) == b.touches(a)
    assert a.overlaps(b) == b.overlaps(a)
    assert a.equals(b) == b.equals(a)


@SYSTEMS
@pytest.mark.parametrize("name", NAMES)
def test_every_method(system: types.ModuleType, name: str) -> None:
    """Every method handles every type of geometry."""
    geom = sample(system)[name]
    copy = sample(system)[name]
    assert geom.equals(geom)
    assert not geom.is_empty()
    assert isinstance(geom.is_simple(), bool)
    assert isinstance(geom.is_valid(return_reason=True), tuple)
    for value in (geom.area(), geom.length(), geom.perimeter()):
        assert value >= 0
    bounds = geom.bounds()
    assert bounds[0] <= bounds[2]
    assert bounds[1] <= bounds[3]
    assert isinstance(geom.envelope(), system.Box)
    assert isinstance(geom.convex_hull(), system.Polygon)
    assert isinstance(geom.closest_points(system.Point(50, 0)), system.Segment)
    for result in (geom.reversed(), geom.corrected()):
        assert type(result) is type(geom)
        assert result is not geom
    assert type(geom.without_duplicates()) is type(geom)
    assert type(geom.simplify(1e-3)) is type(geom)
    # The distance is in meters in geographic coordinates
    assert geom.densify(1e6).equals(geom) or system is geographic
    assert geom.to_wkt() == system.algorithms.to_wkt(geom)
    assert geom.__geo_interface__ == json.loads(geom.to_geojson())
    # Nothing modified the object
    assert geom == copy


@SYSTEMS
def test_same_values_as_the_functions(system: types.ModuleType) -> None:
    """The methods forward the calls to the functions."""
    algorithms = system.algorithms
    a, b = system.Polygon(SQUARE), system.Polygon(shift(SQUARE, 5))
    line = system.LineString([(-5, 5), (15, 6)])
    assert a.area() == algorithms.area(a)
    assert a.perimeter() == algorithms.perimeter(a)
    assert line.length() == algorithms.length(line)
    assert a.distance(system.Point(20, 5)) == algorithms.distance(
        a, system.Point(20, 5)
    )
    assert list(a & b) == algorithms.intersection(a, b)
    assert list(a | b) == algorithms.union(a, b)
    assert list(a - b) == algorithms.difference(a, b)
    assert list(line & a) == algorithms.intersection(line, a)


@SYSTEMS
def test_overlay_types(system: types.ModuleType) -> None:
    """The overlays return a collection depending on the dimensions."""
    a, b = system.Polygon(SQUARE), system.Box((5, 5), (15, 15))
    line = system.LineString([(-5, 5), (15, 5)])
    other = system.Segment((5, -5), (5, 15))
    for result in (a & b, a | b, a - b, a ^ b, a - line):
        assert isinstance(result, system.MultiPolygon)
        assert result.is_valid()
    for result in (line & a, a & line, line - a, line - other, line | other):
        assert isinstance(result, system.MultiLineString)
    for result in (line & other, system.Point(5, 5) & a):
        assert isinstance(result, system.MultiPoint)
        assert len(result) == 1
    assert line.intersection(a).length() + line.difference(
        a
    ).length() == pytest.approx(line.length())


@SYSTEMS
def test_overlay_areas(system: types.ModuleType) -> None:
    """The areas of the overlays are consistent, whatever the orientation."""
    a, b = system.Polygon(SQUARE), system.Polygon(shift(SQUARE, 4))
    # The rings of an existing polygon can still be modified
    a.outer = system.Ring(SQUARE)
    system.algorithms.reverse(a)
    shared = (a & b).area()
    assert shared > 0
    assert (a | b).area() == pytest.approx(a.area() + b.area() - shared)
    assert (a - b).area() == pytest.approx(a.area() - shared)
    assert (a ^ b).area() == pytest.approx(a.area() + b.area() - 2 * shared)
    assert a.symmetric_difference(b).area() == (a ^ b).area()


def test_symmetric_difference_function() -> None:
    """boost::geometry::sym_difference is wrong for these polygons."""
    a = cartesian.Polygon([(5, 1), (2, 0), (0, 2), (3, 1), (5, 1)])
    b = cartesian.Polygon([(0, 4), (2, 3), (5, 5), (0, 1), (0, 2), (0, 4)])
    parts = cartesian.algorithms.symmetric_difference(a, b)
    assert sum(cartesian.algorithms.area(p) for p in parts) == pytest.approx(
        6.673202614379084
    )

    c, d = (cartesian.algorithms.convert_to_geographic(g) for g in (a, b))
    pieces = geographic.algorithms.symmetric_difference(c, d)
    area = sum(geographic.algorithms.area(p) for p in pieces)
    assert area == pytest.approx(
        c.area() + d.area() - 2 * (c & d).area(), rel=1e-5
    )


def test_overlay_with_repeated_vertices() -> None:
    """The repeated vertices do not change the result."""
    box = cartesian.Box((0, 5), (2, 6))
    polygon = cartesian.Polygon([(1, 5), (1, 5), (6, 3), (5, 0), (5, 2)])
    assert (box & polygon).area() == 0


@SYSTEMS
def test_points_overlays(system: types.ModuleType) -> None:
    """The overlays of points."""
    polygon = system.Polygon(SQUARE)
    points = system.MultiPoint([(5, 5), (5, 5), (50, 5)])
    inside, outside = system.Point(5, 5), system.Point(50, 5)
    assert list(points & polygon) == [inside]
    assert list(polygon & points) == [inside]
    assert list(points - polygon) == [outside]
    assert list(points | inside) == [inside, outside]
    assert list(points ^ inside) == [outside]
    assert polygon - points == system.MultiPolygon([polygon])


@SYSTEMS
def test_overlay_errors(system: types.ModuleType) -> None:
    """The operations without a meaningful result raise a clear error."""
    polygon = system.Polygon(SQUARE)
    point = system.Point(5, 5)
    with pytest.raises(TypeError, match="would mix points, lines or areas"):
        polygon.union(point)
    with pytest.raises(TypeError, match="would mix"):
        polygon.symmetric_difference(system.Segment((0, 0), (1, 1)))
    with pytest.raises(TypeError, match="unsupported operand"):
        operator.and_(polygon, 1)
    with pytest.raises(TypeError, match=r"expected a .* geometry, got int"):
        polygon.intersects(1)
    with pytest.raises(TypeError, match=r"expected a .* geometry, got"):
        polygon.contains(None)


def test_mixed_systems() -> None:
    """The geometries of different systems cannot be combined."""
    a, b = geographic.Polygon(SQUARE), cartesian.Point(1, 1)
    with pytest.raises(
        TypeError, match="expected a geographic geometry, got cartesian Point"
    ):
        a.contains(b)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="unsupported operand"):
        operator.and_(a, b)
    assert a.contains(b.to_geographic())
    assert a.to_cartesian().contains(b)
    assert not hasattr(a, "buffer")
    assert not hasattr(a, "centroid")
    assert not hasattr(a, "to_geographic")


@SYSTEMS
def test_empty(system: types.ModuleType) -> None:
    """The empty geometries are handled."""
    polygon = system.Polygon(SQUARE)
    empty = system.Polygon()
    assert empty.is_empty()
    assert empty.area() == 0
    assert len(empty & polygon) == 0
    assert (empty | polygon) == system.MultiPolygon([polygon])
    assert all(math.isnan(item) for item in empty.bounds())


@SYSTEMS
@pytest.mark.parametrize(
    "pair", list(itertools.product(("LineString", *NAMES[6:]), NAMES))
)
def test_compare_with_empty(
    system: types.ModuleType, pair: tuple[str, str]
) -> None:
    """An empty geometry has nothing in common with the others."""
    empty, geom = getattr(system, pair[0])(), sample(system)[pair[1]]
    for a, b in ((empty, geom), (geom, empty)):
        assert a.disjoint(b)
        assert not any(
            getattr(a, name)(b) for name in PREDICATES if name != "disjoint"
        )
        assert math.isnan(a.distance(b))
    matrix = empty.relation(geom)
    assert matrix.startswith("FFFFFF")
    assert geom.relation(empty) == "".join(matrix[i::3] for i in range(3))
    assert empty.relate(geom, "FF*FF****")
    assert not empty.relate(geom, "T********")
    assert empty.equals(system.Polygon())


def test_buffer() -> None:
    """Buffer of the Cartesian geometries."""
    point = cartesian.Point(0, 0)
    assert point.buffer(1).area() == pytest.approx(math.pi, rel=1e-2)
    square = cartesian.algorithms.PointSquare()
    assert point.buffer(1, point=square).area() == pytest.approx(4)
    assert cartesian.Box((0, 0), (2, 2)).buffer(-0.5).area() == pytest.approx(
        1
    )
    segment = cartesian.Segment((0, 0), (1, 0))
    flat = cartesian.algorithms.EndFlat()
    assert segment.buffer(1, end=flat).area() == pytest.approx(2)


def test_cartesian_centroid() -> None:
    """Centroid of the Cartesian geometries."""
    assert cartesian.Polygon(SQUARE).centroid() == cartesian.Point(5, 5)
    assert cartesian.Box((0, 0), (2, 4)).centroid() == cartesian.Point(1, 2)


def test_geographic_centroid() -> None:
    """The method of the C++ class is kept."""
    assert geographic.Box((0, 0), (2, 4)).centroid() == geographic.Point(1, 2)
    assert geographic.Segment((0, 0), (4, 0)).centroid() == geographic.Point(
        2, 0
    )


def test_geodesic_options() -> None:
    """The spheroid and the strategy are given to the functions."""
    algorithms = geographic.algorithms
    sphere = geographic.Spheroid(6_371_000.0, 0.0)
    line = geographic.LineString([(0, 0), (0, 90)])
    assert line.length(spheroid=sphere) == pytest.approx(
        math.pi / 2 * 6_371_000.0
    )
    basin = geographic.Polygon(SQUARE)
    track = geographic.LineString([(-5, 1), (15, 9)])
    assert (
        track.intersection(basin, strategy=algorithms.VINCENTY)
        .simplify(1000)
        .length(spheroid=sphere, strategy=algorithms.VINCENTY)
    ) == pytest.approx(1.2e6, rel=0.05)


def test_geographic_box_follows_the_parallels() -> None:
    """The edges of a box are not the geodesics joining its corners."""
    box = geographic.Box((0, 40), (60, 60))
    polygon = geographic.Polygon([(0, 40), (0, 60), (60, 60), (60, 40)])
    # Between the parallel 60 and the geodesic
    point = geographic.MultiPoint([(30, 61)])
    assert not box.covers(point)
    assert polygon.covers(point)
    converted = box | box
    assert converted.area() == pytest.approx(box.area(), rel=1e-4)


@pytest.mark.parametrize(
    "corners",
    [
        ((-60, 70), (120, 90)),
        ((0, -90), (90, -50)),
        ((0, -90), (300, -60)),
        ((-10, -90), (10, 90)),
    ],
)
def test_box_at_the_pole(corners: tuple[Any, Any]) -> None:
    """A box ending at a pole is converted to a valid polygon."""
    box = geographic.Box(*corners)
    result = box | box
    assert result.is_valid()
    assert result.area() == pytest.approx(box.area(), rel=1e-3)


def test_global_box() -> None:
    """A box around the Earth has no equivalent polygon."""
    box = geographic.Box((-180, -90), (180, 90))
    assert box.contains(geographic.Point(3, 3))
    with pytest.raises(ValueError, match="split it along a meridian"):
        box.intersection(geographic.Polygon(SQUARE))


def test_antimeridian() -> None:
    """The geometries crossing the antimeridian."""
    polygon = geographic.Polygon(
        [(170, -10), (-170, -10), (-170, 10), (170, 10)]
    )
    assert polygon.contains(geographic.Point(180, 0))
    assert not polygon.contains(geographic.Point(0, 0))
    bounds = polygon.bounds()
    assert (bounds[0], bounds[2]) == (170, 190)


def test_polygon_around_the_pole() -> None:
    """A polygon surrounding a pole holds this pole, however it is drawn."""
    points = [(lon, 70) for lon in range(0, 360, 30)]
    for ring in (points, points[::-1]):
        polygon = geographic.Polygon(ring)
        assert polygon.is_valid()
        assert polygon.contains(geographic.Point(20, 89))
        assert not polygon.contains(geographic.Point(0, 0))


@SYSTEMS
def test_predicates_of_unoriented_ring(system: types.ModuleType) -> None:
    """The orientation of a ring does not change the predicates."""
    inside, outside = system.Point(5, 5), system.Point(50, 5)
    for points in (SQUARE, SQUARE[::-1]):
        ring = system.Ring(points)
        assert ring.contains(inside)
        assert not ring.contains(outside)
        assert ring.area() == pytest.approx(system.Polygon(SQUARE).area())


def test_geo_interface() -> None:
    """The geometries can be read by shapely."""
    shapely = pytest.importorskip("shapely")
    rng = np.random.default_rng(1)
    for name, geom in sample(cartesian).items():
        shape = shapely.geometry.shape(geom)
        assert shape.area == pytest.approx(geom.area())
        assert shape.bounds == geom.bounds()
        for xy in rng.uniform(-5, 20, (20, 2)):
            expected = shape.distance(shapely.Point(xy))
            distance = geom.distance(cartesian.Point(*xy))
            assert distance == pytest.approx(expected), name


def test_degenerate_box_at_the_pole() -> None:
    """A box reduced to a pole has no area."""
    for lat in (90, -90):
        box = geographic.Box((0, lat), (10, lat))
        assert (box & geographic.Polygon(SQUARE)).area() == 0


def test_box_crossing_the_antimeridian() -> None:
    """The conversion of a box keeps its longitudes together."""
    box = geographic.Box((170, -10), (-170, 10))
    assert (box | box).area() == pytest.approx(box.area(), rel=1e-4)


@SYSTEMS
def test_points_overlay_with_modified_polygon(
    system: types.ModuleType,
) -> None:
    """The overlays of points handle the same polygons as the others."""
    point = system.Point(5, 5)
    polygon = system.Polygon(SQUARE)
    assert len(point & polygon.reversed()) == 1
    assert len(point - polygon.reversed()) == 0
    for empty in (system.Polygon(), system.LineString()):
        assert len(point & empty) == 0
        assert len(point - empty) == 1


@SYSTEMS
def test_closest_points_of_empty_geometry(system: types.ModuleType) -> None:
    """The closest point of an empty geometry is undefined."""
    with pytest.raises(ValueError, match="no closest point"):
        system.Point(0, 0).closest_points(system.Polygon())


@SYSTEMS
def test_invalid_mask(system: types.ModuleType) -> None:
    """The mask is checked, even if a geometry is empty."""
    polygon = system.Polygon(SQUARE)
    for other in (polygon, system.Polygon()):
        with pytest.raises(RuntimeError):
            polygon.relate(other, "Z********")
        with pytest.raises(TypeError, match="must be a string"):
            polygon.relate(other, 1)


def test_invalid_options() -> None:
    """The options are checked, even if the result does not need them."""
    box = geographic.Box((-180, -90), (180, 90))
    point = geographic.Point(1, 1)
    line = geographic.LineString([(0, 0), (1, 1)])
    polygon = geographic.Polygon(SQUARE)
    with pytest.raises(TypeError, match="invalid strategy"):
        box.distance(point, strategy="bad")  # type: ignore[arg-type]
    for function, args in (
        (point.intersection, (polygon,)),
        (polygon.difference, (line,)),
        (point.distance, (geographic.Polygon(),)),
        (point.simplify, (1,)),
        (line.perimeter, ()),
    ):
        with pytest.raises(TypeError, match="'spheroids' is not an option"):
            function(*args, spheroids=None)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="not an option of the cartesian"):
        cartesian.Point(0, 0).distance(
            cartesian.Point(1, 1),
            spheroid=None,  # type: ignore[call-arg]
        )


@SYSTEMS
def test_symmetric_difference_of_lines(system: types.ModuleType) -> None:
    """The function accepts the lines and their multiple version."""
    a = system.LineString([(0, 0), (0, 10)])
    b = system.LineString([(0, 5), (0, 15)])
    multi = system.MultiLineString
    function = system.algorithms.symmetric_difference
    expected = (a ^ b).length()
    for g1, g2 in ((a, b), (a, multi([b])), (multi([a]), b)):
        assert sum(line.length() for line in function(g1, g2)) == (
            pytest.approx(expected)
        )
    assert expected == pytest.approx((a - b).length() + (b - a).length())


def _parallel(
    lat: float, step: int = 30, first: int = 0
) -> list[tuple[float, float]]:
    """Get a ring surrounding the pole."""
    return [(lon, lat) for lon in range(first, first + 360, step)]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("multi", [False, True])
def test_hole_around_the_pole(sign: int, order: int, multi: bool) -> None:
    """The gap at the pole does not belong to the polygon."""
    polygon = geographic.Polygon(
        _parallel(sign * 60), [_parallel(sign * 82)[::order]]
    )
    geom = geographic.MultiPolygon([polygon]) if multi else polygon
    assert geom.is_valid()
    for lat, inside in ((90, False), (85, False), (72, True), (40, False)):
        for lon in (0, 10, 185):
            point = geographic.Point(lon, sign * lat)
            assert geom.covers(point) is inside
            assert geom.contains(point) is inside
            assert point.within(geom) is inside
            assert geom.disjoint(point) is not inside
            assert (geom.distance(point) == 0) is inside
            assert len(point & geom) == inside
            points = geographic.MultiPoint([point])
            assert (geom.distance(points) == 0) is inside
        line = geographic.LineString(
            [(0, sign * min(lat, 87)), (10, sign * min(lat, 88))]
        )
        assert geom.covers(line) is inside
        assert geom.intersects(line) is inside
        assert (line & geom).length() == pytest.approx(
            line.length() if inside else 0
        )
        area = geographic.Polygon(
            [(lon, sign * y) for lon, y in _parallel(min(lat, 87) + 1)]
            if lat > 82
            else [
                (0, sign * lat),
                (0, sign * (lat + 2)),
                (10, sign * (lat + 2)),
                (10, sign * lat),
            ]
        )
        common = area.area() if inside else 0
        assert geom.covers(area) is inside
        assert geom.intersects(area) is inside
        assert (geom & area).area() == pytest.approx(common)
        assert (geom - area).area() == pytest.approx(geom.area() - common)
        assert (area - geom).area() == pytest.approx(area.area() - common)
        assert (geom | area).area() == pytest.approx(
            geom.area() + area.area() - common
        )


def test_distance_from_a_hole_around_the_pole() -> None:
    """The nearest edge is that of the hole."""
    gap = _parallel(82)
    polygon = geographic.Polygon(_parallel(60), [gap])
    pole = geographic.Point(0, 90)
    expected = pole.distance(geographic.LineString([*gap, gap[0]]))
    assert expected > 8e5
    assert polygon.distance(pole) == pytest.approx(expected)
    assert polygon.closest_points(pole).length() == pytest.approx(expected)


def test_holes_beside_a_hole_around_the_pole() -> None:
    """The other holes are not nested in that of the pole."""
    island = [(0, 70), (0, 72), (5, 72), (5, 70)]
    polygon = geographic.Polygon(_parallel(60), [_parallel(82), island])
    assert polygon.is_valid()
    assert not polygon.covers(geographic.Point(2, 71))
    assert polygon.covers(geographic.Point(20, 71))
    nested = geographic.Polygon(
        _parallel(60), [_parallel(82), [(0, 85), (0, 86), (5, 86), (5, 85)]]
    )
    assert not nested.is_valid()


def test_ring_around_the_pole() -> None:
    """The direction of a closed ring does not matter."""
    ring = _parallel(80)
    ring.append(ring[0])
    for points in (ring, ring[::-1]):
        covered_by = geographic.algorithms.covered_by
        ring_ = geographic.Ring(points)
        assert covered_by(geographic.Point(5, 85), ring_)
        assert not covered_by(geographic.Point(5, 70), ring_)
        assert not covered_by(geographic.Point(5, -85), ring_)


@pytest.mark.parametrize("start", range(12))
def test_overlay_of_polygons_around_the_pole(start: int) -> None:
    """All the intersections are found, whatever the first vertex.

    The intersections were missed when some consecutive edges, taken together,
    covered more than half of the longitudes.
    """
    first = _parallel(80)
    second = [(lon, 75 if 60 < lon < 270 else 86) for lon in range(5, 365, 30)]
    second = second[start:] + second[:start]
    a = geographic.Polygon(first)
    b = geographic.Polygon(second)
    common = (a & b).area()
    total = a.area() + b.area()
    assert a.overlaps(b)
    assert 0 < common < min(a.area(), b.area())
    assert (a | b).area() == pytest.approx(total - common)
    assert (a - b).area() == pytest.approx(a.area() - common)
    assert (b - a).area() == pytest.approx(b.area() - common)
    assert (a ^ b).area() == pytest.approx(total - 2 * common)
    lines = [geographic.LineString([*x, x[0]]) for x in (first, second)]
    assert len(lines[0] & lines[1]) == 2


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            [(-103.7413, 69.6672), (97.6018, 80.7218), (-19.0471, 86.5445)],
            [(-142.6318, 72.6576), (72.6843, 63.2274), (-64.2445, 87.7226)],
        ),
        (
            [(-157.662, 67.1829), (67.9696, 63.5908), (-89.5795, 69.8605)],
            [(-91.341, 67.8385), (107.8248, 80.4825), (8.457, 82.1171)],
        ),
    ],
)
def test_predicates_of_polygons_around_the_pole(
    sign: int,
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
) -> None:
    """The predicates find the same intersections as the overlays.

    They took these polygons for disjoint, although both contain the pole.
    """
    a = geographic.Polygon([(lon, sign * lat) for lon, lat in first])
    b = geographic.Polygon([(lon, sign * lat) for lon, lat in second])
    assert 0 < (a & b).area() < min(a.area(), b.area())
    assert a.relation(b) == b.relation(a) == "212101212"
    for x, y in ((a, b), (b, a)):
        assert x.intersects(y)
        assert x.overlaps(y)
        assert not x.disjoint(y)
        assert not x.touches(y)
        assert not x.covers(y)
        assert x.distance(y) == 0
        multi = geographic.MultiPolygon([y])
        assert x.intersects(multi)
        assert x.overlaps(multi)
        line = geographic.LineString(list(y.outer))
        assert x.intersects(line)
        assert x.crosses(line)


@pytest.mark.parametrize("strategy", geographic.algorithms.Strategy)
def test_area_of_a_coast_around_the_pole(
    strategy: geographic.algorithms.Strategy,
) -> None:
    """The area does not depend on the crossings of the prime meridian."""
    coast = [
        (10, -70),
        (-10, -72),
        (10, -74),
        (-10, -76),
        (-90, -70),
        (-179, -70),
        (90, -70),
    ]
    areas = [
        geographic.Polygon([(lon + shift, lat) for lon, lat in coast]).area(
            strategy=strategy
        )
        for shift in (0, 100)
    ]
    assert areas[0] == pytest.approx(areas[1])
    assert areas[0] < 2e13


@pytest.mark.parametrize("first", [0, 0.1, 152.9338960144617, 163.4990780449])
def test_envelope_of_a_ring_around_the_pole(first: float) -> None:
    """The envelope contains the pole, whatever the first longitude."""
    exterior = [(first + lon, 60) for lon in range(0, 360, 30)]
    for order in (1, -1):
        polygon = geographic.Polygon(exterior[::order], [_parallel(82)])
        for geom in (polygon, geographic.MultiPolygon([polygon])):
            _, lat_min, _, lat_max = geom.bounds()
            assert lat_max == 90
            assert lat_min == pytest.approx(60, abs=1)
