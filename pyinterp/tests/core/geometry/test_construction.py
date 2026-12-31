# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Tests of the construction, comparison and text of the geometries."""

from __future__ import annotations

import operator
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ....core.geometry import cartesian, geographic


if TYPE_CHECKING:
    import types

SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
HOLE = [(2.0, 2.0), (2.0, 4.0), (4.0, 4.0), (4.0, 2.0)]

SYSTEMS = pytest.mark.parametrize(
    "system", [cartesian, geographic], ids=["cartesian", "geographic"]
)

#: Classes whose objects can be modified, and are therefore not hashable.
MUTABLE = (
    "Segment",
    "LineString",
    "Ring",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
)


def _arrays(points: list[tuple[float, float]]) -> tuple[Any, Any]:
    x, y = np.array(points).T
    return x.copy(), y.copy()


@SYSTEMS
@pytest.mark.parametrize("step", [1, -1])
def test_polygon_orientation(system: types.ModuleType, step: int) -> None:
    """The orientation of the rings given to a polygon does not matter."""
    algorithms = system.algorithms
    ring = system.Ring(*_arrays(SQUARE[::step]))
    hole = system.Ring(*_arrays(HOLE[::step]))
    wkt = (
        f"POLYGON(({','.join(f'{x} {y}' for x, y in SQUARE[::step])}),"
        f"({','.join(f'{x} {y}' for x, y in HOLE[::step])}))"
    )
    geojson = {
        1: '{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,10],'
        "[0,0]],[[2,2],[2,4],[4,4],[4,2],[2,2]]]}",
        -1: '{"type":"Polygon","coordinates":[[[0,10],[10,10],[10,0],[0,0],'
        "[0,10]],[[4,2],[4,4],[2,4],[2,2],[4,2]]]}",
    }[step]
    appended = system.Polygon(ring)
    appended.append(hole)
    assigned = system.Polygon()
    assigned.outer = ring
    assigned.inners = [hole]
    for polygon in (
        system.Polygon(ring, [hole]),
        system.Polygon(SQUARE[::step], [HOLE[::step]]),
        algorithms.from_wkt(wkt),
        algorithms.from_geojson(geojson),
        appended,
        assigned,
    ):
        assert algorithms.is_valid(polygon, return_reason=True) == (
            True,
            "Geometry is valid",
        )
        assert algorithms.area(polygon) > 0
        assert len(polygon.outer) == 5
        assert len(polygon.inners[0]) == 5


@SYSTEMS
def test_overlay_of_unoriented_rings(system: types.ModuleType) -> None:
    """The overlays of counterclockwise polygons are right."""
    polygon = system.Polygon(*_arrays(SQUARE))
    other = system.Polygon([(x + 5, y + 5) for x, y in SQUARE])
    algorithms = system.algorithms
    (shared,) = algorithms.intersection(polygon, other)
    (union,) = algorithms.union(polygon, other)
    total = algorithms.area(polygon) + algorithms.area(other)
    assert 0 < algorithms.area(shared) < algorithms.area(polygon) / 3
    assert algorithms.area(union) + algorithms.area(shared) == pytest.approx(
        total, rel=1e-6
    )


@SYSTEMS
@pytest.mark.parametrize("name", ["LineString", "Ring", "MultiPoint"])
def test_from_points(system: types.ModuleType, name: str) -> None:
    """The lines are also built from points or pairs of coordinates."""
    cls = getattr(system, name)
    expected = cls(*_arrays(SQUARE))
    assert cls(SQUARE) == expected
    assert cls([system.Point(*xy) for xy in SQUARE]) == expected
    assert cls(xy for xy in SQUARE) == expected
    assert cls(np.array(SQUARE)) == expected
    with pytest.raises(TypeError):
        cls([1.0, 2.0])
    with pytest.raises(TypeError):
        cls([(1.0, 2.0, 3.0)])


@SYSTEMS
@pytest.mark.parametrize("name", [*MUTABLE, "Point", "Box"])
def test_compare_with_other_types(system: types.ModuleType, name: str) -> None:
    """A geometry is different from the objects of the other types."""
    geom = getattr(system, name)()
    for other in (None, 1, "a", object()):
        assert operator.eq(geom, other) is False
        assert operator.ne(geom, other) is True


@SYSTEMS
def test_hash(system: types.ModuleType) -> None:
    """Only the points and the boxes are hashable."""
    for name in MUTABLE:
        with pytest.raises(TypeError, match="unhashable"):
            hash(getattr(system, name)())
    assert len({system.Point(1, 2), system.Point(1, 2)}) == 1
    assert len({system.Box((0, 0), (1, 1)), system.Box((0, 0), (1, 1))}) == 1


def test_hash_of_equal_geographic_points() -> None:
    """The points that are equal have the same hash."""
    for a, b in (((350, 10), (-10, 10)), ((180, 5), (-180, 5))):
        assert geographic.Point(*a) == geographic.Point(*b)
        assert hash(geographic.Point(*a)) == hash(geographic.Point(*b))


@SYSTEMS
def test_wkt_round_trip(system: types.ModuleType) -> None:
    """Writing and reading the WKT gives back the same coordinates."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-80, 80, (2, 50))
    line = system.LineString(x, y)
    result = system.algorithms.from_wkt(system.algorithms.to_wkt(line))
    np.testing.assert_array_equal(result.to_arrays(), (x, y))


@SYSTEMS
def test_wkt(system: types.ModuleType) -> None:
    """Check the text of each type of geometry."""
    polygon = system.Polygon(SQUARE, [HOLE])
    text = "((0 0,0 10,10 10,10 0,0 0),(2 2,4 2,4 4,2 4,2 2))"
    line = system.LineString([(0, 0), (1.5, -2)])
    to_wkt = system.algorithms.to_wkt
    for geom, expected in (
        (system.Point(1.5, 2), "POINT(1.5 2)"),
        (line, "LINESTRING(0 0,1.5 -2)"),
        (system.Segment((0, 0), (1, 2)), "LINESTRING(0 0,1 2)"),
        (system.Box((0, 1), (2, 3)), "POLYGON((0 1,0 3,2 3,2 1,0 1))"),
        (polygon, f"POLYGON{text}"),
        (system.MultiPolygon([polygon]), f"MULTIPOLYGON({text})"),
        (system.MultiLineString([line]), "MULTILINESTRING((0 0,1.5 -2))"),
        (system.MultiPoint([(0, 1), (2, 3)]), "MULTIPOINT((0 1),(2 3))"),
    ):
        assert to_wkt(geom) == expected


@SYSTEMS
def test_repr_is_shortened(system: types.ModuleType) -> None:
    """The representation of the large geometries is truncated."""
    line = system.LineString(np.arange(80.0), np.arange(80.0))
    assert repr(line).startswith("<LINESTRING(0 0,1 1,")
    assert repr(line).endswith("...>")
    assert len(repr(line)) <= 80
    assert repr(system.LineString()) == "<LINESTRING()>"


@SYSTEMS
def test_pickle(system: types.ModuleType) -> None:
    """The pickled polygons are unchanged."""
    polygon = system.Polygon(SQUARE, [HOLE])
    assert pickle.loads(pickle.dumps(polygon)) == polygon


@SYSTEMS
def test_repr_tells_when_it_is_truncated(system: types.ModuleType) -> None:
    """No point is dropped silently, whatever the length of the text."""
    for name in ("LineString", "Ring", "MultiPoint"):
        cls = getattr(system, name)
        for size in range(4, 30):
            for digits in range(1, 6):
                step = 10.0**-digits
                geom = cls([(1 + i * step, i % 7) for i in range(size)])
                text = repr(geom)
                assert len(text) <= 80
                if "..." not in text:
                    expected = system.algorithms.to_wkt(geom)
                    if name == "Ring":
                        expected = expected.replace("POLYGON", "RING")
                    assert text == f"<{expected}>"


@SYSTEMS
def test_wkt_of_holes_without_exterior(system: types.ModuleType) -> None:
    """The holes are not mistaken for the exterior."""
    polygon = system.Polygon(SQUARE, [HOLE])
    polygon.outer = system.Ring()
    text = system.algorithms.to_wkt(polygon)
    assert text == "POLYGON((),(2 2,4 2,4 4,2 4,2 2))"
