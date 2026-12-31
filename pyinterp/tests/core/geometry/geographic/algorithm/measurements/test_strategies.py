# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Tests that the geodesic strategies agree with each other.

Boost.Geometry 1.92 and earlier select the wrong quadrant for the angles below
-45 degrees on arm64 (boostorg/geometry#1498), so the Karney strategy returned
wrong or NaN results for ordinary inputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from .......core.geometry.geographic import LineString, Point, Polygon, Ring
from .......core.geometry.geographic.algorithms import (
    Strategy,
    area,
    distance,
    intersection,
    length,
)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 0.1, 1.0, 5.0, 20.0])
def test_distance_karney(scale: float) -> None:
    """Karney and Vincenty distances agree to 1 mm on random pairs."""
    rng = np.random.default_rng(42)
    size = 1000
    lon1 = rng.uniform(-180.0, 180.0, size)
    lat1 = rng.uniform(-65.0, 65.0, size)
    lon2 = lon1 + rng.uniform(-scale, scale, size)
    lat2 = lat1 + rng.uniform(-scale, scale, size)

    karney, vincenty = (
        np.array(
            [
                distance(Point(x1, y1), Point(x2, y2), None, strategy)
                for x1, y1, x2, y2 in zip(lon1, lat1, lon2, lat2, strict=True)
            ]
        )
        for strategy in (Strategy.KARNEY, Strategy.VINCENTY)
    )

    np.testing.assert_allclose(karney, vincenty, rtol=0, atol=1e-3)


def test_length_karney() -> None:
    """Karney and Vincenty lengths agree to 1 mm."""
    line = LineString(np.array([5.0, 15.0]), np.array([43.0, 48.0]))

    result = length(line, strategy=Strategy.KARNEY)

    assert result == pytest.approx(957755.031, abs=1e-3)
    assert result == pytest.approx(
        length(line, strategy=Strategy.VINCENTY), abs=1e-3
    )


def test_intersection_linestrings_karney() -> None:
    """Karney and Vincenty find the same intersections of random lines."""
    rng = np.random.default_rng(42)
    count = 0
    for _ in range(200):
        lon, lat = rng.uniform(-170.0, 170.0), rng.uniform(-70.0, 70.0)
        line1, line2 = (
            LineString(
                lon + rng.uniform(-5.0, 5.0, 6),
                lat + rng.uniform(-5.0, 5.0, 6),
            )
            for _ in range(2)
        )
        karney, vincenty = (
            np.array(
                sorted(
                    (point.lon, point.lat)
                    for point in intersection(line1, line2, None, strategy)
                )
            ).reshape(-1, 2)
            for strategy in (Strategy.KARNEY, Strategy.VINCENTY)
        )
        assert karney.shape == vincenty.shape
        np.testing.assert_allclose(karney, vincenty, rtol=0, atol=1e-7)
        count += len(vincenty)
    assert count > 0


def test_intersection_polygons_karney() -> None:
    """Karney and Vincenty give the same intersection of two polygons."""

    def box(west: float, south: float) -> Polygon:
        lon = np.array([0.0, 0.0, 5.0, 5.0, 0.0]) + west
        lat = np.array([0.0, 5.0, 5.0, 0.0, 0.0]) + south
        return Polygon(Ring(lon, lat))

    for south in (-60.0, -30.0, 10.0, 43.0, 60.0):
        karney, vincenty = (
            sum(
                area(polygon)
                for polygon in intersection(
                    box(5.0, south), box(7.0, south + 2.0), None, strategy
                )
            )
            for strategy in (Strategy.KARNEY, Strategy.VINCENTY)
        )
        assert vincenty > 0
        assert karney == pytest.approx(vincenty, rel=1e-6)
