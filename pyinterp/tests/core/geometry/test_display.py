# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Tests of the display of the geometries."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

import numpy as np
import pytest

from .... import geometry
from ...._geometry_display import _ShapeBuilder
from ....core.geometry import cartesian, geographic
from .test_methods import NAMES, SQUARE, SYSTEMS, sample


if TYPE_CHECKING:
    import types

SVG = "{http://www.w3.org/2000/svg}"

ARCTIC = [(lon, 65 + lon // 30 % 2 * 5) for lon in range(0, 360, 30)]


@pytest.fixture
def pyplot() -> Any:  # noqa: ANN401
    """Get pyplot, with a backend that does not need a display."""
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt  # noqa: PLC0415

    yield plt
    plt.close("all")


@SYSTEMS
@pytest.mark.parametrize("name", NAMES)
def test_svg(system: types.ModuleType, name: str) -> None:
    """Every type of geometry is drawn in the notebooks."""
    root = ElementTree.fromstring(  # noqa: S314
        sample(system)[name]._repr_svg_()
    )
    assert root.tag == f"{SVG}svg"
    tag = "circle" if name.endswith("Point") else "path"
    assert all(child.tag == f"{SVG}{tag}" for child in root)
    assert len(root) == (2 if name == "MultiPoint" else 1)
    x, y, width, height = map(float, root.attrib["viewBox"].split())
    if name == "Box" or system is cartesian:
        x0, y0, x1, y1 = sample(system)[name].bounds()
        assert x < x0
        assert x + width > x1
        assert y < -y1
        assert y + height > -y0


@SYSTEMS
def test_svg_of_empty_geometries(system: types.ModuleType) -> None:
    """The empty geometries give an empty drawing."""
    for name in ("LineString", "Ring", "Polygon", "MultiPolygon"):
        geom = getattr(system, name)()
        root = ElementTree.fromstring(geom._repr_svg_())  # noqa: S314
        assert len(root) == 0


@SYSTEMS
def test_svg_color(system: types.ModuleType) -> None:
    """The invalid geometries are drawn in red."""
    bow_tie = system.Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    assert "#ff3333" in bow_tie._repr_svg_()
    assert "#ff3333" not in system.Polygon(SQUARE)._repr_svg_()
    # The orientation of a ring is not an error
    for points in (SQUARE, SQUARE[::-1]):
        assert "#ff3333" not in system.Ring(points)._repr_svg_()


def test_geodesic_edges() -> None:
    """The long edges follow the geodesics, except those of the boxes."""
    segment = geographic.Segment((-50, 50), (50, 50))
    (line,) = _ShapeBuilder(segment).shape.lines
    assert len(line) > 50
    assert line[:, 1].max() > 60
    box = geographic.Box((-50, 40), (50, 50))
    ((ring,),) = _ShapeBuilder(box).shape.areas
    assert len(ring) == 5


def test_antimeridian() -> None:
    """The geometries crossing the antimeridian are in one piece."""
    polygon = geographic.Polygon(
        [(170, -10), (-170, -10), (-170, 10), (170, 10)],
        [geographic.Ring([(175, -5), (-175, -5), (-175, 5)])],
    )
    ((ring, hole),) = _ShapeBuilder(polygon).shape.areas
    for xy in (ring, hole):
        assert np.abs(np.diff(xy[:, 0])).max() < 180
    assert ring[:, 0].min() < hole[:, 0].min()
    assert ring[:, 0].max() > hole[:, 0].max()


@pytest.mark.parametrize("sign", [1, -1])
def test_polygon_around_the_pole(sign: int) -> None:
    """A polygon surrounding a pole is drawn up to this pole."""
    polygon = geographic.Polygon([(lon, sign * lat) for lon, lat in ARCTIC])
    ((ring,),) = _ShapeBuilder(polygon).shape.areas
    assert np.ptp(ring[:, 0]) == pytest.approx(360)
    assert (sign * ring[:, 1]).max() == 90
    np.testing.assert_array_equal(ring[0], ring[-1])


@SYSTEMS
@pytest.mark.parametrize("name", NAMES)
def test_plot(system: types.ModuleType, name: str, pyplot: Any) -> None:  # noqa: ANN401
    """Every type of geometry is drawn with matplotlib."""
    geom = sample(system)[name]
    ax = geom.plot(color="red", label="a", alpha=0.3)
    assert len(ax.lines) + len(ax.patches) == 1
    assert ax.get_legend_handles_labels()[1] == ["a"]
    assert geom.plot(ax) is ax
    pyplot.gcf().canvas.draw()
    if system is cartesian:
        x0, y0, x1, y1 = geom.bounds()
        assert ax.get_xlim()[0] <= x0
        assert ax.get_xlim()[1] >= x1
        assert ax.get_ylim()[0] <= y0
        assert ax.get_ylim()[1] >= y1


def test_plot_several_geometries(pyplot: Any) -> None:  # noqa: ANN401
    """Each geometry has its own color."""
    _, ax = pyplot.subplots()
    polygon = cartesian.Polygon(SQUARE)
    line = cartesian.LineString(SQUARE)
    assert geometry.plot(polygon, line, line, ax=ax) is ax
    assert len({item.get_color() for item in ax.lines}) == 2
    with pytest.raises(TypeError, match="expected a geometry, got int"):
        geometry.plot(polygon, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("longitude", [0, 180, 30])
@pytest.mark.parametrize("name", ["PlateCarree", "Robinson"])
def test_plot_on_a_map(name: str, longitude: int, pyplot: Any) -> None:  # noqa: ANN401
    """The geographic geometries are drawn on the maps of cartopy."""
    crs = pytest.importorskip("cartopy.crs")
    projection = getattr(crs, name)(central_longitude=longitude)
    ax = pyplot.figure().add_subplot(projection=projection)
    ax.set_global()
    polygon = geographic.Polygon(
        [(170, -10), (-170, -10), (-170, 10), (170, 10)]
    )
    geometry.plot(
        geographic.Polygon(ARCTIC),
        polygon,
        *sample(geographic).values(),
        ax=ax,
    )
    pyplot.gcf().canvas.draw()


def test_matplotlib_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    """The error tells how to install matplotlib."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"pyinterp\[plot\]"):
        cartesian.Point(0, 0).plot()


def test_hole_around_the_pole() -> None:
    """The gap of the polar orbits is drawn up to the pole."""
    gap = [(lon, 82) for lon in range(0, 360, 30)]
    polygon = geographic.Polygon(ARCTIC, [gap])
    ((ring, hole),) = _ShapeBuilder(polygon).shape.areas
    for xy, latitude in ((ring, 65), (hole, 82)):
        assert np.ptp(xy[:, 0]) == pytest.approx(360)
        assert xy[:, 1].min() == pytest.approx(latitude)
        assert xy[:, 1].max() == 90


@SYSTEMS
def test_undefined_coordinates(system: types.ModuleType) -> None:
    """The undefined points are not drawn."""
    points = system.MultiPoint([(0, 0), (np.nan, 1), (2, 2)])
    svg = points._repr_svg_()
    assert "nan" not in svg
    assert svg.count("<circle") == 2
    assert "<circle" not in system.Point(np.nan, 0)._repr_svg_()


def test_style_aliases(pyplot: Any) -> None:  # noqa: ANN401
    """The transparency applies to an explicit color of the inside."""
    polygon = cartesian.Polygon(SQUARE)
    for style in ({"facecolor": "red"}, {"fc": "red"}):
        (patch,) = polygon.plot(alpha=0.2, ec="blue", **style).patches
        assert patch.get_facecolor() == (1, 0, 0, 0.2)
        assert patch.get_edgecolor() == (0, 0, 1, 1)
    (line,) = cartesian.LineString(SQUARE).plot(c="red", lw=3).lines
    assert (line.get_color(), line.get_linewidth()) == ("red", 3)
    pyplot.gcf().canvas.draw()


def test_axes_with_another_projection(pyplot: Any) -> None:  # noqa: ANN401
    """The axes of the other libraries are ordinary axes."""
    _, ax = pyplot.subplots()
    ax.projection = "other"
    assert geographic.Point(0, 0).plot(ax) is ax
