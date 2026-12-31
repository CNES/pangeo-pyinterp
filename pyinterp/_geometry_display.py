# Copyright (c) 2026 CNES.
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Display of the geometric objects, as SVG or with matplotlib."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np


if TYPE_CHECKING:
    from .type_hints import NDArray2DFloat64

#: Geometric object of the C++ extension: the methods are not known statically.
Geometry: TypeAlias = Any

#: Axes of matplotlib, which is an optional dependency.
Axes: TypeAlias = Any

#: Longest edge drawn as a straight line, in meters: the longer edges of the
#: geographic objects are drawn along the geodesic.
_MAX_EDGE = 100_000.0

#: Colors of the SVG drawings of the valid and invalid geometries.
_VALID, _INVALID = "#66cc99", "#ff3333"

#: Smallest and largest side of the SVG drawings, in pixels.
_MIN_SIZE, _MAX_SIZE = 100.0, 300.0

#: Half circle, in degrees.
_HALF_CIRCLE = 180.0

#: Latitude of the north pole, in degrees.
_POLE = 90.0

#: Smallest distance, in degrees, between the edge of a map and the longitude
#: at which the polygons surrounding a pole are cut.
_MIN_CUT_DISTANCE = 0.01


@dataclasses.dataclass(slots=True)
class Shape:
    """Coordinates to draw: arrays of shape ``(n, 2)``."""

    points: list[NDArray2DFloat64] = dataclasses.field(default_factory=list)
    lines: list[NDArray2DFloat64] = dataclasses.field(default_factory=list)
    #: The exterior ring of each polygon, followed by its holes.
    areas: list[list[NDArray2DFloat64]] = dataclasses.field(
        default_factory=list
    )

    def arrays(self) -> list[NDArray2DFloat64]:
        """Get all the arrays of coordinates."""
        return [
            *self.points,
            *self.lines,
            *(ring for rings in self.areas for ring in rings),
        ]


def _unwrap(xy: NDArray2DFloat64, reference: float | None) -> NDArray2DFloat64:
    """Remove the jumps of longitude at the antimeridian.

    Args:
        xy: Longitudes and latitudes.
        reference: Longitude near which to draw the line.

    """
    lon = np.unwrap(xy[:, 0], period=360.0)
    if reference is not None:
        center = 0.5 * (lon.min() + lon.max())
        lon += 360.0 * np.round((reference - center) / 360.0)
    return np.column_stack((lon, xy[:, 1]))


def _surrounds_pole(xy: NDArray2DFloat64) -> bool:
    """Tell whether a closed ring, once unwrapped, goes around the Earth."""
    return bool(abs(xy[-1, 0] - xy[0, 0]) > _HALF_CIRCLE)


def _cut_at(xy: NDArray2DFloat64, longitude: float) -> NDArray2DFloat64:
    """Start a closed ring at its vertex nearest to a longitude.

    The vertices on this very longitude are avoided: cartopy fails to project
    the polygons having an edge on the boundary of the map.
    """
    distance = np.abs((xy[:-1, 0] - longitude + 180.0) % 360.0 - 180.0)
    distance[distance < _MIN_CUT_DISTANCE] = np.inf
    start = int(np.argmin(distance))
    ring = np.roll(xy[:-1], -start, axis=0)
    return _unwrap(np.vstack((ring, ring[:1])), longitude - 180.0)


def _close_at_pole(xy: NDArray2DFloat64, ring: Geometry) -> NDArray2DFloat64:
    """Extend to the pole a ring that surrounds it."""
    module = ring._system.module
    # The polygon can have a hole at the pole: only consider the ring
    north = ring._system.algorithms.covered_by(
        module.Point(0.0, _POLE), module.Polygon(ring)
    )
    pole = _POLE if north else -_POLE
    return np.vstack((xy, [[xy[-1, 0], pole], [xy[0, 0], pole], xy[0]]))


class _ShapeBuilder:
    """Collect the coordinates of a geometry.

    Args:
        geom: Geometry to draw.
        cut: Longitude at which to cut the polygons surrounding a pole.

    """

    def __init__(self, geom: Geometry, cut: float = 180.0) -> None:
        self.system = geom._system
        self.cut = cut
        self.shape = Shape()
        self.reference: float | None = None
        self.add(geom)

    def _prepare(self, xy: NDArray2DFloat64) -> NDArray2DFloat64:
        # The undefined coordinates cannot be drawn
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not self.system.is_geographic or not len(xy):
            return xy
        xy = _unwrap(xy, self.reference)
        if self.reference is None:
            self.reference = float(0.5 * (xy[:, 0].min() + xy[:, 0].max()))
        return xy

    def _densify(self, geom: Geometry) -> Geometry:
        if not self.system.is_geographic:
            return geom
        return self.system.algorithms.densify(geom, _MAX_EDGE)

    def add(self, geom: Geometry) -> None:
        """Add the coordinates of a geometry."""
        module = self.system.module
        if isinstance(
            geom,
            module.MultiPoint | module.MultiLineString | module.MultiPolygon,
        ):
            for part in geom:
                self.add(part)
        elif isinstance(geom, module.Point):
            xy = self._prepare(np.array([self.system.xy(geom)]))
            if len(xy):
                self.shape.points.append(xy)
        elif isinstance(geom, module.Box):
            # The edges are straight lines in longitude and latitude
            x0, y0 = self.system.xy(geom.min_corner)
            x1, y1 = self.system.xy(geom.max_corner)
            corners = [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]
            self.shape.areas.append([np.array(corners)])
        elif isinstance(geom, module.Segment):
            self._add_line(module.LineString(*geom.to_arrays()))
        elif isinstance(geom, module.LineString):
            self._add_line(geom)
        elif isinstance(geom, module.Ring):
            self._add_polygon(module.Polygon(geom))
        else:
            self._add_polygon(geom)

    def _add_line(self, line: Geometry) -> None:
        if not len(line):
            return
        if len(line) > 1:
            line = self._densify(line)
        xy = self._prepare(np.column_stack(line.to_arrays()))
        if len(xy):
            self.shape.lines.append(xy)

    def _add_polygon(self, polygon: Geometry) -> None:
        if not len(polygon.outer):
            return
        dense = self._densify(polygon) if len(polygon.outer) > 1 else polygon
        rings = (self._ring(ring) for ring in (dense.outer, *dense.inners))
        self.shape.areas.append([ring for ring in rings if len(ring)])

    def _ring(self, ring: Geometry) -> NDArray2DFloat64:
        xy = self._prepare(np.column_stack(ring.to_arrays()))
        if not (self.system.is_geographic and len(xy) and _surrounds_pole(xy)):
            return xy
        self.reference = self.cut - _HALF_CIRCLE
        return _close_at_pole(_cut_at(xy, self.cut), ring)


def _svg_path(xy: NDArray2DFloat64, *, close: bool = False) -> str:
    """Write the path of a line, the Y axis pointing up."""
    return (
        "M "
        + " L ".join(f"{x:.8g},{-y:.8g}" for x, y in xy)
        + (" Z" if close else "")
    )


def to_svg(geom: Geometry) -> str:
    """Draw a geometry as SVG.

    Args:
        geom: Geometry to draw.

    Returns:
        The SVG document. An invalid geometry is drawn in red.

    """
    head = '<svg xmlns="http://www.w3.org/2000/svg" '
    shape = _ShapeBuilder(geom).shape
    xy = np.concatenate([np.empty((0, 2)), *shape.arrays()])
    if not len(xy):
        return head + 'width="100" height="100"/>'

    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    margin = 0.05 * max(x1 - x0, y1 - y0) or 1.0
    width, height = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
    scale = _MAX_SIZE / max(width, height)
    module = geom._system.module
    # The orientation of a ring does not matter: it is that of its polygon
    checked = module.Polygon(geom) if isinstance(geom, module.Ring) else geom
    color = _VALID if geom._system.algorithms.is_valid(checked) else _INVALID
    stroke = 'stroke-linejoin="round" vector-effect="non-scaling-stroke"'

    items = [
        f'<path d="{" ".join(_svg_path(ring, close=True) for ring in rings)}" '
        f'fill="{color}" fill-opacity="0.6" fill-rule="evenodd" '
        f'stroke="#555555" stroke-width="1.5" {stroke}/>'
        for rings in shape.areas
    ]
    items += [
        f'<path d="{_svg_path(line)}" fill="none" stroke="{color}" '
        f'stroke-width="2.5" {stroke}/>'
        for line in shape.lines
    ]
    items += [
        f'<circle cx="{x:.8g}" cy="{-y:.8g}" r="{4 / scale:.6g}" '
        f'fill="{color}" stroke="#555555" stroke-width="1" {stroke}/>'
        for x, y in (point[0] for point in shape.points)
    ]
    return (
        f"{head}"
        f'width="{max(width * scale, _MIN_SIZE):.0f}" '
        f'height="{max(height * scale, _MIN_SIZE):.0f}" '
        f'viewBox="{x0 - margin:.8g} {-y1 - margin:.8g} '
        f'{width:.8g} {height:.8g}">{"".join(items)}</svg>'
    )


def _new_axes() -> Axes:
    """Create the axes on which to draw."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    _, ax = plt.subplots()
    ax.set_aspect("equal", adjustable="datalim")
    return ax


def _area_style(style: dict[str, Any], default: str) -> dict[str, Any]:
    """Get the style of a filled patch."""
    from matplotlib.cbook import normalize_kwargs  # noqa: PLC0415
    from matplotlib.colors import to_rgba  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415

    # Resolve the aliases: fc, ec, lw...
    style = normalize_kwargs(style, Patch)
    color = style.pop("color", default)
    alpha = style.pop("alpha", 0.5)
    face = style.pop("facecolor", color)
    # Only the inside is transparent
    if not isinstance(face, str) or face != "none":
        face = to_rgba(face, alpha)
    return {"facecolor": face, "edgecolor": color} | style


def _draw(ax: Axes, geom: Geometry, color: str, style: dict[str, Any]) -> None:
    """Draw a geometry on axes."""
    from matplotlib.cbook import normalize_kwargs  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import PathPatch  # noqa: PLC0415
    from matplotlib.path import Path  # noqa: PLC0415

    cut = _HALF_CIRCLE
    # Only the axes of cartopy have such a projection
    parameters = getattr(getattr(ax, "projection", None), "proj4_params", None)
    if geom._system.is_geographic and parameters is not None:
        import cartopy.crs as ccrs  # noqa: PLC0415

        style = {"transform": ccrs.PlateCarree()} | style
        cut += float(parameters.get("lon_0", 0.0))
    shape = _ShapeBuilder(geom, cut).shape

    if shape.areas:
        rings = [ring for area in shape.areas for ring in area]
        path = Path.make_compound_path(*(Path(r, closed=True) for r in rings))
        ax.add_patch(PathPatch(path, **_area_style(style, color)))
    if shape.lines:
        # A single artist, whose parts are separated by undefined points, has a
        # single entry in the legend
        gap = np.full((1, 2), np.nan)
        xy = np.concatenate([a for line in shape.lines for a in (line, gap)])
        ax.plot(
            xy[:-1, 0],
            xy[:-1, 1],
            **{"color": color} | normalize_kwargs(style, Line2D),
        )
    if shape.points:
        xy = np.concatenate(shape.points)
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            **{"color": color, "marker": "o", "linestyle": "none"}
            | normalize_kwargs(style, Line2D),
        )
    ax.autoscale_view()


def plot(*geometries: Geometry, ax: Axes = None, **style: object) -> Axes:
    """Draw geometries with matplotlib.

    The edges of the geographic objects are drawn along the geodesics, and the
    objects crossing the antimeridian in one piece.

    Args:
        geometries: Geometries to draw, of any type.
        ax: Axes on which to draw, new ones by default. Axes of cartopy are
            also accepted for the geographic geometries.
        style: Properties given to the matplotlib artists: ``color``,
            ``alpha``, ``label``, ``linewidth``... By default, each geometry
            has its own color.

    Returns:
        The axes.

    Raises:
        ImportError: If matplotlib is not installed.
        TypeError: If an argument is not a geometry.

    """
    for geom in geometries:
        if not hasattr(geom, "_system"):
            raise TypeError(f"expected a geometry, got {type(geom).__name__}")
    try:
        import matplotlib as mpl  # noqa: F401, PLC0415
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to draw geometries. Install it with "
            "`pip install pyinterp[plot]`."
        ) from exc
    if ax is None:
        ax = _new_axes()
    for geom in geometries:
        # Next color of the cycle of matplotlib
        color = f"C{(len(ax.patches) + len(ax.lines)) % 10}"
        _draw(ax, geom, color, style)
    return ax
