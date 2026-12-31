from typing import Any

from . import cartesian, geographic, satellite
from .cartesian import _Geometry as _CartesianGeometry
from .geographic import _Geometry as _GeographicGeometry

__all__ = ["cartesian", "geographic", "plot", "satellite"]

def plot(
    *geometries: _CartesianGeometry | _GeographicGeometry,
    ax: Any = None,
    **style: Any,
) -> Any: ...
