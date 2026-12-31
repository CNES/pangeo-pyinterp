// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "pyinterp/pybind/geometry/algorithm_binding_helpers.hpp"
#include "pyinterp/pybind/geometry/geographic/overlay.hpp"

namespace nb = nanobind;
using nb::literals::operator""_a;

namespace pyinterp::geometry::geographic::pybind {

constexpr auto kSymmetricDifferenceDoc = R"doc(
Computes the symmetric difference of two geometries: the parts that belong to
only one of them.

Args:
    geometry1: First geometry.
    geometry2: Second geometry.
    spheroid: Optional spheroid for geodetic calculations. If not provided, uses
        WGS84 ellipsoid.
    strategy: Calculation strategy.

Returns:
    A list of geometries representing the symmetric difference: Polygon objects
    for areal inputs, LineString objects for linear inputs.
)doc";

auto init_symmetric_difference(nb::module_& m) -> void {
  auto polygon_impl = [](const auto& geometry1, const auto& geometry2,
                         const std::optional<Spheroid>& spheroid,
                         StrategyMethod strategy) -> auto {
    nb::gil_scoped_release release;
    return overlay<Overlay::kSymmetricDifference, Polygon>(geometry1, geometry2,
                                                           spheroid, strategy);
  };
  auto linestring_impl = [](const auto& geometry1, const auto& geometry2,
                            const std::optional<Spheroid>& spheroid,
                            StrategyMethod strategy) -> auto {
    nb::gil_scoped_release release;
    return overlay<Overlay::kSymmetricDifference, LineString>(
        geometry1, geometry2, spheroid, strategy);
  };

  geometry::pybind::define_binary_predicate_with_strategy<
      decltype(polygon_impl), Spheroid, StrategyMethod,
      SYMMETRIC_DIFFERENCE_POLYGON_PAIRS(geographic)>(m, "symmetric_difference",
                                                      kSymmetricDifferenceDoc,
                                                      std::move(polygon_impl));
  geometry::pybind::define_binary_predicate_with_strategy<
      decltype(linestring_impl), Spheroid, StrategyMethod,
      SYMMETRIC_DIFFERENCE_LINESTRING_PAIRS(geographic)>(
      m, "symmetric_difference", kSymmetricDifferenceDoc,
      std::move(linestring_impl));
}

}  // namespace pyinterp::geometry::geographic::pybind
