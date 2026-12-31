// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#include <nanobind/nanobind.h>

#include <boost/geometry.hpp>
#include <type_traits>

#include "pyinterp/pybind/geometry/algorithm_binding_helpers.hpp"

namespace nb = nanobind;

namespace pyinterp::geometry::cartesian::pybind {

constexpr auto kCoveredByDoc = R"doc(
Checks if the first geometry is covered by the second geometry.

Args:
    geometry1: First geometric object.
    geometry2: Second geometric object.

Returns:
    True if geometry1 is covered by geometry2, False otherwise.
)doc";

auto init_covered_by(nb::module_& m) -> void {
  auto covered_by_impl = [](const auto& geometry1,
                            const auto& geometry2) -> bool {
    if constexpr (geometry::pybind::kExceedsDimension<
                      std::remove_cvref_t<decltype(geometry1)>,
                      std::remove_cvref_t<decltype(geometry2)>>) {
      return false;
    } else {
      nb::gil_scoped_release release;
      return boost::geometry::covered_by(geometry1, geometry2);
    }
  };

// Define all valid pairs of geometry types for covered_by calculation
#define PAIRS(NS)                                                              \
  SIMPLE_FEATURE_PAIRS(NS), std::pair<NS::Point, NS::Segment>,                 \
      std::pair<NS::Point, NS::Box>, std::pair<NS::Point, NS::Ring>,           \
      std::pair<NS::Box, NS::Box>, std::pair<NS::Box, NS::Ring>,               \
      std::pair<NS::Box, NS::Polygon>, std::pair<NS::Box, NS::MultiPolygon>,   \
      std::pair<NS::LineString, NS::Box>, std::pair<NS::LineString, NS::Ring>, \
      std::pair<NS::Ring, NS::Box>, std::pair<NS::Ring, NS::Ring>,             \
      std::pair<NS::Ring, NS::Polygon>, std::pair<NS::Ring, NS::MultiPolygon>, \
      std::pair<NS::Polygon, NS::Box>, std::pair<NS::Polygon, NS::Ring>,       \
      std::pair<NS::MultiPoint, NS::Segment>,                                  \
      std::pair<NS::MultiPoint, NS::Box>, std::pair<NS::MultiPoint, NS::Ring>, \
      std::pair<NS::MultiLineString, NS::Box>,                                 \
      std::pair<NS::MultiLineString, NS::Ring>,                                \
      std::pair<NS::MultiPolygon, NS::Box>,                                    \
      std::pair<NS::MultiPolygon, NS::Ring>

  geometry::pybind::define_binary_predicate<decltype(covered_by_impl),
                                            PAIRS(cartesian)>(
      m, "covered_by", kCoveredByDoc, std::move(covered_by_impl));
}

}  // namespace pyinterp::geometry::cartesian::pybind
