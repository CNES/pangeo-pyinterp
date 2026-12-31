// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <boost/geometry.hpp>

#include "pyinterp/pybind/geometry/algorithm_binding_helpers.hpp"

namespace nb = nanobind;
using nb::literals::operator""_a;
using pyinterp::geometry::pybind::GeometryNamespace;

namespace pyinterp::geometry::cartesian::pybind {

constexpr auto kSymmetricDifferenceDoc = R"doc(
Computes the symmetric difference of two geometries: the parts that belong to
only one of them.

Args:
    geometry1: First geometry.
    geometry2: Second geometry.

Returns:
    A list of geometries representing the symmetric difference: Polygon objects
    for areal inputs, LineString objects for linear inputs.
)doc";

// Macro for polygon geometry pairs that support the symmetric difference
#define SYMMETRIC_DIFFERENCE_POLYGON_PAIRS(NS)                               \
  std::pair<NS::Ring, NS::Ring>, std::pair<NS::Ring, NS::Polygon>,           \
      std::pair<NS::Polygon, NS::Ring>, std::pair<NS::Polygon, NS::Polygon>, \
      std::pair<NS::MultiPolygon, NS::Ring>,                                 \
      std::pair<NS::MultiPolygon, NS::Polygon>,                              \
      std::pair<NS::MultiPolygon, NS::MultiPolygon>,                         \
      std::pair<NS::Ring, NS::MultiPolygon>,                                 \
      std::pair<NS::Polygon, NS::MultiPolygon>

// Macro for linestring geometry pairs that support the symmetric difference
#define SYMMETRIC_DIFFERENCE_LINESTRING_PAIRS(NS)     \
  std::pair<NS::LineString, NS::LineString>,          \
      std::pair<NS::LineString, NS::MultiLineString>, \
      std::pair<NS::MultiLineString, NS::LineString>, \
      std::pair<NS::MultiLineString, NS::MultiLineString>

auto init_symmetric_difference(nb::module_& m) -> void {
  auto polygon_impl = [](const auto& g1, const auto& g2) -> auto {
    nb::gil_scoped_release release;
    std::vector<cartesian::Polygon> result;
    // boost::geometry::sym_difference silently returns wrong areas for some
    // valid polygons, unlike the other overlay operations.
    cartesian::MultiPolygon all;
    cartesian::MultiPolygon shared;
    boost::geometry::union_(g1, g2, all);
    boost::geometry::intersection(g1, g2, shared);
    boost::geometry::difference(all, shared, result);
    return result;
  };
  geometry::pybind::define_binary_predicate<
      decltype(polygon_impl), SYMMETRIC_DIFFERENCE_POLYGON_PAIRS(cartesian)>(
      m, "symmetric_difference", kSymmetricDifferenceDoc,
      std::move(polygon_impl));

  auto linestring_impl = [](const auto& g1, const auto& g2) -> auto {
    nb::gil_scoped_release release;
    std::vector<cartesian::LineString> result;
    boost::geometry::sym_difference(g1, g2, result);
    return result;
  };
  geometry::pybind::define_binary_predicate<
      decltype(linestring_impl),
      SYMMETRIC_DIFFERENCE_LINESTRING_PAIRS(cartesian)>(
      m, "symmetric_difference", kSymmetricDifferenceDoc,
      std::move(linestring_impl));
}

}  // namespace pyinterp::geometry::cartesian::pybind
