// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>
#include <concepts>
#include <optional>
#include <vector>

#include "pyinterp/geometry/geographic/algorithms/difference.hpp"
#include "pyinterp/geometry/geographic/algorithms/strategy.hpp"
#include "pyinterp/geometry/geographic/multi_polygon.hpp"
#include "pyinterp/geometry/geographic/polygon.hpp"
#include "pyinterp/geometry/geographic/spheroid.hpp"

namespace pyinterp::geometry::geographic {

/// @brief Calculate the symmetric difference using a compile-time strategy
/// @tparam Result Type of the geometries returned (Polygon or LineString)
/// @tparam Geometry1 First geometry type
/// @tparam Geometry2 Second geometry type
/// @tparam Method Strategy method to use
/// @param[in] geometry1 First geometry object
/// @param[in] geometry2 Second geometry object
/// @param[in] spheroid Optional Spheroid for geodetic calculations
/// @return Parts of the geometries that belong to only one of them
template <typename Result, typename Geometry1, typename Geometry2,
          StrategyMethod Method>
[[nodiscard]] inline auto symmetric_difference(
    const Geometry1 &geometry1, const Geometry2 &geometry2,
    const std::optional<Spheroid> &spheroid) -> std::vector<Result> {
  std::vector<Result> result;
  const auto strategy = make_relate_strategy<Method>(make_spheroid(spheroid));
  if constexpr (std::same_as<Result, Polygon>) {
    // boost::geometry::sym_difference silently returns wrong areas for some
    // valid polygons, unlike the other overlay operations.
    MultiPolygon all;
    MultiPolygon shared;
    boost::geometry::union_(geometry1, geometry2, all, strategy);
    boost::geometry::intersection(geometry1, geometry2, shared, strategy);
    boost::geometry::difference(all, shared, result, strategy);
  } else {
    boost::geometry::sym_difference(geometry1, geometry2, result, strategy);
  }
  return result;
}

}  // namespace pyinterp::geometry::geographic
