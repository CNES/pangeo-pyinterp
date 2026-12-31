// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>

#include <utility>

namespace pyinterp::geometry::pybind {

/// @brief Append to a container the points of a Python iterable
/// @tparam Container Container of points (LineString, Ring or MultiPoint)
/// @tparam Point Type of the points
/// @param[in] items Iterable of points, or of pairs of coordinates
/// @return The container filled with the points
/// @throw nanobind::type_error If an item is neither a point nor a pair
template <typename Container, typename Point>
[[nodiscard]] auto from_coordinates(const nanobind::iterable& items)
    -> Container {
  auto result = Container{};
  for (nanobind::handle item : items) {
    if (nanobind::isinstance<Point>(item)) {
      result.push_back(nanobind::cast<const Point&>(item));
      continue;
    }
    auto pair = std::pair<double, double>{};
    if (!nanobind::try_cast(item, pair)) {
      throw nanobind::type_error(
          "expected an iterable of points or of pairs of coordinates");
    }
    result.push_back(Point{pair.first, pair.second});
  }
  return result;
}

}  // namespace pyinterp::geometry::pybind
