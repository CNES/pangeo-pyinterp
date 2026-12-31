// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>

#include "pyinterp/geometry/geographic/point.hpp"

namespace boost::geometry::detail::section {

/// @brief Tell whether a vertex comes before the section to intersect, so that
/// its segment can be skipped
///
/// Boost.Geometry looks for the intersections between sections of several
/// segments. It compares their longitudes with the shortest distance along the
/// parallels, which has no meaning if a section spans more than half of a
/// parallel, as it happens around the poles: segments that intersect were
/// skipped, and the overlays returned one of their operands. This test is only
/// an optimization: nothing is skipped in these sections.
template <>
struct preceding_check<0, model::box<pyinterp::geometry::geographic::Point>,
                       spherical_tag> {
  template <typename Point, typename Box>
  static auto apply(const int dir, const Point& point, const Box& point_box,
                    const Box& other_box) -> bool {
    constexpr auto kHalfCircle = 180.0;
    const auto is_wide = [](const Box& box) -> bool {
      return get<max_corner, 0>(box) - get<min_corner, 0>(box) >= kHalfCircle;
    };
    if (is_wide(point_box) || is_wide(other_box)) {
      return false;
    }
    // The implementation of Boost.Geometry only depends on the coordinates
    return preceding_check<0, pyinterp::geometry::geographic::Point,
                           spherical_tag>::apply(dir, point, point_box,
                                                 other_box);
  }
};

}  // namespace boost::geometry::detail::section
