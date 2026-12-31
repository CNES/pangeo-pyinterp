// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>

#include "pyinterp/geometry/geographic/point.hpp"

namespace pyinterp::geometry::geographic::detail {

/// @brief Tell whether a vertex comes before the section to intersect, so that
/// its segment can be skipped
///
/// Boost.Geometry looks for the intersections between sections of several
/// segments. It compares their longitudes with the shortest distance along the
/// parallels, which has no meaning if a section spans more than half of a
/// parallel, as it happens around the poles: segments that intersect were
/// skipped, the overlays returned one of their operands and the predicates took
/// the geometries for disjoint. This test is only an optimization: nothing is
/// skipped in these sections.
struct SectionPrecedingCheck {
  template <typename Point, typename Box>
  static auto apply(const int dir, const Point& point, const Box& point_box,
                    const Box& other_box) -> bool {
    namespace bg = boost::geometry;
    constexpr auto kHalfCircle = 180.0;
    const auto is_wide = [](const Box& box) -> bool {
      return bg::get<bg::max_corner, 0>(box) -
                 bg::get<bg::min_corner, 0>(box) >=
             kHalfCircle;
    };
    if (is_wide(point_box) || is_wide(other_box)) {
      return false;
    }
    // The implementation of Boost.Geometry only depends on the coordinates
    return bg::detail::section::preceding_check<
        0, geographic::Point, bg::spherical_tag>::apply(dir, point, point_box,
                                                        other_box);
  }
};

/// @brief Point in which Boost.Geometry stores the intersections used by the
/// predicates
using HelperPoint = boost::geometry::helper_geometry<geographic::Point>::type;

}  // namespace pyinterp::geometry::geographic::detail

namespace boost::geometry::detail::section {

/// @brief Test used by the overlays, whose sections are bounded by boxes of
/// geographic points
template <>
struct preceding_check<0, model::box<pyinterp::geometry::geographic::Point>,
                       spherical_tag>
    : pyinterp::geometry::geographic::detail::SectionPrecedingCheck {};

/// @brief Test used by the predicates, whose sections are bounded by boxes of
/// points of Boost.Geometry
template <>
struct preceding_check<
    0, model::box<pyinterp::geometry::geographic::detail::HelperPoint>,
    spherical_tag>
    : pyinterp::geometry::geographic::detail::SectionPrecedingCheck {};

}  // namespace boost::geometry::detail::section
