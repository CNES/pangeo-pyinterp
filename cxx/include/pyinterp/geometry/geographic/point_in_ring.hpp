// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>
#include <cmath>
#include <cstddef>

/// @file
/// Position of a point relative to a geographic ring surrounding a pole.
///
/// The winding strategy of Boost.Geometry uses the direction of a ring to know
/// which pole it surrounds, but reads all the rings as if they were clockwise.
/// The holes of a polygon are counterclockwise: if a hole surrounds a pole,
/// Boost.Geometry takes the rest of the Earth for the hole, which inverts the
/// predicates, the overlays, the distances and the validity of the polygon.
/// These functions read such rings in the right direction. They are called by
/// the specializations of @c point_in_geometry for the geographic rings and
/// polygons, on which all these algorithms rely.

namespace pyinterp::geometry::geographic::detail {

/// @brief Get the position of a point relative to a ring read in a given
/// direction
/// @tparam Order Direction of the ring
/// @param[in] point Point to locate
/// @param[in] ring Ring surrounding, or not, the point
/// @param[in] strategies Strategies of Boost.Geometry
/// @return 1 if the point is inside the ring, 0 if it is on its boundary, and
/// -1 if it is outside
template <boost::geometry::order_selector Order, typename Point, typename Ring,
          typename Strategies>
[[nodiscard]] auto point_in_ring(const Point& point, const Ring& ring,
                                 const Strategies& strategies) -> int {
  namespace bg = boost::geometry;
  constexpr auto kClosure = bg::closure<Ring>::value;

  if (ring.size() <
      bg::core_detail::closure::minimum_ring_size<kClosure>::value) {
    return -1;
  }
  const auto view =
      bg::detail::closed_clockwise_view<const Ring, kClosure, Order>(ring);
  return bg::detail::within::point_in_range(point, view,
                                            strategies.relate(point, ring));
}

/// @brief Tell whether a ring goes around the Earth
/// @param[in] ring Ring to examine
/// @return True if the ring separates the poles
template <typename Ring>
[[nodiscard]] auto surrounds_pole(const Ring& ring) -> bool {
  constexpr auto kHalfCircle = 180.0;
  constexpr auto kCircle = 360.0;
  auto total = 0.0;
  for (std::size_t ix = 0; ix < ring.size(); ++ix) {
    const auto& next = ring[ix + 1 == ring.size() ? 0 : ix + 1];
    auto delta =
        boost::geometry::get<0>(next) - boost::geometry::get<0>(ring[ix]);
    // std::remainder is slow, and rarely necessary
    if (std::abs(delta) > kHalfCircle) {
      delta = std::remainder(delta, kCircle);
    }
    total += delta;
  }
  return std::abs(total) > kHalfCircle;
}

/// @brief Get the position of a point relative to a ring whose direction is
/// unknown
/// @param[in] point Point to locate
/// @param[in] ring Ring surrounding, or not, the point
/// @param[in] strategies Strategies of Boost.Geometry
/// @return 1 if the point is inside the ring, 0 if it is on its boundary, and
/// -1 if it is outside
template <typename Point, typename Ring, typename Strategies>
[[nodiscard]] auto point_in_ring(const Point& point, const Ring& ring,
                                 const Strategies& strategies) -> int {
  namespace bg = boost::geometry;

  // The direction only matters around the poles
  if (surrounds_pole(ring) && bg::area(ring) < 0) {
    return point_in_ring<bg::counterclockwise>(point, ring, strategies);
  }
  return point_in_ring<bg::clockwise>(point, ring, strategies);
}

}  // namespace pyinterp::geometry::geographic::detail
