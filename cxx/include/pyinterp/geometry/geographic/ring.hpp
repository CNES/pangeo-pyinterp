// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>
#include <cmath>
#include <iterator>
#include <numbers>

#include "pyinterp/geometry/geographic/point.hpp"
#include "pyinterp/geometry/geographic/point_in_ring.hpp"
#include "pyinterp/geometry/geographic/ring_envelope.hpp"
#include "pyinterp/geometry/geographic/section_filter.hpp"
#include "pyinterp/geometry/ring.hpp"

namespace pyinterp::geometry::geographic {

/// @brief Ring: closed linestring (for polygon boundaries).
///
/// The `Ring` class represents a closed sequence of `Point` objects used
/// as polygon boundaries. It provides basic container-like operations and
/// iterator support.
using Ring = pyinterp::geometry::Ring<Point>;

}  // namespace pyinterp::geometry::geographic

namespace boost::geometry::traits {

template <>
struct tag<pyinterp::geometry::geographic::Ring> {
  using type = ring_tag;
};

template <>
struct point_type<pyinterp::geometry::geographic::Ring> {
  using type = pyinterp::geometry::geographic::Point;
};

}  // namespace boost::geometry::traits

// Make Ring compatible with boost::geometry range utilities
namespace std {
template <>
class back_insert_iterator<pyinterp::geometry::geographic::Ring>
    : public back_insert_iterator_ring<pyinterp::geometry::geographic::Ring,
                                       pyinterp::geometry::geographic::Point> {
};

}  // namespace std

namespace pyinterp::geometry::geographic::detail {

/// @brief Convert the spherical excess of a ring to an area
///
/// Boost.Geometry adds the area of an hemisphere to that of a ring surrounding
/// a pole for each pair of additional crossings of the prime meridian, although
/// the ring still surrounds the pole once.
/// @param[in] sum Signed area under the ring
/// @param[in] surrounds_pole True if the ring surrounds a pole
/// @param[in] authalic_radius_squared Square of the authalic radius
/// @return The area, positive if the ring is clockwise
[[nodiscard]] inline auto ring_area(const double sum, const bool surrounds_pole,
                                    const double authalic_radius_squared)
    -> double {
  if (!surrounds_pole) {
    return sum;
  }
  const auto area =
      2.0 * std::numbers::pi * authalic_radius_squared - std::abs(sum);
  return sum > 0.0 ? -area : area;
}

}  // namespace pyinterp::geometry::geographic::detail

namespace boost::geometry::strategy::area {

/// Correct the area of the geographic rings for a formula. The overlays use it
/// too, to find the exterior of the holes.
#define PYINTERP_CORRECT_RING_AREA(...)                                       \
  template <>                                                                 \
  template <>                                                                 \
  inline auto                                                                 \
  geographic<__VA_ARGS__>::state<pyinterp::geometry::geographic::Ring>::area( \
      const spheroid_constants& constants) const -> double {                  \
    const auto spherical = constants.m_c2 * m_excess_sum;                     \
    const auto ellipsoidal =                                                  \
        constants.m_e2 * constants.m_a2 * m_correction_sum;                   \
    /* As Boost.Geometry does, ignore an inaccurate ellipsoidal term */       \
    const auto sum = std::abs(ellipsoidal / spherical) > 0.01                 \
                         ? spherical                                          \
                         : spherical + ellipsoidal;                           \
    return pyinterp::geometry::geographic::detail::ring_area(                 \
        sum, m_crosses_prime_meridian % 2 == 1, constants.m_c2);              \
  }

PYINTERP_CORRECT_RING_AREA(strategy::andoyer)
PYINTERP_CORRECT_RING_AREA(strategy::thomas)
PYINTERP_CORRECT_RING_AREA(strategy::vincenty)
PYINTERP_CORRECT_RING_AREA(strategy::vincenty, 5)
PYINTERP_CORRECT_RING_AREA(strategy::karney)

#undef PYINTERP_CORRECT_RING_AREA

}  // namespace boost::geometry::strategy::area

namespace boost::geometry::detail_dispatch::within {

/// @brief Position of a point relative to a geographic ring, whatever the
/// direction of the ring
template <>
struct point_in_geometry<pyinterp::geometry::geographic::Ring, ring_tag> {
  template <typename Point, typename Strategies>
  static auto apply(const Point& point,
                    const pyinterp::geometry::geographic::Ring& ring,
                    const Strategies& strategies) -> int {
    return pyinterp::geometry::geographic::detail::point_in_ring(point, ring,
                                                                 strategies);
  }
};

}  // namespace boost::geometry::detail_dispatch::within
