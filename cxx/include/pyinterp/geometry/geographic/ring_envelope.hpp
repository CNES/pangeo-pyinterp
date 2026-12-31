// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>

namespace boost::geometry::strategy::envelope {

/// @brief Envelope of the geographic rings
///
/// Boost.Geometry extends to the pole the envelope of a ring surrounding it if
/// this envelope covers 360 degrees of longitude. Rounding errors can make this
/// width slightly smaller: the envelope then did not contain the pole, and the
/// overlays lost the holes of the polygon located there.
/// @tparam FormulaPolicy Formula used to calculate the envelope of the segments
template <typename FormulaPolicy>
class geographic_ring<FormulaPolicy, srs::spheroid<double>, void> {
 public:
  using model_type = srs::spheroid<double>;

  geographic_ring() = default;

  /// @brief Build the strategy
  /// @param[in] spheroid Model of the Earth
  explicit geographic_ring(const model_type& spheroid) : spheroid_(spheroid) {}

  /// @brief Calculate the envelope of a ring
  /// @param[in] range Ring to process
  /// @param[out] mbr Envelope of the ring
  template <typename Range, typename Box>
  auto apply(const Range& range, Box& mbr) const -> void {
    constexpr auto kPole = 90.0;
    constexpr auto kHalfCircle = 180.0;
    constexpr auto kTolerance = 1e-9;
    const auto pole_strategy =
        within::detail::spherical_winding_base<detail::side_of_pole<>, void>();

    detail::spheroidal_ring(
        range, mbr, geographic_segment<FormulaPolicy, model_type>(spheroid_),
        expand::geographic_segment<FormulaPolicy, model_type>(spheroid_),
        pole_strategy);

    const auto missing =
        2 * kHalfCircle - (get<max_corner, 0>(mbr) - get<min_corner, 0>(mbr));
    if (missing > 0.0 && missing < kTolerance) {
      set<min_corner, 0>(mbr, -kHalfCircle);
      set<max_corner, 0>(mbr, kHalfCircle);
      if (detail::pole_within(kPole, range, pole_strategy)) {
        set<max_corner, 1>(mbr, kPole);
      }
      if (detail::pole_within(-kPole, range, pole_strategy)) {
        set<min_corner, 1>(mbr, -kPole);
      }
    }
  }

  /// @brief Get the model of the Earth
  [[nodiscard]] auto model() const -> model_type { return spheroid_; }

 private:
  model_type spheroid_{};
};

}  // namespace boost::geometry::strategy::envelope
