// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.
#pragma once

#include <boost/geometry.hpp>
#include <concepts>
#include <cstddef>
#include <format>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>

namespace pyinterp::geometry::pybind {

/// @brief Writes geometries as Well-Known Text (WKT)
///
/// The layout is that of @c boost::geometry::wkt, but the coordinates are
/// written with the shortest representation that restores the same number,
/// where Boost.Geometry only keeps six significant digits.
class WktWriter {
 public:
  /// @brief Build a writer
  /// @param[in] limit Number of characters from which the writer stops writing
  /// new points; the text is complete if it is not longer than this limit.
  explicit WktWriter(
      const size_t limit = std::numeric_limits<size_t>::max()) noexcept
      : limit_(limit) {}

  /// @brief Write a geometry, preceded by its type
  /// @tparam Geometry Geometry type
  /// @param[in] geometry Geometry to write
  template <typename Geometry>
  auto write(const Geometry& geometry) -> void {
    namespace bg = boost::geometry;
    using Tag = typename bg::tag<Geometry>::type;

    if constexpr (std::same_as<Tag, bg::point_tag>) {
      text_ += "POINT(";
      write_point(geometry);
      text_ += ")";
    } else if constexpr (std::same_as<Tag, bg::segment_tag>) {
      text_ += "LINESTRING(";
      write_corner<0, 0>(geometry);
      text_ += ",";
      write_corner<1, 1>(geometry);
      text_ += ")";
    } else if constexpr (std::same_as<Tag, bg::box_tag>) {
      text_ += "POLYGON((";
      write_corner<0, 0>(geometry);
      text_ += ",";
      write_corner<0, 1>(geometry);
      text_ += ",";
      write_corner<1, 1>(geometry);
      text_ += ",";
      write_corner<1, 0>(geometry);
      text_ += ",";
      write_corner<0, 0>(geometry);
      text_ += "))";
    } else if constexpr (std::same_as<Tag, bg::linestring_tag>) {
      text_ += "LINESTRING";
      write_points(geometry, false);
    } else if constexpr (std::same_as<Tag, bg::ring_tag>) {
      text_ += "POLYGON(";
      if (!geometry.empty()) {
        write_points(geometry, true);
      }
      text_ += ")";
    } else if constexpr (std::same_as<Tag, bg::polygon_tag>) {
      text_ += "POLYGON";
      write_rings(geometry);
    } else if constexpr (std::same_as<Tag, bg::multi_point_tag>) {
      text_ += "MULTIPOINT";
      write_sequence(geometry, [this](const auto& point) -> void {
        text_ += "(";
        write_point(point);
        text_ += ")";
      });
    } else if constexpr (std::same_as<Tag, bg::multi_linestring_tag>) {
      text_ += "MULTILINESTRING";
      write_sequence(geometry, [this](const auto& line) -> void {
        this->write_points(line, false);
      });
    } else {
      static_assert(std::same_as<Tag, bg::multi_polygon_tag>,
                    "Unhandled geometry type");
      text_ += "MULTIPOLYGON";
      write_sequence(geometry, [this](const auto& polygon) -> void {
        this->write_rings(polygon);
      });
    }
  }

  /// @brief Get the text written
  /// @return The text written
  [[nodiscard]] auto text() const noexcept -> const std::string& {
    return text_;
  }

 private:
  size_t limit_;
  std::string text_{};

  /// @brief Write a pair of coordinates
  auto write_coordinates(const double x, const double y) -> void {
    std::format_to(std::back_inserter(text_), "{} {}", x, y);
  }

  /// @brief Write the coordinates of a point
  template <typename Point>
  auto write_point(const Point& point) -> void {
    write_coordinates(boost::geometry::get<0>(point),
                      boost::geometry::get<1>(point));
  }

  /// @brief Write a corner of a box, or an end of a segment
  template <size_t IndexX, size_t IndexY, typename Geometry>
  auto write_corner(const Geometry& geometry) -> void {
    write_coordinates(boost::geometry::get<IndexX, 0>(geometry),
                      boost::geometry::get<IndexY, 1>(geometry));
  }

  /// @brief Write the items of a range between parentheses
  template <typename Range, typename WriteItem>
  auto write_sequence(const Range& range, const WriteItem& write_item) -> void {
    text_ += "(";
    auto first = true;
    for (const auto& item : range) {
      if (text_.size() > limit_) {
        break;
      }
      if (!first) {
        text_ += ",";
      }
      first = false;
      write_item(item);
    }
    text_ += ")";
  }

  /// @brief Write the points of a range between parentheses
  /// @param[in] range Range of points
  /// @param[in] close Whether to repeat the first point when the range is open
  template <typename Range>
  auto write_points(const Range& range, const bool close) -> void {
    write_sequence(
        range, [this](const auto& point) -> void { this->write_point(point); });
    if (close && range.size() > 1 && !(range[0] == range[range.size() - 1])) {
      text_.back() = ',';
      write_point(range[0]);
      text_ += ")";
    }
  }

  /// @brief Write the rings of a polygon between parentheses
  template <typename Polygon>
  auto write_rings(const Polygon& polygon) -> void {
    text_ += "(";
    // An empty exterior is only written before the holes
    if (!polygon.outer().empty() || !polygon.inners().empty()) {
      write_points(polygon.outer(), true);
    }
    for (const auto& ring : polygon.inners()) {
      if (text_.size() > limit_) {
        break;
      }
      text_ += ",";
      write_points(ring, true);
    }
    text_ += ")";
  }
};

/// @brief Get the Well-Known Text of a geometry
/// @tparam Geometry Geometry type
/// @param[in] geometry Geometry to write
/// @return The WKT of the geometry
template <typename Geometry>
[[nodiscard]] auto to_wkt(const Geometry& geometry) -> std::string {
  auto writer = WktWriter{};
  writer.write(geometry);
  return writer.text();
}

/// @brief Get the official string representation of a geometry: its WKT,
/// shortened if it is long, between angle brackets
/// @tparam Geometry Geometry type
/// @param[in] geometry Geometry to represent
/// @return The representation of the geometry
template <typename Geometry>
[[nodiscard]] auto wkt_repr(const Geometry& geometry) -> std::string {
  constexpr size_t kMaxLength = 78;
  constexpr std::string_view kEllipsis = "...";
  constexpr std::string_view kPolygon = "POLYGON";
  constexpr std::string_view kRing = "RING";
  constexpr auto kIsRing =
      std::same_as<typename boost::geometry::tag<Geometry>::type,
                   boost::geometry::ring_tag>;
  // The text of a ring is shortened below: the writer must not stop before the
  // remaining text exceeds the limit, which tells that it is truncated.
  auto writer = WktWriter{kIsRing ? kMaxLength + kPolygon.size() - kRing.size()
                                  : kMaxLength};
  writer.write(geometry);
  auto text = writer.text();
  if constexpr (kIsRing) {
    // A ring has no WKT of its own: do not mistake it for a polygon.
    text.replace(0, kPolygon.size(), kRing);
  }
  if (text.size() > kMaxLength) {
    text.resize(kMaxLength - kEllipsis.size());
    text += kEllipsis;
  }
  return "<" + text + ">";
}

}  // namespace pyinterp::geometry::pybind
