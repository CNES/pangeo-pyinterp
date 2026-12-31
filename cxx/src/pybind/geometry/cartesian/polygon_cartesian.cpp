// Copyright (c) 2026 CNES.
//
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <Eigen/Core>
#include <boost/geometry.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pyinterp/geometry/cartesian/polygon.hpp"
#include "pyinterp/geometry/cartesian/ring.hpp"
#include "pyinterp/pybind/geometry/container_view.hpp"
#include "pyinterp/pybind/geometry/coordinates_sequence.hpp"
#include "pyinterp/pybind/geometry/wkt_writer.hpp"
#include "pyinterp/pybind/ndarray_serialization.hpp"

namespace nb = nanobind;
using nb::literals::operator""_a;

using pyinterp::geometry::pybind::bind_container_view;
using pyinterp::geometry::pybind::ContainerView;
using pyinterp::pybind::NanobindArray1DUInt8;
using pyinterp::pybind::reader_from_ndarray;
using pyinterp::pybind::writer_to_ndarray;

namespace pyinterp::geometry::cartesian::pybind {

constexpr auto kPolygonClassDoc = R"doc(
A polygon in Cartesian coordinates.

A Polygon is defined by an exterior ring and zero or more interior rings
(holes).

The rings given to the polygon are corrected: they are closed, the exterior
ring is stored clockwise and the holes counter-clockwise. The rings can
therefore be given in any order. The vertices modified afterwards, through
``outer`` or ``inners``, are not checked: call ``algorithms.correct`` if needed.

Examples:
  >>> import numpy as np
  >>> from pyinterp.geometry.cartesian import Polygon, Ring
  >>> outer = Ring(np.array([0.0, 10.0, 10.0, 0.0, 0.0]),
  ...              np.array([0.0, 0.0, 10.0, 10.0, 0.0]))
  >>> poly = Polygon(outer)
  >>> len(poly.outer), len(poly.inners)
  (5, 0)
  >>> poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
  >>> len(poly.outer)
  5
)doc";

constexpr auto kPolygonInitDoc = R"doc(
Construct a polygon from an exterior ring and optional interior rings.

Args:
    exterior: Exterior ring defining the polygon boundary.
    interiors: Optional sequence of interior rings (holes).
)doc";

constexpr auto kPolygonInitFromArraysDoc = R"doc(
Construct a polygon without holes from the coordinates of its exterior ring.

Args:
    x: Array of x coordinate values.
    y: Array of y coordinate values (must have same size as x).
)doc";

constexpr auto kPolygonInitFromCoordinatesDoc = R"doc(
Construct a polygon from points or pairs of coordinates.

Args:
    exterior: Points, or pairs of coordinates, of the exterior ring.
    interiors: Optional sequence of the points, or pairs of coordinates, of the
        interior rings (holes).
)doc";

/// @brief Build a polygon whose rings are closed and correctly oriented
///
/// The overlay operations silently return wrong results if they are not.
///
/// @param[in] exterior Exterior ring
/// @param[in] interiors Interior rings
/// @return The corrected polygon
[[nodiscard]] static auto make_polygon(Ring exterior,
                                       std::vector<Ring> interiors) -> Polygon {
  auto result = Polygon(std::move(exterior), std::move(interiors));
  boost::geometry::correct(result);
  return result;
}

// Traits for InnerRingsView
struct InnerRingsTraits {
  static auto size_getter(Polygon* poly) -> size_t {
    return poly->inners().size();
  }

  static auto item_getter(Polygon* poly, size_t idx) -> Ring& {
    return poly->inners()[idx];
  }

  static void item_setter(Polygon* poly, size_t idx, const Ring& ring) {
    poly->inners()[idx] = ring;
  }

  static void appender(Polygon* poly, const Ring& ring) {
    poly->inners().push_back(ring);
  }

  static void clearer(Polygon* poly) { poly->inners().clear(); }
};

// Proxy view over the interior rings container.
class InnerRingsView : public ContainerView<Polygon, Ring, InnerRingsTraits> {
 public:
  using ContainerView<Polygon, Ring, InnerRingsTraits>::ContainerView;

  explicit InnerRingsView(Polygon* owner)
      : ContainerView<Polygon, Ring, InnerRingsTraits>(
            owner, "Interior ring index out of range") {}
};

auto init_polygon(nb::module_& m) -> void {
  nb::class_<Polygon>(m, "Polygon", kPolygonClassDoc)
      .def(nb::init<>(), "Construct an empty polygon.")

      .def(
          "__init__",
          [](Polygon* self, std::optional<Ring> exterior,
             std::optional<std::vector<Ring>> interiors) -> void {
            auto exterior_ring = Ring{};
            auto interior_rings = std::vector<Ring>{};
            if (exterior) {
              exterior_ring = std::move(*exterior);
            }
            if (interiors) {
              interior_rings = std::move(*interiors);
            }
            new (self) Polygon(make_polygon(std::move(exterior_ring),
                                            std::move(interior_rings)));
          },
          "exterior"_a = std::nullopt, "interiors"_a = std::nullopt,
          kPolygonInitDoc)

      .def(
          "__init__",
          [](Polygon* self, const Eigen::Ref<const Eigen::VectorXd>& x,
             const Eigen::Ref<const Eigen::VectorXd>& y) -> void {
            if (x.size() != y.size()) {
              throw std::invalid_argument(
                  "x and y arrays must have the same size");
            }
            new (self) Polygon(make_polygon(Ring(x, y), {}));
          },
          "x"_a, "y"_a, kPolygonInitFromArraysDoc)

      .def(
          "__init__",
          [](Polygon* self, const nb::iterable& exterior,
             const std::optional<std::vector<nb::iterable>>& interiors)
              -> void {
            using geometry::pybind::from_coordinates;
            auto interior_rings = std::vector<Ring>{};
            if (interiors) {
              interior_rings.reserve(interiors->size());
              for (const auto& item : *interiors) {
                interior_rings.push_back(from_coordinates<Ring, Point>(item));
              }
            }
            new (self)
                Polygon(make_polygon(from_coordinates<Ring, Point>(exterior),
                                     std::move(interior_rings)));
          },
          "exterior"_a, "interiors"_a = std::nullopt,
          kPolygonInitFromCoordinatesDoc)

      // Accessors
      .def_prop_rw(
          "outer", [](Polygon& self) -> Ring& { return self.outer(); },
          [](Polygon& self, const Ring& ring) -> void {
            self.outer() = ring;
            boost::geometry::correct(self);
          },
          nb::rv_policy::reference_internal, "Exterior ring of the polygon.")

      .def_prop_rw(
          "inners",
          // Getter returns a proxy view; keep the view alive via keep_alive
          [](Polygon& self) -> nb::object {
            return nb::cast(InnerRingsView(&self), nb::rv_policy::reference);
          },
          // Setter accepts a sequence of rings to replace interiors
          [](Polygon& self, const nb::list& rings) -> void {
            std::vector<Ring> new_inners;
            new_inners.reserve(rings.size());
            for (const auto& ring : rings) {
              new_inners.push_back(nb::cast<Ring>(ring));
            }
            self.inners() = std::move(new_inners);
            boost::geometry::correct(self);
          },
          nb::keep_alive<0, 1>(), nb::rv_policy::reference_internal,
          "View over interior rings bound to polygon lifetime.")

      .def(
          "append",
          [](Polygon& self, Ring ring) -> void {
            self.inners().push_back(std::move(ring));
            boost::geometry::correct(self);
          },
          "ring"_a, "Append an interior ring (hole).")

      .def(
          "clear",
          [](Polygon& self) -> void {
            self.outer() = Ring{};
            self.inners().clear();
          },
          "Remove the exterior and all interior rings.")

      // Comparison operators
      .def(
          "__eq__",
          [](const Polygon& self, const Polygon& other) -> bool {
            return boost::geometry::equals(self, other);
          },
          "other"_a, nb::is_operator(), "Check if two polygons are equal.")

      .def(
          "__ne__",
          [](const Polygon& self, const Polygon& other) -> bool {
            return !boost::geometry::equals(self, other);
          },
          "other"_a, nb::is_operator(), "Check if two polygons are not equal.")

      // String representation
      .def(
          "__repr__",
          [](const Polygon& self) -> std::string {
            return geometry::pybind::wkt_repr(self);
          },
          "Return the official string representation of the polygon.")

      .def(
          "__str__",
          [](const Polygon& self) -> std::string {
            std::ostringstream oss;
            oss << "Polygon(exterior=" << self.outer().size()
                << " points, holes=" << self.inners().size() << ")";
            return oss.str();
          },
          "Return the informal string representation of the polygon.")

      // Pickle support
      .def(
          "__getstate__",
          [](const Polygon& self) -> nb::tuple {
            serialization::Writer state;
            {
              nb::gil_scoped_release release;
              state = self.pack();
            }
            return nb::make_tuple(writer_to_ndarray(std::move(state)));
          },
          "Return the state of the Polygon for pickling.")

      .def(
          "__setstate__",
          [](Polygon* self, const nb::tuple& state) -> void {
            if (state.size() != 1) {
              throw std::invalid_argument("Invalid state");
            }
            auto array = nanobind::cast<NanobindArray1DUInt8>(state[0]);
            auto reader = reader_from_ndarray(array);
            {
              nb::gil_scoped_release release;
              new (self) Polygon(Polygon::unpack(reader));
            }
          },
          "state"_a, "Restore the state of the Polygon from pickling.");

  // Compared by value and mutable: not hashable.
  m.attr("Polygon").attr("__hash__") = nb::none();

  // Bind the InnerRingsView helper
  bind_container_view<InnerRingsView, Ring>(m, "InnerRingsView",
                                            "View over interior rings.");
}

}  // namespace pyinterp::geometry::cartesian::pybind
