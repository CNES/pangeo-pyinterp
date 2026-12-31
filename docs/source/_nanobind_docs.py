"""Readable docstrings for the functions bound with nanobind.

nanobind writes one signature per overload, with the full path of the types: the
distance between two geometries has 42 of them. This module merges the overloads
that only differ by their types into a single signature. If a parameter accepts
many types, they are listed in a table below the description instead.
"""

from __future__ import annotations

import ast
import dataclasses
import re

#: Number of types above which a parameter is described in the table.
MAX_TYPES = 3

#: Array types, as written by nanobind.
_ARRAY = re.compile(r"(?:numpy\.)?ndarray\[(dtype=[^\[\]]*)\]")

#: Classes of the library, linked in the tables.
_CLASS = re.compile(r"pyinterp(?:\.\w+)+")


@dataclasses.dataclass(frozen=True)
class Parameter:
    """Parameter of a function."""

    #: Name, with its stars if any, or a separator ("*" or "/").
    name: str
    #: Default value, as displayed.
    default: str | None = None


@dataclasses.dataclass
class Overload:
    """Overload of a function."""

    name: str
    parameters: tuple[Parameter, ...]
    #: Type of each parameter, then the one of the result.
    types: tuple[str, ...]
    doc: str


def _array(match: re.Match[str]) -> str:
    """Write the type of an array: its data type and its shape beyond 1-D."""
    dtype = re.search(r"dtype=(\w+)", match[1])
    assert dtype is not None
    shape = re.search(r"shape=\(([^)]*)\)", match[1])
    sizes = [size.strip() for size in shape[1].split(",")] if shape else []
    if len(sizes) < 2:
        return f"numpy.ndarray[{dtype[1]}]"
    names = iter("nmkl")
    dimensions = ", ".join(
        next(names) if size == "*" else size for size in sizes
    )
    return f"numpy.ndarray[{dtype[1]}, ({dimensions})]"


def _parse(
    signature: str, doc: str | None, defaults: tuple[object, ...]
) -> Overload:
    """Parse a signature written by nanobind."""
    # The decorators, if any, come before the definition
    signature = signature[signature.index("def ") :]
    # A parameter without default value may follow one that has one, which
    # Python does not allow: move the default values to the annotations
    signature = re.sub(r" = \\(\d+)", r" @ __default_\1__", signature)
    node = ast.parse(_ARRAY.sub(_array, signature) + ": ...").body[0]
    assert isinstance(node, ast.FunctionDef)

    parameters: list[Parameter] = []
    types: list[str] = []

    def add(arg: ast.arg, stars: str = "") -> None:
        annotation = ast.unparse(arg.annotation) if arg.annotation else ""
        annotation, _, index = annotation.partition(" @ __default_")
        parameters.append(
            Parameter(
                stars + arg.arg,
                repr(defaults[int(index.rstrip("_"))]) if index else None,
            )
        )
        types.append(annotation)

    def separator(name: str) -> None:
        parameters.append(Parameter(name))
        types.append("")

    args = node.args
    positional = [*args.posonlyargs, *args.args]
    for index, arg in enumerate(positional):
        if index or arg.arg != "self":
            add(arg)
        if index + 1 == len(args.posonlyargs) and parameters:
            separator("/")
    if args.vararg:
        add(args.vararg, stars="*")
    elif args.kwonlyargs:
        separator("*")
    for arg in args.kwonlyargs:
        add(arg)
    if args.kwarg:
        add(args.kwarg, stars="**")

    types.append(ast.unparse(node.returns) if node.returns else "")
    return Overload(node.name, tuple(parameters), tuple(types), doc or "")


def _format_signature(
    name: str, parameters: tuple[Parameter, ...], types: list[str]
) -> str:
    """Write a signature on a single line."""
    items = []
    for parameter, annotation in zip(parameters, types, strict=False):
        text = parameter.name
        if annotation:
            text += f": {annotation}"
        if parameter.default is not None:
            text += (" = " if annotation else "=") + parameter.default
        items.append(text)
    result = f" -> {types[-1]}" if types[-1] else ""
    return f"{name}({', '.join(items)}){result}"


def _link(annotation: str) -> str:
    """Write a type in reStructuredText, with links to the classes."""
    text = _CLASS.sub(r"\\ :py:class:`~\g<0>`\\ ", annotation)
    return text.removeprefix("\\ ").removesuffix("\\ ")


def _format_table(columns: list[str], rows: list[tuple[str, ...]]) -> str:
    """List the accepted types, grouped by the type of the first parameter."""
    links = [tuple(_link(item) for item in row) for row in rows]
    if len(columns) == 1:
        items = ", ".join(dict.fromkeys(row[0] for row in links))
        return f"**Accepted types** for ``{columns[0]}``: {items}."

    if len(columns) == 2:
        groups: dict[str, dict[str, None]] = {}
        for first, second in links:
            groups.setdefault(first, {})[second] = None
        links = [(first, ", ".join(items)) for first, items in groups.items()]

    lines = [
        ".. rubric:: Accepted types",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "",
    ]
    header = tuple(
        "Result" if name == "return" else f"``{name}``" for name in columns
    )
    for row in (header, *dict.fromkeys(links)):
        lines += [
            f"   {'* -' if index == 0 else '  -'} {item}"
            for index, item in enumerate(row)
        ]
    return "\n".join(lines)


def docstring(func: object, class_name: str | None = None) -> str:
    """Get the docstring of a nanobind function.

    Args:
        func: Function to document.
        class_name: Name of the class if the function is its constructor.

    Returns:
        The signatures, one per line, followed by the description.

    """
    overloads = [
        _parse(item[0], item[1], item[2] or () if len(item) > 2 else ())
        for item in func.__nb_signature__  # type: ignore[attr-defined]
    ]

    # The overloads merged share their description and the names of their
    # parameters
    groups: dict[tuple[object, ...], list[Overload]] = {}
    for item in overloads:
        groups.setdefault((item.doc, item.parameters), []).append(item)

    signatures: list[str] = []
    tables: list[str] = []
    descriptions: dict[str, list[str]] = {}
    for (_, parameters), group in groups.items():
        types: list[str] = []
        columns: list[int] = []
        for index, column in enumerate(
            zip(*(item.types for item in group), strict=True)
        ):
            unique = list(dict.fromkeys(column))
            if len(unique) > MAX_TYPES:
                columns.append(index)
                types.append("")
            else:
                types.append(" | ".join(unique))
        if columns:
            names = [parameter.name for parameter in parameters] + ["return"]
            tables.append(
                _format_table(
                    [names[index] for index in columns],
                    [
                        tuple(item.types[index] for index in columns)
                        for item in group
                    ],
                )
            )
        signatures.append(_format_signature(group[0].name, parameters, types))
        call = ", ".join(parameter.name for parameter in parameters)
        descriptions.setdefault(group[0].doc, []).append(
            f"``{class_name or group[0].name}({call})``"
        )

    if len(descriptions) == 1:
        body = list(descriptions)
    else:
        body = [
            f"{', '.join(calls)}\n\n{doc}"
            for doc, calls in descriptions.items()
        ]
    return "\n\n".join(["\n".join(signatures), *body, *tables]) + "\n"
