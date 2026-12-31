"""Configuration file for the Sphinx documentation builder."""

import datetime
import importlib.util
import inspect
import pathlib
import sys
import sysconfig
from types import CoroutineType, FunctionType, MethodType
from typing import Any, TypeIs
from collections.abc import Callable

from sphinx.application import Sphinx
from sphinx.util import inspect as sphinx_inspect, logging as sphinx_logging


# Where this file is located
HERE = pathlib.Path(__file__).absolute().parent

# The root directory of the project
ROOT_DIRECTORY = HERE.parent.parent

# Python major and minor version
MAJOR = sys.version_info[0]
MINOR = sys.version_info[1]

# The README file located here is a copy of the file located in the root
# directory of the project.
README = HERE.joinpath("readme.rst")


def get_build_dirname() -> pathlib.Path:
    """Return the name of the build directory."""
    path = pathlib.Path(
        ROOT_DIRECTORY,
        "build",
        "lib.%s-%d.%d" % (sysconfig.get_platform(), MAJOR, MINOR),
    )
    if path.exists():
        return path
    return pathlib.Path(
        ROOT_DIRECTORY,
        "build",
        f"lib.{sysconfig.get_platform()}-{sys.implementation.cache_tag}",
    )


def _is_nanobind_func(obj: object) -> bool:
    """Check if object is a nanobind function or method."""
    type_name = type(obj).__name__
    return type_name in ("nb_func", "nb_method")


def _is_nanobind_method(obj: object) -> bool:
    """Check if object is a nanobind method."""
    return type(obj).__name__ == "nb_method"


# Store original isfunction
_SPHINX_INSPECT_IS_FUNCTION = sphinx_inspect.isfunction


def mpatch_isfunction(obj: object) -> TypeIs[FunctionType]:
    """Patch isfunction to recognize nb_func."""
    if _is_nanobind_func(obj):
        return True
    return _SPHINX_INSPECT_IS_FUNCTION(obj)


# Patch ismethod to recognize nb_method
def mpatch_ismethod(object: object) -> TypeIs[MethodType]:
    """Patch ismethod to recognize nb_method."""
    if _is_nanobind_method(object):
        return True
    return inspect.ismethod(object)


# Store original isclassmethod
_SPHINX_INSPECT_IS_CLASSMETHOD = sphinx_inspect.isclassmethod


def mpatch_isclassmethod(
    obj: object, cls: object = None, name: str | None = None
) -> TypeIs[classmethod[Any, Any, Any]]:
    """Patch isclassmethod to handle nanobind methods."""
    if _is_nanobind_method(obj):
        return False
    return _SPHINX_INSPECT_IS_CLASSMETHOD(obj, cls, name)


# Store original isstaticmethod
_SPHINX_INSPECT_IS_STATICMETHOD = sphinx_inspect.isstaticmethod


def mpatch_isstaticmethod(
    obj: object, cls: object = None, name: str | None = None
) -> TypeIs[staticmethod[Any, Any]]:
    """Patch isstaticmethod to handle nanobind functions."""
    # Check if it's a nanobind function in a class context
    if type(obj).__name__ == "nb_func" and cls is not None:
        return True
    return _SPHINX_INSPECT_IS_STATICMETHOD(obj, cls, name)


# Patch iscoroutinefunction
_SPHINX_INSPECT_IS_COROUTINEFUNCTION = getattr(
    sphinx_inspect, "iscoroutinefunction", None
)
if _SPHINX_INSPECT_IS_COROUTINEFUNCTION is not None:

    def mpatch_iscoroutinefunction(
        obj: Any,  # noqa: ANN401
    ) -> TypeIs[Callable[..., CoroutineType[Any, Any, Any]]]:
        """Patch iscoroutinefunction to handle nanobind functions."""
        if _is_nanobind_func(obj):
            return False
        assert _SPHINX_INSPECT_IS_COROUTINEFUNCTION is not None
        return _SPHINX_INSPECT_IS_COROUTINEFUNCTION(obj)


# Store original getdoc
_SPHINX_INSPECT_GETDOC = sphinx_inspect.getdoc


def mpatch_getdoc(
    obj: object,
    /,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> str | None:
    """Patch getdoc to merge the overloads of the nanobind functions."""
    if not _is_nanobind_func(obj):
        return _SPHINX_INSPECT_GETDOC(obj, *args, **kwargs)
    cls = kwargs.get("cls")
    is_constructor = kwargs.get("name") == "__init__" and cls is not None
    return _nanobind_docs.docstring(
        obj, cls.__name__ if is_constructor else None
    )


# Add the build directory to sys.path to be able to document the compiled
# extension modules (useful when building the docs in the development
# environment)
build_dirname = get_build_dirname()
if build_dirname.exists():
    sys.path.insert(0, str(build_dirname))

# Make the modules of this directory importable: sphinx-gallery resolves the
# sort keys of _gallery_order by name.
sys.path.insert(0, str(HERE))

try:
    import pyinterp  # type: ignore[import-not-found]
except ImportError as exc:
    raise ImportError(
        "pyinterp module could not be imported. "
        "Make sure the documentation is built "
        "after building the project."
    ) from exc

import _nanobind_docs

# Project information
project = "pyinterp"
copyright = f"({datetime.datetime.now().year}, CNES/CLS)"
author = "CNES/CLS"
release = pyinterp.__version__
version = ".".join(release.split(".")[:2])

# Sphinx extensions
extensions = [
    "sphinx_gallery.gen_gallery",
    "sphinx_inline_tabs",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
# Autosummary configuration
autosummary_generate = True

# Autodoc configuration for nanobind modules
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

# Tell autodoc to use type hints from stub files (.pyi)
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

# The signatures only hold the names of the objects and of the types: the title
# of the page and the links give the modules.
add_module_names = False
python_use_unqualified_type_names = True

# Don't fail on missing type hints
autodoc_type_aliases: dict[str, str] = {}

# Concatenate class and __init__ docstrings
autoclass_content = "both"

numpydoc_class_members_toctree = True
numpydoc_show_class_members = False

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The suffix(es) of source filenames.
source_suffix = ".rst"

# The master toctree document.
master_doc = "index"

# The language for content autogenerated by Sphinx. Refer to documentation
language = "en"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns: list[str] = []

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = None

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "sphinx_book_theme"
html_title = "pyinterp"
html_static_path = ["_static"]
# Files copied as they are to the root of the site, such as llms.txt.
html_extra_path = ["_extra"]
html_css_files = ["pyinterp.css"]
html_favicon = "_static/favicon.svg"
html_theme_options = {
    "logo": {
        "image_light": "_static/pyinterp-light.svg",
        "image_dark": "_static/pyinterp-dark.svg",
        "alt_text": "pyinterp",
    },
    "repository_url": "https://github.com/CNES/pangeo-pyinterp",
    "use_repository_button": True,
    "max_navbar_depth": 2,  # Maximum depth of navigation tree
    "show_toc_level": 2,  # Depth of the contents of a page, always visible
    # pydata-sphinx-theme adds a search field to its header unless this is set
    # explicitly; sphinx-book-theme already shows one in the sidebar.
    "navbar_persistent": [],
}

# Output file base name for HTML help builder.
htmlhelp_basename = "pyinterpdoc"

latex_elements: dict[str, str] = {}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    (master_doc, "pyinterp.tex", "PyInterp Documentation", "CLS", "manual"),
]

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [(master_doc, "pyinterp", "PyInterp Documentation", [author], 1)]

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    (
        master_doc,
        "pyinterp",
        "PyInterp Documentation",
        author,
        "pyinterp",
        "One line description of project.",
        "Miscellaneous",
    ),
]

# Bibliographic Dublin Core info.
epub_title = project

# A list of files that should not be packed into the epub file.
epub_exclude_files = ["search.html"]


# Sphinx-Gallery configuration
sphinx_gallery_conf = {
    "examples_dirs": [HERE.parent.parent.joinpath("examples")],
    # Required by the minigallery directive.
    "backreferences_dir": "auto_examples/backreferences",
    "filename_pattern": r"[\\\/]ex_",
    # Run the examples with as many processes as sphinx-build -j, which
    # requires joblib. See download_natural_earth for the data they share.
    "parallel": importlib.util.find_spec("joblib") is not None,
    "pypandoc": False,
    "subsection_order": "_gallery_order.section_key",
    "default_thumb_file": str(HERE.joinpath("_static", "gallery-thumb.png")),
    "within_subsection_order": "_gallery_order.ExampleKey",
    "binder": {
        "org": "CNES",
        "repo": "pangeo-pyinterp",
        "branch": "master",
        "binderhub_url": "https://mybinder.org",
        "dependencies": [
            HERE.joinpath("..", "..", "binder", "requirements.txt"),
            HERE.joinpath("..", "..", "binder", "runtime.txt"),
        ],
        "use_jupyter_lab": True,
    },
}

# Intersphinx configuration
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "dask": ("https://docs.dask.org/en/latest/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}

# Copy the README file into the docs/source directory, unless the copy is
# already current: a copy written once would go stale as the README changes.
_contents = HERE.joinpath("..", "..", "README.rst").read_text(encoding="utf-8")
if not README.exists() or README.read_text(encoding="utf-8") != _contents:
    README.write_text(_contents, encoding="utf-8")


# Cartopy features drawn by the examples: add here any other one they use.
NATURAL_EARTH_FEATURES = ("BORDERS", "COASTLINE", "LAND", "OCEAN")


def download_natural_earth(app: Sphinx) -> None:
    """Download the Natural Earth data before running the gallery.

    The examples run in parallel and share the cache of cartopy, which does not
    lock it: on a cold cache, an example could read a shapefile that another one
    is still writing. The files already in the cache are not downloaded again.
    """
    if not app.config.sphinx_gallery_conf["plot_gallery"]:
        return

    import cartopy.feature
    from cartopy.io import shapereader

    for name in NATURAL_EARTH_FEATURES:
        feature = getattr(cartopy.feature, name)
        # The scale depends on the extent of each map: get all of them.
        for scale in ("110m", "50m", "10m"):
            try:
                shapereader.natural_earth(
                    scale, feature.category, feature.name
                )
            except OSError as err:
                # Leave it to the examples that need this file to fail.
                sphinx_logging.getLogger(__name__).warning(
                    "unable to download %s at %s: %s", feature.name, scale, err
                )


def setup(app: Sphinx) -> None:
    """Set up the Sphinx application."""
    # Before Sphinx-Gallery, which runs the examples on the same event with the
    # default priority (500).
    app.connect("builder-inited", download_natural_earth, priority=400)

    # Sphinx inspects all objects in the module and tries to resolve their type
    # (attribute, function, class, module, etc.) by using its own functions in
    # `sphinx.util.inspect`. These functions misidentify certain nanobind
    # objects. We monkey patch those functions here.

    sphinx_inspect.isfunction = mpatch_isfunction
    sphinx_inspect.ismethod = mpatch_ismethod
    sphinx_inspect.isclassmethod = mpatch_isclassmethod
    sphinx_inspect.isstaticmethod = mpatch_isstaticmethod
    if _SPHINX_INSPECT_IS_COROUTINEFUNCTION is not None:
        sphinx_inspect.iscoroutinefunction = mpatch_iscoroutinefunction

    # The modules of autodoc import this function by name.
    for name, module in list(sys.modules.items()):
        if name.startswith("sphinx.") and (
            getattr(module, "getdoc", None) is _SPHINX_INSPECT_GETDOC
        ):
            module.getdoc = mpatch_getdoc  # type: ignore[attr-defined]
