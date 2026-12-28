from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

DOCS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

# Use the checkout only when it holds a compiled extension. Elsewhere (Read the
# Docs, plain pip install) src/ would shadow the installed package.
if any(SRC_DIR.glob("dmtlib/libdmt*.so")):
    sys.path.insert(0, str(SRC_DIR))

# -- Project information -----------------------------------------------------
project = "dmt"
author = "Pravir Kumar"
year = datetime.datetime.now(tz=datetime.UTC).date().year
copyright = f"{year}, {author}"  # noqa: A001
# The version lives in one place, CMakeLists.txt project(VERSION), which the
# wheel metadata also reads (pyproject [tool.scikit-build.metadata.version]).
_cmake_version = re.search(
    r"project\([^)]*VERSION\s+([0-9][^\s)]+)",
    (PROJECT_ROOT / "CMakeLists.txt").read_text(encoding="utf-8"),
)
release = _cmake_version.group(1) if _cmake_version else "unknown"
version = release
master_doc = "index"
repo_url = "https://github.com/pravirkr/dmt"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "numpydoc",
    "myst_nb",
    "sphinx_design",
    "sphinx_copybutton",
    "breathe",
]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
    "Doxyfile",
    "CMakeLists.txt",
    # Logo generator and its exports, not documentation pages.
    "logo-src",
    # Kept in the repository but not published yet.
    "pipeline_guide/dm_grids.md",
    "pipeline_guide/fdmt_boxcar.md",
    "pipeline_guide/skewed_window_fdmt.md",
    "pipeline_guide/coherent_hybrid.md",
    "pipeline_guide/coherent_boxcar.md",
    "pipeline_guide/performance.md",
]

# -- HTML
html_theme = "sphinx_book_theme"
html_context = {"default_mode": "light"}
html_title = project
html_last_updated_fmt = "%b %d, %Y"
html_theme_options = {
    "repository_url": repo_url,
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
    "path_to_docs": "docs",
    "repository_branch": "main",
    "show_toc_level": 2,
    "header_links_before_dropdown": 4,
    "use_fullscreen_button": True,
    "show_navbar_depth": 2,
    "navigation_with_keys": True,
    "toc_title": "On this page",
    # An empty list keeps the pydata header out: it duplicates the search button
    # and takes the sidebar toggle's click handler.
    "navbar_persistent": [],
    # The lockup already carries the project name, so no text beside it.
    "logo": {
        "image_light": "_static/logo/dmt-logo.svg",
        "image_dark": "_static/logo/dmt-logo-dark.svg",
        "alt_text": "dmt - Dispersion Measure Transform",
    },
}
html_favicon = "_static/logo/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# -- Autodoc
autoclass_content = "class"
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_preserve_defaults = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
}
# Breathe declares the `dmt` namespace once per `doxygenfile` that opens it
# (backend.hpp, candidate.hpp, types.hpp), which Sphinx reports as duplicate
# `cpp:type:: dmt` declarations. The namespace is not a type; nothing is lost.
suppress_warnings = ["duplicate_declaration.cpp"]


# -- Numpydoc
# Class members are rendered by autodoc. Leaving this on duplicates every
# method and emits "duplicate object description" warnings.
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
numpydoc_xref_aliases = {
    "dtype": "numpy.dtype",
    "ArrayLike": "numpy.typing.ArrayLike",
    "NDArray": "numpy.typing.NDArray",
    "uint8": "numpy.uint8",
    "int32": "numpy.int32",
    "float32": "numpy.float32",
    "float64": "numpy.float64",
    "complex64": "numpy.complex64",
    "Path": "pathlib.Path",
    "Iterator": "collections.abc.Iterator",
    "Callable": "collections.abc.Callable",
    "Literal": "typing.Literal",
}
numpydoc_xref_ignore = {
    "of",
    "or",
    "shape",
    "type",
    "optional",
    "scalar",
    "default",
    "array_like",
    "array-like",
}

# MyST & MyST-NB configuration
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
]
myst_heading_anchors = 3
myst_links_external_new_tab = True

# Tutorials 01-07 are MyST notebooks (.md, no stored outputs): the build runs
# them with the installed dmtlib, so the pages always show the current code's
# results. "cache" re-runs a notebook only when its code changes (jupyter-cache,
# in _build/.jupyter_cache). NB_EXECUTION_MODE=off skips them (pages without
# outputs, e.g. without dmtlib built); "force" re-runs them all.
nb_execution_mode = os.environ.get("NB_EXECUTION_MODE", "cache")
# Needs a CUDA GPU (PyTorch, CuPy, Numba), which a docs build doesn't have: it
# stays an .ipynb with outputs stored from a GPU machine and is never executed.
# getting_started/example.ipynb writes the landing-page images in _static/
# (waterfall*.png, dmt*.png): it keeps its stored outputs and is run by hand.
nb_execution_excludepatterns = [
    "tutorials/08_gpu_zero_copy_arrays.ipynb",
    "getting_started/example.ipynb",
]
nb_execution_timeout = 300
nb_execution_raise_on_error = True

# -- Sphinx copybutton
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

# -- Intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}
intersphinx_timeout = 10


def _pybind_overload_prose(lines: list[str]) -> list[str] | None:
    """Pull the hand-written section out of a pybind overload listing.

    Pybind concatenates every overload into one docstring, indents the
    prose, and separates overloads with a bare signature. That is not valid
    reStructuredText (``*`` starts emphasis, and the indented Parameters
    block unindents into the next overload). The prose is what we want
    numpydoc to format; autodoc already renders a signature.
    """
    if not any(line.strip() == "Overloaded function." for line in lines):
        return None
    prose: list[str] = []
    started = False
    for line in lines:
        if line.startswith((" ", "\t")) and line.strip():
            started = True
            prose.append(line)
            continue
        if started and not line.strip():
            prose.append("")
            continue
        if started:
            break
    if not any(line.strip() for line in prose):
        return None
    return textwrap.dedent("\n".join(prose)).splitlines()


def _escape_pybind_emphasis(
    _app: Any,
    _what: str,
    _name: str,
    _obj: Any,
    _options: Any,
    lines: list[str],
) -> None:
    """Make pybind docstrings safe for docutils before numpydoc sees them."""
    prose = _pybind_overload_prose(lines)
    if prose is not None:
        lines[:] = prose
        return
    markers = ("*args", "**kwargs", ", *,")
    for index, line in enumerate(lines):
        if not line.strip():
            lines[index] = ""
        elif any(marker in line for marker in markers):
            lines[index] = line.replace("*", r"\*")


def setup(app: Any) -> dict[str, bool]:
    # Priority below numpydoc (500) so this runs first. Ascending order.
    app.connect("autodoc-process-docstring", _escape_pybind_emphasis, priority=50)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


# -- Doxygen and Breathe
# api/cpp_*.rst expand the Doxygen XML of the public headers. The XML is made
# here, when it is missing or older than the headers. Without Doxygen the site
# still builds, with a warning for each C++ symbol.
DOXYGEN_XML = DOCS_DIR / "_build" / "doxygen" / "xml"
breathe_projects = {"dmt": str(DOXYGEN_XML)}
breathe_default_project = "dmt"
breathe_default_members = ("members", "undoc-members")


def _drop_special_members(xml_dir: Path) -> None:
    """Remove destructors, copies and moves, which say nothing on an API page."""
    for path in (*xml_dir.glob("class*.xml"), *xml_dir.glob("struct*.xml")):
        tree = ElementTree.parse(path)  # noqa: S314 - our own Doxygen output
        changed = False
        for section in tree.iter("sectiondef"):
            for member in section.findall("memberdef"):
                name = member.findtext("name", "")
                args = member.findtext("argsstring", "")
                copy = rf"\((const )?{re.escape(name)} ?&&?\s*\w*\)"
                if name.startswith("~") or name == "operator=" or re.match(copy, args):
                    section.remove(member)
                    changed = True
        if changed:
            tree.write(path, encoding="UTF-8", xml_declaration=True)


def _run_doxygen() -> None:
    index = DOXYGEN_XML / "index.xml"
    headers = (PROJECT_ROOT / "include").rglob("*.hpp")
    sources = [Path(__file__), DOCS_DIR / "Doxyfile", *headers]
    newest = max(path.stat().st_mtime for path in sources)
    if index.is_file() and index.stat().st_mtime >= newest:
        return
    # Doxygen before 1.10 does not create a nested OUTPUT_DIRECTORY.
    DOXYGEN_XML.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["doxygen", "Doxyfile"], cwd=DOCS_DIR, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Warning: Doxygen did not run, no C++ API symbols: {exc}")
        return
    _drop_special_members(DOXYGEN_XML)


_run_doxygen()
