# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import pathlib
import sys
sys.path.insert(0, pathlib.Path(__file__).parents[2].resolve().as_posix())



# -- Project information -----------------------------------------------------

project = 'ulmRBM'
copyright = '2026, Moritz Feuerle (Ulm University)'
author = 'Moritz Feuerle'

# The full version, including alpha/beta/rc tags
release = '0.1'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    # 'sphinx_toolbox.more_autodoc.augment_defaults',
    'sphinx.ext.autodoc',
    # 'sphinx_toolbox.more_autodoc',
    # 'sphinx_autodoc_typehints',    
    'sphinx.ext.autosummary',
    'sphinx.ext.mathjax',
    'sphinx.ext.intersphinx',
    'sphinx.ext.todo',
    'sphinx.ext.inheritance_diagram',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    # 'sphinx_toolbox.collapse',
]

show_authors = False # show code and section authors

autosummary_generate = True  # Turn on sphinx.ext.autosummary

autoclass_content = 'both'  # integrate __init__ doc in class description 

todo_include_todos = False

default_role = 'any'  # `Name` in docstrings becomes a cross-reference link

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "pydata_sphinx_theme"

html_theme_options ={
    'collapse_navigation': True,
    'navigation_depth': 2,
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
# html_static_path = ['_static']


latex_elements = {
    "preamble": r"""
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage[normalem]{ulem}
\usepackage{hyperref}

\newcommand{\R}{\mathbb{R}}
"""
}


autodoc_default_options = {
    'show-inheritance': True,
    'member-order': 'groupwise',
    'undoc-members': True,
}

autodoc_typehints_format = 'short'
autodoc_typehints = 'description'
autodoc_typehints_description_target = 'all'

# Docstrings are written in NumPy style without types: the types come from the type hints of the signatures.
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = True   # :param: fields, to which autodoc adds the types of the signature
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_attr_annotations = False

# -----------------------------------------------------------------------------
# Intersphinx configuration
# -----------------------------------------------------------------------------
intersphinx_mapping = {
    'python': ('https://docs.python.org/dev', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('http://docs.scipy.org/doc/scipy/reference', None),
    'kron': ('https://mfeuerle.github.io/kron/', None),
    'dolfinx': ('https://docs.fenicsproject.org/dolfinx/v0.10.0/python/', None),
    'ufl': ('https://docs.fenicsproject.org/ufl/main', None),  # no versioned inventory online
}


# -----------------------------------------------------------------------------
# NumPy-style Returns sections without a type
# -----------------------------------------------------------------------------
import inspect
import re

_UNDERLINE = re.compile(r'^\s*-{3,}\s*$')


def _untyped_numpy_returns(app, what, name, obj, options, lines):
    """Let NumPy ``Returns``/``Yields`` sections be written without a type.

    Napoleon reads the first line of such a section as the return type. The
    section body is indented below an empty ``:`` entry, so napoleon takes it
    as the description and autodoc adds the type from the signature.
    """
    i = 0
    while i < len(lines) - 1:
        if lines[i].strip() in ('Returns', 'Yields') and _UNDERLINE.match(lines[i + 1]):
            indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
            end = i + 2
            while end < len(lines) and not (
                lines[end].strip() and end + 1 < len(lines) and _UNDERLINE.match(lines[end + 1])
            ):
                end += 1
            body = lines[i + 2:end]
            while body and not body[-1].strip():
                body.pop()
            if body and body[0].strip() != ':':
                lines[i + 2:end] = [indent + ':'] + [
                    '    ' + line if line.strip() else '' for line in body
                ] + ([''] if end < len(lines) else [])
            i = end
        else:
            i += 1


# -----------------------------------------------------------------------------
# Members inherited from built-in types
# -----------------------------------------------------------------------------
def _defining_module(obj):
    """Module of the class that defines the member ``obj``, ``''`` if unknown."""
    obj = getattr(obj, 'fget', obj)
    cls = getattr(obj, '__objclass__', None)
    if cls is not None:
        return cls.__module__
    return getattr(obj, '__module__', '') if inspect.isroutine(obj) else ''


def _skip_builtin_members(app, what, name, obj, skip, options):
    """Skip the members inherited from built-in types and `enum`, e.g. the methods of `int` in an `enum.IntEnum`."""
    if _defining_module(obj) in (None, 'builtins', 'enum'):
        return True
    return None


# -----------------------------------------------------------------------------
# Tree of the public subclasses, used by the class template
# -----------------------------------------------------------------------------
import importlib

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective


def _public_name(cls):
    """Documented name of ``cls``, i.e. without the private modules, ``None`` for a private class or one outside ulmRBM."""
    parts = cls.__module__.split('.')
    if parts[0] != 'ulmRBM' or cls.__name__.startswith('_'):
        return None
    while parts[-1].startswith('_'):
        parts.pop()
    module = '.'.join(parts)
    try:
        public = getattr(importlib.import_module(module), cls.__name__, None)
    except ImportError:
        return None
    return f'{module}.{cls.__name__}' if public is cls else None


def _public_subclasses(cls):
    """The nearest public subclasses of ``cls``, skipping private ones, in definition order."""
    found = {}
    for sub in cls.__subclasses__():
        name = _public_name(sub)
        if name is None:
            found.update(_public_subclasses(sub))
        else:
            found[name] = sub
    return found


def _subclass_lines(cls, indent=''):
    """Nested bullet list of the public subclasses of ``cls``."""
    lines = []
    for name, sub in _public_subclasses(cls).items():
        lines += [f'{indent}- :class:`~{name}`', '']
        lines += _subclass_lines(sub, indent + '  ')
    return lines


class SubclassTree(SphinxDirective):
    """``.. subclass-tree:: module.Class``: rubric "Subclasses" with the tree of the public subclasses, nothing if there are none."""

    required_arguments = 1

    def run(self):
        module, name = self.arguments[0].rsplit('.', 1)
        lines = _subclass_lines(getattr(importlib.import_module(module), name))
        if not lines:
            return []
        node = nodes.container()
        self.state.nested_parse(StringList(['.. rubric:: Subclasses', ''] + lines), self.content_offset, node)
        return node.children


def setup(app):
    app.add_directive('subclass-tree', SubclassTree)
    app.connect('autodoc-skip-member', _skip_builtin_members)
    # priority below napoleon's 500: runs before napoleon parses the docstring
    app.connect('autodoc-process-docstring', _untyped_numpy_returns, priority=400)
