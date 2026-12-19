"""Configures the fudec documentation build."""

from typing import override

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.ext.autosummary import Autosummary

project = "fudec"
author = "Hiroyuki Deguchi"

extensions = [
    "myst_parser",
    "sphinx.ext.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_design",
]

exclude_patterns = [
    "_api/modules.rst",
    "_build",
]

apidoc_modules = [
    {
        "path": "../src/fudec",
        "destination": "_api",
        "exclude_patterns": ["**/*_test.py", "**/conftest.py"],
        "separate_modules": True,
        "module_first": True,
        "max_depth": 1,
        "automodule_options": {"members", "show-inheritance", "undoc-members"},
    },
]

autodoc_member_order = "bysource"
autodoc_typehints_format = "short"
autosummary_generate = False
default_role = "literal"
napoleon_use_ivar = True

html_theme = "sphinx_book_theme"
html_title = project
html_theme_options = {"use_download_button": False}
html_static_path = ["_static"]
html_css_files = ["recipes.css"]


class AutosummaryWithReferences(Autosummary):
    """Adds a reference column to an autosummary table."""

    @override
    def get_table(
        self, items: list[tuple[str, str | None, str, str]]
    ) -> list[nodes.Node]:
        """Builds an autosummary table with a reference column.

        Args:
            items (list[tuple[str, str | None, str, str]]): Autosummary rows
                containing display names, signatures, summaries, and import paths.

        Returns:
            list[nodes.Node]: The table and its column layout.
        """
        references: dict[str, tuple[str, str]] = {}
        # Autosummary uses the first token as the import path. A row can
        # optionally follow it with a reference written as "Label <URL>".
        for line in self.content:
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                name, reference = parts
                label, url = reference.removesuffix(">").rsplit(" <", 1)
                references[name.removeprefix("~")] = (label, url)

        table_spec, table = super().get_table(items)
        table_spec["spec"] = r"\X{1}{4}\X{2}{4}\X{1}{4}"
        group = next(table.findall(nodes.tgroup))
        body = next(group.findall(nodes.tbody))
        group["cols"] = 3
        group[:2] = [nodes.colspec("", colwidth=width) for width in (25, 50, 25)]
        header = nodes.row()
        for title in ("Class", "Description", "Reference"):
            header += nodes.entry("", nodes.paragraph("", title))
        group.insert(3, nodes.thead("", header))

        for row, (_, _, _, name) in zip(body.children, items, strict=True):
            cell = nodes.paragraph()
            reference = references.get(name)
            if reference is not None:
                label, url = reference
                cell += nodes.reference("", label, refuri=url)
            row += nodes.entry("", cell)

        return [table_spec, table]


def setup(app: Sphinx) -> None:
    """Registers the implementation table directive.

    Args:
        app (Sphinx): Application building the documentation.
    """
    app.add_directive("autosummary-with-references", AutosummaryWithReferences)
