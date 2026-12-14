"""Helper functions for latex strings and latex visualizations."""

from __future__ import annotations

import numpy as np

import reno

# these are the default colors to use when rendering 'selected'
# references in latex. Might want to change in disgusting lightmode contexts
DOC_HIGHLIGHT_COLOR = "teal"
EQ_HIGHLIGHT_COLOR = "cyan"
VAL_COLOR = "lime"


def esc_latex(text: str) -> str:
    r"""Escape any latex special characters of the string so it can be rendered
    correctly inside of a \text block.
    """
    return text.replace("_", "\\_").replace("%", "\\%")


def latex_name(name: str, cmd: str = "text") -> str:
    """Wrap a reference name in a latex string, correctly escaping anything as
    necessary.

    It will _not_ escape if there's a '$', indicating 'yes use mathmode' like in latex.
    This allows reference labels like `"$x_3$"`

    Example:
        >>> latex_name("testing")
        "\\text{testing}"

        >>> latex_name("x_3", "texttt")
        "\\texttt{x\\_3}"
    """  # noqa: D301
    if "$" in name:
        return f"\\{cmd}{{{name}}}"
    escaped_name = name.replace("_", "\\_")
    return f"\\{cmd}{{{escaped_name}}}"


def latex_debug_output(
    eq_part: reno.components.EquationPart,
    latex_str: str,
    color: str = None,
    style: str = "underset",
    **kwargs: dict,
) -> str:
    """Show the evaluated output of the equation part in brackets after the name.

    Style: "beside", "underset", "underbrace"
    """
    t = kwargs["t"]
    sample = kwargs["sample"]
    out_value = eq_part.eval(t)
    if isinstance(out_value, (list, np.ndarray)):
        if isinstance(out_value, np.ndarray) and out_value.shape == ():
            pass
        else:
            out_value = out_value[sample]
    # handle multidim case, for now just use first
    if isinstance(out_value, np.ndarray) and out_value.shape != ():
        out_value = out_value[0]

    if color is None:
        color = VAL_COLOR

    value_latex_str = ""
    value_latex_str += "{\\color{grey}\\{}{\\color{" + color + "}"
    if isinstance(out_value, (int, np.int_, bool, np.bool_)):
        value_latex_str += str(out_value)
    else:
        value_latex_str += f"{out_value:.2f}"
    value_latex_str += "}{\\color{grey}\\}}"
    if style == "beside":
        return latex_str + value_latex_str
    elif style == "underset":
        return "\\underset{" + value_latex_str + "}{" + latex_str + "}"
    elif style == "underbrace":
        return "\\underbrace{" + latex_str + "}_{" + value_latex_str + "}"


def latex_eqline_wrap_doc(doc_text: str, highlight: bool = False) -> str:
    """Wrap a docstring in an appropriate latex block for an equation set display.

    (This handles adding a highlight color if it's a selected reference.)
    """
    string = "& \\mkern36mu "
    if highlight:
        string += "{\\color{" + DOC_HIGHLIGHT_COLOR + "} \\text{" + doc_text + "}}"
    else:
        string += "{\\color{grey} \\text{" + doc_text + "}}"
    string += " \\\\\n"
    return string


def latex_eqline_wrap_doc_multiline(
    doc_text: str, highlight: bool = False, max_line_chars: int = 100
) -> str:
    """Wrap a docstring in an appropriate latex block for an equation set display,
    wrapping lines based on a maximum line length as needed.
    """
    # lines = doc_text
    lines = []
    i = 0
    j = 0
    while j < len(doc_text):
        j = i + max_line_chars
        if j < len(doc_text):
            j = doc_text[:j].rfind(" ")
        lines.append(doc_text[i:j])
        i = j
    return "".join([latex_eqline_wrap_doc(line, highlight) for line in lines])


def latex_eqline_wrap(eq_text: str, highlight: bool = False) -> str:
    """Wrap an equation in an appropriate latex block for an equation set display.

    (This handles adding a highlight color if it's a selected reference.)
    """
    string = "& "
    if highlight:
        string += "{\\color{" + EQ_HIGHLIGHT_COLOR + "} " + eq_text + "}"
    else:
        string += eq_text
    string += " \\\\\n"
    return string


def range_eq_latex(
    min_eq: reno.components.EquationPart,
    max_eq: reno.components.EquationPart,
    **kwargs: dict,
) -> str:
    """Get the latex string for displaying the combined min/max range of a reference."""
    if min_eq is None and max_eq is None:
        return ""

    range_eq = "\\mkern18mu \\in"

    if min_eq is None:  # noqa: SIM108
        min_text = "(-\\infty,"
    else:
        min_text = "[" + min_eq.latex(**kwargs) + ","

    if max_eq is None:  # noqa: SIM108
        max_text = "\\infty)"
    else:
        max_text = max_eq.latex(**kwargs) + "]"

    return range_eq + min_text + max_text
