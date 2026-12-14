"""Helper functions for latex strings and latex visualizations."""

from __future__ import annotations

import numpy as np
from IPython.display import Latex

import reno

# these are the default colors to use when rendering 'selected'
# references in latex. Might want to change in disgusting lightmode contexts
DOC_HIGHLIGHT_COLOR = "teal"
EQ_HIGHLIGHT_COLOR = "cyan"
VAL_COLOR = "lime"
DEBUG_OP_VAL_COLOR = "orange"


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


def latex_str_with_highlight(  # noqa: C901
    ref_list: list[reno.components.Reference],
    hl_name: str = None,
    t: int = None,
    sample: int = 0,
    debug_ops: bool = False,
    show_docs: bool = True,
) -> list[str]:
    r"""Returns a list of latex strings, one for each ref in the ref list.

    Note that the strings do _not_ include the '$\\begin{align*}' or
    corresponding end, leaving it up to the caller to format the resulting
    strings however necessary. (Note that the align* is
    expected _somewhere_ because of the indentation for docstrings).
    """
    debug = t is not None
    kwargs = {}
    if hl_name is not None:
        kwargs["hl"] = hl_name
    if debug:
        kwargs["t"] = t
        kwargs["sample"] = sample
    if debug_ops:
        kwargs["debug_ops"] = True

    latex_strs = []
    for ref in ref_list:
        if hasattr(ref, "implicit") and ref.implicit:
            continue

        ref_latex_str = ""

        highlight = ref.qual_name() == hl_name
        if isinstance(ref, reno.components.Stock):
            # stocks have to be handled differently because they have
            # multiple equations
            if debug:
                equation_str = ref.debug_equation(**kwargs)
                ref_latex_str += latex_eqline_wrap(equation_str, highlight)
            else:
                for equation in ref.equations(**kwargs):
                    ref_latex_str += latex_eqline_wrap(equation, highlight)

            if ref.doc is not None and show_docs:
                ref_latex_str += latex_eqline_wrap_doc_multiline(
                    esc_latex(ref.name) + ": " + esc_latex(ref.doc),
                    highlight,
                )
        else:
            if debug:
                equation_str = ref.debug_equation(**kwargs)
            else:
                equation_str = ref.equation(**kwargs)

            ref_latex_str += latex_eqline_wrap(equation_str, highlight)
            if ref.doc is not None and show_docs:
                ref_latex_str += latex_eqline_wrap_doc_multiline(
                    esc_latex(ref.doc), highlight
                )

        latex_strs.append(ref_latex_str)
    return latex_strs


class ModelLatexIPythonWidget:
    """A non-interactive jupyter widget that displays all of the latex equations of a model.

    Use with `debug=True` to display all of the values in the equation at a particular
    timestep and sample.

    Example:
        >>> ModelLatex(my_model).widget

        >>> ModelLatex(my_model, t=3, sample=0, debug=True).widget
    """

    def __init__(
        self,
        model: reno.Model,
        show_docs: bool = False,
        t: int = None,
        sample: int = 0,
        debug: bool = False,
        ref_list: list[str | reno.components.Reference] = None,
        debug_ops: bool = False,
    ):
        """Create ModelLatex instance.

        Args:
            model (reno.Model): The system dynamics model to get the equations for.
            show_docs (bool): Whether to display docstrings below each equation.
            t (int): Only used when `debug` is `True`, refers to the timestep to use for
                displaying the current values within each equation.
            sample (int): Only used when `debug` is `True`, refers to which sample to
                use for displaying the current values within each equation.
            debug (bool): If true, display the value of every reference at the specified
                `t` and `sample`.
            ref_list (list[str | reno.components.Reference]): Limit the displayed
                equations to only the specified references/component names.
            debug_ops (bool): If true, display the value of every individual operation
                at specified `t` and `sample`.
        """
        self.model = model
        self.widget = Latex()
        """This is the actual displayable object, use this to "view" the equations."""

        self.ref_list = ref_list
        if self.ref_list is None:
            self.ref_list = (
                self.model.all_vars()
                + self.model.all_flows()
                + self.model.all_stocks()
                + self.model.metrics
            )

        self.show_docs = show_docs
        self.debug = debug
        self.debug_ops = debug_ops
        self.t = t
        self.sample = sample

        self.widget.data = self.build_latex_str()

    def build_latex_str(self, hl_name: str = None) -> str:
        """Construct the latex string with highlighting for the specified name."""
        # TODO: rename function

        string = "$\n\\begin{align*}\n"

        # fix any entries in ref_list to be the actual references
        ref_list = [
            getattr(self.model, ref) if isinstance(ref, str) else ref
            for ref in self.ref_list
        ]

        string += "".join(
            latex_str_with_highlight(
                ref_list=ref_list,
                hl_name=hl_name,
                t=self.t,
                sample=self.sample,
                debug_ops=self.debug_ops,
                show_docs=self.show_docs,
            )
        )

        string += "\\end{align*}$"
        return string
