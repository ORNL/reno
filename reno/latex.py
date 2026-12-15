"""Helper functions for latex strings and latex visualizations."""

from __future__ import annotations

from typing import Any

import numpy as np
import panel as pn
import param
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

    (This handles adding a highlight color if it's a selected reference.)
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
    show_docs: bool = True,
    debug_ops: bool = False,
) -> list[str]:
    r"""Returns a list of latex strings, one for each ref in the ref list.

    Note that the strings do _not_ include the '$\\begin{align*}' or
    corresponding end, leaving it up to the caller to format the resulting
    strings however necessary. (Note that the align* is
    expected _somewhere_ because of the indentation for docstrings).

    This is the main latex construction function used by both model latex
    widgets.

    Args:
        ref_list (list[reno.components.Reference]): The collection of components
            to build the equations for.
        hl_name (str): The name of the component to highlight in all equations, or
            ``None`` for no highlight.
        t (int): The timestep to show debug values for. Setting this to a non-None
            value activates debug mode, leave ``None`` for normal.
        sample (int): Which sample run of a previous simulation to show values for
            when in debug mode.
        debug_ops (bool): Whether to show the debug output of each individual
            operation.
        show_docs (bool): Whether to include the docstrings of components below their
            equations.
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
    """A non-interactive jupyter widget that displays all of the latex equations of a
    model.

    Example:
        >>> ModelLatex(my_model).widget

        >>> ModelLatex(my_model, t=3, sample=0, debug_ops=True).widget
    """

    def __init__(
        self,
        model: reno.Model,
        ref_list: list[str | reno.components.Reference] = None,
        t: int = None,
        sample: int = 0,
        show_docs: bool = True,
        debug_ops: bool = False,
    ):
        """Create ModelLatexIPythonWidget instance.

        Args:
            model (reno.Model): The system dynamics model to get the equations for.
            show_docs (bool): Whether to display docstrings below each equation.
            t (int): The timestep to show debug values for. Setting this to a non-None
                value activates debug mode, leave ``None`` for normal.
            sample (int): Which sample run of a previous simulation to show values for
                when in debug mode.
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
        self.debug = t is not None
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


class InteractiveModelLatex(pn.custom.JSComponent):
    """An interactive panel widget that displays all the latex equations of a
    model, and highlights all uses of a component in other equations when clicked
    on.
    """

    objects = pn.custom.Children()
    clicked_row = param.Integer()
    latex_rows = param.List()

    # these may not need to be params, leaving for now as we may eventually
    # want to trigger event handlers to refresh on these. (For now requires
    # manually calling build_latex_objs)
    t = param.Integer(0)
    sample = param.Integer(0)
    debug = param.Boolean(False)
    debug_ops = param.Boolean(False)
    show_docs = param.Boolean(True)
    hl_name = param.String()

    _stylesheets = [  # noqa: RUF012
        """
        div {
            margin: 0 !important;
        }

        div > span, div > span > span.katex-display {
            margin: 0 !important;
        }
        """
    ]

    _esm = """
    export function render({ model }) {
        const container = document.createElement("div");

        for (let i = 0; i < model.get_child("objects").length; i++) {
            let row = document.createElement("div");
            if (i in model.latex_rows) {
                row.addEventListener("mouseup", (e) => {
                    let found_row = model.latex_rows.indexOf(i);
                    model.send_msg({"event": "row_click", "data": found_row});
                });
            }
            row.append(model.get_child("objects")[i]);
            container.append(row);
        }

        return container
    }
    """

    def __init__(
        self,
        model: reno.Model,
        ref_list: list[str | reno.components.Reference] = None,
        **kwargs: dict,
    ):
        """Create InteractiveModelLatex instance.

        Args:
            model (reno.Model): The system dynamics model to get the equations for.
            ref_list (list[str | reno.components.Reference]): Limit the displayed
                equations to only the specified references/component names.
            kwargs (dict): Remainder of arguments to pass along to panel widget
                constructor.
        """
        pn.extension("katex")
        super().__init__(**kwargs)
        self.model = model
        if ref_list is None:
            ref_list = (
                self.model.all_vars()
                + self.model.all_flows()
                + self.model.all_stocks()
                + self.model.metrics
            )
        self.ref_list = ref_list
        self.build_latex_objs()

    def build_latex_objs(self) -> None:
        """Refresh the view/fill it with a panel latex pane for each individual
        reference. This is to eventually support potential for annotations or
        graphs in-between rows.
        """
        ref_list = [
            getattr(self.model, ref) if isinstance(ref, str) else ref
            for ref in self.ref_list
        ]

        t = self.t
        if not self.debug:
            t = None

        latex_strs = latex_str_with_highlight(
            ref_list=ref_list,
            hl_name=self.hl_name,
            t=t,
            sample=self.sample,
            debug_ops=self.debug_ops,
            show_docs=self.show_docs,
        )

        # note that katex doesn't support align* in math mode, hence the $$
        # instead of the $ ($$ is called display mode, who knew, not me)
        latex_objs = [
            pn.pane.LaTeX(
                f"$$\\begin{{align*}}\n{obj}\\end{{align*}}$$",
                styles={"font-size": "11pt"},
                stylesheets=self._stylesheets,
            )
            for obj in latex_strs
        ]
        self.latex_rows = list(range(len(latex_objs)))
        self.objects = latex_objs

    def _handle_msg(self, msg: Any) -> None:
        if msg["event"] == "row_click":
            self.clicked_row = msg["data"]
            hl_ref = self.ref_list[self.clicked_row]
            self.hl_name = hl_ref.qual_name()
            self.build_latex_objs()
