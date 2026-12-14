"""Custom panel component to wrap a jupyter latex widget with the ability
to click on equation lines to highlight everywhere else that equation
is used.
"""

import panel as pn
import param


class InteractiveLatex(pn.custom.JSComponent):
    objects = pn.custom.Children()
    clicked_row = param.Integer()
    latex_rows = param.List()

    _esm = """
    export function render({ model }) {
        const container = document.createElement("div");

        for (let i = 0; i < model.get_child("objects").length; i++) {
            const row = document.createElement("div");
            if (i in model.latex_rows) {
                row.addEventListener("mouseup", (e) => {
                    let found_row = model.latex_rows.indexOf(i);
                    model.clicked_row = found_row;
                    console.log("Setting to " + found_row.toString() + " " + i.toString());
                });
            }
            row.append(model.get_child("objects")[i]);
            container.append(row);
        }

        return container
    }
    """

    def __init__(self, *args, **kwargs):
        pn.extension("katex")
        super().__init__(*args, **kwargs)
