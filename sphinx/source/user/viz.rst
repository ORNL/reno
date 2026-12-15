Visualizations
##############


Diagrams
========


Stock and flow diagrams are a useful way to visually check that component references are
set up as expected, with corresponding lines between flow, variables, and stock
based on what other equations they're used in. The basic method for generating a
stock and flow diagram is the :py:func:`model.graph() <reno.model.Model.graph>`
function, which as shown on the getting started page might look something like
this:

.. figure:: ../_static/tub_sf_diagram.png
   :align: center


Highly complex stock and flow diagrams with lots of components can be challenging to interpret
when everything is rendered. The ``graph`` function has a variety of parameters
to control what references get included in the final output, prioritized by the
following:

1. Individually listed references included in either ``show`` or ``hide`` lists.
2. Group names passed to ``show_groups``/``hide_groups`` lists.
3. Bulk component flags with ``vars`` (``True`` by default, displaying all
   variables) and ``metrics`` (``False`` by default, hiding any metric
   components.)

Note that in all show/hide groupings, hide takes precedence over show.

For example, if a model has dozens of variables, and only one group of them
should be shown except for one specific variable in that group, one could
combine all three of the ``vars``, ``show_groups``, and ``hide`` like so:

.. code-block:: python

    graph = my_model.graph(
        vars=False,
        show_groups=["variable_group_of_interest"],
        hide=[my_model.hide_this_variable_in_group_of_interest],
    )

Highly linear models that don't have many branches or cycles can be oriented
left-to-right instead of top-down by passing ``lr=True``.


Sparklines
----------

Mini "sparkline" plots can be added to the sides of various component types
within the stock and flow diagrams to quickly get an overview of component values
in the context of where they sit in the overall system. Which components get
sparklines is controlled by the ``*_sparklines`` flags (``var_sparklines``,
``flow_sparklines``, ``stock_sparklines``, and ``metric_sparklines``), or
individual references can be listed in ``sparklines``.

Running with ``stock_sparklines=True`` will add a sparkline plot to every stock in the
system:

.. figure:: ../_static/tub_w_sparklines.png
   :align: center

``flow_sparklines=True`` will further add plots for every flow:

.. figure:: ../_static/tub_sparkall.png
   :align: center

Variables that have probability distributions with them will render as
histograms/density plots if static, or collections of timeseries if dynamic,
included with ``var_sparklines``:

.. figure:: ../_static/tub_all_sparks.png
   :align: center

By default, the sparkline plots will be based on the last simulation run that
completed. To use specific runs or render multiple runs at the same time, pass
the traces to the ``traces`` array parameter.

Groups/Color groups
-------------------

Every tracked reference optionally has both a :py:attr:`group
<reno.components.TrackedReference.group>` and :py:attr:`cgroup
<reno.components.TrackedReference.cgroup>` attribute, which influences how they
appear in the diagrams. The ``group`` attribute is used to encourage graphviz to
visually tighten up/keep elements within the same group closer to each other.
This is primarily done by straightening and shortening any connections between
elements of a group where possible.

In this example, suppose a variable applies to two different flows:

.. code-block:: python

    import reno as r

    m = r.Model()
    with m:
        s1 = r.Stock()
        v1 = r.Variable()
        f1, f2 = r.Flow(v1), r.Flow(v1)
        f1 >> s1 >> f2

The stock/flow diagram looks like this:

.. figure:: ../_static/non_grouped_diagram.png
    :align: center

If we assign the same group name to the variable and the second flow, it
straightens out the connection between ``v1`` and ``f2``:

.. code-block:: python

    import reno as r

    m = r.Model()
    with m:
        s1 = r.Stock()
        v1 = r.Variable(group="test")
        f1, f2 = r.Flow(v1), r.Flow(v1, group="test")
        f1 >> s1 >> f2

.. figure:: ../_static/grouped_diagram.png
    :align: center

``cgroup`` is a "color group" attribute intended to make it easier to change
colors of specific sets of references in the diagram without influencing layout.

Either groups or color groups can be colored from a :py:func:`model.graph() <reno.model.Model.graph>` call with the ``group_colors`` attribute:

.. code-block:: python

    m.graph(group_colors={"test":"#4499AA"})


.. figure:: ../_static/colored_diagram.png
    :align: center


Settings can be defined on models to hide specific groups or set default
colors for designated groups, making them potentially easier to interpret
when given to someone else.

These settings can also be specified manually on a :py:func:`model.graph() <reno.model.Model.graph>` call with the ``hide_groups``, ``show_groups`` (to override a model's ``default_hide_groups`` setting), and ``group_colors``.

Get a list of the groups/cgroups on a model with the :py:attr:`groups
<reno.model.Model.groups>` property.

Universe
--------

To limit diagram rendering to only a specific set of components (beyond just
hiding certain variables), directly pass a list of tracked references to include
in the diagram to the ``universe`` parameter. This is useful if a very large
system has multiple "areas" and you want to individually render each area
separately.

Latex
=====

As shown on the getting started page, an interactive latex output listing all
component equations can be generated with the :py:func:`model.latex()
<reno.model.Model.latex>` function:

.. figure:: ../_static/tub_latex_example.png
   :align: center


The latex view can also be useful for debugging systems by passing a ``t``
parameter - this will include the values of every reference at the specified
timestep:


.. code-block:: python

    tub.latex(t=5, hl=tub.faucet_off_time)

.. figure:: ../_static/tub_latex_t_example.png
   :align: center


This can be taken one step further by including ``debug_ops=True``, which will
additionally use under braces to show the evaluated output at every single
operation:

.. code-block:: python

    tub.latex(t=5, debug_ops=True)

.. figure:: ../_static/tub_latex_t_debug_ops_example.png
   :align: center


Note that you can selectively render only a specific set of reference equations
by passing a list of strings and/or component references with the ``ref_list``
parameter:

.. code-block:: python

    tub.latex(t=5, ref_list=["faucet", tub.drain])

.. figure:: ../_static/tub_latex_ref_list_example.png
   :align: center


Passing the parameter ``interactive=True`` to the ``latex()`` function will
create an interactive Panel widget, where clicking on any equation will
automatically highlight all other equations where that component is used.


Plots
=====


Multi-trace plots
-----------------

The :py:func:`reno.viz.plot_trace_refs` function allows comparing specified
components across multiple different simulation runs.

.. code-block:: python

    trace1 = predator_prey(
        rabbit_growth_rate=0.07,
        rabbit_death_rate=0.0001,
        fox_death_rate=0.01,
        fox_growth_rate=1e-05,
        rabbits_0=200.0,
        foxes_0=700.0,
        steps=2000
    )
    trace2 = predator_prey(
        rabbit_growth_rate=0.071,
        rabbit_death_rate=0.0001,
        fox_death_rate=0.012,
        fox_growth_rate=1e-05,
        rabbits_0=200.0,
        foxes_0=700.0,
        steps=2000
    )
    reno.plot_trace_refs(
        predator_prey,
        {"run1": trace1, "run2": trace2},
        ref_list=["foxes", predator_prey.rabbits]
    )

.. figure:: ../_static/foxes_rabbits_separate.png
   :align: center

Single axis plots
-----------------

A common figure type used for system dynamics models compares multiple
components on the same plot axes. The logic for labelling the axes is a bit
tricky, so :py:func:`reno.viz.plot_refs_single_axis` handles it for you:

(Note this can only handle rendering from one trace/simulation run at a time.)

.. code-block:: python

    reno.plot_refs_single_axis(trace1, [predator_prey.foxes, predator_prey.rabbits])

.. figure:: ../_static/foxes_rabbits_single_axis.png
   :align: center
