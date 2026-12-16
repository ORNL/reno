"""Tests for the latex functions and widgets"""

import pytest


import reno as r


@pytest.mark.parametrize(
    "kwargs",
    [
        (dict()),
        (dict(interactive=True)),
        (dict(hl="rabbit_growth_rate")),
        (dict(hl="rabbit_growth_rate", interactive=True)),
        (dict(hl="rabbit_growth_rate", t=1)),
        (dict(hl="rabbit_growth_rate", t=1, interactive=True)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, interactive=True)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, raw_str=True)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, debug_ops=True)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, debug_ops=True, interactive=True)),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, debug_ops=True, ref_list=["rabbit_growth_rate", "rabbit_death_rate"])),
        (dict(hl="rabbit_growth_rate", t=1, sample=1, debug_ops=True, ref_list=["rabbit_growth_rate", "rabbit_death_rate"], interactive=True)),
    ]
)
def test_latex_widgets_no_crash(predator_prey, kwargs):
    """Any combination of the parameters to a model's latex function shouldn't crash."""

    predator_prey(n=2)
    predator_prey.latex(**kwargs)
