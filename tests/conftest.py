import os
import shutil

import pytest

import reno as r


@pytest.fixture
def data_file_loc():
    filepath = "tests/data"
    # remove the filepath if error occurred on cleanup from previous run
    shutil.rmtree(filepath, ignore_errors=True)

    # setup
    os.makedirs(filepath, exist_ok=True)

    yield filepath

    # teardown
    shutil.rmtree(filepath, ignore_errors=True)


@pytest.fixture
def predator_prey():
    from reno.examples import lotka_volterra
    return lotka_volterra.predator_prey


@pytest.fixture
def tub_model():
    t = r.TimeRef()

    m = r.Model("tub", steps=50, doc="A simple model of water filling a tub.")
    m.faucet_shutoff_time = r.Variable(15, doc="Timestep at which to stop filling tub.")
    m.faucet_volume = r.Variable(5, doc="Rate of flow of the tub faucet.")

    m.water_level = r.Stock(doc="Amount of water in tub basin.")

    m.faucet = r.Flow(
        r.piecewise(
            [m.faucet_volume, 0],
            [t < m.faucet_shutoff_time, t >= m.faucet_shutoff_time],
        )
    )

    m.drain = r.Flow(r.sin(t) + 2, min=0, max=m.water_level)

    m.water_level += m.faucet
    m.water_level -= m.drain

    m.final_water_level = r.Metric(r.index(m.water_level.timeseries, -1))

    return m


@pytest.fixture
def tub_multimodel(tub_model):
    plumbing = r.Model("plumbing")
    plumbing.intake = r.Flow()
    plumbing.water_usage = r.Stock()

    plumbing.loss_multiplier = r.Variable(1.2)
    plumbing.loss = r.Variable(plumbing.loss_multiplier * 2.0)

    plumbing.water_usage += plumbing.intake
    plumbing.water_usage += plumbing.loss

    whole_system = r.Model("combined")
    whole_system.tub = tub_model
    whole_system.after_drain = plumbing
    whole_system.after_drain.intake.eq = whole_system.tub.drain

    return whole_system


@pytest.fixture
def multidim_model():
    t = r.TimeRef()
    m = r.Model()
    m.v1 = r.Flow(r.Categorical([0.25, 0.25, 0.25, 0.25]), dim=4)
    m.v2 = r.Flow(5)
    m.v3 = r.Variable(m.v1 + 10 + t, dim=4)
    m.v4 = r.Variable(r.Categorical([0.25, 0.25, 0.25, 0.25]), dim=6)

    m.s = r.Stock(dim=4)
    m.s += m.v1
    m.s += m.v2

    return m


@pytest.fixture
def multidim_model_determ():
    t = r.TimeRef()
    m = r.Model()
    m.v1 = r.Flow([0.25, 0.35, 0.45, 0.55], dim=4)
    m.v2 = r.Flow(5)
    m.v3 = r.Variable(m.v1 + 10 + t, dim=4)

    m.s = r.Stock(dim=4)
    m.s += m.v1
    m.s += m.v2

    return m


@pytest.fixture
def multidim_model_determ_implicit():
    t = r.TimeRef()
    m = r.Model()
    m.v1 = r.Flow([0.25, 0.35, 0.45, 0.55])
    m.v2 = r.Flow(5)
    m.v3 = r.Variable(m.v1 + 10 + t)

    m.s = r.Stock()
    m.s += m.v1
    m.s += m.v2

    return m
