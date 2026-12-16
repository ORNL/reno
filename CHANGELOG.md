# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [0.17.0] - 2026-12-15

### Added

* A `.t` property on `Model` to get a `TimeRef` instance. This removes the need
  to separately define an instance beforehand


### Changed

* The previous `Piecewise` component was moved to a `piecewise` op. A
  deprecation warning remains for use of the `Piecewise` component for the next
  couple versions
* `model.latex()` to output an IPywidget by default, with an optional
  `interactive=True` flag to output an interactive Panel widget instead
* Moved explorer and related code into a `server` submodule

### Fixed

* Scan signature deprecation warning from PyMC
* Numpy eval of `DiscreteUniform` op not matching PyMC's
* Incorrectly escaped docstrings in `.latex()` output, as well as multi-line output
* `plot_refs` plotting incorrectly since serial sampling was introduced


### Removed

* `ipyvuetify` dependency. The interactive latex component is now implemented
  via a Panel custom component





## [0.16.0] - 2026-11-15

### Added

* Triangular distribution

### Fixed

* Absolute value op with incorrect init signature
* Lack of shape caching causing performance issues for complex models
* Stack op incorrectly handling non-static values




## [0.15.3] - 2026-10-15

### Added

* Missing examples module from published package




## [0.15.2] - 2026-10-15

### Fixed

* Retrieving a dataset after a model simulation through `dataset()`




## [0.15.1] - 2026-10-14

### Fixed

* Explorer UI using outdated pymc custom progress bar code
* Explorer UI incorrectly initializing observables during posterior run




## [0.15.0] - 2026-09-23

### Added

* Optional data dimension parameter to all distribution ops, can now produce
  vectors per timestep from a distribution
* Support to `Observation` for any defined distribution as the likelihood,
  rather than only the default
* `data` parameter to a model's `.pymc()` function, allowing easier simultaneous
  configuration of free variables and observed values from a dataframe, see [the
  Bayesian inference
docs](https://ornl.github.io/reno/stable/user/bayes.html#observations-and-config-via-data)
  for more information
* Equation parts that take defined values (e.g. variables, distributions, etc.)
  now support pandas series


### Changed

* Default parameter ordering of an ``Observation`` to match default Normal
  distribution, see the [migration guide](https://ornl.github.io/reno/stable/user/migration_guide.html)
* Samples in a multi-sample simulation are now run in series rather than in
  parallel. This is to reduce complexity of many of the numpy operations and fix
  some of the inconsistencies in implementation between the pytensor and numpy
  sides. As a result, many internal functions no longer have a `n` param, and
  component `.value` attributes only reflect a single sample's data at a time.


### Fixed

* Plots of components with data dimension not plotting correctly



## [0.14.2] - 2026-09-11

### Added

* Component `cgroup` and model group handling variables in output JSON

### Fixed

* Parser incorrectly handling references within distributions
* String outputs of scalars of numpy arrays not including commas, breaking parsing




## [0.14.1] - 2026-09-02

### Fixed

* `sampling_kwargs` not passing through to `sample_prior_predictive` calls




## [0.14.0] - 2026-07-08

### Changed

* PyMC dependency to version >=6. (Biggest relevant change is output traces from
  PyMC are `xarray.DataTree` objects now.)
* Minimum Python version of 3.12 (necessary to support newer arviz versions)

### Fixed

* Significantly improved `.pymc()` performance on models with lots of variables,
  based on workaround in https://github.com/pymc-devs/pymc/issues/8347




## [0.13.0] - 2026-06-29

### Changed

* Stock and flow diagram handling now uses much cleaner OOP approach
* `Model.graph` now returns a reno graph object, which can be reconfigured on
  the fly
* Stock and flow diagrams optionally include metrics now
* Diagram component inclusion/exclusion has much more fine-grained controls (via
`hide`/`show`, `hide_groups`/`show_groups`)
* Sparklines can be individually turned on per component type or for
  individually specified components




## [0.12.2] - 2026-06-03

### Fixed

* Models with static metrics breaking when adding to XArray dataset




## [0.12.1] - 2026-04-20

Code cleaning and documentation updates.




## [0.12.0] - 2026-03-13

### Added

* `pow` operation (overloads `**`)
* `ifelse` operation (for simpler piecewise cases)
* Ability to specify list of references to display latex equations for (instead
  of always showing the entire system)
* Cleaner latex debug views (component values now render underneath as a latex
  `\underset`)
* Excessive debug_ops mode to latex function, which renders the value of every
  single operation underneath via latex `\underbrace`

### Changed

* Operation classes should now implement `op_latex` instead of `latex`

### Fixed

* Raw boolean scalar values not handled correctly in pymc translation




## [0.11.0] - 2026-03-05

### Added

* `reno` CLI to run the explorer UI server

### Changed

* "Session" in explorer UI to "Workspace" to avoid confusion with actual web
  sessions
* Pinned dependencies, newer pytensor works with python 3.14 and newest
  panel/bokeh combo currently not working

### Fixed

* Assignment ops and scalar text unnecessarily cluttering up various places of
  explorer UI




## [0.10.0] - 2026-02-18

### Added

* Example models directly within the package, see `reno.examples` module
* Active session switching within the explorer
* Sample smc progress bar to explorer
* Ability to remove pane in explorer
* A configuration dataframe pane for explorer

### Fixed

* Any error within the explorer crashing entire server process
* Init refs in saved models breaking explorer
* Error when parsing `repeated_pulse`, incorrectly added additional sub equation
  part
* Issue with json decode of invalid data not correctly throwing a syntax error
  during parsing
* Missing sub equation parts breaking implicit timerefs (repeated_pulse didn't
  work if no other time ref used)
* Parsing full ops from explorer inputs not working




## [0.9.0] - 2026-02-09

### Added

* `nonzero` op (mimics numpy's `nonzero` or `where` with only a condition)
* `diff` op (mimics numpy's `diff`)
* `nanindex` op to support negative indices in ragged/NaN padded arrays
* Implicit metrics when raw equations are added as observations

### Changed

* Several numpy operations to use their `nan` equivalent (to support "ragged"
  (in our case `NaN` padded) arrays output from `nonzero`)

### Fixed

* `dtype` not applying correctly on static non-dim values
* `index` op not correctly working when each sample is indexed differently




## [0.8.1] - 2026-01-14

### Added

* `mean` series operation

### Fixed

* Diagrams breaking on certain TrackedReferences not including cgroup/group
* `Index` op not evaluating index equation




## [0.8.0] - 2025-12-18

### Added

* `raw_str` parameter to `.latex()` calls to allow getting the output latex as a
  string rather than an interactive widget

### Fixed

* Incorrect diagram edge colors in dark mode
* Recursive parsing not working for non-prefix-notation parser
* Minor latex issues (some names not escaping correctly, missing sub equation
    part latex calls)
* Incorrect boolean parsing
* Free refs list not handling implicit components correctly
* `orient_timeseries` breaking parsing when no timeref included in the model by
    default
* `index` operation breaking on 1D arrays
* interactive_latex.vue not being included in package resources correctly
* A `compile_kwargs` bug when running with earlier PyMC versions




## [0.7.0] - 2025-11-25

### Added

* `cgroup` parameter to `TrackedReference`, allowing control over display and
  coloring
* `group_colors` in `Model` to allow specifying colors to use for `cgroup` or
  `group` in diagrams
* `default_hide_groups` in `Model` to specify whether to hide specific `cgroup`
  or `group` labeled references by default in diagrams
* `inflow` operation to allow semantically stating that a flow is actually an
  inflow to another flow (only impacts diagrams, to help indicate "flow of
  material" when a particular flow should indirectly be the inflow to a stock

### Changed

* `seek_refs` can now return additional "type" information for each reference in
  an equation, allowing more fine grained control during diagramming




## [0.6.1] - 2025-11-19

### Changed

* Implicit flows having very unhelpful names, making debugging annoying and
  difficult. (They now are named according to the stock they target and which
  index inflow they are on that stock)


### Fixed

* Index operation incorrectly handling non-timeseries values
* `stack` and several element-wise operations breaking when model run with n>1
  due to numpy broadcasting issues
* Variables added to diagram from stock min/max refs even if show_vars False
* Stock sparklines inconsistent with flow sparklines in diagrams




## [0.6.0] - 2025-11-18

### Added

* Implicit inflows to Stocks. If an equation (rather than a flow) is given
  (either through `>>` or `+=` syntax) to a stock, an implicit flow wrapping
  that equation is used. (Previously, only flows were allowed to be explicitly
  used with stocks.) This allows "conversion" of the outputs of one stock to
  the inputs of another without having to explicitly create a new flow to support
  it. Example:

  ```python
  m = Model()
  with m:
      s0, s1 = Stock(), Stock()
      f0 = Flow(3)
      s0 >> f0
      (f0 - 1) >> s1
  ```
* Handling lists of inflows to Stocks. To simultaneously add multiple flows as
  inflows, pass them in a list either via `>>` or `+=` syntax:

  ```python
  m = Model()
  with m:
      s0 = Stock(), Stock()
      f0, f1 = Flow(3), Flow(2)
      [f0, f1] >> s1
  ```
* `stack` operation for creating a multidim value from multiple single dim
  values.

### Changed

* The `.timeseries` operation is now allowed for non-metric equations in both
  regular Reno and PyMC math. This should not be used in place of `.history`
  when only individual values from a reference's history is needed,
  `.timeseries` is intended for operating across multiple values in history e.g.
  summing up values across a range of historical timesteps:

  ```python
  m = Model()
  t = TimeRef()
  with m:
      v0 = Variable(t + 2)
      v1 = Variable(v0.timeseries[t-3:t-1].sum())
  ```

### Fixed

* Bugs in how `.timeseries` was handled for static variables (was inconsistent
  with an equivalent dynamic variable with the same values)




## [0.5.0] - 2025-11-15

### Added

* A `stock.outflows` op which evaluates to the sum of the flows leaving a stock.
* A `stock.space` op which, when a stock has a `max` specified, returns the
  remaining quantity between the max and the actual value, after accounting for
  any outflows leaving the stock in that timestep. (This allows for bottlenecking
  a flow to not "overfill" a stock without simply throwing excess values away.)
* `>>` and `<<` handling to stocks and flows as syntax sugar for quickly
  specifying a pipeline of in and outflows, e.g.:

  ```python
  m = Model()
  with m:
    s0, s1, s2 = Stock(), Stock(), Stock()
    f0, f1 = Flow(), Flow()

    # stuff in s1 is moved to s0 and s2 through f0 and f1
    s0 << f0 << s1 >> f1 >> s2
  ```




## [0.4.0] - 2025-11-13

### Added

* Models can be used as context managers similar to PyMC, any variables/submodels
  defined within the `with` block will automatically be added to the model:

  ```python
  my_model = reno.Model()
  with my_model:
    my_variable = reno.Variable(5)
  assert my_variable.name == "my_variable"
  assert my_variable.model == my_model
  assert my_variable == my_model.my_variable
  ```

### Changed

* `compile_kwargs` handling in pymc calls to allow for older pymc versions
  (`pymc==5.12.0` should now be supported)




## [0.3.0] - 2025-11-07

### Added

* Dynamic history indexing, index equations for `HistoricalValue` no longer need
  to follow a strict `t - [static_equation]` format
* `astype` op, to convert `float` -> `int` or `int` -> `float` etc.
* Per-timestep and additional data dimension support to the remaining
  distribution operations




## [0.2.0] - 2025-10-24

### Added

* `implicit` property to `TrackedReferences` - these don't show up in diagrams
  or equation lists, but are still calculated during simulation/bayesian
  inference
* `ExtendedOperation` base class, this is an `Operation` that's built with
  internal `implicit` components
* `pulse`, `repeated_pulse`, `step` operations
* `delay1`, `delay3`, `smooth` extended operations
* Explicit `dtype` and `shape` properties to `EquationPart`
* An additional data dimension through the `dim` attribute on
  `TrackedReferences`, allowing the value at each timestep to be a vector rather
  than a single value
* A `plot_refs_single_axis` visualization function that will graph all
  references on the same set of axes each with their own ranges
* Ability for distributions to generate per timestep rather than singular static
  values or vectors

### Changed

* All `eval` functions now default to `t=0` if unspecified (allows non-time-based
  equations to run a bit more ergonomically)
* Moved `PostMeasurement` implementation to base `Metric` class, as it's the
  most basic/obvious type of metric to use
* Aggregate operations to operate in the data dimension by default, the new
  `timeseries` property/operation on tracked references can be used to apply
  aggregate operations (e.g. within metrics) across the time dimension

### Fixed

*  Model's `.pymc` function not correctly using the passed number of timesteps
* Reference values incorrectly being converted to floats when didn't start off
  as floats

### Removed

* Support for python 3.10 (exception `add_note()` functionality is only in >=3.11)




## [0.1.1] - 2025-10-14

Set python version requirement to <3.14




## [0.1.0] - 2025-10-13

First open source release!
