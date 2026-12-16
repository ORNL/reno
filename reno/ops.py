"""Classes for math operations, these are used to build up symbolic equations,
similar in principle to what something like PyTensor is doing.
"""

# make it so we don't have to quote every type annotation ever
from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
import pytensor.tensor as pt

import pymc as pm
import reno

EquationOrValue: TypeAlias = (
    reno.components.EquationPart | int | float | bool | np.ndarray
)

# NOTE: remember to add anything added here into __init__.py
__all__ = [  # noqa: RUF022
    # -- series math operations --
    "series_max",
    "series_min",
    "mean",
    "sum",
    "nonzero",
    "diff",
    "nanindex",
    "index",
    "slice",
    "orient_timeseries",
    # -- normal math operations --
    "add",
    "sub",
    "mul",
    "div",
    "mod",
    "abs",
    "lt",
    "lte",
    "gt",
    "gte",
    "eq",
    "ne",
    "bool_and",
    "bool_or",
    "minimum",
    "maximum",
    "clip",
    "pow",
    "log",
    "sin",
    "interpolate",
    "assign",
    "astype",
    "stack",
    "piecewise",
    "Piecewise",
    # -- "higher order" --
    "ifelse",
    "pulse",
    "repeated_pulse",
    "step",
    "delay1",
    "delay3",
    "smooth",
    # -- meta --
    "inflow",
    "outflows",
    # -- distributions --
    "Normal",
    "Uniform",
    "Triangular",
    "DiscreteUniform",
    "Bernoulli",
    "Categorical",
    "List",
    "Observation",
    # "Sweep",
]


# ==================================================
# SERIES MATH OPERATIONS
# ==================================================
# These are primarily meant for metric equations that run after a
# simulation and operate on a whole timeseries at a time, rather
# than calculating for a single timestep


# NOTE: can't use 'proper' name of max because TrackedReferences already have a
# max (equation max) which I don't want to rename.
class series_max(reno.components.AggregationOperation):
    """Maximum value in an array. Effectively a row-wise np.max. This can either be
    applied to a timeseries or a value with a data dimension.

    String notation: ``(max A)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> a = r.Variable([6, 5, 4, 8])
            >>> a.series_max().eval()
            np.int64(8)

            >>> m = r.Model()
            >>> t = r.TimeRef()
            >>> m.v0 = r.Variable(t + 5)
            >>> m.max_value = r.Metric(m.v0.timeseries.series_max())
            >>> m()
            >>> m.v0.value
            array([[ 5,  6,  7,  8,  9, 10, 11, 12, 13, 14]])

            >>> m.max_value.value
            array([14])
    """

    OP_REPR = "max"

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{max}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def get_shape(self) -> int:
        return 1

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        value = self.sub_equation_parts[0].value
        if value is None:
            value = self.sub_equation_parts[0].eval(**kwargs)
        axis = 0
        # NOTE: removed when sample dim removed
        # if len(value.shape) != 1:
        #     axis += 1
        return np.nanmax(value, axis=axis)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.max(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.max({self.sub_equation_parts[0].pt_str(**refs)})"


# NOTE: can't use 'proper' name of min because TrackedReferences already have a
# min (equation min) which I don't want to rename.
class series_min(reno.components.AggregationOperation):
    """Minimum value in an array. Effectively a row-wise np.min. This can either be
    applied to a timeseries or a value with a data dimension.

    String notation: ``(min A)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> a = r.Variable([6, 5, 4, 8])
            >>> a.series_min().eval()
            np.int64(4)

            >>> m = r.Model()
            >>> t = r.TimeRef()
            >>> m.v0 = r.Variable(t + 5)
            >>> m.min_value = r.Metric(m.v0.timeseries.series_min())
            >>> m()
            >>> m.v0.value
            array([[ 5,  6,  7,  8,  9, 10, 11, 12, 13, 14]])

            >>> m.min_value.value
            array([5])
    """

    OP_REPR = "min"

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{min}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def get_shape(self) -> int:
        return 1

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        value = self.sub_equation_parts[0].value
        if value is None:
            value = self.sub_equation_parts[0].eval(**kwargs)
        axis = 0
        # NOTE: removed when sample dim removed
        # if len(value.shape) != 1:
        #     axis += 1
        return np.nanmin(value, axis=axis)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.min(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.min({self.sub_equation_parts[0].pt_str(**refs)})"


class mean(reno.components.AggregationOperation):
    """Average across the values of a vector (either timeseries or data dim).

    String notation: ``(mean A)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> a = r.Variable([0, 1, 2, 3])
            >>> a.mean().eval()
            np.float64(1.5)

            >>> m = r.Model()
            >>> t = r.TimeRef()
            >>> m.v0 = r.Variable(t + 1)
            >>> m.v1 = r.Variable(m.v0.timeseries[t-2:t].mean())
            >>> m()
            >>> m.v0.value
            array([[ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10]])

            >>> m.v1.value
            array([[nan, 1. , 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]])
    """

    def __init__(self, a: EquationOrValue, axis: int = 0):
        self.axis = axis
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{mean}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def get_shape(self) -> int:
        return 1

    def get_type(self) -> type:
        return float

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        # value = self.sub_equation_parts[0].value
        # if value is None:
        value = self.sub_equation_parts[0].eval(**kwargs)
        axis = self.axis
        # NOTE: removed when sample dim removed
        # if len(value.shape) != 1:
        #     axis = self.axis + 1  # to account for "batch"/n dimension
        return np.nanmean(value, axis=axis)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.mean(self.sub_equation_parts[0].pt(**refs), axis=self.axis)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.mean({self.sub_equation_parts[0].pt_str(**refs)}, axis={self.axis})"


class sum(reno.components.AggregationOperation):
    """Series-wise sum (e.g. row-wise if a matrix).

    String notation: ``(sum A)``
    """

    # NOTE: sums of static values won't give you a multiple by timesteps by default,
    # e.g. if you have a static variable with value 5, the variable.sum() will return 5.
    # In order to expand a static value based on the timeseries, access a slice of the
    # variable. For instance, to get the full series of static values, use
    # variable[:].sum()

    # NOTE: NOTE: nope, since changed to make operand automatically a slice if it's
    # static. Remember that this operation is really only meant for metrics, use history
    # components for equations within the stocks/flows

    def __init__(self, a: EquationOrValue, axis: int = 0):
        self.axis = axis
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\Sigma {self.sub_equation_parts[0].latex(**kwargs)}"

    def get_shape(self) -> int:
        return 1

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        # value = self.sub_equation_parts[0].value
        # if value is None:
        value = self.sub_equation_parts[0].eval(**kwargs)
        axis = self.axis
        # NOTE: removed when sample dim removed
        # if len(value.shape) != 1:
        #     axis = self.axis + 1  # to account for "batch"/n dimension
        return np.nansum(value, axis=axis)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.sum(self.sub_equation_parts[0].pt(**refs), axis=self.axis)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.sum({self.sub_equation_parts[0].pt_str(**refs)}, axis={self.axis})"


class nonzero(reno.components.Operation):
    """Similar to the numpy nonzero or the numpy ``where`` specified with only a
    condition.

    Note that in numpy evaluation this returns a "jagged" array, padded at the end by
    np.NaN values. Also note that since np.NaN is a float value, the resulting array is
    converted to floats.

    String notation: ``(nonzero A)``

    Example:
        .. code-block::

            >>> import reno as r
            >>> v = r.Variable([0, 0, 1, 0, 0, 0, 1])
            >>> r.nonzero(v).eval()
            array([2., 6., nan, nan, nan, nan, nan])
    """

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def get_type(self) -> type:
        return int

    def op_eval(self, **kwargs: dict) -> np.ndarray:

        value = self.sub_equation_parts[0].eval(**kwargs)
        indices = np.nonzero(value)

        # TODO: case where dim == 1 and we just have a time dim
        # (we actually already have that case?)

        # say we start with
        # np.array([
        #   [0, 0, 1, 0, 0, 0, 1],
        #   [1, 0, 0, 1, 0, 0, 1]
        # ])

        # the np.nonzero returns:
        # (array([0, 0, 1, 1, 1]), array([2, 6, 0, 3, 6]))

        # the goal is to have a "jagged" matrix with the indices (2, 6, 0, 3, 6)
        # as the left-most columns and of course in the appropriate rows

        # create full matrix of nan's as padding
        result = np.empty(value.shape)
        result[:] = np.nan

        if len(value.shape) == 2:
            # create incrementing sequences for the columns for each row index
            conditions = [indices[0] == val for val in np.unique(indices[0])]
            # e.g.
            # [array([ True,  True, False, False, False]),
            #  array([False, False,  True,  True,  True])]
            # make the sequences
            ranges = [np.arange(0, condition.sum()) for condition in conditions]
            # e.g. [array([0, 1]), array([0, 1, 2])]
            # np.select requires a set of matching size arrays, so we make a bunch
            # of zeros with the sequences embedded where the conditions dictate
            condition_ranges = [np.zeros(condition.shape) for condition in conditions]
            for i in range(len(condition_ranges)):
                condition_ranges[i][conditions[i]] = ranges[i]
            # e.g. [array([0., 1., 0., 0., 0.]), array([0., 0., 0., 1., 2.])]
            index_indexers = np.select(conditions, condition_ranges).astype(int)
            # e.g. array([0., 1., 0., 1., 2.])
            # this fills the first part of every row with the column indices from
            # the initial nonzero call
            # so equivalent to result[[0, 0, 1, 1, 1], [0, 1, 0, 1, 2]] = [2, 6, 0, 3, 6]
            result[indices[0], index_indexers] = indices[1]
        elif len(value.shape) == 1:
            print(indices[0])
            result[: len(indices[0])] = indices[0]
        else:
            raise RuntimeError("Cannot yet run nonzero op on an extra data dimension")

        # so going from:
        # np.array([
        #   [0, 0, 1, 0, 0, 0, 1],
        #   [1, 0, 0, 1, 0, 0, 1]
        # ])
        # to:
        # array([
        #   [ 2.,  6., nan, nan, nan, nan, nan],
        #   [ 0.,  3.,  6., nan, nan, nan, nan]
        # ]

        return result

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        # TODO: I don't think this handles extra data dim?
        return pt.nonzero(self.sub_equation_parts[0].pt(**refs))[0]

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.nonzero({self.sub_equation_parts[0].pt_str(**refs)})[0]"


class diff(reno.components.Operation):
    """Returns the difference between every value in the list and the value before it.

    Note that the size of the output list is one less than the input, so likely need to
    process in some other way instead of directly including in e.g. a metric.

    String notation: ``(diff A)``
    """

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        value = self.sub_equation_parts[0].eval(**kwargs)
        return np.diff(value)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.diff(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.diff({self.sub_equation_parts[0].pt_str(**refs)})"


class nanindex(reno.components.Operation):
    """Special index op for jagged arrays that come from the nonzero op. These convert
    any negative indices to ignore any nans at the end of each row. Is equivalent to
    normal index for pymc math.

    String notation: ``(nanindex A INDEX)``
    """

    def __init__(self, a: EquationOrValue, ind: EquationOrValue):
        super().__init__(a, ind)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)}[{self.sub_equation_parts[1].latex(**kwargs)}]"

    def get_shape(self) -> int:
        return 1

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        # TODO: support for static?
        value = self.sub_equation_parts[0].eval(**kwargs)
        indices = self.sub_equation_parts[1].eval(**kwargs)
        # should axis that's 1 actually be -1?
        indices = np.where(
            indices < 0, (~np.isnan(value)).sum(axis=-1) + indices, indices
        )
        if isinstance(indices, np.ndarray) and len(indices) > 1:
            return np.choose(indices, value.T)
        else:
            return value[indices]

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs)[
            self.sub_equation_parts[1].pt(**refs)
        ]

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"{self.sub_equation_parts[0].pt_str(**refs)}[{self.sub_equation_parts[1].pt_str(**refs)}]"


class index(reno.components.AggregationOperation):
    """Get a previous value in the time series at specified index, only works for
    tracked references inside of equations for metrics.

    String notation: ``(index A INDEX)``
    """

    def __init__(self, a: EquationOrValue, ind: EquationOrValue):
        super().__init__(a, ind)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)}[{self.sub_equation_parts[1].latex(**kwargs)}]"

    def get_shape(self) -> int:
        return self.sub_equation_parts[0].shape

    def op_eval(self, **kwargs: dict) -> list | np.ndarray:
        # TODO: support for static?
        value = self.sub_equation_parts[0].eval(**kwargs)
        # if len(value.shape) > 1:
        #     return value[:, self.sub_equation_parts[1].value]  # TODO: eval sub_eq_parts[1]?
        # else:
        #     return value[self.sub_equation_parts[1].value]  # TODO: eval sub_eq_parts[1]?

        # return value[..., self.sub_equation_parts[1].value]
        # TODO: which part of this is necessary for removing sample dim?
        indices = self.sub_equation_parts[1].eval(**kwargs)
        if isinstance(indices, np.ndarray) and len(indices) > 1:
            return np.choose(indices, value.T)
        else:
            return value[indices]

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs)[
            self.sub_equation_parts[1].pt(**refs)
        ]

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"{self.sub_equation_parts[0].pt_str(**refs)}[{self.sub_equation_parts[1].pt_str(**refs)}]"


class slice(reno.components.AggregationOperation):
    """Can be applied along with timeseries op in metrics for getting specific time
    segments, or can be applied generally in equations when dealing with vector data.

    Similar to normal python slices, top is exclusive

    String notation: ``(slice A [START] [STOP])``
    """

    def __init__(
        self,
        a: EquationOrValue,
        start: EquationOrValue = None,
        stop: EquationOrValue = None,
    ):
        self.start = start
        self.stop = stop

        if self.start is not None:
            # keep these ensure_scalars since start/stop stored
            # on this class, and the ensure_scalar applied to sub_equation_parts
            # in EquationPart obv won't magically apply to these
            self.start = reno.utils.ensure_scalar(self.start)

        if self.stop is not None:
            self.stop = reno.utils.ensure_scalar(self.stop)

        operands = [a]
        if start is not None:
            operands.append(self.start)
        if stop is not None:
            operands.append(self.stop)
        super().__init__(*operands)

    def op_latex(self, **kwargs: dict) -> str:
        start = "" if self.start is None else self.start.latex(**kwargs)
        stop = "" if self.stop is None else self.stop.latex(**kwargs)
        return f"{self.sub_equation_parts[0].latex(**kwargs)}[{start}:{stop}]"

    # TODO: (2025.09.22) will need to think about how best to implement a
    # get_shape for this

    def op_eval(self, t: int, **kwargs: dict) -> list | np.ndarray:
        start = self.start.eval(t, **kwargs) if self.start is not None else None
        stop = self.stop.eval(t, **kwargs) if self.stop is not None else None

        if isinstance(start, np.ndarray):
            start = start[0]
        if isinstance(stop, np.ndarray):
            stop = stop[0]

        if start is None or start < 0:
            start = 0
        if stop is not None and stop < start:
            stop = start

        value = self.sub_equation_parts[0].value
        if value is None:
            value = self.sub_equation_parts[0].eval(t, **kwargs)

        # dims = []
        # Note we don't have explicit handling for statics, use of .timeseries
        # op is assumed where necessary.
        # TODO: is it cleaner to use ellipsis? https://stackoverflow.com/questions/12116830/numpy-slice-of-arbitrary-dimensions
        # for i, dim in enumerate(value.shape):
        #     if i == len(value.shape) - 1:
        #         dims.append(slice(start, stop))
        #     else:
        #         dims.append(slice(None, None))
        # print(dims)
        return value[start:stop]

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        if self.start is None and self.stop is None:
            return self.sub_equation_parts[0].pt(**refs)
        t_0 = (
            pt.as_tensor(0)
            if self.start is None
            else pt.maximum(pt.as_tensor(0), self.start.pt(**refs))
            # else self.start.pt(**refs)
        )
        if self.stop is None:
            return self.sub_equation_parts[0].pt(**refs)[..., t_0:]
        return self.sub_equation_parts[0].pt(**refs)[
            ..., t_0 : pt.maximum(self.stop.pt(**refs), t_0)
        ]

    def pt_str(self, **refs: dict[str, str]) -> str:
        if self.start is None and self.stop is None:
            return f"{self.sub_equation_parts[0].pt_str(**refs)}"
        t0 = (
            "pt.as_tensor(0)"
            if self.start is None
            else f"pt.maximum(pt.as_tensor(0), {self.start.pt_str(**refs)})"
        )
        if self.stop is None:
            return f"{self.sub_equation_parts[0].pt_str(**refs)}[..., {t0}:]"
        return f"{self.sub_equation_parts[0].pt_str(**refs)}[..., {t0} : pt.maximum({self.stop.pt_str(**refs)}, {t0})]"


class orient_timeseries(reno.components.Operation):
    """Get the full data of a component/equation as an array over time, allowing
    aggregate operations to operate across the full timeseries, e.g. for metric
    equations. This is in essence "reorienting" the underlying data to include the time
    dimension.

    NOTE: for pytensor I suspect this will only work in metric equations. pt/pt_str are
    dependent on whether the refs are populated with the full series or not, which will
    only occur within the metrics section?
    TODO: we can _eventually_ make this work within pytensor by the approach to solving
    general history time equations - if a timeseries op detected within non-metric
    context, include the full stops of the relevant variables

    NOTE: only use this in a non-metric equation if a _range_ of timeseries values are
    needed. Otherwise use `.history()` for single values

    String notation: ``(orient_timeseries A)``
    """

    # TODO: it probably doesn't make sense to call this on anything except a trackedreference,
    # may want to add checks for this.

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)}.\\text{{timeseries}}"

    def __repr__(self) -> str:
        """Explicit repr is necessary to avoid including a timeref in sub equation parts
        if added from the pt() or pt_str() calls.
        """
        return f"({self.op_repr()} {self.sub_equation_parts[0].__repr__()})"

    # TODO: how best to get timeseries length for get_shape?
    # def get_shape(self) -> int:
    #     if self.model is not None:
    #     return

    def op_eval(self, t: int, **kwargs: dict) -> np.ndarray:
        # if self.sub_equation_parts[0].model is not None:
        #     full_steps = self.sub_equation_parts[0].model.steps
        # elif self.sub_equation_parts[0].value is not None and reno.utils.shapiness(self.sub_equation_parts[0].value) > 0 and not self.sub_equation_parts[0].is_static():
        #     full_steps = len(self.sub_equation_parts[0].value)
        # else:
        #     full_steps = 10
        #

        values = []
        for i in range(t + 1):
            values.append(self.sub_equation_parts[0].eval(i, **kwargs))

        # remainder = full_steps - (t + 1)
        # NOTE: ...this is the dumbest way possible to ensure type is kept...but
        # it works? I'm going to claim that with horseshoe theory, this is so
        # dumb that it's actually smart.
        # zero_value = values[0] * 0
        # for i in range(remainder):
        #     values.append(zero_value)

        return np.array(values)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        # NOTE: have to have a time ref for this to work, so we add one if none
        # found. As a result, have to make sure
        if self.sub_equation_parts[0].model.find_timeref_name() is None:
            self.sub_equation_parts.append(reno.components.TimeRef())

        # for static underlying values, we reconstruct an array as if that
        # underlying value were building up through an array of all zeros,
        # so ""fill"" accordingly based on timestep
        if self.sub_equation_parts[0].is_static():
            seq_length = refs["__PT_SEQ_LEN__"]
            if "__TIMESERIES__" in refs:
                if refs["__TIMESERIES__"] == "init":
                    return pt.concatenate(
                        [
                            [self.sub_equation_parts[0].pt(**refs)],
                            pt.as_tensor(0).repeat(seq_length - 1),
                        ]
                    )
                elif refs["__TIMESERIES__"] == "scan":
                    t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                    return pt.concatenate(
                        [
                            self.sub_equation_parts[0].pt(**refs).repeat(t + 1),
                            pt.as_tensor(0).repeat(seq_length - (t + 1)),
                        ]
                    )
            # in principle this should never be reached?
            return pt.repeat(self.sub_equation_parts[0].pt(**refs), seq_length)
        if "__TIMESERIES__" in refs:
            name = self.sub_equation_parts[0].qual_name()
            # NOTE: _h is what's stored in refs during init and scan,
            # assuming I still need this to ensure the post calculation
            # is done correctly with the full sequence instead of the historical
            # ones.
            if refs["__TIMESERIES__"] == "init":
                name += "_h"
                # TODO: this doesn't work if no timeref included.
                # t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                # have to concatenate to reorder, since pymc is passing in
                # history (taps) according to the current timestep.
                return pt.concatenate([refs[name][-1:], refs[name][:-1]])
            elif refs["__TIMESERIES__"] == "scan":
                name += "_h"
                # TODO: this doesn't work if no timeref included.
                t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                # have to concatenate to reorder, since pymc is passing in
                # history (taps) according to the current timestep.
                return pt.concatenate([refs[name][-(t + 1) :], refs[name][: -(t + 1)]])
            return refs[name]
        return self.sub_equation_parts[0].pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        # have to have a time ref for this to work
        if self.sub_equation_parts[0].model.find_timeref_name() is None:
            self.sub_equation_parts.append(reno.components.TimeRef())

        # for static underlying values, we reconstruct an array as if that
        # underlying value were building up through an array of all zeros,
        # so ""fill"" accordingly based on timestep
        if self.sub_equation_parts[0].is_static():
            seq_length = refs["__PT_SEQ_LEN__"]
            if "__TIMESERIES__" in refs:
                if refs["__TIMESERIES__"] == "init":
                    return f"pt.concatenate([[{self.sub_equation_parts[0].pt_str(**refs)}], pt.as_tensor(0).repeat({seq_length - 1})])"
                elif refs["__TIMESERIES__"] == "scan":
                    t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                    return f"pt.concatenate([{self.sub_equation_parts[0].pt_str(**refs)}.repeat(t + 1), pt.as_tensor(0).repeat({seq_length} - ({t} + 1))])"
            # in principle this should never be reached?
            return (
                f"pt.repeat({self.sub_equation_parts[0].pt_str(**refs)}, {seq_length})"
            )
        if "__TIMESERIES__" in refs:
            name = self.sub_equation_parts[0].qual_name()
            if refs["__TIMESERIES__"] == "init":
                name += "_h"
                # t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                return f"pt.concatenate([{refs[name]}[-1:], {refs[name]}[:-1]])"
            elif refs["__TIMESERIES__"] == "scan":
                name += "_h"
                t = refs[self.sub_equation_parts[0].model.find_timeref_name()]
                return f"pt.concatenate([{refs[name]}[-({t}+1):], {refs[name]}[:-({t}+1)]])"
            return refs[name]
        else:
            return self.sub_equation_parts[0].pt_str(**refs)


# ==================================================
# NORMAL MATH OPERATIONS
# ==================================================


# NOTE: this might still be necessary even after removing sample dim,
# for when dealing with timeseries and for eventual arbitrary multidim
def adjust_shapes_for_n(
    *parts: list[reno.components.EquationPart], **kwargs: dict
) -> list[int | float | np.ndarray]:
    """For numpy calculations, while () can broadcast to (dim,)
    but not (n,) to (n,dim), so handle converting (n,) to (n,1)
    if necessary, given the other components.

    Note that this runs and returns the evaluations for each part.
    """
    dims = [part.shape for part in parts]
    vals = [part.eval(**kwargs) for part in parts]
    if max(dims) == 1:
        return vals
    for i, val in enumerate(vals):
        if dims[i] == 1:
            vals[i] = np.expand_dims(val, -1)
    return vals


class add(reno.components.Operation):
    """a + b.

    String notation: ``(+ A B)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(3) + 2
            (+ Scalar(3) Scalar(2))

            >>> (r.Scalar(3) + 2).eval()
            5

            >>> a = r.Variable([0, 1, 2])
            >>> b = r.Variable([3, 4, 5])
            >>> (a + b).eval()
            array([3, 5, 7])
    """

    OP_REPR = "+"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} + {self.sub_equation_parts[1].latex(**kwargs)}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a + b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) + self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} + {self.sub_equation_parts[1].pt_str(**refs)})"


class sub(reno.components.Operation):
    """a - b.

    String notation: ``(- A B)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(3) - 2
            (- Scalar(3) Scalar(2))

            >>> (r.Scalar(3) - 2).eval()
            1

            >>> a = r.Variable([0, 1, 2])
            >>> b = r.Variable([3, 4, 5])
            >>> (b - a).eval()
            array([3, 3, 3])
    """

    OP_REPR = "-"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} - {self.sub_equation_parts[1].latex(**kwargs)}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a - b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) - self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} - {self.sub_equation_parts[1].pt_str(**refs)})"


class mul(reno.components.Operation):
    """a * b.

    String notation: ``(* A B)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(3) * 2
            (* Scalar(3) Scalar(2))

            >>> (r.Scalar(3) * 2).eval()
            6

            >>> a = r.Variable([0, 1, 2])
            >>> b = r.Variable([3, 4, 5])
            >>> (a * b).eval()
            array([0, 4, 10])
    """

    OP_REPR = "*"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} * {self.sub_equation_parts[1].latex(**kwargs)}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a * b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) * self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} * {self.sub_equation_parts[1].pt_str(**refs)})"


class div(reno.components.Operation):
    """a / b.

    String notation: ``(/ A B)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(4) / 2
            (/ Scalar(4) Scalar(2))

            >>> (r.Scalar(4) / 2).eval()
            2.0

            >>> a = r.Variable([0, 1, 2])
            >>> b = r.Variable([3, 4, 5])
            >>> (a / b).eval()
            array([0, 0.25, 0.4])
    """

    OP_REPR = "/"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\frac{{{self.sub_equation_parts[0].latex(**kwargs)}}}{{{self.sub_equation_parts[1].latex(**kwargs)}}}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a / b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) / self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} / {self.sub_equation_parts[1].pt_str(**refs)})"


class mod(reno.components.Operation):
    """a % b.

    String notation: ``(% A B)``
    """

    OP_REPR = "%"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\% {self.sub_equation_parts[1].latex(**kwargs)}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a % b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.mod(
            self.sub_equation_parts[0].pt(**refs), self.sub_equation_parts[1].pt(**refs)
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.mod({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)})"


class abs(reno.components.Operation):
    """|a| (absolute value).

    String notation: ``(abs A)``
    """

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def op_latex(self, **kwargs: dict) -> str:
        return f"|{self.sub_equation_parts[0].latex(**kwargs)}|"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        return np.abs(self.sub_equation_parts[0].eval(**kwargs))

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.abs(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.abs({self.sub_equation_parts[0].pt_str(**refs)})"


class lt(reno.components.Operation):
    """a < b.

    String notation: ``(< A B)``
    """

    OP_REPR = "<"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} < {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a < b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) < self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} < {self.sub_equation_parts[1].pt_str(**refs)})"


class lte(reno.components.Operation):
    """a <= b.

    String notation: ``(<= A B)``
    """

    OP_REPR = "<="

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\leq {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a <= b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) <= self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} <= {self.sub_equation_parts[1].pt_str(**refs)})"


class gt(reno.components.Operation):
    """a > b.

    String notation: ``(> A B)``
    """

    OP_REPR = ">"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} > {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a > b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) > self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} > {self.sub_equation_parts[1].pt_str(**refs)})"


class gte(reno.components.Operation):
    """a >= b.

    String notation: ``(>= A B)``
    """

    OP_REPR = ">="

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\geq {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a >= b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) >= self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} >= {self.sub_equation_parts[1].pt_str(**refs)})"


class eq(reno.components.Operation):
    """a == b.

    String notation: ``(== A B)``
    """

    OP_REPR = "=="

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} = {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a == b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.eq(
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.eq({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)})"


class ne(reno.components.Operation):
    """a != b.

    String notation: ``(!= A B)``
    """

    OP_REPR = "!="

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\neq {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a != b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.neq(
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.ne({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)})"


# TODO: rename to just and?
class bool_and(reno.components.Operation):
    """a and b.

    String notation: ``(and A B)``
    """

    OP_REPR = "and"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\text{{ and }} {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a & b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) & self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} & {self.sub_equation_parts[1].pt_str(**refs)})"


# TODO: rename to just or?
class bool_or(reno.components.Operation):
    """a or b.

    String notation: ``(or A B)``
    """

    OP_REPR = "or"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)} \\text{{ or }} {self.sub_equation_parts[1].latex(**kwargs)}"

    def get_type(self) -> type:
        return bool

    def op_eval(self, **kwargs: dict) -> bool | np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return a | b

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) | self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)} | {self.sub_equation_parts[1].pt_str(**refs)})"


class minimum(reno.components.Operation):
    """Element-wise minimum of array elements between two arrays or values, same as
    np.minimum.

    String notation: ``(minimum A B)``
    """

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{min}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return np.minimum(a, b)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.minimum(
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.minimum({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)})"


class maximum(reno.components.Operation):
    """Element-wise maximum of array elements between two arrays or values, same as
    np.maximum.

    String notation: ``(maximum A B)``
    """

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{max}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        a, b = adjust_shapes_for_n(*self.sub_equation_parts[0:2], **kwargs)
        return np.maximum(a, b)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.maximum(
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.maximum({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)})"


class clip(reno.components.Operation):
    """Simultaneously apply upper and lower bound constraint (element-wise).

    String notation: ``(clip A B C)``
    """

    def __init__(self, a: EquationOrValue, b: EquationOrValue, c: EquationOrValue):
        super().__init__(a, b, c)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{clip}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)}, {self.sub_equation_parts[2].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        return np.clip(
            self.sub_equation_parts[0].eval(**kwargs),
            self.sub_equation_parts[1].eval(**kwargs),
            self.sub_equation_parts[2].eval(**kwargs),
        )

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.clip(
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
            self.sub_equation_parts[2].pt(**refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.clip({self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)}, {self.sub_equation_parts[2].pt_str(**refs)})"


class pow(reno.components.Operation):
    """a ** b: raise the first value to the power of the second.

    String notation: ``(^ A B)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(3) ** 2
            (^ Scalar(3) Scalar(2))

            >>> (r.Scalar(3) ** 2).eval()
            9

            >>> a = r.Variable([3, 3, 9])
            >>> b = r.Variable([1, 2, .5])
            >>> (a ** b).eval()
            array([3., 9., 3.])
    """

    OP_REPR = "^"

    def __init__(self, a: EquationOrValue, b: EquationOrValue):
        super().__init__(a, b)

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)}^{{{self.sub_equation_parts[1].latex(**kwargs)}}}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.sub_equation_parts[0].eval(**kwargs) ** self.sub_equation_parts[
            1
        ].eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs) ** self.sub_equation_parts[1].pt(
            **refs
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"{self.sub_equation_parts[0].pt_str(**refs)}**{self.sub_equation_parts[1].pt_str(**refs)}"


class log(reno.components.Operation):
    """ln(a) (natural log, naming it log because this is pytensor's and numpy's
    default).

    String notation: ``(log A B C)``
    """

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def get_type(self) -> type:
        return float

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{ln}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        return np.log(self.sub_equation_parts[0].eval(**kwargs))

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.log(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.log({self.sub_equation_parts[0].pt_str(**refs)})"


class sin(reno.components.Operation):
    """sin(a).

    String notation: ``(sin A)``
    """

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def get_type(self) -> type:
        return float

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{sin}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        return np.sin(self.sub_equation_parts[0].eval(**kwargs))

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.sin(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.sin({self.sub_equation_parts[0].pt_str(**refs)})"


# TODO: all the other trig functions


class interpolate(reno.components.Operation):
    """Given a dataset of x -> y datapoints, interpolate any new data along the line
    formed by the points. Equivalent to numpy's interp function.

    String notation: ``(interpolate X X_DATA Y_DATA)``

    Args:
        x: The input x-coordinates that you want interpolated into y outputs.
        x_data: The x-coordinate data to base interpolation on.
        y_data: the y-coordinate data to base interpolation on.
    """

    def __init__(
        self, x: EquationOrValue, x_data: list | np.ndarray, y_data: list | np.ndarray
    ):
        super().__init__(x, x_data, y_data)

    def get_shape(self) -> int:
        """The shapes of x_data and y_data don't matter, should be same as input."""
        return self.sub_equation_parts[0].shape

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{interpolate}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)}, {self.sub_equation_parts[2].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        input_eval = self.sub_equation_parts[0].eval(**kwargs)
        x_eval = self.sub_equation_parts[1].eval(**kwargs)
        y_eval = self.sub_equation_parts[2].eval(**kwargs)
        return np.interp(
            input_eval,
            x_eval,
            y_eval,
        )

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.interpolate1d(
            self.sub_equation_parts[1].pt(**refs),
            self.sub_equation_parts[2].pt(**refs),
            extrapolate=False,
        )(self.sub_equation_parts[0].pt(**refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.interpolate1d({self.sub_equation_parts[1].pt_str(**refs)}, {self.sub_equation_parts[2].pt_str(**refs)},)({self.sub_equation_parts[0].pt_str(**refs)})"


class assign(reno.components.Operation):
    """This is to handle the weird seek_refs issues when you just set a tracked ref's
    equation to another tracked ref. By "wrapping" it in an effectively blank operation,
    this mitigates the annoying recursion issue.

    String notation: ``(= A)``

    Don't use this operation directly, it's implicitly added where needed.
    """

    OP_REPR = "="

    def __init__(self, a: EquationOrValue):
        super().__init__(a)

    def get_shape(self) -> int:
        return self.sub_equation_parts[0].shape

    def get_type(self) -> type:
        return self.sub_equation_parts[0].dtype

    def op_latex(self, **kwargs: dict) -> str:
        return self.sub_equation_parts[0].latex(**kwargs)

    def op_eval(self, **kwargs: dict) -> int | float | bool | np.ndarray:
        return self.sub_equation_parts[0].eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.sub_equation_parts[0].pt_str(**refs)


class astype(reno.components.Operation):
    """Allow explicitly converting to float, int, etc.

    String notation: ``(astype A DTYPE)``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> r.Scalar(3).eval()
            3
            >>> r.Scalar(3).astype(float).eval()
            3.0
    """

    def __init__(self, a: EquationOrValue, dtype: type):
        self.__dtype = dtype
        super().__init__(a)

    def get_type(self) -> type:
        return self.__dtype

    def op_latex(self, **kwargs: dict) -> str:
        return self.sub_equation_parts[0].latex(**kwargs)

    def op_eval(self, **kwargs: dict) -> int | float | bool | np.ndarray:
        sub_val = self.sub_equation_parts[0].eval(**kwargs)
        if isinstance(sub_val, np.ndarray):
            sub_val = sub_val.astype(self.__dtype)
        else:
            sub_val = self.__dtype(sub_val)
        return sub_val

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs).astype(self.__dtype)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"({self.sub_equation_parts[0].pt_str(**refs)}).astype({self.__dtype.__name__})"

    @staticmethod
    def parse(
        arg_strs: list[str], refs: dict[str, reno.components.Reference]
    ) -> astype:
        if len(arg_strs) != 2:
            raise SyntaxError(
                "astype op expects two arguments, the reference to convert, and the string type to convert to"
            )
        ref = reno.parser.parse(arg_strs[0], refs)
        if arg_strs[1] == "int":
            dtype = int
        elif arg_strs[1] == "float":
            dtype = float
        elif arg_strs[1] == "bool":
            dtype = bool
        return astype(ref, dtype)

    def __repr__(self) -> str:
        return (
            f"(astype {self.sub_equation_parts[0].__repr__()} {self.__dtype.__name__})"
        )


class stack(reno.components.Operation):
    """Stack a set of 1 dimensional values into a multidim value.

    This does not yet implement stacking multiple multidim values.
    (may need to be a separate concat operator for that)

    String notation: ``(stack A ...)``
    """

    def __init__(self, *args: list[EquationOrValue]):
        super().__init__(*args)

    def get_shape(self) -> int:
        return len(self.sub_equation_parts)

    def get_type(self) -> type:
        # any float types need to make the entire thing float-based
        types = [part.dtype for part in self.sub_equation_parts]
        if float in types:
            return float
        return types[0]

    def op_latex(self, **kwargs: dict) -> str:
        building_str = (
            f"[{','.join(part.latex(**kwargs) for part in self.sub_equation_parts)}]"
        )
        return building_str

    def op_eval(self, **kwargs: dict) -> np.ndarray:
        to_stack = [part.eval(**kwargs) for part in self.sub_equation_parts]

        # have to find the actual n-shape to correctly handle
        implied_n = 1
        for i, part in enumerate(self.sub_equation_parts):
            if (
                part.shape == 1
                and hasattr(to_stack[i], "shape")
                and len(to_stack[i].shape) != 0
                and to_stack[i].shape[0] != 1
            ):
                implied_n = to_stack[i].shape[0]

        for index, item in enumerate(to_stack):
            if implied_n > 1:
                to_stack[index] = np.broadcast_to(item, (implied_n,))

        # for i, part in enumerate(to_stack):
        #     if not isinstance(part, np.ndarray):
        #         to_stack[i] = np.array([part])
        # print("The stack then is ", np.stack(to_stack, axis=-1))

        return np.stack(to_stack, axis=0)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return pt.stack([part.pt(**refs) for part in self.sub_equation_parts])

    def pt_str(self, **refs: dict[str, str]) -> str:
        return f"pt.stack([{','.join(part.pt_str(**refs) for part in self.sub_equation_parts)}])"


class piecewise(reno.components.Operation):
    """A conditional allowing evaluation of two or more condition equations
    to determine which output equation to use.

    Mathematically allows something like:
           ⎧ 1     if t < 4
    f(t) = ⎨ 5     if 4 <= t < 7
           ⎩ 9 + t if 7 <= t

    String notation: ``(piecewise (CONDITION1 EQ_IF_TRUE) (CONDITION2 EQ_IF_TRUE) ...)``
    """

    def __init__(
        self,
        equations: list[reno.components.EquationPart],
        conditions: list[reno.components.EquationPart | Callable],
    ):
        """Create a piecewise ("if-else operation") node.

        Args:
            equations (list[EquationPart]): The possible equation branches that
                selectively evaluate based on which condition is true. Must have
                same number of equations as conditions.
            conditions (list[Callable]): The boolean conditions to evaluate to
                determine which equation to output. These can all either be an
                equation based on EquationPart (see the boolean ops in ops.py),
                or a function that accepts a single parameter (t) as an input.
                Must have same number of conditions as equations.
        """
        # ensure scalar on each equation to allow specifying raw integers as
        # outputs without having to specify Scalar
        equations = [reno.utils.ensure_scalar(equation) for equation in equations]
        all_parts = [*equations]
        for condition in conditions:
            if isinstance(condition, reno.components.EquationPart):
                all_parts.append(condition)
        super().__init__(*all_parts)
        self.equations = equations
        self.conditions = conditions

        assert len(self.equations) == len(self.conditions), (
            "Number of equations and number of conditions must match"
        )

    # NOTE: concerns over using self.conditions/self.equations instead of
    # equation parts? Not sure if there are implications to this, the only
    # potential problem I can see would be if there's anything that modifies
    # sub_equation_parts (which...really probably _shouldn't_ happen?)
    def eval_condition(self, i: int, *args: list, **kwargs: dict) -> bool | np.ndarray:
        """Recursively build nested np.where to handle all conditions.

        Note that this does evaluate all equations and all conditions, there are
        likely ways to improve efficiency/reduce unnecessary compute (e.g. this
        used to use np.piecewise, but adding data dimensions significantly
        increased complexity)
        """
        condition = self.conditions[i].eval(*args, **kwargs)
        eqn1 = self.equations[i].eval(*args, **kwargs)
        if i < len(self.conditions) - 2:
            eqn2 = self.eval_condition(i + 1, *args, **kwargs)
        else:
            eqn2 = self.equations[i + 1].eval(*args, **kwargs)
        return np.where(condition, eqn1, eqn2)

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        """Evaluate condition equations/functions until a ``True`` is returned,
        and then evaluate and return the corresponding equation.
        """
        return self.eval_condition(0, **kwargs)

    def op_latex(self, **kwargs: dict) -> str:
        r"""Get a latex piecewise string (left bracket with eqs and conditions).

        Conditions that aren't EquationParts can't really be converted meaningfully, so
        are represented simply with ``\\lambda(t)``.
        """
        # allow a more generic representation for limited latex environments,
        # like trying to output a text png from matplotlib
        # if "simplified_output" in kwargs and kwargs["simplified_output"]:
        #     pass
        # else
        string = "\\begin{cases}\n"
        for index, eq in enumerate(self.equations):
            condition_repr = (
                "\\lambda(t)"
                if not hasattr(self.conditions[index], "latex")
                else self.conditions[index].latex(**kwargs)
            )
            string += eq.latex(**kwargs) + " & \\text{if }" + condition_repr + " \\\\\n"
        string += "\\end{cases}"
        return string

    def pt_condition(
        self, i: int, refs: dict[str, pt.TensorVariable]
    ) -> pt.TensorVariable:
        """Get the pytensor equation starting at the ith condition (using ifelse).

        Recursively includes all >i conditions.
        """
        condition = self.conditions[i].pt(**refs)
        eqn1 = self.equations[i].pt(**refs)
        eqn2 = self.equations[i + 1].pt(**refs)
        if i < len(self.conditions) - 2:
            eqn2 = self.pt_condition(i + 1, refs)
        # pymc gets the big angry if you try to mix float64 and float32
        # pymc getting the big angry gets me the big angry
        if eqn1.dtype == "float32":
            eqn1 = eqn1.astype("float64")
        if eqn2.dtype == "float32":
            eqn2 = eqn2.astype("float64")
        return pt.switch(condition, eqn1, eqn2)

    def pt_condition_str(self, i: int, refs: dict[str, str]) -> str:
        """Get the string for the pytensor code for the ith condition (using ifelse).

        Recursively includes all >i conditions.
        """
        condition_str = self.conditions[i].pt_str(**refs)
        # we get the actual equations just so we can check if casts are necessary
        eqn1 = self.equations[i].pt()
        eqn1_str = self.equations[i].pt_str(**refs)
        eqn2 = self.equations[i + 1].pt()
        eqn2_str = self.equations[i + 1].pt_str(**refs)
        if i < len(self.conditions) - 2:
            eqn2 = self.pt_condition(i + 1, {})
            eqn2_str = self.pt_condition_str(i + 1, refs)
        if eqn1.dtype == "float32":
            eqn1_str += '.astype("float64")'
        if eqn2.dtype == "float32":
            eqn2_str += '.astype("float64")'
        return f"pt.switch({condition_str}, {eqn1_str}, {eqn2_str})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.pt_condition(0, refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.pt_condition_str(0, refs)

    def get_type(self) -> type:
        """Get the type of the target output of this equation expression.

        Prefer using ``dtype`` property over directly calling this function.

        Overriden for this op because we don't care about passing on any
        types from the _conditions_, only the equations themselves.
        """
        types = []
        for equation in self.equations:
            types.append(equation.dtype)
        # order of precedence, no idea if this is the correct way or not
        if float in types:
            return float
        if int in types:
            return int
        if bool in types:
            return bool
        return None

    @staticmethod
    def parse(
        arg_strs: list[str], refs: dict[str, reno.components.Reference]
    ) -> piecewise:
        """Convert a set of argument strings and references into a piecewise node.

        Parsing a piecewise has to be handled differently from normal operations because
        of the collection of associated arguments.
        """
        equations = []
        conditions = []
        for arg_str in arg_strs:
            arg_str_parts = reno.parser.parse_op_str(arg_str, no_op=True)
            if len(arg_str_parts) != 2:
                raise SyntaxError(
                    f"Every piecewise argument should contain a condition and an equation, found {len(arg_str_parts)} parts in '{arg_str}'"
                )
            condition = reno.parser.parse(arg_str_parts[0], refs)
            equation = reno.parser.parse(arg_str_parts[1], refs)
            conditions.append(condition)
            equations.append(equation)
        return piecewise(equations, conditions)

    def __repr__(self) -> str:
        piece_str = "(piecewise"
        for i, condition in enumerate(self.conditions):
            piece_str += f" ({condition.__repr__()} {self.equations[i].__repr__()})"
        piece_str += ")"
        return piece_str


def Piecewise(*args, **kwargs):  # noqa: ANN201, ANN002, ANN003
    """This class is deprecated, use ``piecewise`` instead."""
    from warnings import warn

    warn(
        "The Piecewise component class is deprecated, replace `r.Piecewise` with `r.piecewise`",
        DeprecationWarning,
        stacklevel=2,
    )
    return piecewise(*args, **kwargs)


# ==================================================
# "HIGHER ORDER"
# ==================================================


class ifelse(reno.components.Operation):
    """A simpler piecewise for a single boolean conditional.

    Allows replacing

    .. code-block:: python

        r.piecewise([SOMETHING, 0], [CONDITION.equal(True), CONDITION.not_equal(True)])

    .. code-block:: python

        r.ifelse(CONDITION, SOMETHING)

    String notation: ``(if CONDITION VAL_IF_TRUE [VAL_IF_FALSE=0])``
    """

    OP_REPR = "if"

    def __init__(
        self,
        condition: EquationOrValue,
        val_if_true: EquationOrValue,
        val_if_false: EquationOrValue = 0,
    ):
        self.sub_eq = piecewise(
            [val_if_true, val_if_false],
            [condition.equal(True), condition.not_equal(True)],
        )
        super().__init__(val_if_true, val_if_false, condition, self.sub_eq)
        self.non_repr_part_indices.append(3)  # ignore sub_eq in parsing/str

    def op_latex(self, **kwargs: dict) -> str:
        return self.sub_eq.latex(**kwargs)

    def op_eval(self, **kwargs: dict) -> int | float | bool | np.ndarray:
        return self.sub_eq.eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_eq.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.sub_eq.pt_str(**refs)


class pulse(reno.components.Operation):
    """Return a '1' signal for ``width`` number of timesteps starting at timestep
    ``start``, and 0 at all other timesteps.

    String notation: ``(pulse START [WIDTH=1])``
    """

    def __init__(self, start: EquationOrValue, width: EquationOrValue = 1):
        t = reno.components.TimeRef()
        self.sub_eq = piecewise(
            [0, 1],
            [
                (t < start) | (t >= (start + width)),
                (t >= start) & (t < (start + width)),
            ],
        )
        super().__init__(start, width, self.sub_eq)
        self.non_repr_part_indices.append(2)  # ignore sub_eq in parsing/str

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{pulse}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.sub_equation_parts[2].eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[2].pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.sub_equation_parts[2].pt_str(**refs)


class repeated_pulse(reno.components.Operation):
    """Return a '1' signal for ``width`` number of timesteps starting at timestep
    ``start``, with ``interval`` number of timesteps between each subsequent leading
    edge. Returns 0 at all other timesteps.

    String notation: ``(repeated_pulse START INTERVAL [WIDTH=1])``

    Example:
        .. code-block:: python

            >>> import reno as r
            >>> m = r.Model()
            >>> m.v0 = r.Variable(r.repeated_pulse(4, 4, 2))
            >>> m()
            >>> m.v0.value
            array([[0, 0, 0, 0, 1, 1, 0, 0, 1, 1]])

            >>> m.v0.eq = r.repeated_pulse(0, 3, 1)
            >>> m()
            >>> m.v0.value
            array([[1, 0, 0, 1, 0, 0, 1, 0, 0, 1]])
    """

    def __init__(
        self,
        start: EquationOrValue,
        interval: EquationOrValue,
        width: EquationOrValue = 1,
    ):
        t = reno.components.TimeRef()
        self.sub_eq = piecewise(
            [0, 1],
            [
                (t < start) | ((t - start) % interval >= width),
                (t >= start) & ((t - start) % interval < width),
            ],
        )
        super().__init__(start, interval, width, self.sub_eq)
        self.non_repr_part_indices.append(3)  # ignore sub_eq in parsing/str

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{repeated\\_pulse}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)}, {self.sub_equation_parts[2].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        # return self.sub_equation_parts[3].eval(**kwargs)
        return self.sub_eq.eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        # return self.sub_equation_parts[3].pt(**refs)
        return self.sub_eq.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        # return self.sub_equation_parts[3].pt_str(**refs)
        return self.sub_eq.pt_str(**refs)


class step(reno.components.Operation):
    """Return a specified value after a specified number of timesteps, otherwise 0.

    String notation: ``(step VALUE TIMESTEPS)``
    """

    def __init__(self, value: EquationOrValue, timesteps: EquationOrValue):
        t = reno.components.TimeRef()
        self.sub_eq = piecewise([0, value], [t < timesteps, t >= timesteps])
        super().__init__(value, timesteps, self.sub_eq)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{step}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.sub_equation_parts[2].eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[2].pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.sub_equation_parts[2].pt_str(**refs)


class delay1(reno.components.ExtendedOperation):
    """First order material delay, returns an exponential delay of the input.

    String notation: ``(delay1 INPUT DELAY_TIME)``
    """

    def __init__(self, input: EquationOrValue, delay_time: EquationOrValue):
        self.inflow = reno.Flow(input)
        self.delay_stock = reno.Stock()
        self.outflow = reno.Flow(self.delay_stock / delay_time)
        self.delay_stock += self.inflow
        self.delay_stock -= self.outflow
        super().__init__(
            [input, delay_time],
            {
                "inflow": self.inflow,
                "delay_stock": self.delay_stock,
                "outflow": self.outflow,
            },
        )

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{delay1}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.outflow.eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.outflow.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.outflow.pt_str(**refs)


class delay3(reno.components.ExtendedOperation):
    """Third order material delay, or three chained first order delays.

    String notation: ``(delay3 INPUT DELAY_TIME)``
    """

    def __init__(self, input: EquationOrValue, delay_time: EquationOrValue):
        self.delay1 = delay1(input, delay_time / 3)
        self.delay2 = delay1(self.delay1, delay_time / 3)
        self.delay3 = delay1(self.delay2, delay_time / 3)
        super().__init__([input, delay_time, self.delay3], {})
        # don't need to pass any implicit components up because the individual
        # delays should handle that.

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{delay3}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    # TODO: does this work just as delay3 or do we need to explicitly reference
    # outflow?
    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.delay3.eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.delay3.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.delay3.pt_str(**refs)


class smooth(reno.components.ExtendedOperation):
    """An information delay, material isn't necessarily preserved but the range is?

    String notation: ``(smooth INPUT ADJUSTMENT_TIME [INITIAL_VALUE=0])``
    """

    def __init__(
        self,
        input: EquationOrValue,
        adjustment_time: EquationOrValue,
        initial_value: EquationOrValue = 0,
    ):
        self.actual_value = reno.Variable(input, dtype=float)
        self.output = reno.Stock(init=initial_value, dtype=float)  # "perceived" value
        self.gap = reno.Variable(self.actual_value - self.output, dtype=float)
        self.adjustment = reno.Flow(self.gap / adjustment_time, dtype=float)
        self.output += self.adjustment
        super().__init__(
            [input, adjustment_time, initial_value],
            {
                "actual_value": self.actual_value,
                "output": self.output,
                "gap": self.gap,
                "adjustment": self.adjustment,
            },
        )

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{smooth}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)}, {self.sub_equation_parts[2].latex(**kwargs)})"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.output.eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.output.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.output.pt_str(**refs)


# ==================================================
# META
# ==================================================


class inflow(reno.components.Operation):
    """A purely semantic op to aid in diagramming that allows specifying a flow
    as an "inflow" to another flow. This does not impact any equations, but alters
    rendering to show a thicker "material" line between the two flows.

    This is relevant e.g. when a flow is purely a modification on some other flow,
    and is subsequently used as an inflow to a stock. This op helps avoid the
    separated "islands" that can crop up in certain circumstances

    String notation: ``(inflow FLOW)``
    """

    def __init__(self, flow: reno.components.Flow):
        super().__init__(flow)
        if not isinstance(flow, reno.components.Flow):
            raise TypeError(f"The inflow op must be on a Flow, not a {type(flow)}")

    def seek_refs(
        self, include_ref_types: bool = False
    ) -> list[reno.Reference] | dict[reno.Reference, list[str]]:
        if not include_ref_types:
            return [self.sub_equation_parts[0]]
        return {self.sub_equation_parts[0]: ["inflow"]}

    def get_shape(self) -> int:
        return self.sub_equation_parts[0].shape

    def get_type(self) -> type:
        return self.sub_equation_parts[0].dtype

    def op_latex(self, **kwargs: dict) -> str:
        return self.sub_equation_parts[0].latex(**kwargs)

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return self.sub_equation_parts[0].eval(**kwargs)

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return self.sub_equation_parts[0].pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        return self.sub_equation_parts[0].pt_str(**refs)


class outflows(reno.components.Operation):
    """Returns the combined value (sum) outflows from a stock in the (current?) timestep.

    String notation: ``(outflows STOCK)``
    """

    def __init__(self, stock: reno.components.Stock):
        # WAIT: optionally include a list of flows to exclude??
        super().__init__(stock)
        if not isinstance(stock, reno.components.Stock):
            raise TypeError(f"The outflows op must be on a Stock, not a {type(stock)}")

    def seek_refs(
        self, include_ref_types: bool = False
    ) -> list[reno.Reference] | dict[reno.Reference, list[str]]:
        # have to override because outflows is "substituting in" the sum of flows.
        # print("In outflows seek refs!")
        if not include_ref_types:
            return self.sub_equation_parts[0].out_flows
        else:
            return {flow: ["outflows"] for flow in self.sub_equation_parts[0].out_flows}

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.sub_equation_parts[0].latex(**kwargs)}.\\text{{outflows}}"

    def op_eval(self, **kwargs: dict) -> int | float | np.ndarray:
        return (
            self.sub_equation_parts[0]
            .combine_eqs(self.sub_equation_parts[0].out_flows)
            .eval(**kwargs)
        )

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        return (
            self.sub_equation_parts[0]
            .combine_eqs(self.sub_equation_parts[0].out_flows)
            .pt(**refs)
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        return (
            self.sub_equation_parts[0]
            .combine_eqs(self.sub_equation_parts[0].out_flows)
            .pt_str(**refs)
        )


# ==================================================
# DISTRIBUTIONS
# ==================================================


def dist_shape(dist: reno.components.Distribution, steps: int, dim: int) -> int | tuple:
    """Compute the shape/dimensions needed to populate the passed distribution."""
    if not dist.per_timestep and dim == 1:
        shape = None
        # shape = n
        # shape = (n, 1)
    elif dist.per_timestep and dim == 1:
        shape = (steps,)
        # shape = (n, steps)
        # shape = (n, steps, 1)
    elif dist.per_timestep and dim > 1:
        shape = (steps, dim)
        # shape = (n, steps, dim)
    else:
        shape = dim
        # shape = (n, dim)
    return shape


def dist_params(
    dist: reno.components.Distribution, refs: dict
) -> tuple[str, int, str, int]:
    """Extract any dunder variables in the refs passed from pymc.py for setting up
    parameters for the pymc converted distribution.
    """
    name = "dist" + str(id(dist))
    if "__PTNAME__" in refs:
        name = refs["__PTNAME__"]
    # dim = 1
    dim = dist.dim
    if "__DIM__" in refs:
        dim = refs["__DIM__"]
    dim_name = "vec"
    if "__DIMNAME__" in refs:
        dim_name = refs["__DIMNAME__"]
    seq = 0
    if "__PT_SEQ_LEN__" in refs:
        seq = refs["__PT_SEQ_LEN__"]
    return name, dim, dim_name, seq


def dist_dim_shape_args(dist: reno.components.Distribution, refs: dict) -> dict:
    _name, dim, dim_name, seq = dist_params(dist, refs)
    if not dist.per_timestep and dim == 1:
        return dict()
    elif dist.per_timestep and dim == 1:
        return dict(shape=(seq,), dims="t")
    elif dist.per_timestep and dim > 1:
        return dict(shape=(seq, dim), dims=("t", dim_name))
    else:
        return dict(shape=(dim,), dims=dim_name)


def dist_dim_shape_args_str(
    dist: reno.components.Distribution, refs: dict[str, str]
) -> str:
    _name, dim, dim_name, seq = dist_params(dist, refs)
    if not dist.per_timestep and dim == 1:
        return ""
    elif dist.per_timestep and dim == 1:
        return f', shape=({seq},), dims="t"'
    elif dist.per_timestep and dim > 1:
        return f', shape=({seq}, {dim}), dims=("t", "{dim_name}")'
    else:
        return f', shape=({dim},), dims="{dim_name}"'


def dist_extra_kwargs_str(
    dist: reno.components.Distribution, refs: dict[str, str]
) -> str:
    if len(dist._extra_pymc_kwargs) == 0:
        return ""
    string = ", "
    # string += ", ".join([f"{key}={value}" for key, value in dist._extra_pymc_kwargs.items()])
    new_strings = []
    for key, value in dist._extra_pymc_kwargs.items():
        if isinstance(value, reno.components.EquationPart):
            new_strings.append(f"{key}={value.pt_str(**refs)}")
        else:
            new_strings.append(f"{key}={value}")
    string += ", ".join(new_strings)
    return string


def dist_extra_kwargs(
    dist: reno.components.Distribution, refs: dict[str, pt.TensorVariable]
) -> dict[str, Any]:
    if len(dist._extra_pymc_kwargs) == 0:
        return {}
    new_args = {}
    for key, value in dist._extra_pymc_kwargs.items():
        if isinstance(value, reno.components.EquationPart):
            new_args[key] = value.pt(**refs)
        else:
            new_args[key] = value
    return new_args


class Normal(reno.components.Distribution):
    """Normal/Gaussian distribution.

    String notation: ``Normal(mean, std=1.0, per_timestep=False)``
    """

    def __init__(
        self,
        mean: int | float,
        std: int | float = 1.0,
        per_timestep: bool = False,
        dim: int = 1,
    ):
        super().__init__(mean, std, per_timestep=per_timestep, dim=dim)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\mathcal{{N}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)}^2)"

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        self.value = np.random.normal(
            self.sub_equation_parts[0].eval(),
            self.sub_equation_parts[1].eval(),
            size=dims,
        )

    def get_type(self) -> type:
        return float

    def __repr__(self) -> str:
        if not self.per_timestep:
            return f"Normal({self.clean_part_repr(0)}, {self.clean_part_repr(1)})"
        return f"Normal({self.clean_part_repr(0)}, {self.clean_part_repr(1)}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return pm.Normal(
            name,
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
            **dist_dim_shape_args(self, refs),
            **dist_extra_kwargs(self, refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)
        # return f'pm.Normal("{name}", {self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)}{dist_dim_shape_args_str(self, refs)})'
        return f'pm.Normal("{name}", {self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)}{dist_dim_shape_args_str(self, refs)}{dist_extra_kwargs_str(self, refs)})'


class Uniform(reno.components.Distribution):
    """Uniform/flat distribution across a provided range.

    String notation: ``Uniform(low=0.0, high=1.0, per_timestep=False)``
    """

    def __init__(
        self,
        low: float = 0.0,
        high: float = 1.0,
        per_timestep: bool = False,
        dim: int = 1,
    ):
        super().__init__(low, high, per_timestep=per_timestep, dim=dim)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\mathcal{{U}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def get_type(self) -> type:
        return float

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        self.value = np.random.uniform(
            self.sub_equation_parts[0].eval(),
            self.sub_equation_parts[1].eval(),
            size=dims,
        )

    def __repr__(self) -> str:
        if not self.per_timestep:
            return f"Uniform({self.clean_part_repr(0)}, {self.clean_part_repr(1)})"
        return f"Uniform({self.clean_part_repr(0)}, {self.clean_part_repr(1)}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return pm.Uniform(
            name,
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
            **dist_dim_shape_args(self, refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)
        return f'pm.Uniform("{name}", {self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)}{dist_dim_shape_args_str(self, refs)})'


class Triangular(reno.components.Distribution):
    """Triangular distribution with lower bound, upper bound, and mode.

    String notation: ``Triangular(lower=0.0, upper=1.0, c=0.5, per_timestep=False)``
    ``c`` is the most likely value of the distribution. Must be between ``lower`` and ``upper``.
    """

    def __init__(
        self,
        lower: float = 0.0,
        upper: float = 1.0,
        c: float = 0.5,
        per_timestep: bool = False,
        dim: int = 1,
    ):
        super().__init__(lower, upper, c, per_timestep=per_timestep, dim=dim)

    def op_latex(self, **kwargs: dict) -> str:
        return (
            f"\\text{{Triangular}}("
            f"{self.sub_equation_parts[0].latex(**kwargs)}, "
            f"{self.sub_equation_parts[1].latex(**kwargs)}, "
            f"{self.sub_equation_parts[2].latex(**kwargs)})"
        )

    def get_type(self) -> type:
        return float

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        lower = self.sub_equation_parts[0].eval()
        upper = self.sub_equation_parts[1].eval()
        c = self.sub_equation_parts[2].eval()
        self.value = np.random.triangular(lower, c, upper, size=dims)

    def __repr__(self) -> str:
        args = (
            f"{self.clean_part_repr(0)}, "
            f"{self.clean_part_repr(1)}, "
            f"{self.clean_part_repr(2)}"
        )
        if not self.per_timestep:
            return f"Triangular({args})"
        return f"Triangular({args}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return pm.Triangular(
            name,
            lower=self.sub_equation_parts[0].pt(**refs),
            upper=self.sub_equation_parts[1].pt(**refs),
            c=self.sub_equation_parts[2].pt(**refs),
            **dist_dim_shape_args(self, refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)
        lower = self.sub_equation_parts[0].pt_str(**refs)
        upper = self.sub_equation_parts[1].pt_str(**refs)
        c = self.sub_equation_parts[1].pt_str(**refs)
        return (
            f'pm.Triangular("{name}", lower={lower}, upper={upper}, c={c}'
            f"{dist_dim_shape_args_str(self, refs)})"
        )


class DiscreteUniform(reno.components.Distribution):
    """Uniform/flat distribution across a provided range, returning only integer values.

    Low and high are both inclusive

    String notation: ``DiscreteUniform(low=0, high=2, per_timestep=False)``
    """

    def __init__(
        self, low: int = 0, high: int = 2, per_timestep: bool = False, dim: int = 1
    ):
        super().__init__(low, high, per_timestep=per_timestep, dim=dim)

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{DiscreteUniform}}({self.sub_equation_parts[0].latex(**kwargs)}, {self.sub_equation_parts[1].latex(**kwargs)})"

    def get_type(self) -> type:
        return int

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        # add 1 to the high when we pass to randint - the upper bound is
        # exclusive, which doesn't match pymc's discrete uniform
        self.value = np.random.randint(
            self.sub_equation_parts[0].eval(),
            self.sub_equation_parts[1].eval() + 1,
            size=dims,
        )

    def __repr__(self) -> str:
        if not self.per_timestep:
            return (
                f"DiscreteUniform({self.clean_part_repr(0)}, {self.clean_part_repr(1)})"
            )
        return f"DiscreteUniform({self.clean_part_repr(0)}, {self.clean_part_repr(1)}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return pm.DiscreteUniform(
            name,
            self.sub_equation_parts[0].pt(**refs),
            self.sub_equation_parts[1].pt(**refs),
            **dist_dim_shape_args(self, refs),
        )

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)
        return f'pm.DiscreteUniform("{name}", {self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[1].pt_str(**refs)}{dist_dim_shape_args_str(self, refs)})'


class Bernoulli(reno.components.Distribution):
    """Discrete single event probability (p is probability of eval == 1).

    Specifying ``use_p_dist`` models p (in pymc) with an additional interpolated
    distribution with a prior pdf_points set at 0 and 1 with the 1-p, p values.

    String notation: ``Bernoulli(p, use_p_dist=False, per_timestep=False)``
    """

    def __init__(
        self,
        p: float,
        use_p_dist: bool = False,
        per_timestep: bool = False,
        dim: int = 1,
    ):
        super().__init__(p, per_timestep=per_timestep, dim=dim)
        self.use_p_dist = use_p_dist

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{Bernoulli}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        self.value = np.random.binomial(1, self.sub_equation_parts[0].eval(), dims)

    def get_type(self) -> type:
        return int

    def __repr__(self) -> str:
        if not self.use_p_dist and not self.per_timestep:
            return f"Bernoulli({self.clean_part_repr(0)})"
        return f"Bernoulli({self.clean_part_repr(0)}, {self.use_p_dist}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)

        inner_dist = self.sub_equation_parts[0].pt(**refs)
        if self.use_p_dist:
            inner_dist = pm.Interpolated(
                f"{name}_p",
                x_points=np.array([0.0, 1.0]),
                pdf_points=np.array(
                    [
                        1 - self.sub_equation_parts[0].pt(**refs),
                        self.sub_equation_parts[0].pt(**refs),
                    ]
                ),
            )
        return pm.Bernoulli(name, inner_dist, **dist_dim_shape_args(self, refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)

        inner_dist = self.sub_equation_parts[0].pt_str(**refs)
        if self.use_p_dist:
            inner_dist = f'pm.Interpolated("{name}_p", x_points=np.array([0.0, 1.0]), pdf_points=np.array([{1 - self.sub_equation_parts[0].pt_str(**refs)}, {self.sub_equation_parts[0].pt_str(**refs)}]))'
        return (
            f'pm.Bernoulli("{name}", {inner_dist}{dist_dim_shape_args_str(self, refs)})'
        )


class Categorical(reno.components.Distribution):
    """Random categorical distribution - you specify the probability per category,
    and the output is a set of category indices.

    Specifying ``use_p_dist`` models p (in pymc) with an additional dirichlet
    distribution with a prior of the passed p.

    String notation: ``Categorical(p, use_p_dist=False, per_timestep=False)``
    """

    def __init__(
        self,
        p: list[float],
        use_p_dist: bool = False,
        per_timestep: bool = False,
        dim: int = 1,
    ):
        super().__init__(p, per_timestep=per_timestep, dim=dim)
        self.use_p_dist = use_p_dist
        self.expected_arg_num_dims[0] = 1

    def op_latex(self, **kwargs: dict) -> str:
        return f"\\text{{Categorical}}({self.sub_equation_parts[0].latex(**kwargs)})"

    def get_type(self) -> type:
        return int

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        dims = dist_shape(self, steps, dim)
        # TODO: how would p_dist apply here? Should it?
        self.value = np.argmax(
            np.random.multinomial(1, self.sub_equation_parts[0].eval(), dims), axis=-1
        )

    def __repr__(self) -> str:
        return f"Categorical({self.clean_part_repr(0)}, {self.use_p_dist}, {self.per_timestep})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)

        inner_dist = self.sub_equation_parts[0].pt(**refs)
        if self.use_p_dist:
            inner_dist = pm.Dirichlet(
                f"{name}_p", self.sub_equation_parts[0].pt(**refs)
            )
        return pm.Categorical(name, inner_dist, **dist_dim_shape_args(self, refs))

    def pt_str(self, **refs: dict[str, str]) -> str:
        name, *_ = dist_params(self, refs)
        inner_dist = self.sub_equation_parts[0].pt_str(**refs)
        if self.use_p_dist:
            inner_dist = f'pm.Dirichlet("{name}_p", {self.p.pt_str(**refs)})'
        return f'pm.Categorical("{name}", {inner_dist}{dist_dim_shape_args_str(self, refs)})'


class List(reno.components.Distribution):
    """Tile passed list to the sample size so each value is hit roughly
    equally (dependent on exact sample size) and deterministically.
    """

    def __init__(self, values: list | np.ndarray | set):
        super().__init__()
        self.values = values
        self._sample_index = 0

    def op_latex(self, **kwargs: dict) -> str:
        return f"{self.values}"

    def get_shape(self) -> int:
        if isinstance(self.values, np.ndarray) and len(self.values.shape) == 2:
            return self.values.shape[1]
        if isinstance(self.values[0], (set, list)):
            return len(self.values[0])
        return 1

    def get_type(self) -> type:
        # TODO: this doesn't handle a value with a np array with shape > 2
        value = self.values
        # get to the first real value so we can determine type
        while isinstance(value, np.ndarray):
            value = value[0]
        while isinstance(value, (list, set)):
            value = value[0]

        if isinstance(value, np.floating):
            return float
        elif isinstance(value, np.integer):
            return int
        elif isinstance(value, bool):
            return bool
        return type(value)

    def populate(self, steps: int = 0, dim: int = 1) -> None:
        index = self._sample_index
        # repetitions = n / len(self.values)
        # # if the specified value is _larger_ than the samples, we have to
        # # truncate (and warn, does the user know this is what's happening?)
        # if repetitions < 1:
        #     warnings.warn(
        #         f"Not enough samples in simulation to hit every value in list '{self.values}', would require at least `n={len(self.values)}`",
        #         RuntimeWarning,
        #     )
        #     expanded = np.array(self.values)
        # else:
        #     expanded = np.tile(self.values, math.ceil(repetitions))
        # self.value = expanded[:n][index]

        self.value = self.values[index % len(self.values)]

        # handle repetitions for multidim lists
        # if dim > 1:
        #     if (
        #         isinstance(self.values, np.ndarray) and len(self.values.shape) == 1
        #     ) or not isinstance(self.values[0], (list, set)):
        #         self.value = np.repeat(np.expand_dims(self.value, axis=1), dim, axis=1)[index]

    def __repr__(self) -> str:
        return f"List({self.values})"

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return pm.Data(name, self.values)

    def pt_str(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        name, *_ = dist_params(self, refs)
        return f'pm.Data("{name}", {self.values})'


class Observation(reno.components.Distribution):
    """Likelihood distribution."""

    def __init__(
        self,
        ref: reno.components.Reference | reno.components.EquationPart,
        data: int | float | list | np.ndarray | pd.Series,
        *args: list,
        dist: type = Normal,
        **kwargs: dict,
    ):
        super().__init__()
        self.data = data
        self.ref = ref
        self.args = args
        self.kwargs = kwargs
        self.dist = dist

    def add_tensors(self, pymc_model: pm.Model) -> None:
        with pymc_model:
            dist = self.dist(
                reno.components._PTReference(pymc_model[self.ref.qual_name()]),
                *(self.args),
                **(self.kwargs),
            )
            dist._extra_pymc_kwargs["observed"] = self.data
            refs = {}
            refs["__PTNAME__"] = f"{self.ref.qual_name()}_likelihood"
            dist.pt(**refs)
            # if self.dist == Normal:
            #     pm.Normal(
            #         f"{self.ref.qual_name()}_likelihood",
            #         pymc_model[self.ref.qual_name()],
            #         *(self.args),
            #         **(self.kwargs),
            #         observed=self.data,
            #     )

    # TODO: dataset dimension?

    def pt(self, **refs: dict[str, pt.TensorVariable]) -> pt.TensorVariable:
        dist = self.dist(self.ref, *(self.args), **(self.kwargs))
        dist._extra_pymc_kwargs["observed"] = self.data
        refs["__PTNAME__"] = f"{self.ref.qual_name()}_likelihood"
        return dist.pt(**refs)

    def pt_str(self, **refs: dict[str, str]) -> str:
        dist = self.dist(self.ref, *(self.args), **(self.kwargs))
        dist._extra_pymc_kwargs["observed"] = self.data
        refs["__PTNAME__"] = f"{self.ref.qual_name()}_likelihood"
        return dist.pt_str(**refs)


# class Sweep(reno.components.Distribution):
#     """Similar in principle to ops.List, unimplemented idea for this is to
#     grab all variables that are sweeps and collectively make sure they are fully
#     permutated, rather than requiring user to manually make sure they change at
#     varying rates between samples."""
#
#     # TODO: semantically tells to ensure that for _all_ sweep dists
#     # in a system, make sure all value combinations are hit (if size allows, warn if
#     # doesn't)
#     def __init__(self, sweep_values: list | np.ndarray | set):
#         super().__init__()
#         self.sweep_values = sweep_values
#
#     def op_latex(self, **kwargs):
#         return f"\\text{{Sweep}}({self.sweep_values})"
#
#     def populate(self, n):
#         # TODO: this will be difficult to implement, need to find all other
#         # sweeps in system? We have no ref to that
#         pass
#
#     def __repr__(self):
#         return f"Sweep({self.sweep_values})"
#
