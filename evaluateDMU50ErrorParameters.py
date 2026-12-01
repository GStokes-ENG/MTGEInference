from types import SimpleNamespace

import jax.numpy as jnp


def evaluateDMU50ErrorParameters(model, commands, valueSet=None,
                                  outOfRangePolicy=None):
    # EVALUATEDMU50ERRORPARAMETERS Interpolate the error dataset at each command.
    # valueSet is 'model', 'forward', or 'backward'. outOfRangePolicy is
    # 'error', 'clamp', or 'extrapolate'. C-axis profiles wrap periodically.

    # if valueSet is None:
    #     valueSet = model.defaultValueSet
    # if outOfRangePolicy is None:
    #     outOfRangePolicy = model.defaultOutOfRangePolicy
    # if valueSet not in ("model", "forward", "backward"):
    #     raise ValueError("valueSet must be 'model', 'forward', or 'backward'.")
    # if outOfRangePolicy not in ("error", "clamp", "extrapolate"):
    #     raise ValueError("outOfRangePolicy must be 'error', 'clamp', or 'extrapolate'.")
    # commands = jnp.asarray(commands)
    # if commands.ndim == 1:
    #     commands = commands.reshape(1, -1)
    # if commands.ndim != 2 or commands.shape[1] != 5:
    #     raise ValueError("commands must have shape (n, 5).")

    n = commands.shape[0]
    values = jnp.zeros((n, model.parameterCount))
    outside = jnp.zeros((n, model.parameterCount), dtype=bool)
    queryUsed = jnp.full((n, model.parameterCount), jnp.nan)
    axisColumns = {"X": 0, "Y": 1, "Z": 2, "B": 3, "C": 4}

    for k in range(model.parameterCount):
        p = model.parameters[k]
        y = _selectValueLocal(p, valueSet)
        if p.isConstant:
            values = values.at[:, k].set(y)
            continue

        q = commands[:, axisColumns[p.inputAxis]]
        if p.positionUnit == "deg":
            q = jnp.rad2deg(q)

        if p.isPeriodic:
            period = p.domain[1] - p.domain[0]
            q = jnp.mod(q - p.domain[0], period) + p.domain[0]

        else:
            outside_k = (q < p.domain[0]) | (q > p.domain[1])
            outside = outside.at[:, k].set(outside_k)
            if outOfRangePolicy == "error":
                if bool(jnp.any(outside_k)):
                    firstRow = int(jnp.nonzero(outside_k, size=1)[0][0])
                    raise ValueError(
                        f"{p.name} query at row {firstRow + 1} is {float(q[firstRow]):.9g} "
                        f"{p.positionUnit}, outside the dataset range "
                        f"[{float(p.domain[0]):.9g}, {float(p.domain[1]):.9g}] {p.positionUnit}."
                    )
                
            elif outOfRangePolicy == "clamp":
                q = jnp.clip(q, p.domain[0], p.domain[1])
                
            elif outOfRangePolicy == "extrapolate":
                # interp1 is called with explicit extrapolation below.
                pass

        queryUsed = queryUsed.at[:, k].set(q)
        values = values.at[:, k].set(_pchip_interpolate(p.position, y, q))

    info = SimpleNamespace()
    info.valueSet = valueSet
    info.outOfRangePolicy = outOfRangePolicy
    info.parameterOrder = model.parameterOrder
    info.outsideSupport = outside
    info.anyOutsideSupportByRow = jnp.any(outside, axis=1)
    info.outsideSupportCount = int(jnp.count_nonzero(outside))
    info.queryUsed = queryUsed
    return values, info


def _selectValueLocal(p, valueSet):
    if valueSet == "model":
        y = p.modelValue
    elif valueSet == "forward":
        y = p.forwardValue
    elif valueSet == "backward":
        y = p.backwardValue
    return y


def _pchip_interpolate(x, y, q):
    """JAX implementation of shape-preserving piecewise cubic interpolation."""
    x = jnp.asarray(x)
    y = jnp.asarray(y)
    q = jnp.asarray(q)
    h = jnp.diff(x)
    slopes = jnp.diff(y) / h

    def endpoint_slope(h0, h1, slope0, slope1):
        derivative = ((2 * h0 + h1) * slope0 - h0 * slope1) / (h0 + h1)
        derivative = jnp.where(jnp.sign(derivative) != jnp.sign(slope0), 0.0, derivative)
        derivative = jnp.where(
            (jnp.sign(slope0) != jnp.sign(slope1)) & (jnp.abs(derivative) > 3 * jnp.abs(slope0)),
            3 * slope0,
            derivative,
        )
        return derivative

    same_sign = (slopes[:-1] * slopes[1:]) > 0
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    middle = (w1 + w2) / (w1 / slopes[:-1] + w2 / slopes[1:])
    middle = jnp.where(same_sign, middle, 0.0)
    first = endpoint_slope(h[0], h[1], slopes[0], slopes[1])
    last = endpoint_slope(h[-1], h[-2], slopes[-1], slopes[-2])
    derivatives = jnp.concatenate([first[None], middle, last[None]])

    interval = jnp.clip(jnp.searchsorted(x, q, side="right") - 1, 0, x.size - 2)
    interval_h = x[interval + 1] - x[interval]
    t = (q - x[interval]) / interval_h
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2

    return (h00 * y[interval] + h10 * interval_h * derivatives[interval]
            + h01 * y[interval + 1] + h11 * interval_h * derivatives[interval + 1])
