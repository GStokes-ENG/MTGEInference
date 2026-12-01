from types import SimpleNamespace

import jax
import jax.numpy as jnp


# ====================================================================
# Main spline evaluator
# ====================================================================

def spline(
    model,
    commands,
    valueSet="model",
    outOfRangePolicy="error",
    numCoeffs=12,
    degree=5
):

    commands = jnp.asarray(commands)

    # ----------------------------------------------------------------
    # Input checks
    # ----------------------------------------------------------------

    if commands.ndim == 1:
        commands = commands.reshape(1, -1)

    if commands.ndim != 2 or commands.shape[1] != 5:
        raise ValueError(
            "commands must have shape (n, 5)."
        )

    if valueSet not in (
        "model",
        "forward",
        "backward"
    ):
        raise ValueError(
            "valueSet must be 'model', 'forward', or 'backward'."
        )

    if outOfRangePolicy not in (
        "error",
        "clamp",
        "extrapolate"
    ):
        raise ValueError(
            "outOfRangePolicy must be 'error', 'clamp', or 'extrapolate'."
        )

    if numCoeffs <= degree:
        raise ValueError(
            "numCoeffs must be greater than spline degree."
        )

    # ----------------------------------------------------------------
    # Output arrays
    # ----------------------------------------------------------------

    n = commands.shape[0]

    numParams = model.parameterCount

    values = jnp.zeros(
        (n, numParams)
    )

    outside = jnp.zeros(
        (n, numParams),
        dtype=bool
    )

    queryUsed = jnp.full(
        (n, numParams),
        jnp.nan
    )

    axisColumns = {
        "X": 0,
        "Y": 1,
        "Z": 2,
        "B": 3,
        "C": 4
    }

    # Store spline information for each PDGE
    splines = {}

    # ================================================================
    # Loop through 41 error parameters
    # ================================================================

    for k in range(numParams):

        p = model.parameters[k]

        y = _selectValueLocal(
            p,
            valueSet
        )

        # ============================================================
        # PIGE
        # ============================================================

        if p.isConstant:

            values = values.at[:, k].set(
                jnp.asarray(y)
            )

            continue

        # ============================================================
        # PDGE
        # ============================================================

        xData = jnp.asarray(
            p.position
        )

        yData = jnp.asarray(
            y
        )

        # ------------------------------------------------------------
        # Fit B-spline to stored PDGE measurements
        #
        # knots  -> fixed
        # coeffs -> fitted values (later these can be inferred)
        # ------------------------------------------------------------

        knots, coeffs = _fitBSplineJAX(
            xData,
            yData,
            numCoeffs=numCoeffs,
            degree=degree
        )

        # Save spline information
        splines[p.name] = SimpleNamespace(
            knots=knots,
            coeffs=coeffs,
            degree=degree
        )
        
        # ------------------------------------------------------------
        # Select relevant commanded axis
        # ------------------------------------------------------------

        q = commands[
            :,
            axisColumns[p.inputAxis]
        ]

        # ------------------------------------------------------------
        # Convert radians -> degrees when required by dataset
        # ------------------------------------------------------------

        if p.positionUnit == "deg":

            q = jnp.rad2deg(q)

        # ============================================================
        # Periodic axis
        # ============================================================

        if p.isPeriodic:

            period = (
                p.domain[1]
                - p.domain[0]
            )

            q = (
                jnp.mod(
                    q - p.domain[0],
                    period
                )
                + p.domain[0]
            )

        # ============================================================
        # Non-periodic axis
        # ============================================================

        else:

            outside_k = (
                (q < p.domain[0])
                |
                (q > p.domain[1])
            )

            outside = outside.at[
                :, k
            ].set(
                outside_k
            )

            # --------------------------------------------------------
            # Error
            # --------------------------------------------------------

            if outOfRangePolicy == "error":

                if bool(jnp.any(outside_k)):

                    firstRow = int(
                        jnp.nonzero(
                            outside_k,
                            size=1
                        )[0][0]
                    )

                    raise ValueError(
                        f"{p.name} query at row "
                        f"{firstRow + 1} is "
                        f"{float(q[firstRow]):.9g} "
                        f"{p.positionUnit}, "
                        f"outside the dataset range "
                        f"[{float(p.domain[0]):.9g}, "
                        f"{float(p.domain[1]):.9g}] "
                        f"{p.positionUnit}."
                    )

            # --------------------------------------------------------
            # Clamp
            # --------------------------------------------------------

            elif outOfRangePolicy == "clamp":

                q = jnp.clip(
                    q,
                    p.domain[0],
                    p.domain[1]
                )

            # --------------------------------------------------------
            # Extrapolate
            # --------------------------------------------------------

            elif outOfRangePolicy == "extrapolate":

                pass

        # ------------------------------------------------------------
        # Save query positions
        # ------------------------------------------------------------

        queryUsed = queryUsed.at[
            :, k
        ].set(
            q
        )

        # ============================================================
        # Evaluate fitted spline at machine commands
        # ============================================================

        yCommand = _evaluateBSplineJAX(
            q,
            knots,
            coeffs,
            degree
        )

        # ============================================================
        # Store resulting PDGE values
        # ============================================================

        values = values.at[
            :, k
        ].set(
            yCommand
        )

    # ================================================================
    # Information
    # ================================================================

    info = SimpleNamespace()

    info.valueSet = valueSet

    info.outOfRangePolicy = (
        outOfRangePolicy
    )

    info.parameterOrder = (
        model.parameterOrder
    )

    info.outsideSupport = (
        outside
    )

    info.anyOutsideSupportByRow = (
        jnp.any(
            outside,
            axis=1
        )
    )

    info.outsideSupportCount = int(
        jnp.count_nonzero(
            outside
        )
    )

    info.queryUsed = (
        queryUsed
    )

    # B-spline information for every PDGE
    info.splines = splines
    print(jnp.unique(info.splines["DXX"].knots))
    print(info.splines["DXX"].coeffs)
    return values, info


# ====================================================================
# Select dataset
# ====================================================================

def _selectValueLocal(
    p,
    valueSet
):

    if valueSet == "model":

        return p.modelValue

    elif valueSet == "forward":

        return p.forwardValue

    elif valueSet == "backward":

        return p.backwardValue

    else:

        raise ValueError(
            "Unknown valueSet."
        )


# ====================================================================
# Construct fixed B-spline knots
# ====================================================================

def _makeBSplineKnots(
    position,
    numCoeffs=10,
    degree=5
):

    position = jnp.asarray(
        position
    )

    if numCoeffs <= degree:

        raise ValueError(
            "numCoeffs must be greater than degree."
        )

    xmin = jnp.min(
        position
    )

    xmax = jnp.max(
        position
    )

    # ------------------------------------------------------------
    # Number of internal knots
    # ------------------------------------------------------------

    numInternal = (
        numCoeffs
        - degree
        - 1
    )

    # ------------------------------------------------------------
    # Uniformly spaced internal knots
    # ------------------------------------------------------------

    if numInternal > 0:

        internal = jnp.linspace(
            xmin,
            xmax,
            numInternal + 2
        )[1:-1]

    else:

        internal = jnp.array(
            [],
            dtype=position.dtype
        )

    # ------------------------------------------------------------
    # Clamped knot vector
    # ------------------------------------------------------------

    knots = jnp.concatenate([
        jnp.repeat(
            xmin,
            degree + 1
        ),
        internal,
        jnp.repeat(
            xmax,
            degree + 1
        )
    ])

    return knots


# ====================================================================
# B-spline basis matrix
# ====================================================================

def _bsplineBasis(
    x,
    knots,
    degree,
    numCoeffs
):

    x = jnp.asarray(
        x
    )

    knots = jnp.asarray(
        knots
    )

    # ================================================================
    # Degree-zero basis
    # ================================================================

    B = (
        (
            x[:, None]
            >=
            knots[:-1][None, :]
        )
        &
        (
            x[:, None]
            <
            knots[1:][None, :]
        )
    ).astype(
        x.dtype
    )

    # ================================================================
    # Cox-de Boor recursion
    # ================================================================

    for d in range(
        1,
        degree + 1
    ):

        nBasis = (
            knots.shape[0]
            - d
            - 1
        )

        # ------------------------------------------------------------
        # Left side
        # ------------------------------------------------------------

        leftDen = (
            knots[
                d:d + nBasis
            ]
            -
            knots[
                :nBasis
            ]
        )

        leftNum = (
            x[:, None]
            -
            knots[
                :nBasis
            ][None, :]
        )

        safeLeftDen = jnp.where(
            leftDen != 0.0,
            leftDen,
            1.0
        )

        leftFactor = (
            leftNum
            /
            safeLeftDen[None, :]
        )

        leftFactor = jnp.where(
            leftDen[None, :] != 0.0,
            leftFactor,
            0.0
        )

        left = (
            leftFactor
            *
            B[:, :nBasis]
        )

        # ------------------------------------------------------------
        # Right side
        # ------------------------------------------------------------

        rightDen = (
            knots[
                d + 1:
                d + 1 + nBasis
            ]
            -
            knots[
                1:
                1 + nBasis
            ]
        )

        rightNum = (
            knots[
                d + 1:
                d + 1 + nBasis
            ][None, :]
            -
            x[:, None]
        )

        safeRightDen = jnp.where(
            rightDen != 0.0,
            rightDen,
            1.0
        )

        rightFactor = (
            rightNum
            /
            safeRightDen[None, :]
        )

        rightFactor = jnp.where(
            rightDen[None, :] != 0.0,
            rightFactor,
            0.0
        )

        right = (
            rightFactor
            *
            B[
                :,
                1:nBasis + 1
            ]
        )

        B = (
            left
            +
            right
        )

    # ================================================================
    # Final basis
    # ================================================================

    B = B[
        :,
        :numCoeffs
    ]

    # ================================================================
    # Exact right endpoint
    #
    # For clamped spline:
    #
    # B_last(xmax) = 1
    # ================================================================

    atRightEndpoint = jnp.isclose(
        x,
        knots[-1]
    )

    rightBasis = jnp.zeros(
        numCoeffs,
        dtype=x.dtype
    )

    rightBasis = (
        rightBasis.at[-1].set(
            1.0
        )
    )

    B = jnp.where(
        atRightEndpoint[:, None],
        rightBasis[None, :],
        B
    )

    return B


# ====================================================================
# Fit B-spline using JAX least squares
# ====================================================================

def _fitBSplineJAX(
    x,
    y,
    numCoeffs=10,
    degree=5
):

    x = jnp.asarray(
        x
    )

    y = jnp.asarray(
        y
    )

    # ------------------------------------------------------------
    # Sort measured data
    # ------------------------------------------------------------

    order = jnp.argsort(
        x
    )

    x = x[order]
    y = y[order]

    # ------------------------------------------------------------
    # Fixed knots
    # ------------------------------------------------------------

    knots = _makeBSplineKnots(
        x,
        numCoeffs=numCoeffs,
        degree=degree
    )

    # ------------------------------------------------------------
    # Design matrix
    #
    # y ≈ B c
    # ------------------------------------------------------------

    B = _bsplineBasis(
        x,
        knots,
        degree,
        numCoeffs
    )

    # ------------------------------------------------------------
    # Least-squares fit
    #
    # c* = argmin ||B c - y||²
    # ------------------------------------------------------------

    coeffs, _, _, _ = (
        jnp.linalg.lstsq(
            B,
            y,
            rcond=None
        )
    )

    return knots, coeffs


# ====================================================================
# Evaluate B-spline using JAX
# ====================================================================

def _evaluateBSplineJAX(
    x,
    knots,
    coeffs,
    degree=5
):

    x = jnp.asarray(
        x
    )

    knots = jnp.asarray(
        knots
    )

    coeffs = jnp.asarray(
        coeffs
    )

    # ------------------------------------------------------------
    # Allow scalar query
    # ------------------------------------------------------------

    scalarInput = (
        x.ndim == 0
    )

    if scalarInput:

        x = x[None]

    # ------------------------------------------------------------
    # Number of coefficients
    # ------------------------------------------------------------

    numCoeffs = (
        coeffs.shape[0]
    )

    # ------------------------------------------------------------
    # B-spline basis
    # ------------------------------------------------------------

    B = _bsplineBasis(
        x,
        knots,
        degree,
        numCoeffs
    )

    # ------------------------------------------------------------
    # Evaluate
    #
    # f(x) = B(x)c
    # ------------------------------------------------------------

    y = (
        B
        @
        coeffs
    )

    if scalarInput:

        return y[0]

    return y