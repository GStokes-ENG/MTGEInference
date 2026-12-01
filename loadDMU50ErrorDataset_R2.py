from pathlib import Path
import csv
import jax.numpy as jnp


# ---------------------------------------------------------------------
# Fixed parameter ordering
# ---------------------------------------------------------------------

ERROR_ORDER = [
    "DXX", "DYX", "DZX", "EXX", "EYX", "EZX",
    "DYY", "DXY", "DZY", "EXY", "EYY", "EZY",
    "DZZ", "DXZ", "DYZ", "EXZ", "EYZ", "EZZ",
    "SXY", "SYZ", "SXZ", "DXOC", "DYOC", "DXOB", "DZOB",
    "SAOB", "SCOB", "SAOC", "SBOC",
    "DXB", "DYB", "DZB", "EXB", "EYB", "EZB",
    "DXC", "DYC", "DZC", "EXC", "EYC", "EZC",
]


# ---------------------------------------------------------------------
# Simple container for one geometric error
# ---------------------------------------------------------------------

class ErrorParam:
    pass

def loadDMU50ErrorDataset(csvPath=None):

    # -------------------------------------------------------------
    # Find CSV
    # -------------------------------------------------------------

    if csvPath is None:

        modelRoot = Path(__file__).resolve().parent.parent

        csvPath = (
            modelRoot
            / "data"
            / "DMU50_41_error_parameters_forward_backward.csv"
        )

    csvPath = Path(csvPath)

    header = [
        "parameter_index",
        "parameter",
        "parameter_class",
        "parameter_subclass",
        "machine_axis",
        "error_kind",
        "position_value",
        "position_unit",
        "source_measurement_unit",
        "forward_value",
        "backward_value",
        "model_value",
        "value_unit",
        "unit_conversion_to_model",
        "forward_definition",
        "backward_definition",
        "model_value_definition",
        "processing_stage",
        "source_key",
        "manual_review_status",
    ]

    with csvPath.open(
        newline="",
        encoding="utf-8-sig"
    ) as stream:

        reader = csv.reader(stream)

        fileHeader = next(reader, [])

        if len(fileHeader) != len(header):

            raise ValueError(
                f"Expected {len(header)} CSV columns; "
                f"found {len(fileHeader)}."
            )

        data = []

        for rowNumber, row in enumerate(reader, start=2):

            if not row:
                continue

            if len(row) != len(header):

                raise ValueError(
                    f"CSV row {rowNumber} has {len(row)} columns; "
                    f"expected {len(header)}."
                )

            data.append(
                dict(zip(header, row))
            )

    rowCount = len(data)

    if rowCount not in (4265, 4925):

        raise ValueError(
            f"Expected 4,265 or 4,925 data rows; "
            f"found {rowCount}."
        )


    approvedRows = [
        row["manual_review_status"]
        == "APPROVED_BY_USER_2026-07-16"
        for row in data
    ]


    surrogateRows = [
        row["manual_review_status"].startswith(
            "SURROGATE_EXTENSION_NOT_A_MEASUREMENT"
        )
        for row in data
    ]


    if any(
        not approved and not surrogate
        for approved, surrogate
        in zip(approvedRows, surrogateRows)
    ):

        raise ValueError(
            "At least one dataset row has neither the original "
            "approval nor the explicit surrogate-extension label."
        )


    # -------------------------------------------------------------
    # Original dataset
    # -------------------------------------------------------------

    if rowCount == 4265:

        if (
            sum(approvedRows) != 4265
            or any(surrogateRows)
        ):

            raise ValueError(
                "The 4,265-row dataset must contain only "
                "original approved rows."
            )


    # -------------------------------------------------------------
    # Dataset containing B-axis surrogate extension
    # -------------------------------------------------------------

    if rowCount == 4925:

        bNames = {
            "DXB",
            "DYB",
            "DZB",
            "EXB",
            "EYB",
            "EZB",
        }

        validSurrogate = [

            surrogate
            and row["parameter"] in bNames
            and int(row["parameter_index"]) in range(30, 36)
            and (
                float(row["position_value"]) < 0
                or float(row["position_value"]) > 90
            )

            for row, surrogate
            in zip(data, surrogateRows)
        ]


        if (
            sum(approvedRows) != 4265
            or sum(surrogateRows) != 660
            or any(
                surrogate != valid
                for surrogate, valid
                in zip(surrogateRows, validSurrogate)
            )
        ):

            raise ValueError(
                "The integrated dataset must contain exactly "
                "4,265 original rows and 660 labelled B-axis "
                "surrogate rows outside the measured 0--90 deg interval."
            )


    # -------------------------------------------------------------
    # Build dictionary of error parameters
    #
    # errors["EYX"]
    # errors["EYX"].position
    # errors["EYX"].modelValue
    # etc.
    # -------------------------------------------------------------

    errors = {}


    for k, name in enumerate(ERROR_ORDER):

        # CSV uses indices 1 ... 41
        csvIndex = k + 1

        rows = [
            row
            for row in data
            if int(row["parameter_index"]) == csvIndex
        ]


        if not rows:

            raise ValueError(
                f"Parameter index {csvIndex} is absent."
            )


        namesAtIndex = {
            row["parameter"]
            for row in rows
        }


        if namesAtIndex != {name}:

            raise ValueError(
                f"Parameter index {csvIndex} does not "
                f"match expected name {name}."
            )


        # ---------------------------------------------------------
        # Create one error object
        # ---------------------------------------------------------

        p = ErrorParam()

        # Python/JAX column index: 0 ... 40
        p.index = k

        p.name = name

        p.parameterClass = rows[0]["parameter_class"]

        p.subclass = rows[0]["parameter_subclass"]

        p.inputAxis = rows[0]["machine_axis"]

        p.positionUnit = rows[0]["position_unit"]

        p.valueUnit = rows[0]["value_unit"]


        p.isConstant = (
            p.parameterClass == "PIGE"
        )

        p.isPeriodic = (
            p.inputAxis == "C"
        )


        # ---------------------------------------------------------
        # PIGE
        # ---------------------------------------------------------

        if p.isConstant:

            p.position = jnp.asarray([])

            p.domain = jnp.asarray([])


            p.forwardValue = jnp.asarray(
                float(rows[0]["forward_value"])
            )

            p.backwardValue = jnp.asarray(
                float(rows[0]["backward_value"])
            )

            p.modelValue = jnp.asarray(
                float(rows[0]["model_value"])
            )


        # ---------------------------------------------------------
        # PDGE
        # ---------------------------------------------------------

        else:

            p.position = jnp.asarray([
                float(row["position_value"])
                for row in rows
            ])


            p.forwardValue = jnp.asarray([
                float(row["forward_value"])
                for row in rows
            ])


            p.backwardValue = jnp.asarray([
                float(row["backward_value"])
                for row in rows
            ])


            p.modelValue = jnp.asarray([
                float(row["model_value"])
                for row in rows
            ])


            # Sort by axis position

            order = jnp.argsort(
                p.position
            )


            p.position = (
                p.position[order]
            )

            p.forwardValue = (
                p.forwardValue[order]
            )

            p.backwardValue = (
                p.backwardValue[order]
            )

            p.modelValue = (
                p.modelValue[order]
            )


            # Check finite values

            sampledValues = jnp.concatenate([
                p.position,
                p.forwardValue,
                p.backwardValue,
                p.modelValue,
            ])


            if not bool(
                jnp.all(
                    jnp.isfinite(sampledValues)
                )
            ):

                raise ValueError(
                    f"Nonfinite sampled data found for {p.name}."
                )


            # Position grid must be unique

            if bool(
                jnp.any(
                    jnp.diff(p.position) <= 0
                )
            ):

                raise ValueError(
                    f"The position grid for "
                    f"{p.name} is not unique."
                )


            p.domain = jnp.array([
                p.position[0],
                p.position[-1],
            ])


        # ---------------------------------------------------------
        # Store by error name
        # ---------------------------------------------------------

        errors[name] = p


    # -------------------------------------------------------------
    # Verify ordering
    # -------------------------------------------------------------

    if list(errors.keys()) != ERROR_ORDER:

        raise ValueError(
            "The fixed 41-parameter order failed."
        )
    
    if rowCount == 4925:

        expectedBGrid = jnp.arange(
            -35,
            110.5,
            0.5
        )


        for name in [
            "DXB",
            "DYB",
            "DZB",
            "EXB",
            "EYB",
            "EZB",
        ]:

            p = errors[name]


            if (
                p.position.size
                != expectedBGrid.size

                or float(
                    jnp.max(
                        jnp.abs(
                            p.position
                            - expectedBGrid
                        )
                    )
                ) > 1e-12
            ):

                raise ValueError(
                    f"{name} does not cover "
                    "-35:0.5:110 deg."
                )


    # -------------------------------------------------------------
    # Return errors dictionary
    # -------------------------------------------------------------

    return errors