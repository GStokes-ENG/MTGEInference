import csv
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp


def loadDMU50ErrorDataset(csvPath=None):
    # LOADDMU50ERRORDATASET Read the 41 geometric error profiles and constants.
    # Values are in mm and rad; no unit conversion or smoothing is applied.
    # The included dataset has 4,265 original rows and 660 labelled B-axis
    # surrogate rows. The original-only 4,265-row format is also accepted.

    if csvPath is None:
        modelRoot = Path(__file__).resolve().parent.parent
        csvPath = (
            modelRoot
            / "data"
            / "DMU50_41_error_parameters_forward_backward.csv"
        )

    csvPath = Path(csvPath)

    if not csvPath.is_file():
        raise FileNotFoundError(
            f"The consolidated 41-parameter CSV was not found:\n{csvPath}"
        )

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

    with csvPath.open(newline="", encoding="utf-8-sig") as stream:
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

            data.append(dict(zip(header, row)))

    rowCount = len(data)

    if rowCount not in (4265, 4925):
        raise ValueError(
            f"Expected 4,265 or 4,925 data rows; found {rowCount}."
        )

    approvedRows = [
        row["manual_review_status"] == "APPROVED_BY_USER_2026-07-16"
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
        for approved, surrogate in zip(approvedRows, surrogateRows)
    ):
        raise ValueError(
            "At least one dataset row has neither the original approval "
            "nor the explicit surrogate-extension label."
        )

    if rowCount == 4265:
        if sum(approvedRows) != 4265 or any(surrogateRows):
            raise ValueError(
                "The 4,265-row dataset must contain only original approved rows."
            )

    if rowCount == 4925:
        bNames = {"DXB", "DYB", "DZB", "EXB", "EYB", "EZB"}

        validSurrogate = [
            surrogate
            and row["parameter"] in bNames
            and int(row["parameter_index"]) in range(30, 36)
            and (
                float(row["position_value"]) < 0
                or float(row["position_value"]) > 90
            )
            for row, surrogate in zip(data, surrogateRows)
        ]

        if (
            sum(approvedRows) != 4265
            or sum(surrogateRows) != 660
            or any(
                surrogate != valid
                for surrogate, valid in zip(surrogateRows, validSurrogate)
            )
        ):
            raise ValueError(
                "The integrated dataset must contain exactly 4,265 "
                "original rows and 660 labelled B-axis surrogate rows "
                "outside the measured 0--90 deg interval."
            )

    expectedOrder = [
        "DXX", "DYX", "DZX", "EXX", "EYX", "EZX",
        "DYY", "DXY", "DZY", "EXY", "EYY", "EZY",
        "DZZ", "DXZ", "DYZ", "EXZ", "EYZ", "EZZ",
        "SXY", "SYZ", "SXZ", "DXOC", "DYOC", "DXOB", "DZOB",
        "SAOB", "SCOB", "SAOC", "SBOC",
        "DXB", "DYB", "DZB", "EXB", "EYB", "EZB",
        "DXC", "DYC", "DZC", "EXC", "EYC", "EZC",
    ]

    parameters = []

    for k in range(1, 42):
        rows = [
            row for row in data
            if int(row["parameter_index"]) == k
        ]

        if not rows:
            raise ValueError(f"Parameter index {k} is absent.")

        namesAtIndex = {row["parameter"] for row in rows}

        if namesAtIndex != {expectedOrder[k - 1]}:
            raise ValueError(
                f"Parameter index {k} does not match expected name "
                f"{expectedOrder[k - 1]}."
            )

        p = ErrorParam()

        p.index = k
        p.name = expectedOrder[k - 1]
        p.parameterClass = rows[0]["parameter_class"]
        p.subclass = rows[0]["parameter_subclass"]
        p.inputAxis = rows[0]["machine_axis"]
        p.positionUnit = rows[0]["position_unit"]
        p.valueUnit = rows[0]["value_unit"]

        p.isConstant = p.parameterClass == "PIGE"
        p.isPeriodic = p.inputAxis == "C"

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

        else:
            p.position = jnp.asarray([
                float(row["position_value"]) for row in rows
            ])
            p.forwardValue = jnp.asarray([
                float(row["forward_value"]) for row in rows
            ])
            p.backwardValue = jnp.asarray([
                float(row["backward_value"]) for row in rows
            ])
            p.modelValue = jnp.asarray([
                float(row["model_value"]) for row in rows
            ])

            order = jnp.argsort(p.position)

            p.position = p.position[order]
            p.forwardValue = p.forwardValue[order]
            p.backwardValue = p.backwardValue[order]
            p.modelValue = p.modelValue[order]

            sampledValues = jnp.concatenate([
                p.position,
                p.forwardValue,
                p.backwardValue,
                p.modelValue,
            ])

            if not bool(jnp.all(jnp.isfinite(sampledValues))):
                raise ValueError(
                    f"Nonfinite sampled data found for {p.name}."
                )

            if bool(jnp.any(jnp.diff(p.position) <= 0)):
                raise ValueError(
                    f"The position grid for {p.name} is not unique."
                )

            p.domain = jnp.array([
                p.position[0],
                p.position[-1],
            ])

        parameters.append(p)

    if [p.name for p in parameters] != expectedOrder:
        raise ValueError("The fixed 41-parameter order failed.")

    #model = SimpleNamespace()
    class modelParams:
        pass

    model = modelParams

    if rowCount == 4925:
        expectedBGrid = jnp.arange(-35, 110.5, 0.5)

        for name in ["DXB", "DYB", "DZB", "EXB", "EYB", "EZB"]:
            p = next(p for p in parameters if p.name == name)

            if (
                p.position.size != expectedBGrid.size
                or float(
                    jnp.max(jnp.abs(p.position - expectedBGrid))
                ) > 1e-12
            ):
                raise ValueError(
                    f"{name} does not cover -35:0.5:110 deg."
                )

        model.schemaVersion = (
            "DMU50_41_WITH_B_WORKSPACE_SURROGATE_V1_2026_07_27"
        )

    else:
        model.schemaVersion = (
            "DMU50_41_CONSOLIDATED_CSV_V1_2026_07_16"
        )

    model.csvPath = str(csvPath)
    model.rowCount = rowCount
    model.measuredOrOriginalRowCount = sum(approvedRows)
    model.surrogateRowCount = sum(surrogateRows)
    model.containsSurrogateExtension = any(surrogateRows)
    model.parameterCount = 41
    model.parameterOrder = expectedOrder
    model.parameters = parameters

    #model.index = SimpleNamespace()
    model.index = modelParams

    for k in range(41):     ## SETS THE INDEX = to the parameter name, ie index, "EXX",0 => model.EXX = 0
        setattr(model.index, parameters[k].name, k)     

    model.interpolation = (
        "Shape-preserving cubic interpolation (pchip); C profiles are "
        "evaluated periodically. No new smoothing or unit conversion."
    )

    model.defaultValueSet = "model"
    model.defaultOutOfRangePolicy = "error"

    model.qualifications = [
        "EXX, EYY, and EZZ are unmeasured and fixed to zero.",
        "Rotary PDGEs are mean-referenced; absolute DC terms are not identified.",
        "Rotary physical polarity is conditional on fixture-direction evidence.",
        "Squareness signs must remain consistent with the Xiang transform convention.",
    ]

    if model.containsSurrogateExtension:
        model.qualifications.append(
            "B-axis PDGEs outside 0--90 deg are validation-weighted "
            "surrogates for simulation/training augmentation, not measurements."
        )

    return model


# def _emptyParameterLocal():
#     return SimpleNamespace(
#         index=0,
#         name="",
#         parameterClass="",
#         subclass="",
#         inputAxis="",
#         positionUnit="",
#         valueUnit="",
#         position=jnp.asarray([]),
#         forwardValue=jnp.asarray([]),
#         backwardValue=jnp.asarray([]),
#         modelValue=jnp.asarray([]),
#         isConstant=False,
#         isPeriodic=False,
#         domain=jnp.asarray([]),
#     )

class ErrorParam:
    def __init__(self):
        index=0,
        name="",
        parameterClass="",
        subclass="",
        inputAxis="",
        positionUnit="",
        valueUnit="",
        position=jnp.asarray([]),
        forwardValue=jnp.asarray([]),
        backwardValue=jnp.asarray([]),
        modelValue=jnp.asarray([]),
        isConstant=False,
        isPeriodic=False,
        domain=jnp.asarray([]),




if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)

    model = loadDMU50ErrorDataset()

    # print(f"Dataset: {model.csvPath}")
    # print(f"Rows: {model.rowCount}")
    # print(f"Parameters: {model.parameterCount}")
    # print(f"Surrogate rows: {model.surrogateRowCount}")