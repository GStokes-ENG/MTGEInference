import jax.numpy as jnp


def makeDMU50ResultsTable(result):
    # MAKEDMU50RESULTSTABLE Human-readable table of volumetric predictions.

    q = result.commands
    pn = result.positionNominal_mm
    pa = result.positionActual_mm
    ep = 1000 * result.positionError_mm       # mm -> um
    er = 1e6 * result.orientationError_rad    # rad -> urad
    kn = result.toolAxisNominal
    ka = result.toolAxisActual

    output = {
        "X_cmd_mm": q[:, 0], "Y_cmd_mm": q[:, 1], "Z_cmd_mm": q[:, 2],
        "B_cmd_deg": jnp.rad2deg(q[:, 3]), "C_cmd_deg": jnp.rad2deg(q[:, 4]),
        "X_nominal_mm": pn[:, 0], "Y_nominal_mm": pn[:, 1], "Z_nominal_mm": pn[:, 2],
        "X_actual_mm": pa[:, 0], "Y_actual_mm": pa[:, 1], "Z_actual_mm": pa[:, 2],
        # "Ex_um": ep[:, 0], "Ey_um": ep[:, 1], "Ez_um": ep[:, 2],
        # "Eposition_um": 1000 * result.positionErrorMagnitude_mm,
        # "Rx_error_urad": er[:, 0], "Ry_error_urad": er[:, 1], "Rz_error_urad": er[:, 2],
        # "Eorientation_urad": 1e6 * result.orientationErrorAngle_rad,
        # "Etool_axis_urad": 1e6 * result.toolAxisErrorAngle_rad,
        # "I_nominal": kn[:, 0], "J_nominal": kn[:, 1], "K_nominal": kn[:, 2],
        # "I_actual": ka[:, 0], "J_actual": ka[:, 1], "K_actual": ka[:, 2],
        # "Outside_error_data_support": result.errorDataInfo.anyOutsideSupportByRow,
    }
    return output
