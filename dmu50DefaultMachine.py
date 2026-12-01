from types import SimpleNamespace

import jax.numpy as jnp


def dmu50DefaultMachine(toolLength_mm=0, workpieceOriginMCS_mm=None):
    # DMU50DEFAULTMACHINE Nominal geometry and travel limits for the DMU-50.
    # The default WCS origin is the B/C intersection at B=C=0.
    # Positive tool length places the TCP along the spindle's local -Z axis.

    if toolLength_mm is None:
        toolLength_mm = 0
    qBC = jnp.array([-250.0, -235.0, -575.0])
    if workpieceOriginMCS_mm is None:
        workpieceOriginMCS_mm = qBC

    workpieceOriginMCS_mm = jnp.asarray(workpieceOriginMCS_mm)
    if jnp.asarray(toolLength_mm).size != 1 or float(toolLength_mm) < 0:
        raise ValueError("toolLength_mm must be a nonnegative scalar.")
    if workpieceOriginMCS_mm.size != 3:
        raise ValueError("workpieceOriginMCS_mm must contain 3 elements.")

    machine = SimpleNamespace()

    # Rotary geometry in the machine coordinate system (MCS).
    machine.qBC_MCS_mm = qBC
    machine.rotary = SimpleNamespace()
    machine.rotary.B = SimpleNamespace(axis=jnp.array([0.0, 1.0, 0.0]), expSign=-1)
    machine.rotary.C = SimpleNamespace(axis=jnp.array([0.0, 0.0, 1.0]), expSign=-1)

    machine.limits = SimpleNamespace()
    machine.limits.names = ["X", "Y", "Z", "B", "C"]
    machine.limits.units = ["mm", "mm", "mm", "rad", "rad"]
    machine.limits.lower = jnp.array([-650, -520, -475, jnp.deg2rad(-35), jnp.deg2rad(-360)])
    machine.limits.upper = jnp.array([0, 0, 0, jnp.deg2rad(110), jnp.deg2rad(360)])

    # Zero-command poses of the workpiece and tool frames in MCS.
    machine.workpieceOriginMCS_mm = workpieceOriginMCS_mm.reshape(3)
    machine.gbw0 = jnp.eye(4).at[:3, 3].set(machine.workpieceOriginMCS_mm)
    machine.toolLength_mm = float(toolLength_mm)
    machine.gbt0 = jnp.eye(4).at[:3, 3].set(jnp.array([0.0, 0.0, -machine.toolLength_mm]))
    machine.tool = SimpleNamespace()
    machine.tool.point = jnp.array([0.0, 0.0, 0.0, 1.0])
    machine.tool.axis = jnp.array([0.0, 0.0, 1.0, 0.0])
    return machine
