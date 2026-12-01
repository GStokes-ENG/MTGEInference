from types import SimpleNamespace

import jax.numpy as jnp


def validateDMU50Commands(machine, commands, throwOnViolation=True):
    # VALIDATEDMU50COMMANDS Check [X Y Z B C] commands against physical limits.
    #
    # Linear units are mm and rotary units are radians.

    if throwOnViolation is None:
        throwOnViolation = True
    commands = jnp.asarray(commands)
    if commands.ndim == 1:
        commands = commands.reshape(1, -1)
    if commands.ndim != 2 or commands.shape[1] != 5:
        raise ValueError("commands must have shape (n, 5).")
    tolerance = 1e-10
    below = commands < machine.limits.lower - tolerance
    above = commands > machine.limits.upper + tolerance
    violations = below | above

    validation = SimpleNamespace()
    validation.withinPhysicalLimits = ~jnp.any(violations, axis=1)
    validation.violations = violations
    validation.violationCount = int(jnp.count_nonzero(violations))
    validation.axisViolationCount = jnp.sum(violations, axis=0)

    if throwOnViolation and validation.violationCount > 0:
        row, column = map(int, jnp.argwhere(violations)[0])
        axisName = machine.limits.names[column]
        value = float(commands[row, column])
        lower = float(machine.limits.lower[column])
        upper = float(machine.limits.upper[column])
        unit = machine.limits.units[column]
        if unit == "rad":
            value = float(jnp.rad2deg(value))
            lower = float(jnp.rad2deg(lower))
            upper = float(jnp.rad2deg(upper))
            unit = "deg"
        raise ValueError(
            f"Command row {row + 1} has {axisName} = {value:.9g} {unit}; physical limits are "
            f"[{lower:.9g}, {upper:.9g}] {unit}."
        )
    return validation
