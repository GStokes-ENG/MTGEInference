from types import SimpleNamespace

import jax.numpy as jnp
import jax 
import time 

#from .dmu50KinematicTransforms import makeCompiledKinematics
def trajectoryGeneration(commands,machine,parameterValues,trajectory,compiledKinematics):
    i = 0
    n = commands.shape[0]
    for row in range(n):

        gwtNominal, gwtActual = compiledKinematics(commands[row, :],parameterValues[row, :])
        # trajectory.gwtNominal = trajectory.gwtNominal.at[:, :, row].set(gwtNominal) --> dont really care about this
        trajectory.gwtActual = trajectory.gwtActual.at[:, :, row].set(gwtActual) 

        pNominal = gwtNominal @ machine.tool.point
        pActual = gwtActual @ machine.tool.point

        trajectory.positionNominal_mm = trajectory.positionNominal_mm.at[row, :].set(pNominal[:3])
        trajectory.positionActual_mm = trajectory.positionActual_mm.at[row, :].set(pActual[:3])

        # -- This for i,j,k -- #
        # kNominal = gwtNominal @ machine.tool.axis
        # kActual = gwtActual @ machine.tool.axis

        # trajectory.toolAxisNominal = trajectory.toolAxisNominal.at[row, :].set(kNominal[:3])
        # trajectory.toolAxisActual = trajectory.toolAxisActual.at[row, :].set(kActual[:3])

    return trajectory