from types import SimpleNamespace

import jax.numpy as jnp
import jax 
import time 

from .dmu50KinematicTransforms import dmu50KinematicTransforms

#from .dmu50KinematicTransforms import makeCompiledKinematics


## Note: IN order to run this, you must get rid of the pose class in dmu50KinematicTransforms.py


def vecTrajectoryGeneration(commands,machine,parameterValues,errorModel):
    n = commands.shape[0]
    print(n)

    def kinematicWrapper(commands,parameterValues):
        return dmu50KinematicTransforms(machine,
        commands,
        parameterValues,
        errorModel
    )
    # vectorizedKinematics = jax.jit(jax.vmap(kinematicWrapper,in_axes=(0,0))) --> faster?
    vectorizedKinematics = jax.vmap(kinematicWrapper,in_axes=(0,0))

    gbwNominal, gbwActual = vectorizedKinematics(
        commands,
        parameterValues
    )
    return gbwNominal,gbwActual,
        # -- This for i,j,k -- #

        # kNominal = gwtNominal @ machine.tool.axis
        # kActual = gwtActual @ machine.tool.axis

        # trajectory.toolAxisNominal = trajectory.toolAxisNominal.at[row, :].set(kNominal[:3])
        # trajectory.toolAxisActual = trajectory.toolAxisActual.at[row, :].set(kActual[:3])

