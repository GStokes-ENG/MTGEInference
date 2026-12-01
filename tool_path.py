import jax
import jax.numpy as jnp


def trajectoryGeneration(theta, commands, machine, parameterValues, compiledKinematics):
    def position(command, parameters):
        _, actual = compiledKinematics(command, parameters, theta)
        return (actual @ machine.tool.point)[:3]

    positions = jax.vmap(position)(commands, parameterValues)
    return positions.astype(jnp.zeros(()).dtype)


# def trajectoryGeneration(theta, commands, machine, parameterValues, compiledKinematics): -> #WORKING AND OLD
#     n = commands.shape[0]
#     positionActual_mm = jnp.zeros((n, 3))
#     # err = []
#     # i = 0
#     for row in range(n):
#         _, gwtActual = compiledKinematics(
#             commands[row, :],
#             parameterValues[row, :],
#             theta
#         )
#         # error = residual(gwtActual,y_a,i)

#         # err.append(error)
        
#         # i+=1
#         pActual = gwtActual @ machine.tool.point

#         positionActual_mm = positionActual_mm.at[row, :].set(
#             pActual[:3]
#         )
#     return positionActual_mm