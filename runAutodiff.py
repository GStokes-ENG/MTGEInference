import pymc as pm
import numpy as np
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

#EXTERNAL LIB.
from pytensor.graph import Apply, Op
from scipy.optimize import approx_fprime

from .trajectoryGeneration import trajectoryGeneration
# from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
# from .jitCompiledKinematics import jitCompileKinematics


def runDiffCompare(errors,commands,machine,parameterValues,compiledKinematics):
    n = commands.shape[0]

    var_cmm = 0.01**2

    @jax.jit
    def f(theta):
        return trajectoryGeneration(
            theta,
            commands,
            machine,
            parameterValues,
            compiledKinematics
            )
    
    y_a = jnp.asarray(f(errors)) #Actual likelihood in matrix form

    def log_likelihood(theta):
        y_pred = f(theta)
        L = -(1/(2*var_cmm))*jnp.sum((y_a - y_pred) * (y_a - y_pred)) #loss function for position errors... 
        return L

    # autoDiff = jax.jit(jax.grad(log_likelihood))
    # # P_theta = jnp.ones(len(theta))    
    # import time

    # theta_test = jnp.asarray(errors, dtype=jnp.float64)

    # for i in range(2):
    #     print(f"Starting gradient call {i + 1}", flush=True)
    #     start = time.perf_counter()
    #     gradient = autoDiff(theta_test)
    #     gradient.block_until_ready()

    #     print(
    #         f"Gradient call {i + 1}: "
    #         f"{time.perf_counter() - start:.4f} seconds",
    #         flush=True,
    #     )
    #     print("Finite:", bool(jnp.all(jnp.isfinite(gradient))), flush=True)

    ## FINITE DIFFERENCES ### 
    def finite_differences_loglike(theta,eps1 = 1e-6, eps2 = 1e-6, eps3 = 1e-6):
        #['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
        def inner_func(theta):
            return log_likelihood(theta)
        
        grad_wrt_theta = approx_fprime(
            theta,
            inner_func,
            [eps1, eps1, eps1, 
             eps2, eps2, eps2, eps2, 
             eps3, eps3, eps3, eps3 ]
        )

        return grad_wrt_theta
    
    autoDiff = jax.jit(jax.grad(log_likelihood))
        # P_theta = jnp.ones(len(theta))    
    import time
    
    theta_test = jnp.asarray(errors, dtype=jnp.float64)
    
    for i in range(2):
        print(f"Starting gradient call {i + 1}", flush=True)
        start = time.perf_counter()
        gradient = finite_differences_loglike(theta_test)

        print(
            f"Gradient call {i + 1}: "
            f"{time.perf_counter() - start:.4f} seconds",
            flush=True,
        )
        print("Finite:", bool(jnp.all(jnp.isfinite(gradient))), flush=True)

   
def trajectoryGeneration(theta, commands, machine, parameterValues, compiledKinematics):
    n = commands.shape[0]
    positionActual_mm = jnp.zeros((n, 3))
    for row in range(n):
        _, gwtActual = compiledKinematics(
            commands[row, :],
            parameterValues[row, :],
            theta
        )
        pActual = gwtActual @ machine.tool.point

        positionActual_mm = positionActual_mm.at[row, :].set(
            pActual[:3]
        )
    return positionActual_mm

from .dmu50KinematicTransforms import dmu50KinematicTransforms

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
    return gbwNominal,gbwActual



    
    
