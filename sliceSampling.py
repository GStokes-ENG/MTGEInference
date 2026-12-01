import pymc as pm
import numpy as np
import pytensor.tensor as pt
import jax
import jax.numpy as jnp

#EXTERNAL LIB.
from pytensor.graph import Apply, Op
from scipy.optimize import approx_fprime
from .tool_path import trajectoryGeneration

def runSlice(errors, commands, machine, parameterValues, compiledKinematics):
    n = commands.shape[0]

    var_cmm = 1e-5

    @jax.jit
    def f(theta):
        return trajectoryGeneration(
            theta,
            commands,
            machine,
            parameterValues,
            compiledKinematics
        )
    print(errors)
    y_a = jnp.asarray(f(errors)) #Actual likelihood in matrix form

    def log_likelihood(theta):
        y_pred = f(theta)
        L = -(1/(2*var_cmm))*jnp.sum((y_a - y_pred) * (y_a - y_pred)) #loss function for position errors...
        return L

   # NO GRADIENT METHOD #
    class LogLike(Op):
        def make_node(self, theta):
            theta = pt.as_tensor_variable(theta)
            return Apply(self, [theta], [pt.scalar(dtype=theta.dtype)])

        def perform(self, node, inputs, outputs):
            theta, = inputs
            loglike_eval = log_likelihood(theta)
            outputs[0][0] = np.asarray(loglike_eval, dtype=theta.dtype)

    loglike_op = LogLike()

    # use PyMC to sampler from log-likelihood
    with pm.Model() as n_grad_model:
            # uniform priors on m and c
    
            #['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
            errors = np.asarray(errors)           
            SXY = pm.Uniform("SXY", lower = -1e-5, upper = 1e-3)  
            SYZ = pm.Uniform("SYZ", lower = -1e-3, upper = 1e-3)
            SXZ = pm.Uniform("SXZ", lower = -1e-3, upper = 1e-3)
            DXOC = pm.Normal("DXOC", mu = -0.02, sigma = 2e-2)
            DYOC = pm.Uniform("DYOC", lower = -1e-1, upper = 1e-1)
            DXOB = pm.Normal("DXOB", mu = 0.01, sigma = 2e-2)
            DZOB = pm.Uniform("DZOB", lower = -1e-1, upper = 1e-1)
            SAOB = pm.Normal("SAOB", mu = 0, sigma = 5e-6)
            SCOB = pm.Uniform("SCOB", lower = -1e-4, upper = 1e-4)
            SAOC = pm.Normal("SAOC", mu = -2e-5,sigma = 1e-5)
            SBOC = pm.Uniform("SBOC", lower = -1e-4, upper = 1e-4) 
            
            theta = pt.stack([
                SXY, 
                SYZ, 
                SXZ,
                DXOC,  # DXOC
                DYOC,   # DYOC
                DXOB,  # DXOB
                DZOB,  # DZOB
                SAOB, 
                SCOB, 
                SAOC, 
                SBOC
            ])



            #theta = pt.stack([SXY, SYZ, SXZ, DXOC, DYOC, DXOB, DZOB])
            pm.Potential(
                "likelihood", 
                loglike_op(theta))
            map_estimate = pm.find_MAP()
            print("MAP: "+str(map_estimate))
    
    with n_grad_model:
        idata_grad = pm.sample(
        draws=5000,
        tune=1000,
        chains=4,
        cores=4
        )
        prior_idata = pm.sample_prior_predictive(draws=500)

    return idata_grad, y_a, prior_idata
                    
