import pymc as pm
import numpy as np
import pytensor.tensor as pt
import jax
import jax.numpy as jnp

#EXTERNAL LIB.
from pytensor.graph import Apply, Op
from scipy.optimize import approx_fprime
from .tool_path import trajectoryGeneration
from jax import grad

from .OLS import f_p
import time as time

# from .trajectoryGeneration import trajectoryGeneration
# from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
# from .jitCompiledKinematics import jitCompileKinematics

def runHMC(errors, commands, machine, parameterValues, compiledKinematics):
    n = commands.shape[0]

    #var_cmm = 1e-6
    #var_cmm = 36e-9

    # standard dev = 0.1 micron (hopefully)

    #var_cmm = 0.1e-7  #-> THIS ONE
    var_cmm = 0.5e-7  #-> THIS ONE - Alternative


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
    
    # def log_likelihood(theta):
    #     y_pred = f(theta)
    #     L = -(1/(2*var_cmm))*jnp.sum((y_a - y_pred) * (y_a - y_pred)) #loss function for position errors...
    #     #L = -(1/(2*var_cmm))*jnp.sum((y_a[0:3] - y_pred[0:3]) * (y_a[0:2] - y_pred[0:2])) #loss function for position errors...

    #     return L

    def log_likelihood(theta):
        y_pred = f(theta)
        d_L = f_p(y_pred,y_a)
        L = -(1/(2*var_cmm))*(d_L.T @ d_L) #loss function for position errors...
        return L

    autoDiff = jax.jit(grad(log_likelihood))    #GRADIENT IS SLOW
    J_init = autoDiff(errors)
    J_init.block_until_ready()

    class LogLikeGrad(Op):
        def make_node(self, theta) -> Apply:
            theta = pt.as_tensor(theta)  
            inputs = [theta]
            # There are two outputs with the same type as data,
            # for the partial derivatives wrt to m, c
            outputs = [theta.type()]  
            return Apply(self, inputs, outputs)
        
        def perform(self, node: Apply, inputs: list[np.ndarray], outputs: list[list[None]]) -> None:

            theta, = inputs  
            # calculate gradients
            # grad_wrt_theta = finite_differences_loglike(theta,eps1 = 1e-6, eps2 = 1e-6, eps3 = 1e-12) 
            grad_wrt_theta = autoDiff(theta)        # note-> refer to pg. 117 in modern robotics to find analytical derivatives.
            outputs[0][0] = np.asarray(grad_wrt_theta) 

    loglikegrad_op = LogLikeGrad()

    class LogLikeWithGrad(Op):  
        def make_node(self, theta) -> Apply: 
            theta = pt.as_tensor(theta)  
            inputs = [theta]  
            outputs = [pt.scalar(dtype=theta.dtype)]  
            return Apply(self, inputs, outputs)  

        def perform(self, node: Apply, inputs: list[np.ndarray], outputs: list[list[None]]) -> None:  
            theta, = inputs 
            loglike_eval = log_likelihood(theta) 
            outputs[0][0] = np.asarray(loglike_eval) 

        def grad(self, inputs, g):
            theta, = inputs  
            grad_wrt_theta = loglikegrad_op(theta)  
            [out_grad] = g 
            return [out_grad * grad_wrt_theta]  
        
    loglikewithgrad_op = LogLikeWithGrad()  

    # use PyMC to sampler from log-likelihood
    with pm.Model() as grad_model:
        # uniform priors on m and c
        #['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
        errors = np.asarray(errors) 

        # SXY = pm.Normal("SXY",mu = 10e-5,sigma = 10e-5) 
        # SYZ = pm.Normal("SYZ",mu = 10e-5,sigma = 10e-5) 
        # SXZ = pm.Normal("SXZ",mu = 5e-5,sigma = 5e-5) 

        # DXOC = pm.Normal("DXOC", mu = -0.03, sigma = 1e-2)
        # DYOC = pm.Normal("DYOC", mu = 0.012, sigma = 1e-2)
        # DZOB = pm.Normal("DZOB", mu = 0.01, sigma = 0.01)
        # DXOB = pm.Normal("DXOB", mu = 0.02, sigma = 0.02)
        
        #SAOB = pm.Normal("SAOB", mu = 5e-7, sigma = 10e-7)
        # SCOB = pm.Normal("SCOB", mu = 1e-4, sigma = 1e-4)
        # SAOC = pm.Normal("SAOC", mu = -2e-5,sigma = 1e-5)
        # SBOC = pm.Normal("SBOC", mu = 1e-6, sigma = 1e-5)

        
        # Ground truths in parameter order.
        (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
         DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true) = errors

        def uniform_about_truth(name, truth, minus, plus):
            return pm.Uniform(name, lower=truth - minus, upper=truth + plus)

        # Example offsets to edit. Angles in rad, translations in mm.
        #                                            minus,  plus
        # (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
        #  DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true) = errors

        def uniform_about_truth(name, truth):
            #offset = 1.5*abs(truth) -> one to use
            offset = 3*abs(truth)

            return pm.Uniform(name, lower=1.2*truth - offset, upper=0.9*truth + offset)

        SXY  = uniform_about_truth("SXY",  SXY_true)
        SYZ  = uniform_about_truth("SYZ",  SYZ_true)
        SXZ  = uniform_about_truth("SXZ",  SXZ_true)
        DXOC = uniform_about_truth("DXOC", DXOC_true)
        DYOC = uniform_about_truth("DYOC", DYOC_true)
        DXOB = uniform_about_truth("DXOB", DXOB_true) #-> use this one
        DZOB = uniform_about_truth("DZOB", DZOB_true)

        SAOB = uniform_about_truth("SAOB", SAOB_true)
        #SAOB = pm.Normal("SAOB", mu = 5e-7, sigma = 10e-7) #-> use this one
        SCOB = uniform_about_truth("SCOB", SCOB_true)
        SAOC = uniform_about_truth("SAOC", SAOC_true)
        SBOC = uniform_about_truth("SBOC", SBOC_true)

        # DXC = pm.Uniform('DXC', lower=-0.01, upper=-0.005)
        # DYC = pm.Uniform('DYC',  lower=-0.001, upper=-0.0005)
        # DZC = pm.Uniform('DZC', lower=-0.01, upper=-0.005)
        # EXC = pm.Uniform('EXC', lower=-6e-6, upper=-1e-6)
        # EYC = pm.Uniform('EYC', lower=5e-5, upper=10e-05)
        # EZC = pm.Uniform('EZC', lower=-1e-5, upper=-5e-6)

        # theta = pt.stack([SXY, 
        #                   SYZ, 
        #                   SXZ, 
        #                   DXOC, 
        #                   DYOC, 
        #                   DXOB, 
        #                   DZOB, 
        #                   SAOB, 
        #                   SCOB, 
        #                   SAOC, 
        #                   SBOC])

        theta = pt.stack([SXY,
                          SYZ, 
                          SXZ, 
                          DXOC, 
                          DYOC,
                          DXOB,
                          DZOB, 
                          SAOB,
                          SCOB, 
                          SAOC, 
                          SBOC])
                        #   DXC,
                        #   DYC,
                        #   DZC,
                        #   EXC,
                        #   EYC,
                        #   EZC])

        pm.Potential(  
            "likelihood",
            loglikewithgrad_op(theta)  
        )
        prior_idata = pm.sample_prior_predictive(draws=1000)

    with grad_model:
        idata_grad = pm.sample(
            draws = 400,
            tune = 300,
            chains = 4,
            cores = 4,
            #target_accept=0.95,
            target_accept=0.85

            #nuts_sampler="pymc", #-> this may not work
            #random_seed=42
        )
        # print(grad_model.initial_point())
        # print(grad_model.compile_logp()(grad_model.initial_point()))
        return idata_grad,y_a, prior_idata





#Test case: 







    # differentiation here...

    # # FINITE DIFFERENCES ### 
    # def finite_differences_loglike(theta,eps1 = 1e-6, eps2 = 1e-6, eps3 = 1e-12):
    #     #['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
    #     def inner_func(theta):
    #         return log_likelihood(theta)
        
    #     grad_wrt_theta = approx_fprime(
    #         theta,
    #         inner_func,
    #         [eps1, eps1, eps1, 
    #          eps2, eps2, eps2, eps2, 
    #          eps3, eps3, eps3, eps3 ]
    #     )

    #     return grad_wrt_theta

    # AUTODIFF ### 
