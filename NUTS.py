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


def runHMC(errors, commands, machine, parameterValues, compiledKinematics,target):
    n = commands.shape[0]

    #var_cmm = 1e-6
    #var_cmm = 36e-9

    # standard dev = 0.1 micron (hopefully)

    #var_cmm = 0.1e-7  #-> THIS ONE
    #var_cmm = 0.5e-7  #-> THIS ONE - Alternative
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

    print("Errors:", errors)
    print("break")
    
    y_k = jnp.asarray(f(errors)) #Actual likelihood in matrix form -> taget generated from same kinematics 
    y_a = target 

    print(y_a-y_k)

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

    log_likelihood = jax.jit(log_likelihood)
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
        
        # Ground truths in parameter order.
        (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
         DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true, 
         DZC_true,DXC_true,DYC_true,EZC_true,EXC_true,EYC_true,
         DZC_true_2,DXC_true_2,DYC_true_2,EZC_true_2,EXC_true_2,EYC_true_2,
         DZB_true,DXB_true,DYB_true,EZB_true,EXB_true,EYB_true,
         DZB_true_2,DXB_true_2,DYB_true_2,EZB_true_2,EXB_true_2,EYB_true_2) = errors
        # (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
        #  DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true, 
        #  DZC_true,DXC_true,DYC_true,EZC_true,EXC_true
        #  ) = errors

        # (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
        #  DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true, 
        #  DZC_true,DXC_true,DYC_true,EZC_true,EXC_true,EYC_true
        #  ) = errors

        # (SXY_true, SYZ_true, SXZ_true, DXOC_true, DYOC_true, DXOB_true,
        #      DZOB_true, SAOB_true, SCOB_true, SAOC_true, SBOC_true, 
        #      DZC_true,EZC_true) = errors

        def uniform_about_truth(name, truth):
            #offset = 1.5*abs(truth) -> one to use
            offset = 0.25*abs(truth)
            lower=1.09*truth - offset
            upper=0.96*truth + offset
            print(f"Gaussian prior for {name}: upper={upper}, lower={lower}")
            return pm.Uniform(name, lower, upper)

        # def uniform_about_truth(name, truth):

        #     lower, upper = sorted((0.85 * truth, 1.12 * truth))
        #     if lower == upper:
        #         raise ValueError("truth must be nonzero for these bounds")

        #     z = pm.Uniform(f"{name}_z", lower=0, upper=1)
        #     return pm.Deterministic(name, lower + (upper - lower) * z)

            

        def gaussian_about_truth(name, truth):
            offset = 1.4 * abs(truth)

            lower = 1.15 * truth - offset
            upper = 0.94 * truth + offset

            mu = (lower + upper) / 2
            sigma = (upper - lower) / 6
            print(f"Gaussian prior for {name}: mu={mu}, sigma={sigma}")
            
            z = pm.Normal(f"{name}_z", 0, 1,initval=0)  
            return pm.Deterministic(name, mu + sigma * z)

        SXY  = gaussian_about_truth("SXY",  SXY_true)
        SYZ  = gaussian_about_truth("SYZ",  SYZ_true)
        SXZ  = gaussian_about_truth("SXZ",  SXZ_true)

        DXOC = gaussian_about_truth("DXOC", DXOC_true)
        DYOC = gaussian_about_truth("DYOC", DYOC_true)
        DXOB = gaussian_about_truth("DXOB", DXOB_true)
        DZOB = gaussian_about_truth("DZOB", DZOB_true)

        SAOB = gaussian_about_truth("SAOB", SAOB_true)
        SCOB = gaussian_about_truth("SCOB", SCOB_true)
        SAOC = gaussian_about_truth("SAOC", SAOC_true)
        SBOC = gaussian_about_truth("SBOC", SBOC_true)

        DZC = gaussian_about_truth("DZC", DZC_true)
        DXC = gaussian_about_truth("DXC", DXC_true)
        DYC = gaussian_about_truth("DYC", DYC_true)
        
        EZC = gaussian_about_truth("EZC", EZC_true)
        EXC = gaussian_about_truth("EXC", EXC_true)
        EYC = gaussian_about_truth("EYC", EYC_true)

        DZC_2 = gaussian_about_truth("DZC_2", DZC_true_2)
        DXC_2 = gaussian_about_truth("DXC_2", DXC_true_2)
        DYC_2 = gaussian_about_truth("DYC_2", DYC_true_2)
        
        EZC_2 = gaussian_about_truth("EZC_2", EZC_true_2)
        EXC_2 = gaussian_about_truth("EXC_2", EXC_true_2)
        EYC_2 = gaussian_about_truth("EYC_2", EYC_true_2)

        DZB = gaussian_about_truth("DZB", DZB_true)
        DXB = gaussian_about_truth("DXB", DXB_true)
        DYB = gaussian_about_truth("DYB", DYB_true)
        
        EZB = gaussian_about_truth("EZB", EZB_true)
        EXB = gaussian_about_truth("EXB", EXB_true)
        EYB = gaussian_about_truth("EYB", EYB_true)

        DZB_2 = gaussian_about_truth("DZB_2", DZB_true_2)
        DXB_2 = gaussian_about_truth("DXB_2", DXB_true_2)
        DYB_2 = gaussian_about_truth("DYB_2", DYB_true_2)
        
        EZB_2 = gaussian_about_truth("EZB_2", EZB_true_2)
        EXB_2 = gaussian_about_truth("EXB_2", EXB_true_2)
        EYB_2 = gaussian_about_truth("EYB_2", EYB_true_2)

        
        # SXY  = uniform_about_truth("SXY",  SXY_true)
        # SYZ  = uniform_about_truth("SYZ",  SYZ_true)
        # SXZ  = uniform_about_truth("SXZ",  SXZ_true)

        # DXOC = uniform_about_truth("DXOC", DXOC_true)
        # DYOC = uniform_about_truth("DYOC", DYOC_true)
        # DXOB = uniform_about_truth("DXOB", DXOB_true)
        # DZOB = uniform_about_truth("DZOB", DZOB_true)

        # SAOB = uniform_about_truth("SAOB", SAOB_true)
        # SCOB = uniform_about_truth("SCOB", SCOB_true)
        # SAOC = uniform_about_truth("SAOC", SAOC_true)
        # SBOC = uniform_about_truth("SBOC", SBOC_true)

        # DZC = uniform_about_truth("DZC", DZC_true)
        # DXC = uniform_about_truth("DXC", DXC_true)
        # DYC = uniform_about_truth("DYC", DYC_true)
        
        # EZC = uniform_about_truth("EZC", EZC_true)
        # EXC = uniform_about_truth("EXC", EXC_true)
        # EYC = uniform_about_truth("EYC", EYC_true)

        # DZC_2 = uniform_about_truth("DZC_2", DZC_true_2)
        # DXC_2 = uniform_about_truth("DXC_2", DXC_true_2)
        # DYC_2 = uniform_about_truth("DYC_2", DYC_true_2)
        
        # EZC_2 = uniform_about_truth("EZC_2", EZC_true_2)
        # EXC_2 = uniform_about_truth("EXC_2", EXC_true_2)
        # EYC_2 = uniform_about_truth("EYC_2", EYC_true_2)

        # DZB = uniform_about_truth("DZB", DZB_true)
        # DXB = uniform_about_truth("DXB", DXB_true)
        # DYB = uniform_about_truth("DYB", DYB_true)
        
        # EZB = uniform_about_truth("EZB", EZB_true)
        # EXB = uniform_about_truth("EXB", EXB_true)
        # EYB = uniform_about_truth("EYB", EYB_true)

        # DZB_2 = uniform_about_truth("DZB_2", DZB_true_2)
        # DXB_2 = uniform_about_truth("DXB_2", DXB_true_2)
        # DYB_2 = uniform_about_truth("DYB_2", DYB_true_2)
        
        # EZB_2 = uniform_about_truth("EZB_2", EZB_true_2)
        # EXB_2 = uniform_about_truth("EXB_2", EXB_true_2)
        # EYB_2 = uniform_about_truth("EYB_2", EYB_true_2)

        


    #     SXY  = uniform_about_truth("SXY",  SXY_true)
    #     SYZ  = uniform_about_truth("SYZ",  SYZ_true)
    #     SXZ  = uniform_about_truth("SXZ",  SXZ_true)
    #     DXOC = uniform_about_truth("DXOC", DXOC_true)
    #     DYOC = uniform_about_truth("DYOC", DYOC_true)
    #     DXOB = uniform_about_truth("DXOB", DXOB_true) #-> use this one
    #     DZOB = uniform_about_truth("DZOB", DZOB_true)

    #    # SAOB = uniform_about_truth("SAOB", SAOB_true)
    #     SAOB = pm.Normal("SAOB", mu = 5e-7, sigma = 10e-7) #-> use this one
    #     SCOB = uniform_about_truth("SCOB", SCOB_true)
    #     SAOC = uniform_about_truth("SAOC", SAOC_true)
    #     SBOC = uniform_about_truth("SBOC", SBOC_true)

    #     # DXC = uniform_about_truth("DXC", DXC_true)
    #     # DYC = uniform_about_truth("DYC", DYC_true)
    #     DZC = uniform_about_truth("DZC", DZC_true)
        # EXC = uniform_about_truth("EXC", EXC_true)
        # EYC = uniform_about_truth("EYC", EYC_true)
        # EZC = uniform_about_truth("EZC", EZC_true)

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
                            SBOC,
                            DZC,
                            DXC,
                            DYC,
                            EZC,
                            EXC,
                            EYC,
                            DZC_2,
                            DXC_2,
                            DYC_2,
                            EZC_2,
                            EXC_2,
                            EYC_2,
                            DZB,
                            DXB,
                            DYB,
                            EZB,
                            EXB,
                            EYB,
                            DZB_2,
                            DXB_2,
                            DYB_2,
                            EZB_2,
                            EXB_2,
                            EYB_2
                          ])

        pm.Potential(  
            "likelihood",
            loglikewithgrad_op(theta)  
        )
        prior_idata = pm.sample_prior_predictive(draws=1000)

    with grad_model:
        idata_grad = pm.sample(
            draws = 200,
            tune = 400,
            chains = 4,
            cores = 4,

            #init="adapt_diag", #-> for normal priors, this is the best option. For uniform priors, use "adapt_full"
            #target_accept=0.85,
            nuts_sampler="nutpie", #-> this may not work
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
