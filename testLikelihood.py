import numpy as np
import jax
import jax.numpy as jnp

#EXTERNAL LIB.
from pytensor.graph import Apply, Op
from scipy.optimize import approx_fprime

# from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
# from .jitCompiledKinematics import jitCompileKinematics
from pathlib import Path
import arviz as az
import matplotlib.pyplot as plt
import numpy as np

import time as time

from .dmu50DefaultMachine import dmu50DefaultMachine
from .loadDMU50ErrorDataset import loadDMU50ErrorDataset

from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
# from .errorQuant import residual
from .OLS import f_p

# Enable MATLAB-like double precision for the small geometric errors.
jax.config.update("jax_enable_x64", True)

# %% DMU-50 volumetric error model


###################################################################
### This code runs both likelihood evaluations and the jacobian ### 
###################################################################

modelRoot = Path(__file__).resolve().parent


def trajectoryGeneration(theta, commands, machine, parameterValues, compiledKinematics):
    n = commands.shape[0]
    positionActual_mm = jnp.zeros((n, 3))
    positionNominal_mm = jnp.zeros((n, 3))

    err = []
    i = 0
    for row in range(n):
        gwtNominal, gwtActual = compiledKinematics(
            commands[row, :],
            parameterValues[row, :],
            theta
        )
        # error = residual(gwtActual,gwtNominal,i)
        # err.append(error)
        
        i+=1
        pActual = gwtActual @ machine.tool.point
        pNominal = gwtNominal @ machine.tool.point


        positionActual_mm = positionActual_mm.at[row, :].set(
            pActual[:3]
        )
        positionNominal_mm = positionNominal_mm.at[row, :].set(
                    pNominal[:3]
                )
    return positionActual_mm, positionNominal_mm



if __name__ == "__main__":
    # %% Settings
    cfg = {}
    cfg["parameterValueSet"] = "model"    # 'model', 'forward', or 'backward'
    cfg["outOfRangePolicy"] = "error"     # 'error', 'clamp', or 'extrapolate'
    cfg["toolLength_mm"] = 0
    cfg["workpieceOriginMCS_mm"] = None    # None uses the B/C intersection
    cfg["datumCommand"] = None             # Optional reference [X Y Z B C]

    ## LOADING DATA SET ## 

    machine = dmu50DefaultMachine(cfg["toolLength_mm"], cfg["workpieceOriginMCS_mm"])
    errorModel = loadDMU50ErrorDataset()

    from .dmu50_processParameters import configureErrors

    errors,errorNames = configureErrors(errorModel, valueSet="model")

    from .tool_path import trajectoryGeneration
    from .NCcommands import commands


    commands_1, N = commands("pyramid", N=10)  


    parameterValues_1, dataInfo = evaluateDMU50ErrorParameters(
        errorModel, 
        commands_1, 
        cfg["parameterValueSet"], 
        cfg["outOfRangePolicy"]
        )

    # parameterValues_2, dataInfo = evaluateDMU50ErrorParameters(
    #     errorModel, 
    #     commands_2, 
    #     cfg["parameterValueSet"], 
    #     cfg["outOfRangePolicy"]
    #     )
    compiledKinematics = jitCompileKinematics(machine, errorModel.index)   #WRAPPED FUNCTION
    gwtNominal, gwtActual = compiledKinematics(commands_1[0, :],parameterValues_1[0, :], errors)

    @jax.jit
    def f(theta):
        return trajectoryGeneration(
                theta,
                commands_1,
                machine,
                parameterValues_1,
                compiledKinematics
                )
    
    start = time.time()
    theta_test = errors 
    y_a = jnp.asarray(f(theta_test)) #Actual likelihood in matrix form

    # def log_likelihood1(theta):
    #         y_a = f(theta)[0]
    #         var_cmm = 1e-5
    #         y_pred = f(theta)[1]
    #         L = -(1/(2*var_cmm))*jnp.sum((y_a - y_pred) * (y_a - y_pred)) #loss function for position errors...
    #         print(L)
    #         return L
    # L1 = log_likelihood1(errors)

    var_cmm = 36e-9
    def log_likelihood(theta):
        y_pred = f(theta)
        d_L = f_p(y_pred,y_a)
        L = -(1/(2*var_cmm))*(d_L.T @ d_L) #loss function for position errors...
        return L    

    #DXOC_e1=-0.025613078
    # DXOC_e1=-0.00704
    # SAOB = 0
    # DXOB = 0
    # errors = errors.at[3].set(DXOC_e1)
    # errors = errors.at[5].set(DXOB)
    # errors = errors.at[7].set(SAOB)


    L = log_likelihood(errors)
    print(L)
    # grad_L = hessian(log_likelihood2) 
    # print(grad_L(errors))

    # J_T = jax.jacfwd(f)(theta_test)
    # print(J_T[0][0])


    # J = 0*((J_T[0][0].T) @ J_T[0][0])
    # for i in range(N):
    #     J_ = (J_T[0][i].T) @ J_T[0][i]
    #     J+=J_
        #print(X)
    #   print(J_)
#     print(J)


# from matplotlib.colors import SymLogNorm

# A = np.asarray(J)
# print("Shape:", A.shape, "Range:", A.min(), A.max())

# fig, ax = plt.subplots(figsize=(8, 7))

# im = ax.imshow(
#     A,
#     cmap="RdBu",
#     norm=SymLogNorm(linthresh=1e-3, vmin=A.min(), vmax=A.max()),
#     interpolation="nearest"
# )

# fig.colorbar(im, ax=ax, label="Value (symmetric log scale)")
# ax.set_xticks(range(11), labels=range(1, 12),fontsize=14)
# ax.set_yticks(range(11), labels=range(1, 12),fontsize=14)
# ax.set_xlabel("Parameter",fontsize=18)
# ax.set_ylabel("Parameter",fontsize=18)

# plt.tight_layout()
# plt.show()


    ################
    ### PLOTTING ###
    ################

    # names = [
    #     "SXY", "SYZ", "SXZ",
    #     "DXOC", "DYOC", "DXOB", "DZOB",
    #     "SAOB", "SCOB", "SAOC", "SBOC",
    # ]
    # J_plot = np.asarray(J_positions)  # (N, 3, 11)
    # points = np.arange(1, J_plot.shape[0] + 1)

    # fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    # axes = axes.ravel()

    # for j, name in enumerate(names):
    #     ax = axes[j]

    #     for k, coordinate in enumerate(["X", "Y", "Z"]):
    #         ax.plot(points, J_plot[:, k, j], label=coordinate)

    #     ax.set_title(name)
    #     ax.set_xlabel("Path point")
    #     ax.set_ylabel("Position derivative")
    #     ax.grid(alpha=0.3)
    #     ax.legend()

    # axes[-1].set_visible(False)
    # plt.tight_layout()
    # plt.show()
    
    # fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    
    # points = p_nom_1 

    