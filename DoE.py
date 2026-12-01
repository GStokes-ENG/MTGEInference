import jax
import jax.numpy as jnp

# from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
# from .jitCompiledKinematics import jitCompileKinematics
from pathlib import Path
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


import time as time

from .dmu50DefaultMachine import dmu50DefaultMachine
from .loadDMU50ErrorDataset import loadDMU50ErrorDataset

from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
from .parameterSubsetSelection import parameterSubsetSelection


from .tool_path import trajectoryGeneration
from .NCcommands import commands

# from .errorQuant import residual
from .OLS import f_p

# Enable MATLAB-like double precision for the small geometric errors.
jax.config.update("jax_enable_x64", True)

# %% DMU-50 volumetric error model

modelRoot = Path(__file__).resolve().parent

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

    #commands_1, N = commands("splineXYZBC", N=50)
    #commands_1, N = commands("splineXYZ", N=200)
    #commands_1, N = commands("circular_XY_ZY", N=100)  
    #commands_1, N = commands("linearXYZ_line", N=50)  

    #commands_1, N = commands("pyramid", N=10)  
    #commands_1, N = commands("fiveAxis", N= 40)  


    #commands_1, N = commands("linearX", N=93) 
    #commands_1, N = commands("pyramid_ubc2", N=5)
    #commands_1, N = commands("pyramidsimple3", N=10)


    commands_1, N = commands("pyramidcomp_ubc", N=10)
    #commands_1, N = commands("pyramidsimple_ubc", N=10)


    print(commands_1)    
    print(commands_1.shape)
    #commands_1, N = commands("linearXYZBC", N=50) 
    #print("Resolution: "+ str(N) +" samples.")


    parameterValues_1, dataInfo = evaluateDMU50ErrorParameters(
        errorModel, 
        commands_1, 
        cfg["parameterValueSet"], 
        cfg["outOfRangePolicy"]
        )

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
    var_cmm = 1.33e-6
    
    parameterNames = [
    "SXY", "SYZ", "SXZ", "DXOC", "DYOC", "DXOB",
    "DZOB", "SAOB", "SCOB", "SAOC", "SBOC"
    ]

    # grad_L = hessian(log_likelihood2) 
    # print(grad_L(errors))
    # print(f(errors))
    s = time.time()
    J_T = jax.jacfwd(f)(errors)
    # print(s - time.time())
    # print(J_T[0])

   
    # print(V)

    # idx = jnp.argsort(w)[::-1]
    # w = w[idx]
    # V = V[:, idx]
        

    w,V = parameterSubsetSelection(J_T,N,parameterNames,errors,var_cmm)

    # table_vw = pd.DataFrame(
    #     Vw,
    #     index=parameterNames,
    #     columns=[f"v{k}" for k in range(len(w))]
    # )

    # print(table_vw)
    # print("Corresponding eigenvalues:", w)


    table_v = pd.DataFrame(
        V,
        index=parameterNames,
        columns=[f"v{k}" for k in range(len(w))]
    )
    print("Eigenvalues:")
    print(w)
    # print(table_v)


    #PLot Tool Path
    X = (f)(errors)
    # print(X)
    #######################################
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection='3d')

    ax.scatter3D(X[:,0], X[:,1], X[:,2])  # B-spline curve

    # Add labels using the correct 3D methods
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.set_zlabel("Z-axis")
    ax.axis('equal')
    ax.grid(True)
    plt.show()

    #######################################
    #import pandas as pd

    # ax = table_vw.T.plot.bar(rot=0, figsize=(16, 6))
    # ax.set_xlabel("Eigenvector")
    # ax.set_ylabel("Component")
    # ax.legend(title="Parameter", bbox_to_anchor=(1.02, 1))

    # plt.tight_layout()
    # plt.show()

    # #print information here
    # print('SXY        SYZ         SXZ         DXOC        DYOC        DXOB        DZOB        SAOB        SCOB        SAOC        SBOC')
    # for row in I:
    #     # :<{col_width}.4e formats as sci-notation with 4 decimals, left-aligned
    #     formatted_row = "".join(f"{item:<{12}.2e}" for item in row)
    #     print(formatted_row)



# from matplotlib.colors import SymLogNorm

# I = np.asarray(I)
# print("Shape:", I.shape, "Range:", I.min(), I.max())

# fig, ax = plt.subplots(figsize=(8, 7))

# im = ax.imshow(
#     I,
#     cmap="RdBu",
#     norm=SymLogNorm(linthresh=1e-3, vmin=I.min(), vmax=I.max()),
#     interpolation="nearest"
# )

# fig.colorbar(im, ax=ax, label="Value (symmetric log scale)")
# ax.set_xticks(range(11), labels=range(1, 12),fontsize=14)
# ax.set_yticks(range(11), labels=range(1, 12),fontsize=14)
# ax.set_xlabel("Parameter",fontsize=18)
# ax.set_ylabel("Parameter",fontsize=18)

# plt.tight_layout()
# plt.show()
