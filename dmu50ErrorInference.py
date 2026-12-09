from pathlib import Path
import arviz as az
import matplotlib.pyplot as plt
import numpy as np

import pandas as pd


import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from .dmu50DefaultMachine import dmu50DefaultMachine
from .loadDMU50ErrorDataset import loadDMU50ErrorDataset
from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
from .dmu50_processParameters import configureErrors
from .targetGeneration_MD import targetGeneration_MD
# from .targetGeneration_MD import targetGeneration_MD
# from modelDisc.dmu50KinematicTransforms import dmu50KinematicTransforms_MD
# from modelDisc.targetGeneration_MD import dmu50TargetGeneration_MD


# from .fitBSpline import errGen
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters

# Enable MATLAB-like double precision for the small geometric errors.
jax.config.update("jax_enable_x64", True)

# %% DMU-50 volumetric error model
modelRoot = Path(__file__).resolve().parent

# from .sliceSampling import runSlice
import arviz_plots as azp
from .NCcommands import commands

if __name__ == "__main__":

        #PARARMETERS
        variables = [
                'SXY', 
                'SYZ', 
                'SXZ',
                'DXOC',
                'DYOC',
                'DXOB',
                'DZOB',
                'SAOB', 
                'SCOB',
                'SAOC',
                'SBOC',
                'DZC',
                'DXC',
                'DYC',
                'EZC',
                'EXC',
                'EYC',
                'DZC_2',
                'DXC_2',
                'DYC_2',
                'EZC_2',
                'EXC_2',
                'EYC_2',
                'DZB',
                'DXB',
                'DYB',
                'EZB',
                'EXB',
                'EYB',
                'DZB_2',
                'DXB_2',
                'DYB_2',
                'EZB_2',
                'EXB_2',
                'EYB_2'
                ]
                
        
        cfg = {}
        cfg["parameterValueSet"] = "model"    # 'model', 'forward', or 'backward'
        cfg["outOfRangePolicy"] = "error"     # 'error', 'clamp', or 'extrapolate'
        cfg["toolLength_mm"] = 0
        cfg["workpieceOriginMCS_mm"] = None    # None uses the B/C intersection
        cfg["datumCommand"] = None             # Optional reference [X Y Z B C]

        #Tool path#
        commands_1, N = commands("pyramidcomp_ubc", N=30)
        #commands_1, N = commands("linearX", N=10)
        print(commands_1)

        print("Loading Dataset...")
        machine = dmu50DefaultMachine(cfg["toolLength_mm"], cfg["workpieceOriginMCS_mm"])
        errorModel = loadDMU50ErrorDataset()

        errors,errorNames = configureErrors(errorModel, variables, valueSet="model")
        #print(errors)
        #print(errorNames)      

        parameterValues, dataInfo = evaluateDMU50ErrorParameters(
                errorModel, commands_1, cfg["parameterValueSet"], cfg["outOfRangePolicy"] )

        n = commands_1.shape[0]


        #PREPARE JIT COMPILED KINEMATICS
        compiledKinematics = jitCompileKinematics(machine, errorModel.index)   #WRAPPED FUNCTION
        gwtNominal, gwtActual = compiledKinematics(commands_1[0, :],parameterValues[0, :], errors)

        print(errors)
        target = targetGeneration_MD(errors, commands_1, machine, parameterValues,errorModel.index)
        print(target)

        # ========================= HMC =========================
        from .NUTS import runHMC

        idata_grad,y_a,priori = runHMC(
                errors, 
                commands_1, 
                machine,
                parameterValues, 
                compiledKinematics,
                target
                )

        #plot = az.plot_trace_dist(idata_grad, combined = True)
        summary = az.summary(idata_grad)
        #plot.show()
        print(summary)


        # ========================= SLICE =========================        
        # idata_grad, y_a, priori = runSlice(
        #                 errors, 
        #                 commands_1, 
        #                 machine,
        #                 parameterValues, 
        #                 compiledKinematics,
        #                 )
        # summary = az.summary(idata_grad)
        # print(summary)

#         # ========================= Plotting - showing prior.. ========================
        rows = []

        for var, actual in zip(variables, errors):
                samples = idata_grad.posterior[var].values.flatten()

                rows.append({
                        "Parameter": var,
                        "Actual": actual,
                        "Mean": np.mean(samples),
                        "SD": np.std(samples, ddof=1),
                        "Mean Error": np.mean(samples) - actual
                })

                results_df = pd.DataFrame(rows)
        
        idata_grad["prior"] = priori["prior"]

        idata_grad.to_netcdf(r"C:\Users\grahamstokes\OneDrive - University of Victoria\MASC_Research\UBC Collab\MTGE_R0\results\idata_grad2U_test_DC_EC.nc")

        print(
        results_df.to_string(
                index=False,
                formatters={
                "Actual": lambda x: f"{x:.8e}",
                "Mean": lambda x: f"{x:.8e}",
                "SD": lambda x: f"{x:.8e}",
                "Mean Error": lambda x: f"{x:.8e}",
                }
        )
        )
        plott = azp.plot_prior_posterior(
        idata_grad,
        var_names=variables,
        )
        plott.show()
                        
        summary_df = az.summary(idata_grad)
        print(summary_df)
        
        points = y_a
        
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

        ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2]
                )

        ax.set_xlim([
        float(jnp.min(points[:, 0]) - 0.1),
        float(jnp.max(points[:, 0]) + 0.1)
                ])
        ax.set_xlabel("X")

        ax.set_ylim([
        float(jnp.min(points[:, 1]) - 0.1),
        float(jnp.max(points[:, 1]) + 0.1)
                ])
        ax.set_ylabel("Y")


        ax.set_zlim([
        float(jnp.min(points[:, 2]) - 0.1),
        float(jnp.max(points[:, 2]) + 0.1)
                ])
        ax.set_zlabel("Z")
        ax.set_aspect('equal')

        plt.show()

        # az.plot_trace(idata_grad)
        # plt.show()
