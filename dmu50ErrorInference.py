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
from .makeDMU50ResultsTable import makeDMU50ResultsTable
from .predictDMU50VolumetricError import predictDMU50VolumetricError
from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters

# from .fitBSpline import errGen
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters

# Enable MATLAB-like double precision for the small geometric errors.
jax.config.update("jax_enable_x64", True)

# %% DMU-50 volumetric error model
modelRoot = Path(__file__).resolve().parent

# from .sliceSampling import runSlice
import arviz_plots as azp
from .NCcommands import commands

# %% Settings
cfg = {}
cfg["parameterValueSet"] = "model"    # 'model', 'forward', or 'backward'
cfg["outOfRangePolicy"] = "error"     # 'error', 'clamp', or 'extrapolate'
cfg["toolLength_mm"] = 0
cfg["workpieceOriginMCS_mm"] = None    # None uses the B/C intersection
cfg["datumCommand"] = None             # Optional reference [X Y Z B C]

## COMMAND TOOL PATH ## 

################################################################

## SPLINE CODE ## FIT LATER...
# from .fitBSpline import spline
# parameterValues, dataInfo = spline(errorModel, cfg["commands"], cfg["parameterValueSet"], cfg["outOfRangePolicy"] )

# traj_init = SimpleNamespace()

# traj_init.parameterValues = parameterValues

# from .runAutodiff import runDiffCompare
# runDiffCompare(errors,commands_1,machine,parameterValues,compiledKinematics)

if __name__ == "__main__":
        #commands_1, N = commands("splineXY", N=50)
        #commands_1, N = commands("linearXYZBC", N=30)  
        #commands_1, N = commands("linearXYZ", N=30)  
        #commands_1, N = commands("linearY", N=30)  
        #commands_1, N = commands("splineXYZ", N=50)
        #commands_1, N = commands("pyramidsimple_ubc", N=10)  
        #commands_1, N = commands("pyramidsimple", N=10)
        
        ####### THESE TWO:
        #commands_1, N = commands(""pyramidsimple_ubc"", N=20)
        commands_1, N = commands("pyramidcomp_ubc", N=10)

        print(commands_1)

        ## LOADING DATA SET ## 
        print("Loading Dataset...")

        machine = dmu50DefaultMachine(cfg["toolLength_mm"], cfg["workpieceOriginMCS_mm"])
        errorModel = loadDMU50ErrorDataset()

        from .dmu50_processParameters import configureErrors

        errors,errorNames = configureErrors(errorModel, valueSet="model")
        #print(errors)
        #print(errorNames)

        parameterValues, dataInfo = evaluateDMU50ErrorParameters(
                errorModel, commands_1, cfg["parameterValueSet"], cfg["outOfRangePolicy"] )

        n = commands_1.shape[0]

        # traj_init.gwtNominal = jnp.zeros((4, 4, n))
        # traj_init.gwtActual = jnp.zeros((4, 4, n))
        # traj_init.positionNominal_mm = jnp.zeros((n, 3))
        # traj_init.positionActual_mm = jnp.zeros((n, 3))
        
        compiledKinematics = jitCompileKinematics(machine, errorModel.index)   #WRAPPED FUNCTION

        gwtNominal, gwtActual = compiledKinematics(commands_1[0, :],parameterValues[0, :], errors)

        ### RUN BUS - NOT WORKING...### 

        # x = runBUS(errors, 
        #        commands_1, 
        #        machine,
        #        parameterValues, 
        #        compiledKinematics
        #         )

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
        'SBOC'
        # 'DXC',
        # 'DYC',
        # 'DZC',
        # 'EXC',
        # 'EYC',
        # 'EZC'
        ]



        # ========================= HMC =========================
        from .NUTS import runHMC

        idata_grad,y_a,priori = runHMC(
                errors, 
                commands_1, 
                machine,
                parameterValues, 
                compiledKinematics,
                )

        plot = az.plot_trace_dist(idata_grad, combined = True)
        summary = az.summary(idata_grad)
        plot.show()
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

        idata_grad.to_netcdf(r"C:\Users\grahamstokes\OneDrive - University of Victoria\MASC_Research\UBC Collab\InverseErrorModeling\results\idata_grad2U_old.nc")
        #idata_grad.to_netcdf(r"C:\Users\grahamstokes\OneDrive - University of Victoria\MASC_Research\UBC Collab\InverseErrorModeling\results\idata_grad2U_T_0001mmNoise_UBC_BAE.nc")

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
        
        # prior = idata_grad.prior["SAOB"].values.ravel()
        # posterior = idata_grad.posterior["SAOB"].values.ravel()

        # prior_sd = prior.std(ddof=1)
        # posterior_sd = posterior.std(ddof=1)

        # print(f"Prior SD:           {prior_sd * 1e6:.3f} µrad")
        # print(f"Posterior SD:       {posterior_sd * 1e6:.3f} µrad")
        # print(f"Posterior/prior SD: {posterior_sd / prior_sd:.3f}")

        # print(az.summary(idata_grad, var_names=["SAOB"], kind="diagnostics"))       
# ########################################################################################################















# # # variables = ['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
# # # actual = errors
# # # fig, axes = plt.subplots(1, 11, figsize=(18, 4))
# # # for ax, var, actual_val in zip(axes, variables, actual):
# # #         samples = idata_grad.posterior[var].values.flatten()
# # #         print(np.var(samples))
# # #         kde = gaussian_kde(samples)
# # #         grid = np.linspace(samples.min(), samples.max(), 1000)
# # #         pdf = kde(grid)

# # #         map_est = grid[np.argmax(pdf)]

# # #         # Posterior PDF
# # #         ax.plot(grid, pdf)

# # #         # MAP
# # #         ax.axvline(
# # #             map_est,
# # #             linestyle="--",
# # #             label=f"MAP = {map_est:.4f}"
# # #         )

# # #         # Actual
# # #         ax.axvline(
# # #             actual_val,
# # #             linestyle=":",
# # #             label=f"Actual = {actual_val:.4f}"
# # #         )

# # #         ax.set_title(var.upper())
# # #         ax.set_xlabel(var)
# # #         ax.set_ylabel("Probability Density")
# # #         ax.legend()

# # #         print(var, map_est)



    


# # # plt.figure(1)
# # # points = positionActual_mm

# # # plt.scatter(points[:, 0], points[:, 2])

# # # plt.xlim([float(jnp.min(points[:, 0]) - 0.1),
# # #           float(jnp.max(points[:, 0]) + 0.1)])

# # # plt.ylim([float(jnp.min(points[:, 2]) - 0.1),
# # #           float(jnp.max(points[:, 2]) + 0.1)])
# # # plt.show()






# # ### PRECOMPILE THE KINEMATICS MODEL ### 


# # # trajectory = trajectoryGeneration(
# # #     cfg["commands"],
# # #     machine,
# # #     parameterValues,
# # #     traj_init,
# # #     compiledKinematics
# # # )





# # GENERATE/PLOT TRAJECTORY
# # #######################################
# # # plt.figure(1)
# # # points = trajectory.positionActual_mm
# # # pointsNominal = trajectory.positionNominal_mm

# # # plt.scatter(points[:, 0], points[:, 2])
# # # plt.scatter(pointsNominal[:, 0], pointsNominal[:, 2])

# # # plt.xlim([float(jnp.min(points[:, 0]) - 0.1),
# # #           float(jnp.max(points[:, 0]) + 0.1)])

# # # plt.ylim([float(jnp.min(points[:, 2]) - 0.1),
# # #           float(jnp.max(points[:, 2]) + 0.1)])
# # # plt.show()
# # #######################################