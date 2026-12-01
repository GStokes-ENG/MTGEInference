import arviz_plots as azp
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp



from .dmu50DefaultMachine import dmu50DefaultMachine
from .loadDMU50ErrorDataset import loadDMU50ErrorDataset

from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
from .parameterSubsetSelection import parameterSubsetSelection
from arviz_base.labels import MapLabeller
from matplotlib.ticker import MaxNLocator, ScalarFormatter


from .tool_path import trajectoryGeneration
from .NCcommands import commands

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

    #commands_1, N = commands("circular_XY_ZY", N=100)    


    variables_ltx = {
        "SXY":  r"$S_{xy}$",
        "SYZ":  r"$S_{yz}$",
        "SXZ":  r"$S_{xz}$",
        "DXOC": r"$\delta X_{\mathrm{OC}}$",
        "DYOC": r"$\delta Y_{\mathrm{OC}}$",
        "DXOB": r"$\delta X_{\mathrm{OB}}$",
        "DZOB": r"$\delta Z_{\mathrm{OB}}$",
        "SAOB": r"$S_{\mathrm{AOB}}$",
        "SCOB": r"$S_{\mathrm{COB}}$",
        "SAOC": r"$S_{\mathrm{AOC}}$",
        "SBOC": r"$S_{\mathrm{BOC}}$"
    }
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
            ]
    

    idata_grad = az.from_netcdf(
        r"C:\Users\grahamstokes\OneDrive - University of Victoria\MASC_Research"
        r"\UBC Collab\InverseErrorModeling\results\idata_grad2U_FINAL_JA_SQUARE.nc"
    )

   

    summary = az.summary(idata_grad)
    print(summary)

    # parameterValues_1, dataInfo = evaluateDMU50ErrorParameters(
    #         errorModel, 
    #         commands_1, 
    #         cfg["parameterValueSet"], 
    #         cfg["outOfRangePolicy"]
    #         )
    
    # compiledKinematics = jitCompileKinematics(machine, errorModel.index)   #WRAPPED FUNCTION
    # gwtNominal, gwtActual = compiledKinematics(commands_1[0, :],parameterValues_1[0, :], errors)

    # @jax.jit
    # def f(theta):
    #     return trajectoryGeneration(
    #             theta,
    #             commands_1,
    #             machine,
    #             parameterValues_1,
    #             compiledKinematics
    #             )
    # var_cmm = 1.33e-6
    


    
    #PLOT POSTERIOR
    def plot_data(idata_grad, variables_ltx, variables):
        pc = az.plot_prior_posterior(
            idata_grad,
            var_names=list(variables_ltx),
            labeller=MapLabeller(var_name_map=variables_ltx),
            kind="kde",
            color=["orange", "black"],
            visuals={
                "dist": {"linewidth": 1},
                "face": {"alpha": 0.1},
                "title": {"fontsize": 14},
            },
            col_wrap=2,
            figure_kwargs={
                "figsize": (6, 10),
                "layout": "constrained",
            },
            backend="matplotlib",
        )

        for ax in plt.gcf().axes:
            if ax.get_title() == variables_ltx["DYOC"]:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                ax.tick_params(axis="x", labelsize=8)
            
            if ax.get_title() == variables_ltx["SAOC"]:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                ax.tick_params(axis="x", labelsize=8)

            title = ax.get_title()
            if title in variables_ltx.values():
                parameter = title.strip("$")

                ax.set_xlabel(title, fontsize=9)
                ax.set_ylabel(rf"$p({parameter})$", fontsize=9)
                ax.set_title("")

        prior_label = r"$p(\varphi_i)$"
        posterior_label = r"$p(\varphi_i \mid y)$"

        fig = plt.gcf()

        for legend in [
            *fig.legends,
            *(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None),
        ]:
            for text in legend.get_texts():
                if text.get_text().lower() == "prior":
                    text.set_text(prior_label)
                elif text.get_text().lower() == "posterior":
                    text.set_text(posterior_label)

        plt.show()
    plot_data(idata_grad,variables_ltx,variables)

    #     nS = 5
    #     sub_posterior = az.extract(idata_grad, var_names=variables, num_samples = nS, random_seed=np.random.default_rng(42))
    #   #  print(sub_posterior["SAOB"])  # Substitute via this
    #     errors = sub_posterior[variables]
    #     print(errors)


        # for i in range(nS):
        #     errors = sub_posterior[variables]

            
        #plot the posterior predictive using vectorized process




        #plot_data(idata_grad)

        # idata_grad = az.from_netcdf(r"C:\Users\grahamstokes\OneDrive - University of Victoria\MASC_Research\UBC Collab\InverseErrorModeling\results\idata_grad2U.nc")   
        # # plott = azp.plot_prior_posterior(idata_grad,var_names=variables)
        # # plott.show()

        # # az.plot_density(
        # # [idata_grad["prior"], idata_grad["posterior"]],
        # # data_labels=["Prior", "Posterior"],
        # # var_names=variables,
        # # colors=["limegreen", "black"],
        # # shade=0.25,
        # # grid=(1, 2),       # 1 row, 2 columns
        # # figsize=(12, 5),   # total width, height in inches
        # # backend="matplotlib",
        # # )
        
        # pc = az.plot_prior_posterior(
        # idata_grad,
        # var_names=list(variables),  # replace with your parameters
        # kind="kde",
        # color=["lime", "black"],     # prior, posterior
        # visuals={
        #     "dist": {"linewidth": 1},
        #     "face": {"alpha": 0.1},
        #     "title": {"fontsize": 9},
        # },
        # col_wrap=2,
        # figure_kwargs={"figsize": (8, 3)},
        
        # backend="matplotlib",
        # )
        # plt.show()


#     import arviz as az
# import matplotlib.pyplot as plt
