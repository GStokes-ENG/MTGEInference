import csv
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from .dmu50DefaultMachine import dmu50DefaultMachine
from .loadDMU50ErrorDataset import loadDMU50ErrorDataset
from .makeDMU50ResultsTable import makeDMU50ResultsTable
from .predictDMU50VolumetricError import predictDMU50VolumetricError
from .jitCompiledKinematics import jitCompileKinematics
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters


import time

# Enable MATLAB-like double precision for the small geometric errors.
jax.config.update("jax_enable_x64", True)

# %% DMU-50 volumetric error model

modelRoot = Path(__file__).resolve().parent

# %% Settings
cfg = {}
cfg["parameterValueSet"] = "model"    # 'model', 'forward', or 'backward'
cfg["outOfRangePolicy"] = "error"     # 'error', 'clamp', or 'extrapolate'
cfg["toolLength_mm"] = 0
cfg["workpieceOriginMCS_mm"] = None    # None uses the B/C intersection
cfg["datumCommand"] = None             # Optional reference [X Y Z B C]

# One row per machine state: [X_mm Y_mm Z_mm B_rad C_rad].
# cfg["commands"] = jnp.array([[-325, -260, -235, jnp.deg2rad(45), jnp.deg2rad(180)]])
# %% 2.5-axis test commands
# 20 commanded machine states per path
# Format: [X Y Z B C]

# ---------------------------------------------------------
# Path 1: X direction
# ---------------------------------------------------------
N = 65

X = jnp.linspace(0, -650, N)
Y = 0 * jnp.ones(N)
Z = 0 * jnp.ones(N)

commands_1 = jnp.column_stack([X, Y, Z, jnp.zeros(N), jnp.zeros(N)])
# ---------------------------------------------------------

# ---------------------------------------------------------
# Path 2: Y direction
# ---------------------------------------------------------
X = -325 * jnp.ones(N)
Y = jnp.linspace(-260, -210, N)
Z = -235 * jnp.ones(N)
commands_2 = jnp.column_stack([X, Y, Z, jnp.zeros(N), jnp.zeros(N)])
# ---------------------------------------------------------

start = time.time()

print("Loading Dataset...")

machine = dmu50DefaultMachine(cfg["toolLength_mm"], cfg["workpieceOriginMCS_mm"])
errorModel = loadDMU50ErrorDataset()

print("Loading Complete: "+ str(time.time()-start)+" s")

cfg["commands"] = commands_1

parameterValues, dataInfo = evaluateDMU50ErrorParameters(
        errorModel, cfg["commands"], 
        valueSet=None, 
        outOfRangePolicy=None
        )

# result = SimpleNamespace()
# tpathTime = time.time()
# prediction = predictDMU50VolumetricError(
#     machine, 
#     errorModel, 
#     cfg["commands"], 
#     cfg["parameterValueSet"],
#     cfg["outOfRangePolicy"], 
#     True, 
#     cfg["datumCommand"],
#     compiledKinematics,
#     result 
#     )

# result.commands = cfg["commands"]
# result.valueSet = cfg["parameterValueSet"]

# print("Prediction runtime: "+str(time.time()-tpathTime))
# predictionTable = makeDMU50ResultsTable(prediction)

# plt.figure(1)
# plt.scatter(predictionTable["X_actual_mm"], predictionTable["Z_actual_mm"])
# plt.scatter(predictionTable["X_nominal_mm"], predictionTable["Z_nominal_mm"])

# plt.xlim([float(jnp.min(predictionTable["X_nominal_mm"]) - 0.1),
#           float(jnp.max(predictionTable["X_nominal_mm"]) + 0.1)])

# plt.ylim([float(jnp.min(predictionTable["Z_nominal_mm"]) - 0.1),
#           float(jnp.max(predictionTable["Z_nominal_mm"]) + 0.1)])

# plt.xlabel("X")
# plt.ylabel("Y")
# plt.show()

############################################# INFERENCE #####################################################
from .trajectoryGeneration import trajectoryGeneration
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters

parameterValues, dataInfo = evaluateDMU50ErrorParameters(
        errorModel, cfg["commands"], cfg["parameterValueSet"], cfg["outOfRangePolicy"] )

traj_init = SimpleNamespace()

traj_init.parameterValues = parameterValues

n = cfg["commands"].shape[0]

traj_init.gwtNominal = jnp.zeros((4, 4, n))
traj_init.gwtActual = jnp.zeros((4, 4, n))
traj_init.positionNominal_mm = jnp.zeros((n, 3))
traj_init.positionActual_mm = jnp.zeros((n, 3))

# ### PRECOMPILE THE KINEMATICS MODEL ###
# compiledKinematics = jitCompileKinematics(machine, errorModel)
# gwtNominal, gwtActual = compiledKinematics(
#             cfg["commands"][0, :],
#             parameterValues[0, :]
#         )
# ########################################
# print("Starting custom call...")

# s = time.time()

# trajectory = trajectoryGeneration(
#     cfg["commands"],
#     machine,
#     parameterValues,
#     traj_init,
#     compiledKinematics
# )

## VECTORIZED ## 
# from .vecTrajectoryGeneration import vecTrajectoryGeneration

# s = time.time()
# gbwNominal, gbwActual = vecTrajectoryGeneration(
#     cfg["commands"],
#     machine,
#     parameterValues,
#     traj_init,
#     errorModel    
# )
# print(time.time()-s)



# s = time.time()
# vecTrajectoryGeneration(
#     cfg["commands"],
#     machine,
#     parameterValues,
#     traj_init,
#     errorModel    
# )
# print(time.time()-s)

# print("trajTime = "+str(time.time()-t))

# plt.figure(1)
# points = trajectory.positionActual_mm
# pointsNominal = trajectory.positionNominal_mm

# plt.scatter(points[:, 0], points[:, 2])
# plt.scatter(pointsNominal[:, 0], pointsNominal[:, 2])

# plt.xlim([float(jnp.min(points[:, 0]) - 0.1),
#           float(jnp.max(points[:, 0]) + 0.1)])

# plt.ylim([float(jnp.min(points[:, 2]) - 0.1),
#           float(jnp.max(points[:, 2]) + 0.1)])

# plt.xlabel("X")
# plt.ylabel("Z")
# plt.show()
# .parameterOrder = model.parameterOrder
# .datumCommand = datumCommand
# .datumReferencedPDGEs = datumCommand is not None

# .positionError_mm = jnp.zeros((n, 3))
# .positionCorrection_mm = jnp.zeros((n, 3))
# .toolAxisNominal = jnp.zeros((n, 3))
# .toolAxisActual = jnp.zeros((n, 3))
# .toolAxisError = jnp.zeros((n, 3))
# .orientationError_rad = jnp.zeros((n, 3))
# .toolAxisErrorAngle_rad = jnp.zeros(n)




# resultsDir = modelRoot / "results"
# resultsDir.mkdir(exist_ok=True)
# outputPath = resultsDir / "predictions.csv"
# with outputPath.open("w", newline="", encoding="utf-8") as stream:
#     writer = csv.writer(stream)
#     writer.writerow(predictionTable.keys())
#     writer.writerows(zip(*(column.tolist() for column in predictionTable.values())))

# print("\nDMU-50 volumetric error model")
# print(f"  Dataset: {errorModel.rowCount} rows, {errorModel.parameterCount} parameters "
#       f"({errorModel.surrogateRowCount} surrogate rows)")
# print(f"  Value set: {cfg['parameterValueSet']}")
# print(f"  Tool length: {machine.toolLength_mm:.3f} mm")
# print("  WCS origin in MCS: "
#       f"[{float(machine.workpieceOriginMCS_mm[0]):.3f} "
#       f"{float(machine.workpieceOriginMCS_mm[1]):.3f} "
#       f"{float(machine.workpieceOriginMCS_mm[2]):.3f}] mm")
# print("\nPrediction (actual minus nominal, workpiece frame):")
# print(f"Saved: {outputPath}")

# plt.figure(2)
# plt.scatter(predictionTable["X_actual_mm"], predictionTable["Z_actual_mm"])
# plt.plot(predictionTable["X_nominal_mm"], predictionTable["Z_nominal_mm"])
# plt.xlabel("X")
# plt.ylabel("Z")

