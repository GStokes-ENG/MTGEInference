from types import SimpleNamespace

import jax.numpy as jnp
import jax 
import time 

from .dmu50KinematicTransforms import dmu50KinematicTransforms
from .evaluateDMU50ErrorParameters import evaluateDMU50ErrorParameters
from .rotationVectorFromMatrix import rotationVectorFromMatrix
from .validateDMU50Commands import validateDMU50Commands
#from .dmu50KinematicTransforms import makeCompiledKinematics

def predictDMU50VolumetricError(machine, model, commands, valueSet = "model", 
                                outOfRangePolicy = "error", enforcePhysicalLimits = True, 
                                datumCommand = None, compiledKinematics = None, result = None):
    
    # PREDICTDMU50VOLUMETRICERROR Evaluate nominal and actual tool poses.
    # commands columns: [X_mm Y_mm Z_mm B_rad C_rad].
    #
    # Position error is actual minus nominal in the workpiece frame.  The
    # orientation-error vector is log(R_actual*R_nominal^T), also resolved in
    # the workpiece frame.  Its norm is the total small angular error [rad].
    
    st0 = time.time()
    print("Entering Error Kinematics...")

    if commands.ndim == 1:
        commands = commands.reshape(1, -1)

    physicalValidation = validateDMU50Commands(
        machine, commands, enforcePhysicalLimits)
    
    parameterValues, dataInfo = evaluateDMU50ErrorParameters(
        model, commands, valueSet, outOfRangePolicy)

    if datumCommand is not None:
        datumCommand = jnp.asarray(datumCommand)
        if datumCommand.size != 5:
            raise ValueError("datumCommand must contain 5 elements.")
        datumCommand = datumCommand.reshape(1, 5)

        validateDMU50Commands(machine, datumCommand, enforcePhysicalLimits)

        datumValues, _ = evaluateDMU50ErrorParameters(
            model, datumCommand, valueSet, outOfRangePolicy)

        
        isPDGE = jnp.asarray([parameter.parameterClass == "PDGE"
                             for parameter in model.parameters])
        
        parameterValues = parameterValues.at[:, isPDGE].add(-datumValues[0, isPDGE])

    print(time.time()-st0)
    n = commands.shape[0]

    

    result.parameterValues = parameterValues
    result.parameterOrder = model.parameterOrder
    result.datumCommand = datumCommand
    result.datumReferencedPDGEs = datumCommand is not None
    result.positionNominal_mm = jnp.zeros((n, 3))
    result.positionActual_mm = jnp.zeros((n, 3))
    result.positionError_mm = jnp.zeros((n, 3))
    result.positionCorrection_mm = jnp.zeros((n, 3))
    result.toolAxisNominal = jnp.zeros((n, 3))
    result.toolAxisActual = jnp.zeros((n, 3))
    result.toolAxisError = jnp.zeros((n, 3))
    result.orientationError_rad = jnp.zeros((n, 3))
    result.toolAxisErrorAngle_rad = jnp.zeros(n)
    result.gwtNominal = jnp.zeros((4, 4, n))
    result.gwtActual = jnp.zeros((4, 4, n))

    # compiledKinematics = makeCompiledKinematics(machine, model.index)
    
    ttimeKin = 0
    ttimeOther = 0
    st = time.time()
    print("Starting loop...: "+str(st-st0))
    for row in range(n):  

        ts = time.time() 

        gwtNominal, gwtActual = compiledKinematics(
            commands[row, :],
            parameterValues[row, :]
        )

        t = time.time() - ts
            #print(t)
        ttimeKin += t
        jax.block_until_ready((gwtNominal, gwtActual))


        to = time.time()
        result.gwtNominal = result.gwtNominal.at[:, :, row].set(gwtNominal)
        result.gwtActual = result.gwtActual.at[:, :, row].set(gwtActual)

        pNominal = gwtNominal @ machine.tool.point
        pActual = gwtActual @ machine.tool.point

        kNominal = gwtNominal @ machine.tool.axis
        kActual = gwtActual @ machine.tool.axis

        Rdelta = gwtActual[:3, :3] @ gwtNominal[:3, :3].T

        result.positionNominal_mm = result.positionNominal_mm.at[row, :].set(pNominal[:3])
        result.positionActual_mm = result.positionActual_mm.at[row, :].set(pActual[:3])
        ttimeOther+=(time.time()-to)
        
        result.positionError_mm = result.positionError_mm.at[row, :].set(pActual[:3] - pNominal[:3])
        result.positionCorrection_mm = result.positionCorrection_mm.at[row, :].set(-result.positionError_mm[row, :])
        
        result.toolAxisNominal = result.toolAxisNominal.at[row, :].set(kNominal[:3])
        result.toolAxisActual = result.toolAxisActual.at[row, :].set(kActual[:3])
        result.toolAxisError = result.toolAxisError.at[row, :].set(kActual[:3] - kNominal[:3])

        axisCosine = (jnp.dot(kActual[:3], kNominal[:3]) /
                      (jnp.linalg.norm(kActual[:3]) * jnp.linalg.norm(kNominal[:3])))
        
        result.toolAxisErrorAngle_rad = result.toolAxisErrorAngle_rad.at[row].set(jnp.arccos(jnp.clip(axisCosine, -1, 1)))
        
        result.orientationError_rad = result.orientationError_rad.at[row, :].set(rotationVectorFromMatrix(Rdelta))
                
    print ("Runtime of error kinematics: " +str(ttimeKin))
    print ("Other runtime: "+str(ttimeOther))
    result.positionErrorMagnitude_mm = jnp.linalg.norm(result.positionError_mm, axis=1)
    result.orientationErrorAngle_rad = jnp.linalg.norm(result.orientationError_rad, axis=1)

    result.errorDataInfo = dataInfo
    result.physicalValidation = physicalValidation
    return result

