from .dmu50KinematicTransforms import dmu50KinematicTransforms

import jax
import jax.numpy as jnp

# This function creates a wrapper of the dmu50KinematicTransforms code for jit compiling

def jitCompileKinematics(machine, idx):
    
    #@jax.jit
    def compiled(command, p, theta):

        gwtNominal, gwtActual = dmu50KinematicTransforms(machine, command, p, idx, theta)

        return gwtNominal, gwtActual
    
    return compiled