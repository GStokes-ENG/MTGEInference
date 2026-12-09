from pathlib import Path
from turtle import position
import arviz as az
import matplotlib.pyplot as plt
import numpy as np

import pandas as pd


import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from .dmu50KinematicTransforms_MD import dmu50KinematicTransforms_MD

def targetGeneration_MD(errors, commands, machine, parameterValues, idx):
    def position(command_row, parameter_row):
        _, gwtActual = dmu50KinematicTransforms_MD(
            machine, command_row, parameter_row, idx, errors
        )
        return (gwtActual @ machine.tool.point)[:3]

    positions = jax.vmap(position)(commands, parameterValues)
    return positions.astype(jnp.zeros(()).dtype)
