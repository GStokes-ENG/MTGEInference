#from types import SimpleNamespace

import jax
import jax.numpy as jnp

from .axisErrorHTM import axisErrorHTM
from .rotationHTM import rotationHTM
from .translationHTM import translationHTM

def dmu50KinematicTransforms(machine, command, p, idx,theta):
    # DMU50KINEMATICTRANSFORMS Nominal and error-perturbed tool/workpiece poses.
    # p is a 41-parameter row in dataset order. The Xiang and Altintas
    # transform model is arranged with X/Y/Z on the tool chain and B/C on
    # the workpiece chain.

    #['SXY', 'SYZ', 'SXZ', 'DXOC', 'DYOC', 'DXOB', 'DZOB', 'SAOB', 'SCOB', 'SAOC', 'SBOC']
    
    SXY = theta[0]
    SYZ = theta[1]
    SXZ = theta[2]
    DXOC = theta[3] 
    DYOC = theta[4]
    DXOB = theta[5] #ISSUE
    DZOB = theta[6]
    SAOB = theta[7] #ISSUE
    SCOB = theta[8]
    SAOC = theta[9] 
    SBOC = theta[10]

    # DXC = theta[11]
    # DYC = theta[12]
    # DZC = theta[13]
    # EXC = theta[14]
    # EYC = theta[15]
    # EZC = theta[16]



    # SXY = 1.03E-05
    # SYZ = 1.21E-05
    # SXZ = 5.70E-06
    # DXOC = -0.0256130780
    # DYOC = 0.00128006
    # DXOB = 0.018588208
    # DZOB = 0.008206123
    

    
    command = jnp.asarray(command)
    p = jnp.asarray(p)

    if command.size != 5:
        raise ValueError("command must contain 5 elements.")
    if p.size != 41:
        raise ValueError("p must contain 41 elements.")

    command = command.reshape(5)
    p = p.reshape(41)

    X, Y, Z, B, C = command

    #pose = SimpleNamespace()
    # Nominal tool chain.
    TX = translationHTM(jnp.array([X, 0, 0]))
    TY = translationHTM(jnp.array([0, Y, 0]))
    TZ = translationHTM(jnp.array([0, 0, Z]))
    gbtNominal = TX @ TY @ TZ @ machine.gbt0

    # Linear-axis PDGEs: E_i^D = T(delta_i) Rx Ry Rz, Xiang Eq. (12).
    EX = axisErrorHTM(
        p[jnp.array([idx.DXX, idx.DYX, idx.DZX])],
        p[jnp.array([idx.EXX, idx.EYX, idx.EZX])]
    )
    EY = axisErrorHTM(
        p[jnp.array([idx.DXY, idx.DYY, idx.DZY])],
        p[jnp.array([idx.EXY, idx.EYY, idx.EZY])]
    )
    EZ = axisErrorHTM(
        p[jnp.array([idx.DXZ, idx.DYZ, idx.DZZ])],
        p[jnp.array([idx.EXZ, idx.EYZ, idx.EZZ])]
    )

    # Linear PIGEs, Xiang Eq. (13).  X is the reference axis.
    IY = rotationHTM(jnp.array([0, 0, 1]), SXY)
    IZ = (
        rotationHTM(jnp.array([1, 0, 0]), SYZ)
        @ rotationHTM(jnp.array([0, 1, 0]), -SXZ)
    )

    # Adapted tool chain:
    # (TX EX) (IY TY EY) (IZ TZ EZ) gbt0.
    gbtActual = (
        TX @ EX @ IY @ TY @ EY @ IZ @ TZ @ EZ @ machine.gbt0
    )

    # Workpiece chain: express rotary errors about the B/C intersection.
    # Q maps the local rotary-center frame into MCS.
    Q = translationHTM(machine.qBC_MCS_mm)
    gbw0Local = jnp.linalg.solve(Q, machine.gbw0)

    RB = rotationHTM(
        machine.rotary.B.axis,
        machine.rotary.B.expSign * B
    )
    RC = rotationHTM(
        machine.rotary.C.axis,
        machine.rotary.C.expSign * C
    )

    gbwNominal = Q @ RB @ RC @ gbw0Local

    IB = (
        translationHTM(jnp.array([DXOB, 0, DZOB]))
        @ rotationHTM(jnp.array([1, 0, 0]), -SAOB)
        @ rotationHTM(jnp.array([0, 0, 1]), -SCOB)
    )
    IC = (
        translationHTM(jnp.array([DXOC, DYOC, 0]))
        @ rotationHTM(jnp.array([1, 0, 0]), SAOC)
        @ rotationHTM(jnp.array([0, 1, 0]), -SBOC)
    )

    EB = axisErrorHTM(
        p[jnp.array([idx.DXB, idx.DYB, idx.DZB])],
        p[jnp.array([idx.EXB, idx.EYB, idx.EZB])]
    )
    EC = axisErrorHTM(
        p[jnp.array([idx.DXC, idx.DYC, idx.DZC])],
        p[jnp.array([idx.EXC, idx.EYC, idx.EZC])]
    )

        #     jnp.array([DXC,DYC,DZC]),
        # jnp.array([EXC,EYC,EZC])

    # Adapted table chain: Q (IB EB RB) (IC EC RC) Q^-1 gbw0.
    gbwActual = Q @ IB @ EB @ RB @ IC @ EC @ RC @ gbw0Local
    
    #gbwActual = Q @ IB @ RB @ IC @ RC @ gbw0Local   #2.5 axis tool chain.. -> incorrect. 

    # Relative tool pose expressed in the workpiece coordinate system.
    gwtNominal = jnp.linalg.solve(
        gbwNominal, gbtNominal
    )
    gwtActual = jnp.linalg.solve(
        gbwActual, gbtActual
    )

    return gwtNominal, gwtActual
