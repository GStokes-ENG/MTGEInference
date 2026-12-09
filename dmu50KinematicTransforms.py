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
    DZC_1 = theta[11]
    DXC_1 = theta[12]
    DYC_1 = theta[13]
    EZC_1 = theta[14]
    EXC_1 = theta[15]
    EYC_1 = theta[16]

    # DZB_1 = theta[17]
    # DXB_1 = theta[18]
    # DYB_1 = theta[19]
    # EZB_1 = theta[20]
    # EXB_1 = theta[21]
    # EYB_1 = theta[22]
    # DZB_2 = theta[23]
    # DXB_2 = theta[24]
    # DYB_2 = theta[25]
    # EZB_2 = theta[26]
    # EXB_2 = theta[27]
    # EYB_2 = theta[28]


    DZC_2 = theta[17]
    DXC_2 = theta[18]
    DYC_2 = theta[19]
    EZC_2 = theta[20]
    EXC_2 = theta[21]
    EYC_2 = theta[22]
    DZB_1 = theta[23]
    DXB_1 = theta[24]
    DYB_1 = theta[25]
    EZB_1 = theta[26]
    EXB_1 = theta[27]
    EYB_1 = theta[28]
    DZB_2 = theta[29]
    DXB_2 = theta[30]
    DYB_2 = theta[31]
    EZB_2 = theta[32]
    EXB_2 = theta[33]
    EYB_2 = theta[34]

    DZC = [DZC_1,DZC_2]
    DXC = [DXC_1,DXC_2]
    DYC = [DYC_1,DYC_2]

    EZC = [EZC_1,EZC_2]
    EXC = [EXC_1,EXC_2]
    EYC = [EYC_1,EYC_2]

    DZB = [DZB_1,DZB_2]
    DXB = [DXB_1,DXB_2]
    DYB = [DYB_1,DYB_2]

    EZB = [EZB_1,EZB_2]
    EXB = [EXB_1,EXB_2]
    EYB = [EYB_1,EYB_2]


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
    print(command)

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

    DB_0 = jnp.array([DXB[0], DYB[0], DZB[0]])
    DB_90 = jnp.array([DXB[1], DYB[1], DZB[1]])
    EB_0 = jnp.array([EXB[0], EYB[0], EZB[0]])
    EB_90 = jnp.array([EXB[1], EYB[1], EZB[1]])

    EB = axisErrorHTM(
        # p[jnp.array([idx.DXB, idx.DYB, idx.DZB])],
        # p[jnp.array([idx.EXB, idx.EYB, idx.EZB])]
        jnp.where(B==0,DB_0,DB_90),
        jnp.where(B==0,EB_0,EB_90)
    )

    DC_0 = jnp.array([DXC[0], DYC[0], DZC[0]])
    DC_90 = jnp.array([DXC[1], DYC[1], DZC[1]])
    EC_0 = jnp.array([EXC[0], EYC[0], EZC[0]])
    EC_90 = jnp.array([EXC[1], EYC[1], EZC[1]])

    EC = axisErrorHTM(
        #p[jnp.array([idx.DXC, idx.DYC, idx.DZC])],
        #jnp.append(p[jnp.array([idx.DXC, idx.DYC])], DZC),
        #jnp.array([DXC_1, DYC_1, DZC_1]),
        jnp.where(C==0,DC_0,DC_90),
        jnp.where(C==0,EC_0,EC_90)
        #p[jnp.array([idx.EXC, idx.EYC, idx.EZC])]
        #jnp.append(p[jnp.array([idx.EXC, idx.EYC])], EZC_1),
        #jnp.array([EXC_1, p[idx.EYC], EZC_1])
        #jnp.array([EXC_1, EYC_1, EZC_1])
    )
    # jax.debug.print(
    # "B={b} D_B={d} E_B={e}",
    # b=C,
    # d=p[jnp.array([idx.DXC, idx.DYC, idx.DZC])],
    # e=p[jnp.array([idx.EXC, idx.EYC, idx.EZC])],
    # )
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
