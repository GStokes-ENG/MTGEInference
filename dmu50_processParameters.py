    
import jax.numpy as jnp

def configureErrors(errorModel, variables, valueSet="model"):

    theta = []
    thetaNames = []

    print(errorModel.parameterOrder)
    print(variables)

    common = list(set(variables) & set(errorModel.parameterOrder))
    print("Common parameters:", common)

    for name in errorModel.parameterOrder:
        idx = getattr(errorModel, name)
        p = errorModel.parameters[idx]

        if p.parameterClass == "PIGE":
            if valueSet == "model":
                value = p.modelValue

            elif valueSet == "forward":
                value = p.forwardValue

            elif valueSet == "backward":
                value = p.backwardValue

            else:
                raise ValueError(
                    "valueSet must be 'model', 'forward', or 'backward'."
                )

            # PIGE should be a scalar
            value = jnp.asarray(value).squeeze()

            theta.append(value)
            thetaNames.append(name)

    # Convert list of scalar PIGEs -> JAX vector
    # DZC, DXC, DZC, EZC, EXC, EYC 
    
    # extension_1 = jnp.array([-0.008073618,-0.007550752,-0.000792519,-0.0000343,-0.0000024,0.0000791, #0 degrees C-axis
    #                          -0.008773211,0.001603627,0.003602284,-0.0000139,0.0000732,-0.00000572, #90 degrees 
    #                          0.00560545,0.015785422,0.000638004,-0.0000257,0.0000359,-0.0000207, #0 degrees - B-axis
    #                          0.006159966,-0.005426257,0.009240693,0.0000609,-0.00000985,0.0000334]) #90 degrees 
    extension_1 = jnp.array([-0.008073618,-0.007550752,-0.000792519,-0.0000343,-0.0000024,0.0000791,
                             -0.008773211,0.001603627,0.003602284,-0.0000139,0.0000732,-0.00000572,
                              0.00560545,0.015785422,0.000638004,-0.0000257,0.0000359,-0.0000207, #0 degrees - B-axis
                              0.006159966,-0.005426257,0.009240693,0.0000609,-0.00000985,0.0000334]) #90 degrees ]) #90 degrees 

    theta = jnp.stack(theta)
    theta = jnp.append(theta,extension_1)

    return theta, thetaNames




    # for name in errorModel.parameterOrder:
    #     idx = getattr(errorModel, name)
    #     p = errorModel.parameters[idx]
    #     print(p)
    #     if p.parameterClass == "PIGE":
    #         if valueSet == "model":
    #             value = p.modelValue

    #         elif valueSet == "forward":
    #             value = p.forwardValue

    #         elif valueSet == "backward":
    #             value = p.backwardValue

    #         else:
    #             raise ValueError(
    #                 "valueSet must be 'model', 'forward', or 'backward'."
    #             )

    #         # PIGE should be a scalar
    #         value = jnp.asarray(value).squeeze()

    #         theta.append(value)
    #         thetaNames.append(name)

    # # Convert list of scalar PIGEs -> JAX vector
    # theta = jnp.stack(theta)

    # return theta, thetaNames


