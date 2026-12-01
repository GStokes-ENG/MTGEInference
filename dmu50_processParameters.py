    
import jax.numpy as jnp


def configureErrors(errorModel, valueSet="model"):

    theta = []
    thetaNames = []

    for name in errorModel.parameterOrder:

        idx = getattr(errorModel, name)
        p = errorModel.parameters[idx]

        # Only collect PIGEs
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
    theta = jnp.stack(theta)

    return theta, thetaNames