import jax.numpy as jnp


def translationHTM(displacement):
    # TRANSLATIONHTM Homogeneous translation; displacement is a 3-vector in mm.
    displacement = jnp.asarray(displacement)
    if displacement.size != 3:
        raise ValueError("displacement must contain 3 elements.")
    return jnp.eye(4).at[:3, 3].set(displacement.reshape(3))
