import jax.numpy as jnp


def rotationHTM(axisVector, angle_rad):
    # ROTATIONHTM Exact right-hand homogeneous rotation about the origin.
    axisVector = jnp.asarray(axisVector)
    angle_rad = jnp.asarray(angle_rad)
    if axisVector.size != 3:
        raise ValueError("axisVector must contain 3 elements.")
    if angle_rad.size != 1:
        raise ValueError("angle_rad must be scalar.")
    a = axisVector.reshape(3)
    a = a / jnp.linalg.norm(a)
    A = jnp.array([[0, -a[2], a[1]],
                   [a[2], 0, -a[0]],
                   [-a[1], a[0], 0]])
    R = jnp.eye(3) + jnp.sin(angle_rad) * A + (1 - jnp.cos(angle_rad)) * (A @ A)
    T = jnp.eye(4).at[:3, :3].set(R)
    return T
