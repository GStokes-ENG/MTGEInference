import jax
import jax.numpy as jnp


def rotationVectorFromMatrix(R):
    # ROTATIONVECTORFROMMATRIX Logarithmic rotation vector of a 3x3 matrix.
    # The result direction is the rotation axis and its norm is the angle [rad].

    R = jnp.asarray(R)
    if R.shape != (3, 3):
        raise ValueError("R must have shape (3, 3).")
    cosineAngle = jnp.clip((jnp.trace(R) - 1) / 2, -1, 1)
    angle = jnp.arccos(cosineAngle)
    vee = jnp.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

    def small_angle(_):
        return 0.5 * vee

    def near_pi(_):
        eigenvalues, V = jnp.linalg.eigh((R + R.T) / 2)
        index = jnp.argmax(eigenvalues)
        axisVector = V[:, index]
        axisVector = axisVector / jnp.linalg.norm(axisVector)
        axisVector = jnp.where(jnp.dot(axisVector, vee) < 0, -axisVector, axisVector)
        return angle * axisVector

    def ordinary(_):
        return angle / (2 * jnp.sin(angle)) * vee

    return jax.lax.cond(
        angle < 1e-8,
        small_angle,
        lambda _: jax.lax.cond(jnp.pi - angle < 1e-6, near_pi, ordinary, operand=None),
        operand=None,
    )
