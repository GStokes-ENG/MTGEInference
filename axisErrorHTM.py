import jax.numpy as jnp

from .rotationHTM import rotationHTM
from .translationHTM import translationHTM


def axisErrorHTM(delta_mm, epsilon_rad):
    # AXISERRORHTM Xiang Eq. (12) six-component error-motion transform.
    #
    # E = Tx(dx) Ty(dy) Tz(dz) Rx(ex) Ry(ey) Rz(ez).
    # Translations are in mm and angular errors are in radians.
    delta_mm = jnp.asarray(delta_mm)
    epsilon_rad = jnp.asarray(epsilon_rad)
    if delta_mm.size != 3:
        raise ValueError("delta_mm must contain 3 elements.")
    if epsilon_rad.size != 3:
        raise ValueError("epsilon_rad must contain 3 elements.")
    d = delta_mm.reshape(3)
    e = epsilon_rad.reshape(3)
    E = (translationHTM(d) @
         rotationHTM(jnp.array([1, 0, 0]), e[0]) @
         rotationHTM(jnp.array([0, 1, 0]), e[1]) @
         rotationHTM(jnp.array([0, 0, 1]), e[2]))

    return E
