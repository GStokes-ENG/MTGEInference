from types import SimpleNamespace

import jax.numpy as jnp
import jax 
import time 

def residual(y_pred_i,y_a,i):

    #err = jnp.linalg.norm(jnp.linalg.cross(y_pred_i - y_a(i+1),y_pred_i - y_a(i)))/jnp.linalg.norm(y_a(i+1)-y_a(i))
    i = jnp.clip(i, 0, y_a.shape[0] - 2)

    direction = y_a[i + 1] - y_a[i]
    length = jnp.linalg.norm(direction)
    safe_length = jnp.where(length > 0, length, 1.0)

    err = jnp.linalg.norm(
        jnp.cross(y_pred_i - y_a[i + 1], y_pred_i - y_a[i])
    ) / safe_length

    return jnp.where(length > 0, err, jnp.linalg.norm(y_pred_i - y_a[i]))
