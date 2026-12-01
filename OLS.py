import jax.numpy as jnp
import jax

#orthogonal least squares 

@jax.jit
def f_p(y_a, y_pred, m=1):
    y_a = jnp.asarray(y_a)
    y_pred = jnp.asarray(y_pred)

    segment_start = y_a[:-1, :]
    segment_end = y_a[1:, :]

    nSeg = segment_start.shape[0]
    nPred = y_pred.shape[0]

    minDist = jnp.zeros(nPred)
    closestSeg = jnp.zeros(nPred, dtype=jnp.int32)

    for i in range(nPred):
        center = min(i, nSeg - 1)
        lower = max(0, center - m)
        upper = min(nSeg - 1, center + m)
        candidates = jnp.arange(lower, upper + 1)
        d = jnp.zeros(len(candidates))
        #d_t = jnp.zeros((len(candidates),3))

        for k in range(len(candidates)):
            j = candidates[k]
            x1 = segment_start[j, :]
            x2 = segment_end[j, :]
            v = x2 - x1
            x0 = y_pred[i, :]
            t = jnp.dot(x0 - x1, v) / jnp.dot(v, v)
            t = jnp.clip(t, 0.0, 1.0)
            q = x1 + t * v
            dist = jnp.linalg.norm(x0 - q)
            dd = x0 - q
            d = d.at[k].set(dist)
            # print(d_t)
            # print(d)
            #d_t = d_t.at[k,:].set(dd)
            # print(d_t)
        idx = jnp.argmin(d)
        minDist = minDist.at[i].set(d[idx])
        closestSeg = closestSeg.at[i].set(candidates[idx])
    
    return minDist