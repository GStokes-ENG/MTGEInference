import jax
import jax.numpy as jnp

def parameterSubsetSelection(J_T,N,names,errors,var_cmm):
    print(J_T.shape)
    print(J_T)
    I = 0*((J_T[0].T) @ J_T[0])
    for i in range(N):
        J_N = abs(errors)*J_T[i][:]
        #I_i = (J_T[i].T) @ J_T[i]
        I_i = J_N.T @ J_N / var_cmm
        I+=I_i

    w_, V_ = jnp.linalg.eigh(I)    


    w = w_[::-1]  # largest to smallest
    
    V = V_[:, ::-1]
    # print(w)
    # print(V)

    e_H = w[0]
    nu = 1e-12

    L_Subset = []
    for idx in range(len(w)):
        if ((w[idx]/e_H)<=nu):                                    #print idx below threshold
            col = V.T[idx]     
            L_Subset.append(names[int(jnp.argmax(jnp.abs(col)))]) # print    
        else:
            L_Subset = []

    print(L_Subset)
    # Convert to sets and find the symmetric difference
    non_duplicates = list(set(L_Subset) ^ set(names))
    print("identifiable: ")
    print(non_duplicates)
    return w,V