import methods
import numpy as np
import matplotlib.pyplot as plt
import time

rng = np.random.default_rng(seed=0)

t = []
n_arr = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
for n in n_arr:
    m = (n-1)**2
    b = rng.uniform(low=0, high=10, size=m)
    t0 = time.perf_counter()
    u, converged, history = methods.cg(b, n, maxit=10**8)
    t1 = time.perf_counter()
    t.append(t1-t0)

plt.loglog(n_arr, t, '-o', label="CG")
ref_n3 = t[-1] * (n_arr/n_arr[-1])**3
plt.loglog(n_arr, ref_n3, '--', label='$O(n^3)$')
plt.xlabel('n')
plt.ylabel('time')
plt.legend()
plt.show()