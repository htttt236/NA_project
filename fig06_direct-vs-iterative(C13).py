import methods
import numpy as np
import matplotlib.pyplot as plt
import time

rng = np.random.default_rng(seed=0)

def measure_median_cholesky(n):
    m = (n-1)**2
    t = []
    A = methods.make_banded_A(n)
    for i in range(3):
        b = rng.uniform(low=0, high=10, size=m)
        t0 = time.perf_counter()
        L = methods.cholesky_decomposition(A)
        u = methods.solve_banded_cholesky(L, b)
        t1 = time.perf_counter()
        t.append(t1-t0)
    return np.median(t)

def measure_median_it(func, n):
    m = (n-1)**2
    t = []
    for i in range(3):
        b = rng.uniform(low=0, high=10, size=m)
        t0 = time.perf_counter()
        u, converged, history = func(b, n, maxit=10**8)
        t1 = time.perf_counter()
        t.append(t1-t0)
    return np.median(t)

n_arr = np.array([8, 16, 32, 64, 128, 256])
t_cholesky = [];    t_sor = []
t_cg = [];          t_pcg = []

for n in n_arr:
    t_cholesky.append(measure_median_cholesky(n))
    t_sor.append(measure_median_it(methods.sor_rb, n))
    t_cg.append(measure_median_it(methods.cg, n))
    t_pcg.append(measure_median_it(methods.pcg_ssor, n))

times = {
    "banded Cholesky": t_cholesky,
    "SOR": t_sor,
    "CG": t_cg,
    "PCG": t_pcg
}

lines = {
    "banded Cholesky": 'o-',
    "SOR": 's-',
    "CG": 'v-',
    "PCG": '^-'
}

for name, t in times.items():
    plt.loglog(n_arr, t, lines[name], label=name)

ref_n4 = t_cholesky[-1] * (n_arr/n_arr[-1])**4
plt.loglog(n_arr, ref_n4, '--', label='$O(n^4)$')
ref_n3_sor = t_sor[-1] * (n_arr/n_arr[-1])**3
plt.loglog(n_arr, ref_n3_sor, 'y--', label='$O(n^3)$')
ref_n3_pcg = t_pcg[-1] * (n_arr/n_arr[-1])**3
plt.loglog(n_arr, ref_n3_pcg, '--', label='$O(n^3)$')

plt.xlabel('n')
plt.ylabel('time')
plt.legend()
plt.savefig('fig06_direct-vs-iterative(C13).png', dpi=300)
plt.show()