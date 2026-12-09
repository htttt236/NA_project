import methods
import numpy as np
import time

rng = np.random.default_rng(seed=0)

def measure_median_cholesky(n, L=None):
    m = (n-1)**2
    t = []
    if L is None:
        flag = True
    else:
        flag = False
    A = methods.make_banded_A(n)
    for i in range(3):
        b = rng.uniform(low=0, high=10, size=m)
        t0 = time.perf_counter()
        if flag:
            L = methods.cholesky_decomposition(A)
        u = methods.solve_banded_cholesky(L, b)
        t1 = time.perf_counter()
        t.append(t1-t0)
    return np.median(t), L

n = 64
L = None

print(f"n=64 {'case':>6} {'time':>14}")
for i in range(1,11):
    t, L = measure_median_cholesky(n, L)
    print(f"     {i:>6} {t:>14.4f}")