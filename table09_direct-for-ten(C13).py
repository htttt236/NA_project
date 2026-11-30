import methods
import numpy as np
import time

rng = np.random.default_rng(seed=0)

n = 64
m = (n-1)**2

print(f"n=64 {'case':>6} {'time':>14}")


b = rng.uniform(low=0, high=10, size=m)
t0 = time.perf_counter()
L = methods.cholesky_decomposition(methods.make_banded_A(n))
u = methods.solve_banded_cholesky(L, b)
t1 = time.perf_counter()
print(f"     {1:>6} {t1-t0:>14.4f}")
for i in range(2,11):
    b = rng.uniform(low=0, high=10, size=m)
    t0 = time.perf_counter()
    u = methods.solve_banded_cholesky(L, b)
    t1 = time.perf_counter()
    print(f"     {i:>6} {t1-t0:>14.4f}")