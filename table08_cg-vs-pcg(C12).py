import methods
import numpy as np
import time

rng = np.random.default_rng(seed=0)

def measure_median_it(func, n, b):
    m = (n-1)**2
    t = []
    for i in range(3):
        t0 = time.perf_counter()
        u, converged, history = func(b, n, maxit=10**8)
        t1 = time.perf_counter()
        t.append(t1-t0)
    return np.median(t), history

print(f"{'n':>6} {'method':>8} {'it':>8} {'time':>8} {'time-per-it':>13}")
for n in [16, 32, 64, 128, 256]:
    m = (n-1)**2
    b = rng.uniform(low=0, high=20, size=m)

    t, history = measure_median_it(methods.cg, n, b)
    it = len(history)-1
    print(f"{n:>6} {'cg':>8} {it:>8} {t:>8.4f} {t/it:>13.4e}")

    t, history = measure_median_it(methods.pcg_ssor, n, b)
    it = len(history)-1
    print(f"       {'pcg':>8} {it:>8} {t:>8.4f} {t/it:>13.4e}")
