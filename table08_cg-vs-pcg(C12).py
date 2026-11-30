import methods
import numpy as np
import time

rng = np.random.default_rng(seed=0)

print(f"{'n':>6} {'method':>8} {'it':>8} {'time':>8} {'time-per-it':>13}")
for n in [16, 32, 64, 128, 256]:
    m = (n-1)**2
    b = rng.uniform(low=0, high=20, size=m)

    t0 = time.perf_counter()
    u, converged, history = methods.cg(b, n)
    t1 = time.perf_counter()
    t = t1 - t0
    it = len(history)-1
    print(f"{n:>6} {'cg':>8} {it:>8} {t:>8.4f} {t/it:>13.4e}")

    t0 = time.perf_counter()
    u, converged, history = methods.pcg_ssor(b, n)
    t1 = time.perf_counter()
    t = t1 - t0
    it = len(history)-1
    print(f"       {'pcg':>8} {it:>8} {t:>8.4f} {t/it:>13.4e}")
