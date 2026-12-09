import methods
import numpy as np
import time
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=0)

def measure_median_it(func, n, b):
    t = []
    for i in range(3):
        t0 = time.perf_counter()
        u, converged, history = func(b, n, maxit=10**8)
        t1 = time.perf_counter()
        t.append(t1-t0)
    return np.median(t), history

cg_it = []
pcg_it = []
cg_tpi = []
pcg_tpi = []
n_list = [16, 32, 64, 128, 256]
print(f"{'n':>6} {'method':>8} {'it':>8} {'time':>8} {'time-per-it':>13}")
for n in n_list:
    m = (n-1)**2
    b = rng.uniform(low=0, high=20, size=m)

    t, history = measure_median_it(methods.cg, n, b)
    it = len(history)-1
    tpi = t/it
    print(f"{n:>6} {'cg':>8} {it:>8} {t:>8.4f} {tpi:>13.4e}")
    cg_it.append(it)
    cg_tpi.append(tpi)

    t, history = measure_median_it(methods.pcg_ssor, n, b)
    it = len(history)-1
    tpi = t/it
    print(f"       {'pcg':>8} {it:>8} {t:>8.4f} {tpi:>13.4e}")
    pcg_it.append(it)
    pcg_tpi.append(tpi)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# 1. Iteration counts
ax1.plot(n_list, cg_it, marker="o", label="CG")
ax1.plot(n_list, pcg_it, marker="s", label="PCG")
ax1.set_xscale("log", base=2)
ax1.set_xticks(n_list)
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xlabel("n")
ax1.set_ylabel("Iterations")
ax1.set_title("CG vs PCG Iteration Counts")
ax1.grid(True, which="both", linestyle="--", alpha=0.4)
ax1.legend()

# 2. Time per iteration
ax2.plot(n_list, cg_tpi, marker="o", label="CG")
ax2.plot(n_list, pcg_tpi, marker="s", label="PCG")
ax2.set_xscale("log", base=2)
ax2.set_yscale("log")
ax2.set_xticks(n_list)
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_xlabel("n")
ax2.set_ylabel("Time per iteration (s)")
ax2.set_title("CG vs PCG Per-Iteration Cost")
ax2.grid(True, which="both", linestyle="--", alpha=0.4)
ax2.legend()

plt.tight_layout()
plt.savefig("fig05_cg-vs-pcg(C12).png", dpi=300)
plt.show()