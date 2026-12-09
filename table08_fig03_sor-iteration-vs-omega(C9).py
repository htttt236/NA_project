import methods
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=0)
n = 32
m = (n-1)**2
b = rng.uniform(low=0, high=50, size=m)
w_step = 1 / 16
w = 1.0
w_opt = 2.0 / (1.0 + np.sin(np.pi/n))
iterations = []
w_arr = []

i = 1
while w < 2.0:
    u, converged, history = methods.sor_rb(b, n, w=w)
    iterations.append(len(history) - 1)
    w_arr.append(w)

    w_new = 1.0 + i*w_step
    if w_new > w_opt and w < w_opt:
        w = w_opt
    else:
        w = w_new
        i += 1

w = 1.0
i = 1
print(f"{'w':>8} {'it':>10}")
for it in iterations:
    print(f"{w:>8.4f} {it:>10d}")
    w_new = 1.0 + i*w_step
    if w_new > w_opt and w < w_opt:
        w = w_opt
    else:
        w = w_new
        i += 1

plt.plot(w_arr, iterations, '-o')
plt.xlabel("Omega")
plt.ylabel("iterations")
plt.title("SOR Iterations vs Omega (n=32)")
plt.axvline(x=w_opt, linestyle='--', label=f'Optimal omega={w_opt:.4f}')
plt.legend()
plt.savefig('fig03_sor-iteration-vs-omega(C9)', dpi=300)
plt.show()