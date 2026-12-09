import methods
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=0)

n_list = [8, 16, 32, 64, 128, 256, 512]
jacobi_it = []
gs_it = []
sor_it = []
cg_it = []
pcg_it = []

# print table
print(f"      {'jacobi':>10} {'gs':>10} {'sor':>10} {'cg':>10} {'pcg':>10}")
for n in n_list:
    m = (n-1)**2
    b = rng.uniform(low=0, high=50, size=m)

    print(f"n={n:<3d} ", end="", flush=True)
    u, converged, history_jacobi = methods.jacobi(b, n, maxit=10**9)    ; jacobi_it.append(len(history_jacobi) - 1)
    print(f"{jacobi_it[-1]:>10d} ", end="", flush=True)
    u, converged, history_gs = methods.gs_rb(b, n, maxit=10**9)         ; gs_it.append(len(history_gs) - 1)
    print(f"{gs_it[-1]:>10d} ", end="", flush=True)
    u, converged, history_sor = methods.sor_rb(b, n, maxit=10**9)       ; sor_it.append(len(history_sor) - 1)
    print(f"{sor_it[-1]:>10d} ", end="", flush=True)
    u, converged, history_cg = methods.cg(b, n, maxit=10**9)            ; cg_it.append(len(history_cg) - 1)
    print(f"{cg_it[-1]:>10d} ", end="", flush=True)
    u, converged, history_pcg = methods.pcg_ssor(b, n, maxit=10**9)     ; pcg_it.append(len(history_pcg) - 1)
    print(f"{pcg_it[-1]:>10d} ", flush=True)



# print graph
iterations ={
    "Jacobi": jacobi_it,
    "Gauss-Seidel": gs_it,
    "SOR": sor_it,
    "CG": cg_it,
    "PCG": pcg_it
}

line = {
    "Jacobi": 'o-',
    "Gauss-Seidel": '^-',
    "SOR": 'v--',
    "CG": 's-',
    "PCG": 'kx--',
}


log_n = np.log(n_list)
slopes = {}
for name, it in iterations.items():
    slope, intercept = np.polyfit(log_n, np.log(it), 1)
    slopes[name] = slope

print(f"{'method':<14} {'slope':>14} ")
for name in iterations:
    s = slopes[name]
    print(f"{name:<14} {s:>14.4f}")

for name, it in iterations.items():
    plt.loglog(n_list, it, line[name], label=name)

plt.xlabel("n")
plt.xticks(ticks=n_list, labels=[str(n) for n in n_list])
plt.minorticks_off()
plt.ylabel("iteration")
plt.title("iteration counts vs n")
plt.legend()
plt.savefig('fig02_iteration-counts(C9).png', dpi=300)
plt.show()