import methods
import numpy as np

rng = np.random.default_rng(seed=0)

i=1
print(f"{'case':>5} {'n':>3} {'method':>8} {'residual':>12} {'it':>10} {'converged':>12}")
for i in [8,16,32,64]:
    n = rng.integers(low=8, high=32, size=1).item()
    m = (n-1)**2
    b = rng.uniform(low=0, high=10, size=m)

    u_cg, converged_cg, history_cg  = methods.cg(b, n)
    u_pcg, converged_pcg, history_pcg = methods.pcg_ssor(b, n)
    diff = np.linalg.norm(u_cg - u_pcg) / np.linalg.norm(u_cg)  # pcg와 cg의 상대오차
    print(f"{i:>5d}", end="")
    print(f" {n:>3d} {'cg':>8} {history_cg[-1]:>12.4e} {len(history_cg)-1:>10d} {str(converged_cg):>12}")
    print(f"          {'pcg':>8} {history_pcg[-1]:>12.4e} {len(history_pcg)-1:>10d} {str(converged_pcg):>12}")
    print(f"              pcg-cg-difference: {diff:.4e}")
    i+=1