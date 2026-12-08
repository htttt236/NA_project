import methods
import numpy as np

rng = np.random.default_rng(seed=0)

i=1
print(f"{'case':>5} {'n':>3} {'method':>8} {'residual':>12} {'diff(vs cholesky)':>18} {'it':>10} {'converged':>12}")
for n in [8,16,32,64]:
    m = (n-1)**2
    b = rng.uniform(low=0, high=10, size=m)

    L = methods.cholesky_decomposition(methods.make_banded_A(n))
    answer = methods.solve_banded_cholesky(L, b)
    answer_norm = np.linalg.norm(answer)
    u, converged_jacobi, history_jacobi  = methods.jacobi(b, n);    diff_jacobi = np.linalg.norm(answer - u) / answer_norm
    u, converged_gs, history_gs = methods.gs_rb(b, n);              diff_gs = np.linalg.norm(answer - u) / answer_norm
    u, converged_sor, history_sor= methods.sor_rb(b, n);            diff_sor = np.linalg.norm(answer - u) / answer_norm
    u, converged_cg, history_cg = methods.cg(b, n);                 diff_cg = np.linalg.norm(answer - u) / answer_norm
    print(f"{i:>5d}", end="")
    print(f" {n:>3d} {'jacobi':>8} {history_jacobi[-1]:>12.4e} {diff_jacobi:>18.4e} {len(history_jacobi)-1:>10d} {str(converged_jacobi):>12}")
    print(f"          {'gs':>8} {history_gs[-1]:>12.4e} {diff_gs:>18.4e} {len(history_gs)-1:>10d} {str(converged_gs):>12}")
    print(f"          {'sor':>8} {history_sor[-1]:>12.4e} {diff_sor:>18.4e} {len(history_sor)-1:>10d} {str(converged_sor):>12}")
    print(f"          {'cg':>8} {history_cg[-1]:>12.4e} {diff_cg:>18.4e} {len(history_cg)-1:>10d} {str(converged_cg):>12}")
    i+=1