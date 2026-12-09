import methods
import numpy as np

rng = np.random.default_rng(seed=0)
pi = np.pi

n = 128
m = (n-1)**2
h = 1.0 / n
c = np.cos(pi * h)
cond = (4 + 4*c) / (4 - 4*c)

b = rng.uniform(low=0, high=50, size=m)
L = methods.cholesky_decomposition(methods.make_banded_A(n))
answer = methods.solve_banded_cholesky(L, b)
answer_norm = np.linalg.norm(answer)

print(f"{'n':>3} {'method':>8} {'rel-err':>14} {'rel-res':>14} {'cond*rel-res':>14}")
u, converged, history = methods.jacobi(b, n, tol=1e-2);     rel_err = np.linalg.norm(u - answer) / answer_norm
print(f"{n:>3} {'jacobi':>8} {rel_err:>14.4e} {history[-1]:>14.4e} {cond*history[-1]:>14.4e}")
u, converged, history = methods.gs_rb(b, n, tol=1e-2);      rel_err = np.linalg.norm(u - answer) / answer_norm
print(f"{n:>3} {'gs':>8} {rel_err:>14.4e} {history[-1]:>14.4e} {cond*history[-1]:>14.4e}")
u, converged, history = methods.sor_rb(b, n, tol=1e-2);     rel_err = np.linalg.norm(u - answer) / answer_norm
print(f"{n:>3} {'sor':>8} {rel_err:>14.4e} {history[-1]:>14.4e} {cond*history[-1]:>14.4e}")
u, converged, history = methods.cg(b, n, tol=1e-2);         rel_err = np.linalg.norm(u - answer) / answer_norm
print(f"{n:>3} {'cg':>8} {rel_err:>14.4e} {history[-1]:>14.4e} {cond*history[-1]:>14.4e}")
u, converged, history = methods.pcg_ssor(b, n, tol=1e-2);   rel_err = np.linalg.norm(u - answer) / answer_norm
print(f"{n:>3} {'pcg':>8} {rel_err:>14.4e} {history[-1]:>14.4e} {cond*history[-1]:>14.4e}")