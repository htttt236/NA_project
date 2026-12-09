import methods
import numpy as np

rng = np.random.default_rng(seed=0)

print(f"{'n':>3} {'residual':>10} {'diff(vs numpy)':>15} {'nnz-in-A(low)':>14} {'nnz-in-L':>14} {'fill-in':>14}")
for n in [4,8,16]:
    m = (n-1)**2
    b = rng.uniform(low=0, high=1, size=m)
    banded_A = methods.make_banded_A(n)
    banded_L = methods.cholesky_decomposition(banded_A)
    A = methods.make_A(n)
    u1 = methods.solve_banded_cholesky(banded_L, b)
    u2 = np.linalg.solve(A, b)
    residual = np.linalg.norm(A@u1 - b) / np.linalg.norm(b)
    diff = np.linalg.norm(u1-u2) / np.linalg.norm(u2)   # numpy.linalg.solve와의 상대오차
    nnz_A = np.count_nonzero(banded_A)  # number of non-zeros
    nnz_L = np.count_nonzero(banded_L)
    fill_in = (nnz_L - nnz_A) * 2
    print(f"{n:>3d} {residual:>10.4e} {diff:>15.4e} {nnz_A:>14d} {nnz_L:>14d} {fill_in:>14d}")