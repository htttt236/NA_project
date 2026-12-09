import methods
import numpy as np

rng = np.random.default_rng(seed=0)
pi = np.pi

print(f"{'n':>2} {'h':>8} {'cond':>14} {'cond(numpy)':>14}")
for n in [4, 8, 16, 32]:
    h = 1.0 / n
    c = np.cos(pi * h)
    cond1 = (4 + 4*c) / (4 - 4*c)

    A = methods.make_A(n)
    eig = np.linalg.eigvalsh(A)
    cond2 = eig[-1] / eig[0]

    print(f"{n:>2} {h:>8.5f} {cond1:>14.6f} {cond2:>14.6f}")