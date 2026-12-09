import methods
import numpy as np

rng = np.random.default_rng(seed=0)

print(f"{'n':>3}   {'diff(vs dense)':>15}")
for n in [3,4,5,6,7,8]:
    m = (n-1)**2
    u = rng.uniform(low=0, high=1, size=m)
    b1 = methods.apply_A(u, n)
    b2 = methods.apply_dense_A(u, n)
    diff = np.linalg.norm(b1-b2) / np.linalg.norm(b2)
    print(f"{n:>3d}   {diff:>15.4e}")