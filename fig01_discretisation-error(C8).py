import methods
import numpy as np
import matplotlib.pyplot as plt

pi = np.pi

u_32 = None

n_arr = np.array([8, 16, 32, 64, 128, 256])
h_arr = 1.0 / n_arr
err=[]
for n, h in zip(n_arr, h_arr):
    # manufactured solution 만들기
    coords = np.arange(1,n) * h * pi
    s = np.sin(coords)
    manufactured_solution = np.outer(s,s).reshape(-1)

    b = 2 * (h * pi)**2 * manufactured_solution
    L = methods.cholesky_decomposition(methods.make_banded_A(n))
    u = methods.solve_banded_cholesky(L, b)

    if n == 32:
        u_32 = u.copy()

    max_err = np.max(np.abs(u - manufactured_solution))
    err.append(max_err)

padded_u = np.pad(u_32.reshape(31,31), 1)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

im0 = ax[0].imshow(padded_u, origin='lower', extent=[0,1,0,1])
fig.colorbar(im0, ax=ax[0])

ax[0].set_xlabel('x')
ax[0].set_ylabel('y')
ax[0].set_title('Numerical solution (n = 32)')

slope, intercept = np.polyfit(np.log(h_arr), np.log(err), 1)
ax[1].loglog(h_arr, err, 'o', label=f'measured slope = {slope:.4f}')

expected = err[0] * (h_arr / h_arr[0])**2
ax[1].loglog(h_arr, expected, '--', label='expected slope = 2')
ax[1].set_xlabel('grid spacing h')
ax[1].set_ylabel('maximum error')
ax[1].set_title('Discretisation error')
ax[1].legend()

fig.savefig('fig01_discretisation-error(C8).png', dpi=300)
plt.show()