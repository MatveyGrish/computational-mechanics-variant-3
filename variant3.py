"""Расчётная работа, вариант 3. Python 3, NumPy, SciPy.
Запуск: python variant3.py
Графики (требуется Matplotlib): python variant3.py --figures .
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre

A, B = 0.5, 0.8
L, T, DRIFT = 5.0, 10.0, 0.1


class Sweep:
    """Прогонка для фиксированной трёхдиагональной матрицы."""

    def __init__(self, lower, diag, upper):
        self.lower, self.diag, self.upper = lower, diag, upper
        self.pivot = diag.copy()
        self.xi = np.zeros_like(diag)
        self.xi[0] = -upper[0] / self.pivot[0]
        for i in range(1, len(diag)):
            self.pivot[i] += lower[i] * self.xi[i - 1]
            self.xi[i] = -upper[i] / self.pivot[i]

    def solve(self, rhs):
        eta = np.empty_like(rhs)
        eta[0] = rhs[0] / self.pivot[0]
        for i in range(1, len(rhs)):
            eta[i] = (rhs[i] - self.lower[i] * eta[i - 1]) / self.pivot[i]
        for i in range(len(rhs) - 2, -1, -1):
            eta[i] += self.xi[i] * eta[i + 1]
        return eta

    def residual(self, y, rhs):
        residual = self.diag * y - rhs
        residual[1:] += self.lower[1:] * y[:-1]
        residual[:-1] += self.upper[:-1] * y[1:]
        return np.max(np.abs(residual))


def weight(x):
    return np.exp((x * x - A * A) / 2)


def ode_exact(x):
    def integral(s):
        return quad(weight, A, s, epsabs=1e-13, epsrel=1e-13)[0]

    j = integral(B)
    q = (0.7 + 3 / 8 - B * (3 / 8) * j / weight(B)) / (
        1 - B * (1 + j) / weight(B)
    )
    values = [(q + (q - 3 / 8) * integral(s)) / weight(s) for s in x]
    return 1 + np.asarray(x) / 2 + np.asarray(values)


def ode_fd(n):
    x, h = np.linspace(A, B, n + 1, retstep=True)
    lower, diag = 1 - x * h / 2, np.full(n + 1, -2 + h * h)
    upper, rhs = 1 + x * h / 2, (x + 1) * h * h
    lower[0], diag[0], upper[0], rhs[0] = 0, 2 + h, -2, h
    lower[-1], diag[-1], upper[-1], rhs[-1] = -1, 1, 0, 1.2 * h
    sweep = Sweep(lower, diag, upper)
    y = sweep.solve(rhs)
    return x, y, sweep, rhs


def ode_fe(n):
    x, h = np.linspace(A, B, n + 1, retstep=True)
    lower, diag, upper, rhs = np.zeros((4, n + 1))
    derivative = np.array([-1.0, 1.0]) / h
    for e in range(n):
        stiffness, force = np.zeros((2, 2)), np.zeros(2)
        for node in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            shape = np.array([1 - node, 1 + node]) / 2
            point = x[e] + h * shape[1]
            factor = h * weight(point) / 2
            stiffness += factor * (
                np.outer(derivative, derivative) - np.outer(shape, shape)
            )
            force -= factor * (point + 1) * shape
        diag[e:e + 2] += stiffness.diagonal()
        upper[e] += stiffness[0, 1]
        lower[e + 1] += stiffness[1, 0]
        rhs[e:e + 2] += force
    diag[0] += 0.5
    rhs[0] += 0.5
    rhs[-1] += 1.2 * weight(B)
    sweep = Sweep(lower, diag, upper)
    y = sweep.solve(rhs)
    return x, y, sweep, rhs


def heat_fd(n, m):
    x, h = np.linspace(0, L, n + 1, retstep=True)
    t, tau = np.linspace(0, T, m + 1, retstep=True)
    r, s = tau / h**2, DRIFT * tau / (2 * h)
    lower = np.full(n + 1, -r + s)
    diag = np.full(n + 1, 1 + 2 * r)
    upper = np.full(n + 1, -r - s)
    lower[0], diag[0], upper[0] = 0, 1, 0
    lower[-1], diag[-1], upper[-1] = -1, 1, 0
    sweep = Sweep(lower, diag, upper)
    u = np.empty((m + 1, n + 1))
    u[0] = 1 - x / L
    max_res = 0.0
    for j in range(1, m + 1):
        rhs = u[j - 1].copy()
        rhs[0] = np.cos(t[j] / T)
        rhs[-1] = h * t[j] / T
        u[j] = sweep.solve(rhs)
        max_res = max(max_res, sweep.residual(u[j], rhs))
    return x, t, u, max_res


def particular(x, t):
    k, omega = DRIFT / 2, 1 / T
    q = np.sqrt(k * k + 1j * omega)
    distance = L - x
    harmonic = np.exp(-k * x) * (
        np.cosh(q * distance) - (k / q) * np.sinh(q * distance)
    ) / (np.cosh(q * L) - (k / q) * np.sinh(q * L))
    b = DRIFT
    c = np.exp(b * L) / (b * T)
    drop = -np.expm1(-b * x)
    r = c * drop
    s = c * (
        x / b + (L - np.exp(b * L) / b) * drop / b
        - (drop - b * x * np.exp(-b * x)) / b**2
    )
    return (np.exp(1j * omega * t[:, None]) * harmonic).real + t[:, None] * r + s


def heat_exact(x, t, modes=160):
    x, t = np.asarray(x), np.asarray(t)
    k = DRIFT / 2
    theta = np.array([
        brentq(
            lambda z: z / np.tan(z) - k * L,
            j * np.pi + 1e-10,
            (j + 0.5) * np.pi,
        )
        for j in range(modes)
    ])
    mu = theta / L
    nodes, weights = roots_legendre(512)
    nodes = (nodes + 1) * L / 2
    weights *= L / 2
    initial = np.exp(k * nodes) * (1 - nodes / L - particular(nodes, np.array([0]))[0])
    norm = L / 2 - np.sin(2 * theta) / (4 * mu)
    coef = (np.sin(np.outer(mu, nodes)) @ (weights * initial)) / norm
    spatial_modes = np.sin(np.outer(mu, x)) * np.exp(-k * x)
    decay = np.exp(-np.outer(t, mu**2 + k**2))
    u = particular(x, t) + (decay * coef) @ spatial_modes
    u[t == 0] = 1 - x / L
    return u


def results():
    for n in (10, 20, 40, 80):
        x, fd, fd_matrix, fd_rhs = ode_fd(n)
        _, fe, fe_matrix, fe_rhs = ode_fe(n)
        exact = ode_exact(x)
        errs = np.column_stack((abs(fd - exact), abs(fe - exact)))
        print('ODE', n, 'errors', errs.max(axis=0), 'argmax', errs.argmax(axis=0))
        if n == 10:
            print(np.column_stack((x, exact, fd, fe, errs)))
            for name, sweep, y, rhs in (
                ('FD', fd_matrix, fd, fd_rhs), ('FE', fe_matrix, fe, fe_rhs)
            ):
                print(name, 'rows 0, 5, 10', np.column_stack((
                    sweep.lower, sweep.diag, sweep.upper, rhs
                ))[[0, 5, 10]])
                print(name, 'residual', sweep.residual(y, rhs))
    for n, m in ((40, 2000), (80, 4000), (160, 8000)):
        x, t, u, res = heat_fd(n, m)
        exact = heat_exact(x, t)
        error = abs(u - exact)
        j_max, i_max = np.unravel_index(error.argmax(), error.shape)
        print('PDE', n, m, 'final error', error[-1].max(), 'residual', res)
        print('global error and its (x,t)', error[j_max, i_max], x[i_max], t[j_max])
        if n == 40:
            rows = np.rint(np.array([0, 0.005, 1, 2, 5, 10]) * m / T).astype(int)
            cols = [0, 10, 20, 30, 40]
            for label, data in (('FD', u), ('series', exact), ('error', error)):
                print(label, data[np.ix_(rows, cols)], sep='\n')
            print('right derivative residual', np.max(abs(
                (u[1:, -1] - u[1:, -2]) / (x[1] - x[0]) - t[1:] / T
            )))
            print('number of modes check', np.max(abs(exact - heat_exact(x, t, 128))))
            baseline = x, t, u, exact
    return baseline


def figures(path, heat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.labelcolor': '#27303c',
        'axes.edgecolor': '#9aa5b4', 'xtick.color': '#27303c',
        'ytick.color': '#27303c', 'legend.frameon': False,
    })
    decimal_comma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))
    x, fd, _, _ = ode_fd(10)
    _, fe, _, _ = ode_fe(10)
    xx = np.linspace(A, B, 301)
    exact = ode_exact(x)
    blue, red, green = '#155f90', '#b34732', '#317461'

    fig, (ax, err) = plt.subplots(1, 2, figsize=(7.2, 2.45), layout='constrained')
    ax.plot(xx, ode_exact(xx), color='#222833', lw=1.3, label='Точное решение')
    ax.plot(x, fd, 'o--', color=red, ms=3, label='МКР')
    ax.plot(x, fe, 'x', color=blue, ms=4, label='МКЭ')
    ax.set(xlabel='$x$', ylabel='$y$')
    ax.legend(loc='center left', fontsize=8)
    err.semilogy(x, abs(fd - exact), 'o--', color=red, ms=3, label='МКР')
    err.semilogy(x, abs(fe - exact), 'x-', color=blue, ms=4, label='МКЭ')
    err.set(xlabel='$x$', ylabel='Абсолютная погрешность')
    err.legend(loc='center right', fontsize=8)
    for axis in (ax, err):
        axis.grid(alpha=0.22)
        axis.xaxis.set_major_formatter(decimal_comma)
    ax.yaxis.set_major_formatter(decimal_comma)
    fig.savefig(path / 'ode.pdf')
    plt.close(fig)

    x, t, u, exact = heat
    fig, ax = plt.subplots(figsize=(7.2, 2.8), layout='constrained')
    for time, color, ls in zip(
        (0, 1, 2, 5, 10), ('#475569', blue, green, '#8054a0', red),
        ('--', '-.', ':', '--', '-'),
    ):
        j = np.argmin(abs(t - time))
        ax.plot(x, u[j], color=color, ls=ls, lw=1.8, label=f'{time} с')
        if time:
            ax.plot(x[::5], exact[j, ::5], 'o', mfc='white', mec=color, ms=3.1)
    ax.set(xlabel='$x$, м', ylabel='$u(x,t)$')
    ax.legend(ncols=5, loc='upper center', fontsize=9)
    ax.set_ylim(-0.1, u.max() * 1.25)
    ax.grid(alpha=0.22)
    ax.yaxis.set_major_formatter(decimal_comma)
    fig.savefig(path / 'profiles.pdf')
    plt.close(fig)

    fig = plt.figure(figsize=(7.2, 3.55))
    ax = fig.add_axes([0.14, 0.01, 0.61, 0.99], projection='3d')
    xx, tt = np.meshgrid(x, t[::20])
    surface = ax.plot_surface(xx, tt, u[::20], cmap='viridis',
                              rcount=70, ccount=41, linewidth=0)
    surface.set_rasterized(True)
    ax.set(xlabel='$x$, м', ylabel='$t$, с', zlabel='$u(x,t)$')
    ax.view_init(elev=27, azim=-56)
    ax.set_box_aspect((1.18, 1.2, 0.75))
    ax.zaxis.set_major_formatter(decimal_comma)
    bar_axis = fig.add_axes([0.77, 0.17, 0.015, 0.66])
    cb = fig.colorbar(surface, cax=bar_axis)
    cb.ax.yaxis.set_major_formatter(decimal_comma)
    fig.savefig(path / 'surface.pdf', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', type=Path, metavar='DIR')
    args = parser.parse_args()
    np.set_printoptions(precision=10, linewidth=130)
    heat = results()
    if args.figures is not None:
        figures(args.figures, heat)


if __name__ == '__main__':
    main()
