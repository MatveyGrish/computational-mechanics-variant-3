"""Методы вычислительной механики. Вариант 3.
Запуск: python variant3.py
Графики: python variant3.py --figures graphs
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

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
    """Центральные разности с исключением фиктивных узлов на концах."""
    x, h = np.linspace(A, B, n + 1, retstep=True)
    lower, diag = 1 - x * h / 2, np.full(n + 1, -2 + h * h)
    upper, rhs = 1 + x * h / 2, (x + 1) * h * h
    lower[0], diag[0], upper[0], rhs[0] = 0, 2 + h - 1.25*h*h, -2, h - 1.75*h*h
    lower[-1], diag[-1], upper[-1], rhs[-1] = -1, 1 - h*h/2, 0, 1.2*h - 0.42*h*h
    sweep = Sweep(lower, diag, upper)
    y = sweep.solve(rhs)
    return x, y, sweep, rhs


def ode_fe(n):
    """Линейные элементы Галёркина. Локальные интегралы взяты точно."""
    x, h = np.linspace(A, B, n + 1, retstep=True)
    lower, diag, upper, rhs = np.zeros((4, n + 1))
    diffusion = np.array([[1., -1.], [-1., 1.]]) / h
    mass = h * np.array([[2., 1.], [1., 2.]]) / 6
    for e in range(n):
        left, right = x[e:e + 2]
        c1, c2 = (2*left + right) / 6, (left + 2*right) / 6
        convection = np.array([[c1, -c1], [c2, -c2]])
        stiffness = diffusion + convection - mass
        force = -mass @ (1 + x[e:e + 2])
        diag[e:e + 2] += stiffness.diagonal()
        upper[e] += stiffness[0, 1]
        lower[e + 1] += stiffness[1, 0]
        rhs[e:e + 2] += force
    diag[0] += 0.5
    rhs[0] += 0.5
    rhs[-1] += 1.2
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


@lru_cache(maxsize=8)
def spectrum(modes):
    """Корни μ cos(μL) = β sin(μL) и проекции 1, x с весом exp(βx)."""
    beta = DRIFT / 2
    roots = np.array([
        brentq(lambda z: z / np.tan(z) - beta * L,
               j * np.pi + 1e-10, (j + 0.5) * np.pi)
        for j in range(modes)
    ])
    mu = roots / L
    rate = mu**2 + beta**2
    norm = L / 2 - np.sin(2 * roots) / (4 * mu)
    jn = mu / (norm * rate)
    kn = (np.exp(beta * L) * np.sin(roots) / rate - 2*beta*mu / rate**2) / norm
    return mu, rate, jn, kn


def heat_exact(x, t, modes=1200):
    """Ряд из раздела 3 отчёта. Слои обрабатываются блоками для экономии памяти."""
    x, t = np.asarray(x), np.atleast_1d(t)
    mu, rate, jn, kn = spectrum(modes)
    omega = 1 / T
    spatial = np.sin(np.outer(mu, x)) * np.exp(-DRIFT * x / 2)
    result = np.empty((len(t), len(x)))
    for start in range(0, len(t), 128):
        times = t[start:start + 128, None]
        angle = omega * times
        decay = np.exp(-rate * times)
        r0 = -np.expm1(-rate * times) / rate
        r1 = (times - r0) / rate
        rs = (rate*np.sin(angle) - omega*np.cos(angle) + omega*decay) / (rate**2 + omega**2)
        q = -kn/L * decay + DRIFT/T * jn*r1 + omega*jn*rs - kn/T*r0
        result[start:start + len(times)] = np.cos(angle) + x*times/T + q @ spatial
    result[t == 0] = 1 - x/L
    return result


def results(n=10, nx=40, nt=2000):
    x, fd, fd_system, fd_rhs = ode_fd(n)
    _, fe, fe_system, fe_rhs = ode_fe(n)
    exact = ode_exact(x)
    print(f'Задание 1. N = {n}\n       x           МКР           МКЭ      Аналитич.')
    for values in zip(x, fd, fe, exact):
        print(f'{values[0]:8.5f} {values[1]:13.8f} {values[2]:13.8f} {values[3]:13.8f}')
    print('Максимальные погрешности МКР, МКЭ:', abs(fd-exact).max(), abs(fe-exact).max())
    print('Невязки систем:', fd_system.residual(fd, fd_rhs), fe_system.residual(fe, fe_rhs))
    print('Коэффициенты системы МКР: k, a, b, c, d')
    for k in range(n + 1):
        print(f'{k:3d} {fd_system.lower[k]:11.6f} {fd_system.diag[k]:11.6f} '
              f'{fd_system.upper[k]:11.6f} {fd_rhs[k]:11.6f}')
    x, t, u, residual = heat_fd(nx, nt)
    reference = heat_exact(x, t)
    error = abs(u - reference)
    row, col = np.unravel_index(error.argmax(), error.shape)
    print(f'\nЗадание 2. N = {nx}, M = {nt}; h = {L/nx:g}, τ = {T/nt:g}')
    print(f'u(5, 10) = {u[-1,-1]:.8f}; ряд = {reference[-1,-1]:.8f}')
    print(f'Максимальная погрешность {error[row,col]:.8f} при x={x[col]:g}, t={t[row]:g}')
    print(f'Максимальная невязка систем: {residual:.3e}')
    print('       t         x         Схема           Ряд       |Δu|')
    rows = np.unique(np.r_[0, 1, np.rint(np.array([1, 2, 5, 10])*nt/T).astype(int)])
    cols = np.unique(np.rint(np.linspace(0, nx, 5)).astype(int))
    for j in rows:
        for i in cols:
            print(f'{t[j]:8.4f} {x[i]:9.5f} {u[j,i]:13.8f} {reference[j,i]:13.8f} {error[j,i]:11.8f}')
    return x, t, u, reference


def figures(path, heat, ode_n=10):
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
    x, fd, _, _ = ode_fd(ode_n)
    _, fe, _, _ = ode_fe(ode_n)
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
        ax.plot(x, u[j], color=color, ls=ls, lw=1.8, label=f'{t[j]:g} с')
        if t[j] > 0:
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
    rows = np.unique(np.linspace(0, len(t)-1, min(101, len(t)), dtype=int))
    xx, tt = np.meshgrid(x, t[rows])
    surface = ax.plot_surface(xx, tt, u[rows], cmap='viridis',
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
    parser.add_argument('--figures', type=Path, metavar='DIR', help='каталог для графиков')
    parser.add_argument('--ode-n', type=int, default=10, help='число элементов в задании 1')
    parser.add_argument('--space', type=int, default=40, help='число шагов по x в задании 2')
    parser.add_argument('--time', type=int, default=2000, help='число шагов по t в задании 2')
    args = parser.parse_args()
    if args.ode_n < 2 or args.space < 2 or args.time < 1:
        parser.error('Нужно не менее двух шагов по x и одного по t.')
    heat = results(args.ode_n, args.space, args.time)
    if args.figures is not None:
        figures(args.figures, heat, args.ode_n)


if __name__ == '__main__':
    main()
