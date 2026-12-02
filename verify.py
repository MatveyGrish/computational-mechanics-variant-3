"""Воспроизводимые проверки варианта 3. Запуск: python verify.py"""
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_bvp

from variant3 import A, B, L, T, ode_fd, ode_fe, ode_exact, heat_fd, heat_exact


def check_ode():
    mesh = np.linspace(A, B, 31)
    # Независимый контроль исходного уравнения коллокацией.
    sol = solve_bvp(lambda x, y: np.vstack([y[1], x+1-x*y[1]-y[0]]),
                    lambda a, b: np.array([-2*a[1]+a[0]-1, b[1]-1.2]),
                    mesh, np.zeros((2, len(mesh))), tol=1e-10)
    if not sol.success:
        raise AssertionError(sol.message)
    expected = [[.00478490,.00101820], [.00119666,.00025452],
                [.00029919,.00006363], [.00007480,.00001591]]
    for n, bounds in zip((10,20,40,80), expected):
        for solver, target in zip((ode_fd, ode_fe), bounds):
            x, y, system, rhs = solver(n)
            exact = ode_exact(x)
            assert_allclose(exact, sol.sol(x)[0], rtol=0, atol=1e-10)
            assert_allclose(abs(y-exact).max(), target, rtol=0, atol=5.1e-9)
            assert system.residual(y, rhs) < 1e-11
    print('Задание 1: оба метода, независимое решение и четыре сетки — проверено.')


def check_heat():
    for n, target in zip((20,40,80,160), (.14484963,.07198429,.03587769,.01790971)):
        m = 50*n
        x,t,u,residual = heat_fd(n,m)
        assert_allclose(u[0], 1-x/L, rtol=0, atol=1e-14)
        assert_allclose(u[:,0], np.cos(t/T), rtol=0, atol=2e-14)
        assert_allclose((u[1:,-1]-u[1:,-2])/(L/n), t[1:]/T, rtol=0, atol=2e-13)
        assert residual < 1e-12
        ref = heat_exact(x, t[-1:])
        assert_allclose(abs(u[-1]-ref[0]).max(), target, rtol=0, atol=5.1e-9)
        if n == 40:
            ref = heat_exact(x,t)
            error = abs(u-ref)
            assert np.unravel_index(error.argmax(), error.shape) == (m,n)
            assert_allclose(error[-1,-1],target,rtol=0,atol=5.1e-9)
            times = np.array([1.,2.,5.,10.])
            series_change = abs(heat_exact(x,times) - heat_exact(x,times,2400))
            assert series_change[:, ::10].max() < 2e-10  # пять узлов таблицы 2
            assert series_change.max() < 2e-9  # вся пространственная сетка
            table = [
                [1., .75, .5, .25, 0.],
                [1., .749900, .499900, .249900, .031403],
                [.995004, .734207, .493237, .313496, .312832],
                [.980067, .733376, .529448, .432398, .548410],
                [.877583, .804051, .791438, .953299, 1.408939],
                [.540302, 1.026352, 1.530875, 2.232442, 3.284274],
            ]
            assert_allclose(u[[0,1,200,400,1000,2000], ::10], table, rtol=0, atol=5e-7)
    print('Задание 2: начальный слой, обе границы на всех слоях, ряд и четыре сетки — проверено.')


if __name__ == '__main__':
    check_ode()
    check_heat()

