"""Локальный сервер для страниц расчётной работы. Запуск: py server.py"""
import argparse
import json
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

import numpy as np

from variant3 import ode_fd, ode_fe, ode_exact, heat_fd, heat_exact, spectrum

ROOT = Path(__file__).resolve().parent


def steps(data, key, minimum, maximum):
    value = data.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'Число шагов {key} должно быть от {minimum} до {maximum}.')
    return value


def ode(data):
    n = steps(data,'n',10,3000)
    method = data.get('method')
    if method not in ('fd','fe'):
        raise ValueError('Выберите МКР или МКЭ.')
    x,y,*_ = (ode_fd if method=='fd' else ode_fe)(n)
    curve_x = np.linspace(.5,.8,301)
    return dict(x=x.tolist(), y=y.tolist(), exact=ode_exact(x).tolist(),
                curveX=curve_x.tolist(), curveY=ode_exact(curve_x).tolist())


def heat(data):
    n, m = steps(data,'n',10,200), steps(data,'m',10,2000)
    x,t,u,_ = heat_fd(n,m)
    exact = heat_exact(x,t)
    half = heat_exact(x,t,600)
    mu,_,_,kn = spectrum(1200)
    initial_series = 1 - (kn/5) @ (np.sin(np.outer(mu,x))*np.exp(-.05*x))
    return dict(x=x.tolist(), t=t.tolist(), u=u.tolist(), exact=exact.tolist(),
                maxError=float(abs(u-exact).max()), seriesDifference=float(abs(half[1:]-exact[1:]).max()),
                initialError=float(abs(initial_series-u[0]).max()))


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.path = '/'+quote('Расчёты.html')
        super().do_GET()

    def do_POST(self):
        functions = {'/api/ode': ode, '/api/heat': heat}
        if self.path not in functions:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 2048:
                raise ValueError('Некорректный запрос.')
            params = json.loads(self.rfile.read(length))
            if not isinstance(params,dict):
                raise ValueError('Ожидались параметры расчёта.')
            result = functions[self.path](params)
            code = 200
        except (ValueError,TypeError) as exc:
            code, result = 400, {'error':str(exc)}
        raw = json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=0,help='порт, 0 — выбрать свободный')
    parser.add_argument('--no-browser',action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port), partial(Handler,directory=str(ROOT))) as server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'Расчётная работа: {url}  (Ctrl+C для остановки)',flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

