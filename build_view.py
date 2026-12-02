"""Собирает автономные страницы и контрольные таблицы варианта 3."""
import json
from pathlib import Path

import numpy as np

from variant3 import ode_fd, ode_fe, ode_exact, heat_fd, heat_exact, spectrum

ROOT = Path(__file__).resolve().parent
VIEW = ROOT / 'viewer'


def table(headers, rows, caption):
    head = ''.join(f'<th>{v}</th>' for v in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows)
    return (f'<details><summary>{caption}</summary><div class="scroll"><table>'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></details>')


def decimal(value, digits=8):
    return f'{value:.{digits}f}'.replace('.', ',')


def convergence(task):
    rows = []
    if task == 'ode':
        for n in (10, 20, 40, 80):
            x, fd, *_ = ode_fd(n)
            _, fe, *_ = ode_fe(n)
            ref = ode_exact(x)
            rows.append([n, decimal(.3/n, 5), decimal(max(abs(fd-ref))), decimal(max(abs(fe-ref)))])
        return table(['N', 'h', 'Макс. ошибка МКР', 'Макс. ошибка МКЭ'], rows, 'Проверка сходимости на четырёх сетках')
    for n in (20, 40, 80, 160):
        m = 50*n
        x,t,u,_ = heat_fd(n,m)
        rows.append([n,m,decimal(5/n,5),decimal(10/m,5),decimal(abs(u[-1]-heat_exact(x,t[-1:])[0]).max())])
    return table(['N','M','h, м','τ, с','Макс. ошибка при t = 10 с'], rows, 'Проверка сходимости на четырёх сетках')


def slider(key, symbol, minimum, maximum, step, default):
    return (f'<div class="control"><label class="control-title" for="{key}">'
            f'<span>Число шагов по <i>{symbol}</i> (<i>{key.upper()}</i>)</span>'
            f'<output class="pill" id="{key}val" for="{key}">{default}</output></label>'
            f'<input type="range" id="{key}" min="{minimum}" max="{maximum}" step="{step}" value="{default}"></div>')


def main():
    mu, rate, jn, kn = spectrum(1200)
    c1 = float(ode_exact([.5])[0]-1.25)
    coefficients = dict(mu=mu.tolist(), rate=rate.tolist(), jn=jn.tolist(), kn=kn.tolist(),
                        c1=c1, c2=c1-3/8)
    (VIEW/'spectrum.js').write_text('const SPECTRUM='+json.dumps(coefficients, separators=(',',':'))+';', encoding='utf-8')
    template = (VIEW/'index.html').read_text(encoding='utf-8')
    for task, filename, title in [('home','Расчёты.html','Расчётная работа'),('ode','Задание 1.html','Задание 1'),('heat','Задание 2.html','Задание 2')]:
        subtitle = 'Методы вычислительной механики'
        nav = '<span class="variant">Вариант 3</span>'
        if task == 'home':
            meta = 'Гришаев Матвей Алексеевич <span>·</span> М9О-317БВ-24'
            scripts = ''
            report = '<a class="report-link" href="Отчёт.pdf">Открыть отчёт в PDF ↗</a>' if (ROOT/'Отчёт.pdf').is_file() else ''
            body = ('<nav><div class="nav-title"><h2>Задания</h2>'+report+'</div>'
                    '<details class="menu" open><summary>Методы вычислительной механики</summary><div class="task-links">'
                    '<a href="Задание 1.html"><small>Задание 1</small><strong>Краевая задача для ОДУ</strong>'
                    '<span>МКР и МКЭ</span><i aria-hidden="true">↗</i></a>'
                    '<a href="Задание 2.html"><small>Задание 2</small><strong>Перенос и диффузия</strong>'
                    '<span>Неявная разностная схема</span><i aria-hidden="true">↗</i></a></div></details></nav>')
        else:
            subtitle += ' / ' + title
            title = 'Краевая задача для ОДУ' if task == 'ode' else 'Перенос и диффузия'
            meta = ('МКР и МКЭ' if task == 'ode' else 'Неявная конечно-разностная схема') + ' <span>·</span> Вариант 3'
            nav = '<a class="back" href="Расчёты.html">← На главную</a>'
            graph_lib = 'chart' if task=='ode' else 'plotly'
            assets = ['vendor/katex.min.js',f'vendor/{graph_lib}.min.js','spectrum.js','solver.js','charts.js']
            scripts = '\n'.join(f'<script defer src="viewer/{name}"></script>' for name in assets)
            body = (VIEW/f'{task}.html').read_text(encoding='utf-8').replace('{{convergence}}', convergence(task))
            if task == 'heat':
                body = body.replace('{{sliders}}', slider('n','x',10,200,10,40) + slider('m','t',10,2000,10,2000))
        page = template
        for key in ('title','subtitle','meta','body','task','scripts','nav'):
            page = page.replace('{{'+key+'}}',locals()[key])
        (ROOT/filename).write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()

