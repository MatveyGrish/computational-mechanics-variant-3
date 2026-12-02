'use strict';
// Вычисления для запуска с диска. Обозначения совпадают с variant3.py.
const Mechanics = (() => {
    const grid = (a,b,n) => Array.from({length:n+1},(_,i)=>i===n ? b : a+i*((b-a)/n));
    function factor(lower,diagonal,upper) {
        const pivot = diagonal.slice(), c = upper.slice();
        for (let i=0;i<pivot.length;i++) {
            if (i) pivot[i] -= lower[i]*c[i-1];
            c[i] /= pivot[i];
        }
        return rhs => {
            const y = rhs.slice();
            y[0] /= pivot[0];
            for (let i=1;i<y.length;i++) y[i]=(y[i]-lower[i]*y[i-1])/pivot[i];
            for (let i=y.length-2;i>=0;i--) y[i]-=c[i]*y[i+1];
            return y;
        };
    }

    function odeReference(x) {
        const panels=256, h=(x-.5)/panels;
        let sum=0;
        for (let k=0;k<=panels;k++) {
            const s=.5+k*h;
            const weight=k===0||k===panels ? 1 : k%2 ? 4 : 2;
            sum+=weight*Math.exp((s*s-.25)/2);
        }
        return 1+x/2+Math.exp((.25-x*x)/2)*(SPECTRUM.c1+SPECTRUM.c2*sum*h/3);
    }

    function ode(n,method) {
        const x=grid(.5,.8,n), h=(.8-.5)/n;
        const [a,b,c,d]=Array.from({length:4},()=>Array(n+1).fill(0));
        if (method==='fd') {
            for(let i=1;i<n;i++) {
                a[i]=1-x[i]*h/2; b[i]=h*h-2; c[i]=1+x[i]*h/2; d[i]=(1+x[i])*h*h;
            }
            b[0]=2+h-1.25*h*h; c[0]=-2; d[0]=h-1.75*h*h;
            a[n]=-1; b[n]=1-h*h/2; d[n]=1.2*h-.42*h*h;
        } else {
            for(let i=0;i<n;i++) {
                const l=x[i],r=x[i+1],p=(2*l+r)/6,q=(l+2*r)/6;
                b[i]+=1/h+p-h/3; c[i]+=-1/h-p-h/6;
                a[i+1]+=-1/h+q-h/6; b[i+1]+=1/h-q-h/3;
                d[i]-=h*(3+2*l+r)/6; d[i+1]-=h*(3+l+2*r)/6;
            }
            b[0]+=.5; d[0]+=.5; d[n]+=1.2;
        }
        const curveX=grid(.5,.8,300);
        return {x, y:factor(a,b,c)(d), exact:x.map(odeReference), curveX, curveY:curveX.map(odeReference)};
    }

    function heat(n,m) {
        const x=grid(0,5,n),t=grid(0,10,m),h=5/n,tau=10/m,r=tau/(h*h),s=.1*tau/(2*h);
        const a=x.map(()=>-r+s),b=x.map(()=>1+2*r),c=x.map(()=>-r-s);
        a[0]=0; b[0]=1; c[0]=0; a[n]=-1; b[n]=1; c[n]=0;
        const solve=factor(a,b,c), u=[x.map(v=>1-v/5)];
        for(let j=1;j<=m;j++) {
            const d=u[j-1].slice();
            d[0]=Math.cos(t[j]/10); d[n]=h*t[j]/10;
            u.push(solve(d));
        }
        return {x,t,u,...heatReference(x,t,u)};
    }

    function heatReference(x,t,u) {
        // q(t) = A t + B + C sin(ωt) + D cos(ωt) + E exp(−λt).
        // Первые четыре пространственные суммы одинаковы для всех временных слоёв.
        const {mu,rate,jn,kn}=SPECTRUM, count=mu.length, half=count/2, omega=.1;
        const sums=Array.from({length:2},()=>Array.from({length:4},()=>new Float64Array(x.length)));
        const transient=[], initial=new Float64Array(x.length);
        for(let k=0;k<count;k++) {
            const lam=rate[k],j=jn[k],v=kn[k],den=lam*lam+omega*omega;
            const A=.01*j/lam, B=-A/lam-v/(10*lam);
            const C=omega*j*lam/den, D=-omega*omega*j/den, E=-v/5-B-D;
            const group=sums[Number(k>=half)], row=new Float64Array(x.length);
            for(let i=0;i<x.length;i++) {
                const basis=Math.exp(-.05*x[i])*Math.sin(mu[k]*x[i]);
                group[0][i]+=A*basis; group[1][i]+=B*basis;
                group[2][i]+=C*basis; group[3][i]+=D*basis;
                row[i]=E*basis; initial[i]-=v*basis/5;
            }
            transient.push(row);
        }
        const initialError=Math.max(...x.map((v,i)=>Math.abs(1+initial[i]-(1-v/5))));
        let maxError=0,seriesDifference=0;
        const exact=[u[0].slice()];
        for(let j=1;j<t.length;j++) {
            const time=t[j],cos=Math.cos(omega*time),sin=Math.sin(omega*time);
            const parts=sums.map(([A,B,C,D])=>x.map((_,i)=>A[i]*time+B[i]+C[i]*sin+D[i]*cos));
            // После затухания экспоненты её вклад ниже точности double.
            for(let k=0;k<count && rate[k]*time<42;k++) {
                const decay=Math.exp(-rate[k]*time),part=parts[Number(k>=half)],row=transient[k];
                for(let i=0;i<x.length;i++) part[i]+=row[i]*decay;
            }
            exact[j]=x.map((v,i)=>cos+v*time/10+parts[0][i]+parts[1][i]);
            for(let i=0;i<x.length;i++) {
                seriesDifference=Math.max(seriesDifference,Math.abs(parts[1][i]));
                maxError=Math.max(maxError,Math.abs(exact[j][i]-u[j][i]));
            }
        }
        return {exact,maxError,seriesDifference,initialError};
    }
    return {ode, heat};
})();
