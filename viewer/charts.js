'use strict';
const byId=id=>document.getElementById(id);
const fmt=(n,d=8)=>n.toLocaleString('ru-RU',{useGrouping:false,maximumFractionDigits:d});
const value=n=>n.toLocaleString('ru-RU',{useGrouping:false,minimumFractionDigits:9,maximumFractionDigits:9});
const errorText=n=>n>0 && n<.000001 ? n.toExponential(3).replace(/([\d.]+)e(-?)(\d+)/,(_,v,s,p)=>v.replace('.',',')+' × 10'+(s?'⁻':'')+[...p].map(k=>'⁰¹²³⁴⁵⁶⁷⁸⁹'[k]).join('')) : fmt(n,10);
const methodLabel={fd:'МКР',fe:'МКЭ'};
const isOde=document.body.dataset.task==='ode';
const form=byId('controls'), result=byId('result'), statusBox=form.querySelector('.status');
let chart=null, solution=null, surfaceMode=null;

function odeCount() {
    return Math.round(10*Math.pow(300,Number(byId('spacing').value)/99));
}
function updateLabels() {
    if(isOde) byId('hval').textContent=fmt(.3/odeCount(),8);
    else for(const key of ['n','m']) byId(key+'val').textContent=byId(key).value;
}
function makeTable(rows) {
    const body=document.createDocumentFragment();
    for(const cells of rows) {
        const tr=document.createElement('tr');
        for(const v of cells){const td=document.createElement('td');td.textContent=v;tr.append(td);}
        body.append(tr);
    }
    byId('rows').replaceChildren(body);
    byId('rows').closest('.scroll').scrollTop=0;
}

function showOde(data,method) {
    const {x,y,exact,curveX,curveY}=data,label=methodLabel[method];
    const max=Math.max(...y.map((v,i)=>Math.abs(v-exact[i])));
    byId('summary').textContent=label+' · Узлов: '+x.length+' · Фактический шаг: '+fmt(x[1]-x[0])+' · Максимальная абсолютная ошибка: '+errorText(max);
    byId('methodColumn').textContent='Численное решение · '+label;
    makeTable(x.map((v,i)=>[fmt(v),value(y[i]),value(exact[i]),errorText(Math.abs(y[i]-exact[i]))]));
    byId('fdInfo').hidden=method!=='fd';
    byId('feInfo').hidden=method!=='fe';
    const color=method==='fd'?'#7142b9':'#99487e';
    if(chart)chart.destroy();
    chart=new Chart(byId('line'),{type:'line',data:{datasets:[
        {label:'Численное решение · '+label,data:x.map((v,i)=>({x:v,y:y[i]})),borderColor:color,pointBackgroundColor:'white',pointRadius:x.length>100?1:4,borderWidth:2},
        {label:'Аналитическое решение',data:curveX.map((v,i)=>({x:v,y:curveY[i]})),borderColor:'#297267',pointRadius:0,borderDash:[7,4],borderWidth:2}
    ]},options:{responsive:true,maintainAspectRatio:false,animation:false,locale:'ru-RU',
       scales:{x:{type:'linear',min:.5,max:.8,title:{display:true,text:'x'}},y:{title:{display:true,text:'y(x)'}}}}});
}
function layerTrace(k) {
    const {x,t,u}=solution;
    return {type:'scatter3d',mode:'lines+markers',name:'Слой t = '+fmt(t[k])+' с',
        x,y:x.map(()=>t[k]),z:u[k],line:{color:'#e92323',width:8},marker:{color:'#e92323',size:2},
        hovertemplate:'x = %{x:.4f}<br>t = %{y:.4f}<br>u = %{z:.7f}<extra></extra>'};
}
function showLayer() {
    const k=Number(byId('layer').value),{x,t,u,exact,maxError}=solution;
    const err=u[k].map((v,i)=>Math.abs(v-exact[k][i]));
    byId('layerValue').textContent='k = '+k+', t = '+fmt(t[k])+' с';
    byId('summary').textContent='Максимальная ошибка на слое: '+errorText(Math.max(...err))+'. За весь расчёт: '+errorText(maxError)+'.';
    makeTable(x.map((v,i)=>[fmt(t[k]),fmt(v),value(u[k][i]),value(exact[k][i]),errorText(err[i])]));
    if(surfaceMode==='plotly'){
        const trace=layerTrace(k);
        Plotly.restyle(byId('surface'),{y:[trace.y],z:[trace.z],name:trace.name},[1]);
    } else if(surfaceMode==='canvas') drawCanvasSurface(k);
}
function surfaceRows(m) {
    const count=Math.min(100,m);
    return Array.from({length:count+1},(_,i)=>Math.round(i*m/count));
}
// Программная проекция на случай, когда браузер не предоставляет WebGL.
function drawCanvasSurface(k) {
    const area=byId('surface');
    let canvas=area.querySelector('canvas');
    if(!canvas){canvas=document.createElement('canvas');canvas.style.cssText='width:100%;height:100%';canvas.setAttribute('aria-label','Поверхность решения с выделенным временным слоем');area.replaceChildren(canvas);}
    const w=area.clientWidth,h=area.clientHeight,dpr=window.devicePixelRatio||1;
    canvas.width=w*dpr;canvas.height=h*dpr;
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
    const {x,t,u}=solution,rows=surfaceRows(t.length-1);
    const maxZ=Math.max(...rows.map(j=>Math.max(...u[j])),1);
    const project=(i,j,z)=>[w*(.46+.43*x[i]/5-.35*t[j]/10),h*(.80+.10*x[i]/5-.26*t[j]/10-.52*z/maxZ)];
    function path(points){ctx.beginPath();points.forEach(([a,b],n)=>n?ctx.lineTo(a,b):ctx.moveTo(a,b));}
    for(let n=rows.length-2;n>=0;n--){
        const j=rows[n],l=rows[n+1];
        for(let i=0;i<x.length-1;i++){
            const corners=[[i,j],[i+1,j],[i+1,l],[i,l]];
            path(corners.map(([a,b])=>project(a,b,u[b][a])));
            ctx.closePath();ctx.fillStyle='hsl(272 38% '+(92-63*u[j][i]/maxZ)+'%)';ctx.fill();
        }
    }
    path(x.map((_,i)=>project(i,k,u[k][i])));ctx.strokeStyle='#e92323';ctx.lineWidth=3;ctx.stroke();
    ctx.fillStyle='#24345c';ctx.font='14px system-ui';ctx.fillText('u(x, t)',w*.09,h*.13);
    ctx.fillText('t, с',w*.09,h*.59);ctx.fillText('x, м',w*.89,h*.94);
    ctx.fillText('Красная линия — слой t = '+fmt(t[k])+' с',12,22);
}
async function showHeat(data) {
    solution=data;surfaceMode=null;
    const {x,t,u,seriesDifference,initialError}=data;
    byId('layer').max=t.length-1;byId('layer').value=t.length-1;
    byId('seriesSummary').textContent='Вычислено 1200 членов ряда. Максимальное расхождение сумм из 600 и 1200 членов при положительном времени: '+errorText(seriesDifference)+'. Ошибка представления начального профиля суммой из 1200 членов: '+errorText(initialError)+'.';
    showLayer();
    const area=byId('surface'), rows=surfaceRows(t.length-1);
    const probe=document.createElement('canvas');
    let gl=probe.getContext('webgl2')||probe.getContext('webgl');
    if(gl) gl.getExtension('WEBGL_lose_context')?.loseContext();
    if(gl && typeof Plotly!=='undefined'){
        try {
            if(area.querySelector(':scope > canvas'))area.replaceChildren();
            await Plotly.react(area,[{type:'surface',x,y:rows.map(j=>t[j]),z:rows.map(j=>u[j]),colorscale:[[0,'#f3edf9'],[0.3,'#cfb9e8'],[0.65,'#9565c4'],[1,'#482069']],
                colorbar:{title:'u'},hovertemplate:'x = %{x:.4f}<br>t = %{y:.4f}<br>u = %{z:.7f}<extra></extra>'},
                layerTrace(t.length-1)],{uirevision:'variant3',showlegend:true,legend:{x:0,y:1,xanchor:'left',yanchor:'top'},margin:{l:0,r:0,b:0,t:30},
                scene:{xaxis:{title:'x, м'},yaxis:{title:'t, с'},zaxis:{title:'u'},camera:{eye:{x:1.6,y:-1.6,z:1}}}},
                {displaylogo:false,responsive:true});
            surfaceMode='plotly';return;
        }catch{Plotly.purge(area);}
    }
    surfaceMode='canvas';drawCanvasSurface(t.length-1);
}

async function calculate(params) {
    if(location.protocol==='file:') return isOde ? Mechanics.ode(params.n,params.method) : Mechanics.heat(params.n,params.m);
    const response=await fetch('/api/'+(isOde?'ode':'heat'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(params)});
    if(!response.ok)throw Error('Ошибка расчёта на сервере ('+response.status+').');
    return response.json();
}

form.addEventListener('input',()=>{
    updateLabels();
    result.hidden=true;
    statusBox.textContent='';
});
form.addEventListener('submit',async e=>{
    e.preventDefault();
    const params=isOde ? {n:odeCount(),method:form.elements.method.value} : {n:+byId('n').value,m:+byId('m').value};
    const inputs=[...form.querySelectorAll('button,input')];
    inputs.forEach(input=>input.disabled=true);
    statusBox.textContent='Выполняется расчёт…';result.hidden=true;
    await new Promise(resolve=>setTimeout(resolve,30));
    try{
        const data=await calculate(params);
        result.hidden=false;
        if(isOde)showOde(data,params.method);else await showHeat(data);
        statusBox.textContent='Расчёт завершён.';
        result.scrollIntoView({block:'start'});
    }catch(error){result.hidden=true;statusBox.textContent=error.message;}
    finally{inputs.forEach(input=>input.disabled=false);}
});
if(!isOde)byId('layer').addEventListener('input',showLayer);
for(const node of document.querySelectorAll('.formula')) {
    katex.render(node.textContent,node,{displayMode:true,output:'mathml',throwOnError:true});
}
updateLabels();
