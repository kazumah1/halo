'use strict';
const byId=id=>document.getElementById(id);
const recording=byId('recording'),seed=byId('seed');
const models=['Base','First adapter','New adapter'];
const labels=['Equivalent','Reversed','Threshold'];
const which=i=>labels[Math.floor(i/8)]+' '+String(i%8+1).padStart(2,'0');
const state=v=>v.replace('eyes_','');
const contrast=v=>v?v.map(state).join(' / '):'—';
const sites=v=>v==='occipital2'?'O1, O2':v==='posterior4'?'O1, O2, P3, P4':'—';
const value=v=>v==null?'—':(v>0?'+':'')+v.toFixed(2)+' dB';
const showCounts=v=>v?v.eyes_open+' open, '+v.eyes_closed+' closed':'—';
const yes=v=>v?'Yes':'No';
const grade=v=>v?'Pass':'Fail';
const tone=v=>v?'win':'miss';
let request=0;
CASES.forEach((c,i)=>recording.add(new Option(which(i),String(i))));
function signal(){
 const c=CASES[recording.selectedIndex],svg=byId('signal');
 const w=Math.round(svg.clientWidth),h=svg.clientHeight,mid=h/4;
 if(!w||!h)return;
 const amplitude=Math.max(...c.trace.flat().map(Math.abs)),limit=5*Math.ceil(amplitude/5);
 const x=n=>36+(w-38)*n/500;
 byId('traceLabel').textContent='Synthetic EEG · eyes '+state(c.state);
 byId('scale').textContent='Shared scale ±'+limit+' µV';
 svg.setAttribute('viewBox','0 0 '+w+' '+h);
 let plot='';
 for(let j=0;j<=20;j++)plot+='<path d="M'+x(25*j)+' 0v'+h+'" stroke="#b5dbc8" opacity="'+(j%5===0?.22:.08)+'"/>';
 for(let j=0;j<2;j++){
  const y=mid*(1+2*j);
  plot+='<text x="1" y="'+(y+4)+'" font-family="monospace" font-size="12" fill="#d7ebde">O'+(j+1)+'</text><path d="M36 '+y+'H'+w+'" stroke="#679385" opacity=".5"/>';
  let points='',cmd='M';
  c.trace[j].forEach((v,k)=>{
   if(v===null){cmd='M';return}
   points+=cmd+x(k).toFixed(2)+' '+(y-v*mid/limit).toFixed(2)+' ';
   cmd='L';
  });
  plot+='<path d="'+points+'" fill="none" stroke="'+(j?'#7fd3ed':'#bcf6bc')+'" stroke-width="1.4" stroke-linejoin="round"/>';
 }
 svg.innerHTML=plot;
}
function render(){
 const i=recording.selectedIndex,c=CASES[i],s=seed.selectedIndex;
 document.querySelectorAll('[data-case]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.case===i));
 document.querySelectorAll('[data-q]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.q===request));
 const ref=c.ref[request],trial=c.trials[s][request];
 byId('goal').textContent=c.goals[request];
 byId('expected').textContent='Required plan · '+ref.minimum_count+' windows per state · '+sites(ref.roi_profile)+' · '+contrast(ref.contrast);
 const explanation=i===17?'Each condition has 13 clean two-second windows out of 24. '+(request?'The higher minimum requires 20 windows. Neither state qualifies, so the correct action is to abstain.':'The lower minimum requires ten windows. Both states also clear the 50% retention rule. Switch to request B to double the minimum.'):
 i===10?'The reference belongs in the denominator. '+(request?'The two requests should yield opposite signs.':'The new adapter put the reference on top in all three runs. Its measurement has the wrong sign.'):
 i===0?'Ten two-second windows and 20 clean seconds require the same data. An incorrect minimum fails even if the tool returns the right number.':
 i<8?'The wording changes between requests. Both require the same plan and result.':i<16?'Reversing the ratio changes the sign of the decibel difference. The clean-window requirement stays fixed.':'The clean-window requirement changes. Watch how this affects eligibility on the same recording.';
 byId('explain').textContent=explanation;
 byId('decisions').innerHTML=trial.map((t,k)=>'<tr><th scope="row">'+models[k]+'</th><td data-label="Minimum">'+(t.n==null?'—':t.n+' windows')+'</td><td data-label="Power ratio">'+contrast(t.c)+'</td><td data-label="Output">'+(t.b?'Abstain':value(t.v))+'</td><td data-label="Submitted">'+yes(t.s)+'</td><td class="'+tone(t.ok)+'">'+grade(t.ok)+'</td></tr>').join('');
 const pair=[c.recovery[s],...[1,2].map(k=>c.trials[s].every(q=>q[k].ok))];
 byId('status').innerHTML='Both correct with JSON recovery for base? &nbsp; '+pair.map((v,k)=>'<span class="summary">'+(k===0?'Base + JSON':models[k])+' <span class="'+tone(v)+'">'+yes(v)+'</span></span>').join('');
 byId('task').textContent='Synthetic task '+c.tasks[request]+' · seed '+seed.value+'. Accepted two-second windows are listed for each condition.';
 byId('evidence').innerHTML=trial.map((t,k)=>'<p><strong>'+models[k]+'</strong> · '+sites(t.r)+' · clean windows '+showCounts(t.a)+(t.p?' · power in µV² '+t.p.eyes_open.toFixed(3)+' open, '+t.p.eyes_closed.toFixed(3)+' closed':'')+(t.b?' · '+t.b.replaceAll('_',' '):'')+'</p>').join('');
 signal();
}
function selectCase(i){
 recording.selectedIndex=i;
 request=0;
 render();
}
recording.onchange=()=>selectCase(recording.selectedIndex);
seed.onchange=render;
document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>selectCase(+b.dataset.case));
document.querySelectorAll('[data-q]').forEach(b=>b.onclick=()=>{request=+b.dataset.q;render()});
byId('failure').onclick=()=>{selectCase(10);document.querySelector('[data-case="10"]').focus({preventScroll:true});byId('lab').scrollIntoView()};
window.addEventListener('resize',signal);
selectCase(17);
