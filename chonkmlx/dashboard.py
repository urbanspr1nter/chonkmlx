# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Self-contained dense diagnostics dashboard served at /ui (or /dashboard)."""

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChonkMLX diagnostics</title>
<style>
:root{--bg:#0b0f14;--panel:#111821;--panel2:#0e141c;--line:#24303d;--fg:#d8e1ea;--mut:#8293a4;--ok:#4fd18b;--warn:#f0b149;--bad:#ff6b6b;--blue:#61b8ff;--purple:#c79bff;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;--sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--fg);font:12px/1.3 var(--sans)}
body{padding:4px 5px 8px}
header{display:flex;align-items:center;gap:6px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);padding:4px 6px;position:sticky;top:4px;z-index:5}
header strong{font:700 13px var(--mono);color:#fff;letter-spacing:.2px}
.kv{font:11px var(--mono);color:var(--mut);white-space:nowrap}
.kv b{color:var(--fg);font-weight:600}
.flex{flex:1}
button,.btn,select,input{font:11px var(--mono);background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:3px;padding:2px 5px;height:22px;text-decoration:none;cursor:pointer}
button:hover,.btn:hover{background:#182331}
button:disabled{opacity:.35;cursor:default}
input{width:120px;cursor:text}
select{height:22px}
.pill{font:700 10px var(--mono);padding:1px 5px;border-radius:8px;border:1px solid var(--line);color:var(--mut)}
.pill.ok{color:var(--ok);border-color:#22583d;background:#0e231a}
.pill.bad{color:var(--bad);border-color:#5b2b2b;background:#250f12}
.pill.warn{color:var(--warn);border-color:#5d4420;background:#231a0d}
.muted{color:var(--mut);font-weight:400}
#banner{display:none;margin:4px 0 0;padding:3px 6px;border:1px solid var(--line);background:var(--panel);font:11px var(--mono);white-space:pre-wrap}
#banner.show{display:block}
#banner.bad{border-color:#5b2b2b;color:var(--bad)}
#banner.ok{border-color:#22583d;color:var(--ok)}
#banner.warn{border-color:#5d4420;color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;margin-top:4px}
@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:700px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);padding:5px 7px;min-width:0}
.card h2{font:700 10px var(--mono);text-transform:uppercase;letter-spacing:.7px;color:#aab9c8;margin:0 0 4px;display:flex;gap:6px;align-items:baseline}
.card h2 .muted{font-weight:400;text-transform:none;letter-spacing:0}
.big{font:600 13px var(--mono);margin:0 0 3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.big.ok{color:var(--ok)} .big.warn{color:var(--warn)} .big.bad{color:var(--bad)}
.row{display:flex;justify-content:space-between;gap:8px;align-items:baseline;padding:1px 0;font:11px var(--mono);min-width:0}
.row>span:first-child{color:var(--mut);white-space:nowrap}
.row>span:last-child{text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hr{height:1px;background:var(--line);margin:4px 0}
.bar{height:5px;background:#1a2430;position:relative;margin:1px 0 3px;overflow:hidden}
.bar>i{display:block;height:100%;width:0;background:var(--ok);transition:width .25s linear}
.bar>i.warn{background:var(--warn)} .bar>i.bad{background:var(--bad)}
.bar>u{position:absolute;top:0;bottom:0;width:1px;background:#d8e1ea;opacity:.65}
.mini{display:grid;grid-template-columns:auto 1fr;gap:0 6px;font:11px var(--mono)}
.mini .k{color:var(--mut);white-space:nowrap}
.mini .v{text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mini-table{width:100%;border-collapse:collapse;font:11px var(--mono);table-layout:fixed}
.mini-table th{color:var(--mut);font-weight:400;text-align:right;padding:1px 2px;border-bottom:1px solid var(--line);font-size:10px}
.mini-table th:first-child,.mini-table td:first-child{text-align:left;width:34%}
.mini-table td{text-align:right;padding:1px 2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mini-table td.warn{color:var(--warn)} .mini-table td.bad{color:var(--bad)}
.kvlist{font:11px var(--mono);display:grid;grid-template-columns:auto 1fr;gap:0 6px}
.kvlist .k{color:var(--mut);white-space:nowrap}
.kvlist .v{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right}
.kvlist .v.wrap{white-space:normal;word-break:break-all;text-align:left}
.list{font:11px var(--mono)}
.pitem{border:1px solid var(--line);padding:3px 4px;margin:2px 0;background:var(--panel2)}
.pitem .phead{display:flex;gap:5px;align-items:baseline;flex-wrap:wrap}
.badge{font:700 10px var(--mono);padding:0 4px;border-radius:3px;border:1px solid var(--line)}
.badge.vision{color:var(--purple);border-color:#493565}
.badge.prefill{color:var(--blue);border-color:#254d68}
.badge.warn{color:var(--warn);border-color:#5d4420}
.badge.ok{color:var(--ok);border-color:#22583d}
.badge.bad{color:var(--bad);border-color:#5b2b2b}
.events{margin-top:4px;padding:4px 5px}
.evhead{display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:3px}
.evhead h2{margin:0}
.evwrap{max-height:44vh;overflow:auto;border:1px solid var(--line);background:var(--panel2)}
table#evtable{width:100%;border-collapse:collapse;font:11px/1.25 var(--mono);table-layout:fixed}
#evtable th{position:sticky;top:0;background:#121b25;color:var(--mut);font-weight:400;text-align:left;padding:2px 4px;border-bottom:1px solid var(--line);font-size:10px;z-index:1}
#evtable td{padding:1px 4px;border-bottom:1px solid #18222d;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;vertical-align:top}
#evtable tr:hover td{background:#14202c}
#evtable tr.slow td{color:var(--warn)}
#evtable tr.ev-vision td:nth-child(2),#evtable tr.ev-image td:nth-child(2){color:var(--purple)}
#evtable tr.ev-prefill td:nth-child(2){color:var(--blue)}
#evtable tr.ev-mtp td:nth-child(2){color:#a9d7a0}
.c-time{width:72px}.c-ev{width:92px}.c-phase{width:70px}.c-ms{width:56px;text-align:right!important}.c-rid{width:42px}
#evtable td.c-ms{text-align:right}
footer{margin:4px 0 0;font:10px var(--mono);color:var(--mut);display:flex;gap:8px;flex-wrap:wrap}
.chk{font:11px var(--mono);color:var(--mut);display:flex;align-items:center;gap:3px}
.chk input{width:auto;height:auto;padding:0}
</style>
</head>
<body>
<header>
  <strong>ChonkMLX</strong>
  <span id="status" class="pill">…</span>
  <span class="kv">TP <b id="tp">–</b></span>
  <span class="kv">act <b id="active">–</b> q <b id="queued">–</b> fill <b id="prefilling">–</b></span>
  <span class="kv">up <b id="uptime">–</b></span>
  <span class="kv">debug <b id="debugflag">–</b></span>
  <span id="updated" class="kv">–</span>
  <span class="flex"></span>
  <select id="interval" title="refresh interval"><option value="1000">1s</option><option value="2000">2s</option><option value="5000">5s</option></select>
  <button id="pause">pause</button>
  <button id="refresh">refresh</button>
  <a class="btn" href="/diagnostics.json" download="chonkmlx-diagnostics.json">download</a>
  <button id="copy">copy</button>
  <button id="snap">snapshot</button>
  <a class="btn" href="/health" target="_blank">health</a>
  <a class="btn" href="/metrics" target="_blank">metrics</a>
</header>
<div id="banner"></div>
<div class="grid">
  <section class="card" id="mem">
    <h2>Memory <span class="muted">MLX + unified pool</span></h2>
    <div id="mem_big" class="big">–</div>
    <div class="row"><span>active / safe</span><span id="mem_active_txt">–</span></div>
    <div class="bar"><i id="bar_active"></i><u id="mark_safe"></u></div>
    <div class="row"><span>gc limit</span><span id="mem_gc">–</span></div>
    <div class="row"><span>mlx cache / peak</span><span id="mem_cache">–</span></div>
    <div class="hr"></div>
    <div class="row"><span>KV pool pages</span><span id="pool_pages">–</span></div>
    <div class="bar"><i id="bar_pool"></i></div>
    <div class="row"><span>KV pool used / budget</span><span id="pool_used">–</span></div>
    <div class="row"><span>KV admission</span><span id="kv_used">–</span></div>
    <div class="bar"><i id="bar_kv"></i></div>
    <div class="hr"></div>
    <div class="row"><span>prefix entries</span><span id="pc_entries">–</span></div>
    <div class="row"><span>prefix meta / budget</span><span id="pc_meta">–</span></div>
    <div class="bar"><i id="bar_meta"></i></div>
    <div class="row"><span>prefix pages / budget</span><span id="pc_pages">–</span></div>
    <div class="row"><span>plan avail / one-session</span><span id="mem_plan">–</span></div>
  </section>
  <section class="card" id="activity">
    <h2>Current activity</h2>
    <div class="row"><span>prefilling / queued</span><span id="prefill_count">–</span></div>
    <div class="row"><span>decode window</span><span id="decode_rate">–</span></div>
    <div id="prefills" class="list"></div>
    <div class="hr"></div>
    <h2>MTP</h2>
    <div id="mtp_grid" class="mini"></div>
    <div class="hr"></div>
    <h2>Images / vision</h2>
    <div id="img_grid" class="mini"></div>
  </section>
  <section class="card" id="timing">
    <h2>Timing <span class="muted">ms, recent ring</span></h2>
    <div id="step_line" class="mini"></div>
    <div class="hr"></div>
    <table class="mini-table"><thead><tr><th>phase</th><th>last</th><th>p90</th><th>max</th><th>n</th></tr></thead><tbody id="phase_body"></tbody></table>
    <div class="hr"></div>
    <div id="timing_meta" class="mini"></div>
  </section>
  <section class="card" id="debug">
    <h2>Debug / runtime</h2>
    <div id="debug_grid" class="kvlist"></div>
    <div class="hr"></div>
    <div class="row"><span>busy / progress age</span><span id="prog_age">–</span></div>
    <div class="row"><span>slow events</span><span id="slow_events">–</span></div>
    <div class="row"><span>ring</span><span id="ring_info">–</span></div>
    <div class="row"><span>plan warnings</span><span id="plan_warn" title="">–</span></div>
  </section>
</div>
<section class="card events">
  <div class="evhead">
    <h2>Recent events <span class="muted" id="evcount"></span></h2>
    <span class="flex"></span>
    <input id="evfilter" placeholder="filter text…">
    <select id="evkind" title="event kind">
      <option value="all">all</option>
      <option value="image">images</option>
      <option value="vision">vision</option>
      <option value="prefill">prefill</option>
      <option value="mtp">MTP</option>
      <option value="decode">decode</option>
      <option value="step">steps</option>
    </select>
    <label class="chk"><input type="checkbox" id="evslow">slow only</label>
  </div>
  <div class="evwrap">
    <table id="evtable">
      <thead><tr><th class="c-time">time</th><th class="c-ev">event</th><th class="c-phase">phase</th><th class="c-ms">ms</th><th class="c-rid">rid</th><th>details</th></tr></thead>
      <tbody id="evbody"></tbody>
    </table>
  </div>
</section>
<footer id="footer"></footer>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=v=>typeof v==='number'&&isFinite(v)?v:null;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const fmtNm=(mb,dec=1)=>{const v=num(mb);if(v==null)return '–';return v>=1024?(v/1024).toFixed(2)+' GiB':v.toFixed(dec)+' MiB';};
const fmtMb=(mb,dec=1)=>{const v=num(mb);if(v==null)return '–';return v.toFixed(dec)+' MiB';};
const fmtMs=v=>{const x=num(v);if(x==null)return '–';return x>=1000?(x/1000).toFixed(2)+'s':x.toFixed(x<10?2:0)+'ms';};
const fmtAge=s=>{const x=num(s);if(x==null)return '–';if(x<60)return x.toFixed(1)+'s';const m=x/60;return m<60?m.toFixed(1)+'m':(m/60).toFixed(1)+'h';};
const fmtInt=v=>{const x=num(v);return x==null?'–':Math.round(x).toLocaleString();};
const fmtTime=(ts,t)=>{if(num(ts)!=null){const d=new Date(ts*1000);return d.toLocaleTimeString([], {hour12:false})+'.'+String(d.getMilliseconds()).padStart(3,'0');}return t==null?'–':Number(t).toFixed(2)+'s';};
function setT(id,v){const el=$(id);if(el)el.textContent=v;}
function renderKV(el,rows){$(el).innerHTML=rows.map(([k,v,cls])=>`<div class="k">${esc(k)}</div><div class="v ${cls||''}">${esc(v)}</div>`).join('');}
function setBar(id,val,max,cls){const el=$(id);const v=num(val),m=num(max);const pct=(v!=null&&m!=null&&m>0)?clamp(v/m*100,0,100):0;el.style.width=pct.toFixed(1)+'%';el.className=cls||(pct>100?'bad':(pct>=85?'warn':''));}
function showBanner(msg,kind='warn'){const el=$('banner');if(!msg){el.className='';el.textContent='';return;}el.className='show '+kind;el.textContent=msg;}
let paused=false,refreshing=false,lastRecent=[],lastHealth=null,lastSnapshot=null;

function renderMemory(h){
  const m=h.memory||{},pool=h.kv_pool||{},pc=h.prefix_cache||{};
  const rp=pc.pool||pool;
  const active=num(m.active_mb),safe=num(m.safe_active_mb),gc=num(m.gc_limit_mb);
  const big=$('mem_big');let cls='ok',note='';
  if(active!=null&&gc!=null){cls=active>gc?'bad':(active>safe?'warn':'ok');note=' / '+(gc/1024).toFixed(1)+' GiB gc';}
  big.className='big '+cls;
  big.textContent=(active!=null?(active/1024).toFixed(2):'–')+' GiB'+(safe!=null?' safe '+(safe/1024).toFixed(1):'')+note;
  setT('mem_active_txt',(active!=null?fmtNm(active):'–')+' / '+(safe!=null?fmtNm(safe):'–'));
  setT('mem_gc',gc!=null?fmtNm(gc)+' (gc)':'–');
  setT('mem_cache',fmtNm(m.cache_mb)+' / '+fmtNm(m.peak_mb));
  setBar('bar_active',active,gc,cls==='ok'?'':cls);
  if($('mark_safe')&&safe!=null&&gc!=null&&gc>0)$('mark_safe').style.left=clamp(safe/gc*100,0,100)+'%';
  const pu=num(rp.pages_used),pt=num(rp.pages_total);
  setT('pool_pages',pu!=null&&pt!=null?`${pu} / ${pt} (${(pu/pt*100).toFixed(1)}%)`:'–');
  setBar('bar_pool',pu,pt);
  setT('pool_used',fmtNm(rp.used_mb)+' / '+fmtNm(rp.budget_mb));
  setT('kv_used',fmtNm(h.kv_used_mb)+' / '+fmtNm(h.kv_budget_mb));
  setBar('bar_kv',h.kv_used_mb,h.kv_budget_mb);
  setT('pc_entries',`${fmtInt(pc.entries)} (meta ${fmtInt(pc.mtp_entries)})`);
  setT('pc_meta',fmtNm(pc.metadata_used_mb)+' / '+fmtNm(pc.metadata_budget_mb));
  setBar('bar_meta',pc.metadata_used_mb,pc.metadata_budget_mb);
  setT('pc_pages',fmtNm(pc.page_used_mb)+' / '+fmtNm(pc.page_budget_mb));
  setT('mem_plan',fmtNm(m.available_mb)+' / '+fmtNm(m.one_session_mb));
}

function renderActivity(h){
  const progs=h.prefill_progress||[];
  setT('prefill_count',`${progs.length} / ${fmtInt(h.queued)} (queue max ${fmtInt(h.max_queue)})`);
  const lastDec=[...lastRecent].reverse().find(e=>e.event==='decode');
  if(lastDec){
    const ts=num(lastDec.tok_s), ps=num(lastDec.per_req_tok_s);
    setT('decode_rate',`${ts!=null?ts.toFixed(1):'–'} tok/s agg${ps!=null?` · ${ps.toFixed(1)}/req`:''} · ${fmtInt(lastDec.tokens)} tok / ${fmtInt(lastDec.steps)} steps · ${fmtInt(lastDec.active)} active`);
  }else{
    setT('decode_rate',h.active?`${fmtInt(h.active)} active · no completed window yet`:'–');
  }
  const box=$('prefills');
  if(!progs.length){
    box.innerHTML=`<div class="muted">${h.active?`${h.active} active decode request(s)`:'no prefilling · idle'}</div>`;
  }else{
    box.innerHTML=progs.map(p=>{
      const pos=num(p.position)||0,total=num(p.prompt_tokens)||0;
      const pct=total>0?clamp(pos/total*100,0,100):0;
      const phase=p.phase||'prefill';
      const cls=phase==='vision'?'vision':'prefill';
      const layers=(p.vision_layers_total!=null)?` · vision ${p.vision_layers_done}/${p.vision_layers_total}`:'';
      const imgs=(p.images)?` · imgs ${p.images}`:'';
      const ap=p.approx?' · approx':'';
      return `<div class="pitem"><div class="phead"><span class="badge ${cls}">${esc(phase)}</span><span>${fmtInt(pos)} / ${fmtInt(total)} (${pct.toFixed(1)}%)</span>${imgs}${layers}${ap}<span class="muted">${p.elapsed_s!=null?fmtAge(p.elapsed_s):''}</span></div><div class="bar"><i style="width:${pct.toFixed(1)}%" class="${cls}"></i></div></div>`;
    }).join('');
  }
  const mtp=h.mtp||{},ls=mtp.last_stats||{};
  const acc=num(ls.accepted),prop=num(ls.proposed);
  const rate=(acc!=null&&prop)?((acc/prop*100).toFixed(1)+'%'):'–';
  renderKV('mtp_grid',[
    ['enabled',mtp.enabled?'yes':'no',mtp.enabled?'':'warn'],
    ['solo req / tok',`${fmtInt(mtp.solo_requests)} / ${fmtInt(mtp.solo_tokens)}`],
    ['accept',`${acc!=null?acc:'–'} / ${prop!=null?prop:'–'} (${rate})`],
    ['rounds',fmtInt(ls.rounds)],
    ['depth counts',Array.isArray(ls.depth_counts)?ls.depth_counts.join(', '):'–'],
  ]);
  const t=(h.debug||{}).timing||{};
  const v=(t.phases||{}).vision||{};
  const imgEvents=lastRecent.filter(e=>e.event==='image_init');
  const lastImg=imgEvents.length?imgEvents[imgEvents.length-1]:null;
  renderKV('img_grid',[
    ['image requests (ring)',String((t.counts||{}).image_init??'0')],
    ['last new imgs',lastImg?`rid ${lastImg.rid} · ${lastImg.new_images}/${lastImg.images} · ${lastImg.prompt_tokens} tok`:'–'],
    ['vision last / max',`${fmtMs(v.last_ms)} / ${fmtMs(v.max_ms)}`],
    ['vision count',fmtInt(v.count)],
    ['current vision',progs.some(p=>(p.phase||'')==='vision')?'yes':'no',progs.some(p=>(p.phase||'')==='vision')?'warn':''],
  ]);
}

function renderTiming(h){
  const t=(h.debug||{}).timing||{},s=t.step_ms||{};
  const cls=x=>{const v=num(x);return v==null?'':(v>=1000?'bad':(v>=250?'warn':''));};
  setT('step_line',`last ${fmtMs(s.last_ms)} · p50 ${fmtMs(s.p50_ms)} · p90 ${fmtMs(s.p90_ms)} · p99 ${fmtMs(s.p99_ms)} · max ${fmtMs(s.max_ms)} · n ${fmtInt(s.count)}`);
  const order=['vision','prefill','prefill_batch','mtp_round'];
  const phases=t.phases||{};
  const keys=Array.from(new Set(order.filter(k=>phases[k]).concat(Object.keys(phases))));
  $('phase_body').innerHTML=keys.map(k=>{
    const p=phases[k]||{};
    return `<tr><td>${esc(k)}</td><td class="${cls(p.last_ms)}">${fmtMs(p.last_ms)}</td><td class="${cls(p.p90_ms)}">${fmtMs(p.p90_ms)}</td><td class="${cls(p.max_ms)}">${fmtMs(p.max_ms)}</td><td>${fmtInt(p.count)}</td></tr>`;
  }).join('')||'<tr><td colspan="5" class="muted">no phase samples yet</td></tr>';
  const counts=t.counts||{};
  const cstr=Object.keys(counts).sort().map(k=>`${k}=${counts[k]}`).join(' · ');
  renderKV('timing_meta',[
    ['state',`${t.busy?'busy':'idle'} · progress ${fmtAge(t.last_progress_age_s)} ago · slow ${fmtInt(t.slow_events)}`,(t.busy&&num(t.last_progress_age_s)>10)?'warn':''],
    ['events',cstr||'–'],
  ]);
}

function renderDebug(h){
  const d=h.debug||{},m=h.memory||{},t=d.timing||{};
  const logPath=d.log_path||null;
  const rows=[
    ['debug mode',d.enabled?'ON':'off',d.enabled?'ok':''],
    ['stall capture',d.enabled?(d.stall_s?fmtAge(d.stall_s):'disabled'):'–'],
    ['log path',logPath||'–',logPath?'wrap':''],
    ['log dir',d.log_dir||'–','wrap'],
    ['pid / rank',`${fmtInt(h.pid)} / ${fmtInt(h.tp_rank)} of ${fmtInt(h.tp_size)}`],
    ['max model len',fmtInt(h.max_model_len)],
    ['last snapshot',lastSnapshot?lastSnapshot.dir:'–',lastSnapshot?'wrap':''],
  ];
  renderKV('debug_grid',rows);
  setT('prog_age',`${t.busy?'busy':'idle'} · ${fmtAge(t.last_progress_age_s)}`);
  setT('slow_events',fmtInt(t.slow_events));
  setT('ring_info',`${fmtInt(t.ring_entries)} / ${fmtInt(t.ring_capacity)}`);
  const warns=Array.isArray(m.warnings)?m.warnings:[];
  setT('plan_warn',warns.length?warns.join(' | '):'none');
  $('plan_warn').title=warns.join('\n');
  $('snap').disabled=!d.enabled;
  $('footer').innerHTML=`<span>UI /ui · /health · /metrics · /diagnostics.json</span><span>debug log: ${esc(logPath||'disabled (start with --debug)')}</span><span>${lastSnapshot?('snapshot: '+esc(lastSnapshot.dir)):''}</span>`;
  const status=$('status');status.textContent=h.status==='ok'?'OK':'ERR';
  status.className='pill '+(h.status==='ok'?'ok':'bad');
  $('tp').textContent=`${fmtInt(h.tp_size)}·r${fmtInt(h.tp_rank)}`;
  $('active').textContent=fmtInt(h.active);
  $('queued').textContent=fmtInt(h.queued);
  $('prefilling').textContent=fmtInt(h.prefilling);
  $('uptime').textContent=h.uptime_s!=null?fmtAge(h.uptime_s):'–';
  $('debugflag').textContent=d.enabled?'ON':'off';
  $('debugflag').style.color=d.enabled?'var(--ok)':'var(--mut)';
}

function evKind(e){
  const ph=(e.phase||'').toLowerCase();
  if(e.event==='image_init'||ph==='vision'||(e.images&&e.images>0))return 'image';
  if((e.event||'').startsWith('prefill')||ph==='prefill'||ph==='prefill_batch')return 'prefill';
  if(ph==='mtp_round')return 'mtp';
  if(e.event==='decode')return 'decode';
  if(e.event==='step'||e.event==='step_start')return 'step';
  return 'other';
}
function renderEvents(){
  const q=($('evfilter').value||'').toLowerCase();
  const kind=$('evkind').value;
  const onlySlow=$('evslow').checked;
  const all=Array.isArray(lastRecent)?lastRecent:[];
  const rows=[];
  for(const e of all){
    if(kind==='image'){
      const k=evKind(e); if(k!=='image'&&k!=='vision')continue;
    }else if(kind==='vision'){
      const ph=(e.phase||'').toLowerCase(); if(ph!=='vision'&&e.event!=='image_init')continue;
    }else if(kind==='prefill'){
      const k=evKind(e); if(k!=='prefill')continue;
    }else if(kind==='mtp'){
      if(evKind(e)!=='mtp')continue;
    }else if(kind==='decode'){
      if(evKind(e)!=='decode')continue;
    }else if(kind==='step'){
      if(evKind(e)!=='step')continue;
    }
    if(onlySlow&&!e.slow)continue;
    const rid=e.rid!=null?e.rid:'';
    const det=[];
    for(const [k,v] of Object.entries(e)){
      if(['event','t','ts','phase','duration_ms','slow','rid'].includes(k))continue;
      if(v==null||v==='')continue;
      det.push(`${k}=${typeof v==='number'?Number(v.toFixed(3)):v}`);
    }
    if(e.slow)det.push('SLOW');
    const line=`${e.event||''} ${e.phase||''} ${rid} ${det.join(' ')}`.toLowerCase();
    if(q&&!line.includes(q))continue;
    rows.push({e,rid,det:det.join(' '),kind:evKind(e)});
  }
  rows.reverse();
  const limit=180;
  const shown=rows.slice(0,limit);
  $('evcount').textContent=`${rows.length}${rows.length>limit?` (showing ${limit})`:''} / ${all.length}`;
  $('evbody').innerHTML=shown.map(({e,rid,det,kind})=>{
    const ph=e.phase||'';
    const ms=num(e.duration_ms);
    return `<tr class="${e.slow?'slow':''} ev-${esc(kind)}"><td class="c-time">${esc(fmtTime(e.ts,e.t))}</td><td class="c-ev">${esc(e.event||'')}</td><td class="c-phase">${esc(ph)}</td><td class="c-ms">${ms!=null?esc(fmtMs(ms)):''}</td><td class="c-rid">${esc(rid)}</td><td title="${esc(det)}">${esc(det)}</td></tr>`;
  }).join('')||'<tr><td colspan="6" class="muted">no matching events</td></tr>';
}

function render(h,recent){
  lastHealth=h;lastRecent=Array.isArray(recent)?recent:[];
  renderMemory(h);renderActivity(h);renderTiming(h);renderDebug(h);renderEvents();
}
async function fetchJSON(url){
  const r=await fetch(url,{cache:'no-store'});
  if(!r.ok)throw new Error(url+' HTTP '+r.status);
  return r.json();
}
async function refresh(force=false){
  if(paused&&!force)return;
  if(refreshing)return;
  refreshing=true;
  try{
    const [h,rec]=await Promise.all([fetchJSON('/health'),fetchJSON('/debug/recent?limit=300')]);
    render(h,rec.events||[]);
    if(!$('banner').classList.contains('ok'))showBanner('');
    $('updated').textContent='updated '+new Date().toLocaleTimeString([], {hour12:false});
  }catch(e){
    showBanner('connection error: '+e.message,'bad');
  }finally{refreshing=false;}
}
async function copyDiag(){
  try{
    const r=await fetch('/diagnostics.json',{cache:'no-store'});
    const txt=await r.text();
    if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(txt);}
    else{const ta=document.createElement('textarea');ta.value=txt;document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove();}
    showBanner('copied diagnostics JSON ('+txt.length+' bytes) to clipboard','ok');
  }catch(e){showBanner('copy failed: '+e.message,'bad');}
}
async function doSnapshot(){
  if($('snap').disabled)return;
  try{
    showBanner('capturing snapshot (sample ~1s)…','warn');
    const r=await fetch('/debug/snapshot',{cache:'no-store'});
    const j=await r.json();
    if(!r.ok)throw new Error(j.error&&j.error.message||('HTTP '+r.status));
    lastSnapshot=j.snapshot;
    showBanner('snapshot saved: '+(j.snapshot&&j.snapshot.dir)+' files: '+((j.snapshot&&j.snapshot.files)||[]).join(', '),'ok');
    await refresh(true);
  }catch(e){showBanner('snapshot failed: '+e.message,'bad');}
}
let timer=null;
function restartTimer(){
  if(timer)clearInterval(timer);
  timer=setInterval(()=>refresh(false),parseInt($('interval').value,10)||1000);
}
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'resume':'pause';if(!paused)refresh(true);};
$('refresh').onclick=()=>refresh(true);
$('interval').onchange=restartTimer;
$('copy').onclick=copyDiag;
$('snap').onclick=doSnapshot;
$('evfilter').oninput=renderEvents;
$('evkind').onchange=renderEvents;
$('evslow').onchange=renderEvents;
restartTimer();
refresh(true);
</script>
</body>
</html>
"""
