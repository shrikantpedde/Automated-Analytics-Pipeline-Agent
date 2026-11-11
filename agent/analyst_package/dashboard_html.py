"""Self-contained interactive HTML dashboard (no CDN, no external requests).

The page embeds a compact pre-aggregated "cube" (period x up to 3 dimensions) and recomputes
every KPI and chart in the browser when a filter changes, so the numbers always agree with each
other. All data is embedded as JSON and rendered with textContent (never innerHTML) so values
from the upload can never inject markup.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .context import PackageContext
from .engine import fmt_num, fmt_pct, label

MAX_CUBE_ROWS = 40_000
TOP_VALUES = 12


def _safe_json(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    return json.dumps(obj, default=default, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _clean_num(x: float) -> float:
    return 0.0 if x is None or not np.isfinite(x) else round(float(x), 4)


def build_cube(ctx: PackageContext) -> dict[str, Any]:
    a = ctx.analysis
    f = a.fields
    df = ctx.frame
    ts = a.timeseries
    dims = [d for d in f.dims[:3]]

    # period axis
    if f.date and ts.get("available"):
        grain = ts["grain"]
        per = df[f.date].dt.to_period(grain)
        labels_full = [str(p) for p in ts["series"].index]
        partial = [bool(x) for x in ts["series"]["partial"].tolist()]
        pidx = per.map({p: i for i, p in enumerate(ts["series"].index)})
        mask = pidx.notna()
    else:
        labels_full, partial = ["All"], [False]
        pidx = pd.Series(0, index=df.index)
        mask = pd.Series(True, index=df.index)

    # dimension values: top N by metric (or rows) + "Other"
    dim_meta, dim_idx = [], []
    for d in dims:
        s = df[d].astype("string").fillna("(missing)")
        weight = df[f.metric].abs().fillna(0) if f.metric else pd.Series(1.0, index=df.index)
        order = weight.groupby(s).sum().sort_values(ascending=False)
        keep = list(order.index[:TOP_VALUES])
        values = keep + (["Other"] if len(order) > TOP_VALUES else [])
        lookup = {v: i for i, v in enumerate(keep)}
        other_i = len(keep)
        dim_idx.append(s.map(lambda v, lookup=lookup, o=other_i: lookup.get(v, o)).astype(int))
        dim_meta.append({"key": d, "label": label(d), "values": [str(v) for v in values]})

    metric = df[f.metric].astype(float) if f.metric else pd.Series(1.0, index=df.index)
    work = pd.DataFrame({"p": pidx, "val": metric.fillna(0.0), "n": 1, "nn": metric.notna().astype(int)})[mask]
    for i, di in enumerate(dim_idx):
        work[f"d{i}"] = di[mask]
    keys = ["p"] + [f"d{i}" for i in range(len(dims))]
    cube = work.groupby(keys, observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    while len(cube) > MAX_CUBE_ROWS and dims:       # too granular: drop the least important dimension
        dims.pop()
        dim_meta.pop()
        work = work.drop(columns=[f"d{len(dims)}"])
        keys = ["p"] + [f"d{i}" for i in range(len(dims))]
        cube = work.groupby(keys, observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    rows = [[int(r["p"])] + [int(r[f"d{i}"]) for i in range(len(dims))] + [_clean_num(r["val"]), int(r["n"]), int(r["nn"])] for _, r in cube.iterrows()]
    order_unique = bool(f.order and df[f.order].nunique() >= 0.999 * len(df))
    return {"periods": labels_full, "partial": partial, "dims": dim_meta, "rows": rows, "order_unique": order_unique,
            "grain": ts.get("grain_name", "Period") if ts.get("available") else "Period", "has_time": bool(ts.get("available"))}


def _table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th scope='col'>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class='tbl-wrap'><table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _chip(text: str, kind: str) -> str:
    icon = {"good": "✔", "warn": "▲", "bad": "✖", "info": "●"}[kind]
    return f"<span class='chip {kind}'><span aria-hidden='true'>{icon}</span> {html.escape(text)}</span>"


def _static_sections(ctx: PackageContext) -> dict[str, str]:
    a = ctx.analysis
    f = a.fields
    out: dict[str, str] = {}
    # insights
    items = (ctx.insights + ctx.extra_insights)[:12]
    out["insights"] = "".join(
        f"<li><div class='ins-h'><span class='tag'>{html.escape(i['category'])}</span><strong>{html.escape(i['title'])}</strong></div>"
        f"<p>{html.escape(i['finding'])}</p><p class='sowhat'><span>So what:</span> {html.escape(i['so_what'])}</p></li>" for i in items)
    # recommendations
    kinds = {"High": "good", "Medium": "warn", "Low": "info"}
    efk = {"Low": "good", "Medium": "warn", "High": "bad"}
    out["recs"] = _table(
        ["#", "Recommendation", "Impact", "Effort", "Owner", "KPI to track"],
        [[str(r["priority"]), f"<strong>{html.escape(r['title'])}</strong><br><span class='muted'>{html.escape(r['action'])}</span>",
          _chip(r["impact"], kinds[r["impact"]]), _chip(r["effort"], efk[r["effort"]]), html.escape(r["owner"]), html.escape(r["kpi_to_track"])]
         for r in ctx.recommendations], "recs")
    # data quality
    sc = ctx.scorecard
    if not sc.empty:
        def dq(v: float) -> str:
            return _chip(f"{v:.1f}", "good" if v >= 95 else "warn" if v >= 85 else "bad")
        out["dq"] = _table(["Table", "Rows raw → clean", "Completeness", "Validity", "Uniqueness", "Consistency", "Score before", "Score after"],
                           [[html.escape(str(r.table)), f"{int(r.rows_raw):,} → {int(r.rows_clean):,}", f"{r.completeness_before:.1%} → {r.completeness_after_native:.1%}",
                             f"{r.validity_before:.1%} → {r.validity_after:.1%}", f"{r.uniqueness_before:.1%} → {r.uniqueness_after:.1%}", f"{r.consistency_before:.1%} → 100%*",
                             dq(r.dq_score_before), dq(r.dq_score_after)] for r in sc.itertuples()])
    iss = ctx.issues
    if not iss.empty:
        sev = {"High": "bad", "Medium": "warn", "Low": "info"}
        out["issues"] = _table(["ID", "Severity", "Category", "Where", "Issue", "Follow-up"],
                               [[html.escape(r.issue_id), _chip(r.severity, sev.get(r.severity, "info")), html.escape(r.category), html.escape(f"{r.table}.{r.column}"),
                                 html.escape(r.description), html.escape(r.recommended_follow_up)] for r in iss.head(12).itertuples()])
    # crosstab heat table
    c = a.cross
    if c is not None:
        t = c["table"]
        mx = float(np.nanmax(t.to_numpy(dtype=float))) or 1.0
        head = "<th></th>" + "".join(f"<th scope='col'>{html.escape(str(x))}</th>" for x in t.columns)
        body = ""
        for idx, row in t.iterrows():
            cells = ""
            for v in row:
                if pd.isna(v):
                    cells += "<td class='na'>–</td>"
                else:
                    cells += f"<td style='background:color-mix(in srgb,var(--series-1) {max(4, int(70 * v / mx))}%,var(--surface-1))'>{html.escape(fmt_num(v))}</td>"
            body += f"<tr><th scope='row'>{html.escape(str(idx))}</th>{cells}</tr>"
        out["cross"] = f"<div class='tbl-wrap'><table class='heat'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        out["cross_title"] = f"{label(f.metric)}: {label(c['d1'])} × {label(c['d2'])}"
    # histogram
    d = a.dist
    if d:
        out["hist"] = {"counts": d["hist"]["counts"], "edges": d["hist"]["edges"], "note": d["hist"]["clipped_to"],
                       "median": d["median"], "mean": d["mean"]}
    # RFM
    cu = a.customers
    if cu.get("available"):
        seg = cu["segments"]
        out["rfm"] = _table(["Segment", "Customers", "% customers", "% value", "Avg recency (days)", "Avg orders"],
                            [[html.escape(str(i)), f"{int(r.customers):,}", f"{r.customer_share:.1%}", f"{r.revenue_share:.1%}", f"{r.avg_recency_days:.0f}", f"{r.avg_orders:.2f}"] for i, r in seg.iterrows()])
    # KPI definitions
    out["kpidefs"] = _table(["KPI", "Value", "Definition"], [[html.escape(k["name"]), f"<strong>{html.escape(k['display'])}</strong>", html.escape(k["definition"])] for k in a.kpis])
    return out


CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface-1:#fcfcfb;--text:#0b0b0b;--text-2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);
--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--dim:#b7c9e2;--good:#006300;--good-bg:#e7f5e7;--warn-bg:#fff3d6;--warn:#7a4b00;--bad:#d03b3b;--bad-bg:#fdeaea;--info-bg:#eef2f8;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--page:#0d0d0d;--surface-1:#1a1a19;--text:#f0efec;--text-2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--dim:#3a4a61;--good:#0ca30c;--good-bg:#12301a;--warn-bg:#3a2e12;--warn:#fab219;--bad:#ec7777;--bad-bg:#3a1a1a;--info-bg:#232a35;}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface-1:#1a1a19;--text:#f0efec;--text-2:#c3c2b7;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--dim:#3a4a61;--good:#0ca30c;--good-bg:#12301a;--warn-bg:#3a2e12;--warn:#fab219;--bad:#ec7777;--bad-bg:#3a1a1a;--info-bg:#232a35;}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:20px 16px 48px}
header.top{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start;justify-content:space-between;margin-bottom:14px}
h1{font-size:22px;margin:0 0 2px}h2{font-size:15px;margin:0 0 2px}.sub,.muted{color:var(--text-2)}.muted{font-size:12px}
.actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;color:var(--text);background:var(--surface-1);border:1px solid var(--border);border-radius:6px;padding:6px 10px}
button{cursor:pointer}button:hover{background:var(--info-bg)}button:focus-visible,select:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--series-1);outline-offset:2px}
.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:end;padding:10px 12px;background:var(--surface-1);border:1px solid var(--border);border-radius:10px;margin-bottom:14px;position:sticky;top:0;z-index:5}
.filters label{display:flex;flex-direction:column;font-size:11px;color:var(--text-2);gap:3px}
.grid{display:grid;gap:12px}.tiles{grid-template-columns:repeat(auto-fit,minmax(170px,1fr));margin-bottom:12px}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.tile .k{font-size:12px;color:var(--text-2)}.tile .v{font-size:26px;font-weight:650;margin-top:2px}.tile .d{font-size:12px;color:var(--text-2);min-height:16px}
.cols-2{grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr))}.cols-3{grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr))}
.card-h{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:6px}
.card-h button{font-size:12px;padding:3px 8px}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{font-family:inherit;fill:var(--muted);font-size:11px}
.tt{position:fixed;pointer-events:none;z-index:20;background:var(--surface-1);border:1px solid var(--axis);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);display:none;max-width:260px}
.tt b{display:block;font-size:15px}.tt .l{color:var(--text-2)}
.bar{cursor:pointer}.bar:hover rect.m,.bar:focus rect.m{filter:brightness(1.12)}
.tbl-wrap{overflow:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}th{color:var(--text-2);font-weight:600;white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.heat td{text-align:right;font-variant-numeric:tabular-nums}.heat td.na{color:var(--muted);text-align:center}
.chip{display:inline-flex;gap:4px;align-items:center;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}
.chip.good{background:var(--good-bg);color:var(--good)}.chip.warn{background:var(--warn-bg);color:var(--warn)}.chip.bad{background:var(--bad-bg);color:var(--bad)}.chip.info{background:var(--info-bg);color:var(--text-2)}
ul.ins{list-style:none;padding:0;margin:0;display:grid;gap:10px}ul.ins li{border-left:3px solid var(--series-1);padding:2px 0 2px 10px}
.ins-h{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{font-size:11px;background:var(--info-bg);color:var(--text-2);padding:1px 7px;border-radius:4px}
ul.ins p{margin:3px 0}.sowhat span{font-weight:600;color:var(--text-2)}
section{margin-top:18px}section>h2{font-size:16px;margin-bottom:8px}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-2);margin-top:4px;flex-wrap:wrap}.legend i{display:inline-block;width:14px;height:0;border-top:2px solid;vertical-align:middle;margin-right:4px}
.hidden{display:none}footer{margin-top:28px;color:var(--text-2);font-size:12px}
.delta.up{color:var(--good)}.delta.down{color:var(--bad)}
@media print{.filters,.actions,.card-h button{display:none}body{background:#fff}.tile,.card{break-inside:avoid}}
@media (forced-colors:active){.chip{border:1px solid CanvasText}}
"""

JS = r"""
(function(){
'use strict';
const D=JSON.parse(document.getElementById('dp-data').textContent);
const M=D.meta, C=D.cube, S=D.static;
const $=(s,r=document)=>r.querySelector(s);
const el=(t,a={},txt)=>{const e=document.createElement(t);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;};
const NS='http://www.w3.org/2000/svg';
const sv=(t,a={},txt)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;};
const fmt=v=>{if(v==null||!isFinite(v))return 'n/a';const a=Math.abs(v);if(a>=1e9)return (v/1e9).toFixed(2)+'B';if(a>=1e6)return (v/1e6).toFixed(2)+'M';if(a>=1e4)return (v/1e3).toFixed(1)+'K';if(a>=100)return Math.round(v).toLocaleString();if(a>=1)return v.toFixed(2);return Number(v.toPrecision(3)).toString();};
const pct=(v,s)=>v==null||!isFinite(v)?'n/a':((s&&v>0?'+':'')+(v*100).toFixed(1)+'%');
const ND=C.dims.length;
const st={from:0,to:C.periods.length-1,sel:new Array(ND).fill(-1)};
const tt=$('#tt');
function showTT(e,title,rows){tt.replaceChildren();tt.appendChild(el('span',{class:'l'},title));rows.forEach(r=>{const d=el('div');const b=el('b',{},r[1]);d.appendChild(b);d.appendChild(el('span',{class:'l'},r[0]));tt.appendChild(d);});tt.style.display='block';const x=Math.min(window.innerWidth-270,e.clientX+14),y=Math.min(window.innerHeight-110,e.clientY+14);tt.style.left=x+'px';tt.style.top=y+'px';}
function hideTT(){tt.style.display='none';}
// ---------- data access ----------
function slice(ignore){const out=[];for(const r of C.rows){const p=r[0];if(p<st.from||p>st.to)continue;let ok=true;for(let i=0;i<ND;i++){if(i===ignore)continue;if(st.sel[i]>=0&&r[1+i]!==st.sel[i]){ok=false;break;}}if(ok)out.push(r);}return out;}
const V=r=>r[1+ND],N=r=>r[2+ND],NN=r=>r[3+ND];
const val=(sum,nn)=>M.agg==='sum'?sum:(nn?sum/nn:null);
function series(rows){const n=C.periods.length;const s=new Array(n).fill(0),c=new Array(n).fill(0),k=new Array(n).fill(0);for(const r of rows){s[r[0]]+=V(r);c[r[0]]+=N(r);k[r[0]]+=NN(r);}const out=[];for(let i=st.from;i<=st.to;i++)out.push({i,label:C.periods[i],v:val(s[i],k[i]),n:c[i],partial:C.partial[i]});return out;}
function byDim(d){const rows=slice(d);const m=new Map();for(const r of rows){const k=r[1+d];const o=m.get(k)||[0,0,0];o[0]+=V(r);o[1]+=N(r);o[2]+=NN(r);m.set(k,o);}
return [...m.entries()].map(([k,o])=>({k,name:C.dims[d].values[k],v:val(o[0],o[2]),n:o[1]})).sort((a,b)=>b.v-a.v);}
// ---------- charts ----------
function niceMax(x){if(!(x>0))return 1;const e=Math.pow(10,Math.floor(Math.log10(x)));const f=x/e;return (f<=1?1:f<=2?2:f<=2.5?2.5:f<=5?5:10)*e;}
function lineChart(host,pts){host.replaceChildren();const W=host.clientWidth||600,H=260,m={l:52,r:12,t:10,b:28};
const svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':`${M.metric} by ${C.grain.toLowerCase()}`});
const vals=pts.map(p=>p.v).filter(v=>v!=null);if(!vals.length){host.appendChild(el('p',{class:'muted'},'No data for this selection.'));return;}
const lo=Math.min(0,Math.min(...vals)),hi=niceMax(Math.max(...vals));const x=i=>m.l+(pts.length<2?(W-m.l-m.r)/2:i*(W-m.l-m.r)/(pts.length-1)),y=v=>H-m.b-(v-lo)/(hi-lo||1)*(H-m.t-m.b);
for(let g=0;g<=4;g++){const gv=lo+(hi-lo)*g/4,gy=y(gv);svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:gy,y2:gy,stroke:'var(--grid)','stroke-width':1}));svg.appendChild(sv('text',{x:m.l-6,y:gy+4,'text-anchor':'end'},fmt(gv)));}
svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:y(0),y2:y(0),stroke:'var(--axis)'}));
const step=Math.max(1,Math.ceil(pts.length/8));pts.forEach((p,i)=>{if(i%step===0||i===pts.length-1)svg.appendChild(sv('text',{x:x(i),y:H-8,'text-anchor':'middle'},p.label));});
let d='',dash='';const full=pts.filter(p=>!p.partial);
pts.forEach((p,i)=>{if(p.v==null)return;d+=(d?'L':'M')+x(i)+' '+y(p.v);});
const complete=pts.map((p,i)=>({p,i})).filter(o=>!o.p.partial&&o.p.v!=null);let dc='';complete.forEach((o,j)=>{dc+=(j?'L':'M')+x(o.i)+' '+y(o.p.v);});
svg.appendChild(sv('path',{d:dc,fill:'none',stroke:'var(--series-1)','stroke-width':2,'stroke-linejoin':'round'}));
const lastC=complete[complete.length-1];pts.forEach((p,i)=>{if(p.partial&&p.v!=null&&lastC){svg.appendChild(sv('path',{d:`M${x(lastC.i)} ${y(lastC.p.v)}L${x(i)} ${y(p.v)}`,stroke:'var(--series-1)','stroke-width':2,'stroke-dasharray':'4 4',fill:'none'}));svg.appendChild(sv('circle',{cx:x(i),cy:y(p.v),r:4,fill:'var(--surface-1)',stroke:'var(--series-1)','stroke-width':2}));}});
if(pts.length<=40)complete.forEach(o=>svg.appendChild(sv('circle',{cx:x(o.i),cy:y(o.p.v),r:2.5,fill:'var(--series-1)'})));
const cross=sv('line',{y1:m.t,y2:H-m.b,stroke:'var(--axis)','stroke-width':1,visibility:'hidden'});svg.appendChild(cross);const dot=sv('circle',{r:5,fill:'var(--series-1)',stroke:'var(--surface-1)','stroke-width':2,visibility:'hidden'});svg.appendChild(dot);
const hit=sv('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'transparent',tabindex:0});svg.appendChild(hit);
function at(i,e){const p=pts[i];if(!p||p.v==null)return;cross.setAttribute('x1',x(i));cross.setAttribute('x2',x(i));cross.setAttribute('visibility','visible');dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(p.v));dot.setAttribute('visibility','visible');
const prev=pts[i-1];const ch=prev&&prev.v?(p.v/prev.v-1):null;const rows=[[M.metric+(p.partial?' (partial period)':''),fmt(p.v)],[M.rows_label,p.n.toLocaleString()]];if(ch!=null&&!p.partial)rows.push(['vs previous',pct(ch,true)]);
const r=hit.getBoundingClientRect();showTT(e||{clientX:r.left+x(i),clientY:r.top+20},p.label,rows);}
hit.addEventListener('pointermove',e=>{const r=hit.getBoundingClientRect();const px=(e.clientX-r.left)/r.width*(W-m.l-m.r);const i=Math.max(0,Math.min(pts.length-1,Math.round(px/((W-m.l-m.r)/Math.max(1,pts.length-1)))));at(i,e);});
hit.addEventListener('pointerleave',()=>{cross.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');hideTT();});
let ki=pts.length-1;hit.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')ki=Math.max(0,ki-1);else if(e.key==='ArrowRight')ki=Math.min(pts.length-1,ki+1);else return;e.preventDefault();at(ki);});hit.addEventListener('blur',()=>{hideTT();});
host.appendChild(svg);}
function barChart(host,items,d){host.replaceChildren();const top=items.slice(0,10);if(!top.length){host.appendChild(el('p',{class:'muted'},'No data for this selection.'));return;}
const W=host.clientWidth||420,rowH=26,m={l:Math.min(150,Math.max(70,Math.max(...top.map(t=>t.name.length))*6.2)),r:56,t:4,b:4},H=top.length*rowH+m.t+m.b;
const hi=niceMax(Math.max(...top.map(t=>t.v),0)),svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':`${M.metric} by ${C.dims[d].label}`});const x=v=>m.l+Math.max(0,v)/hi*(W-m.l-m.r);
top.forEach((t,i)=>{const y0=m.t+i*rowH;const sel=st.sel[d];const dimmed=sel>=0&&sel!==t.k;
const g=sv('g',{class:'bar',tabindex:0,role:'button','aria-label':`${t.name}: ${fmt(t.v)}. Press Enter to filter.`});
g.appendChild(sv('rect',{x:0,y:y0,width:W,height:rowH,fill:'transparent'}));
g.appendChild(sv('text',{x:m.l-8,y:y0+rowH/2+4,'text-anchor':'end',style:'fill:var(--text-2)'},t.name.length>22?t.name.slice(0,21)+'…':t.name));
g.appendChild(sv('rect',{class:'m',x:m.l,y:y0+4,width:Math.max(2,x(t.v)-m.l),height:rowH-8,rx:3,fill:dimmed?'var(--dim)':'var(--series-1)'}));
g.appendChild(sv('text',{x:x(t.v)+6,y:y0+rowH/2+4,style:'fill:var(--text)'},fmt(t.v)));
const tip=e=>showTT(e||{clientX:g.getBoundingClientRect().left+60,clientY:g.getBoundingClientRect().top},t.name,[[M.metric,fmt(t.v)],[M.rows_label,t.n.toLocaleString()]]);
g.addEventListener('pointermove',tip);g.addEventListener('pointerleave',hideTT);g.addEventListener('focus',()=>tip());g.addEventListener('blur',hideTT);
const pick=()=>{st.sel[d]=(st.sel[d]===t.k)?-1:t.k;sync();render();};g.addEventListener('click',pick);g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick();}});
svg.appendChild(g);});host.appendChild(svg);}
function histChart(host,h){host.replaceChildren();const W=host.clientWidth||520,H=200,m={l:44,r:8,t:8,b:26};const hi=niceMax(Math.max(...h.counts));const n=h.counts.length,bw=(W-m.l-m.r)/n;
const svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Histogram of '+M.metric});
for(let g=0;g<=3;g++){const gv=hi*g/3,gy=H-m.b-gv/hi*(H-m.t-m.b);svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:gy,y2:gy,stroke:'var(--grid)'}));svg.appendChild(sv('text',{x:m.l-6,y:gy+4,'text-anchor':'end'},fmt(gv)));}
h.counts.forEach((c,i)=>{const bh=c/hi*(H-m.t-m.b),bx=m.l+i*bw;const r=sv('rect',{x:bx+1,y:H-m.b-bh,width:Math.max(1,bw-2),height:bh,rx:2,fill:'var(--series-1)',tabindex:0});
const tip=e=>showTT(e||{clientX:r.getBoundingClientRect().left,clientY:r.getBoundingClientRect().top},fmt(h.edges[i])+' – '+fmt(h.edges[i+1]),[['rows',c.toLocaleString()]]);r.addEventListener('pointermove',tip);r.addEventListener('pointerleave',hideTT);r.addEventListener('focus',()=>tip());r.addEventListener('blur',hideTT);svg.appendChild(r);});
[h.median,h.mean].forEach((v,j)=>{if(v<h.edges[0]||v>h.edges[n])return;const px=m.l+(v-h.edges[0])/(h.edges[n]-h.edges[0])*(W-m.l-m.r);svg.appendChild(sv('line',{x1:px,x2:px,y1:m.t,y2:H-m.b,stroke:'var(--series-2)','stroke-width':1.5,'stroke-dasharray':j?'2 3':'0'}));svg.appendChild(sv('text',{x:px+4,y:m.t+10+j*14,style:'fill:var(--text-2)'},(j?'mean ':'median ')+fmt(v)));});
svg.appendChild(sv('text',{x:m.l,y:H-8},fmt(h.edges[0])));svg.appendChild(sv('text',{x:W-m.r,y:H-8,'text-anchor':'end'},fmt(h.edges[n])));host.appendChild(svg);}
// ---------- tiles / tables ----------
function dataTable(host,headers,rows){host.replaceChildren();const t=el('table');const th=el('thead'),tr=el('tr');headers.forEach(h=>tr.appendChild(el('th',{scope:'col'},h)));th.appendChild(tr);t.appendChild(th);const tb=el('tbody');rows.forEach(r=>{const x=el('tr');r.forEach((c,i)=>x.appendChild(el('td',{class:i?'n':''},String(c))));tb.appendChild(x);});t.appendChild(tb);const w=el('div',{class:'tbl-wrap'});w.appendChild(t);host.appendChild(w);}
function tiles(rows,pts){const host=$('#tiles');host.replaceChildren();let s=0,n=0,k=0;rows.forEach(r=>{s+=V(r);n+=N(r);k+=NN(r);});const total=val(s,k);
const done=pts.filter(p=>!p.partial&&p.v!=null);const chg=done.length>=2&&done[done.length-2].v?done[done.length-1].v/done[done.length-2].v-1:null;
const defs=[[M.agg==='sum'?'Total '+M.metric:'Average '+M.metric,fmt(total),st.from>0||st.to<C.periods.length-1||st.sel.some(x=>x>=0)?'filtered view':'all data'],[M.rows_label,n.toLocaleString(),'in selection']];
if(M.agg==='sum'&&n)defs.push(['Average per '+M.row_unit,fmt(s/n),'total ÷ '+M.rows_label.toLowerCase()]);
if(C.has_time)defs.push(['Latest complete '+C.grain.toLowerCase(),done.length?fmt(done[done.length-1].v):'n/a',chg==null?'':'__CH__'+chg+'__'+done[done.length-1].label]);
if(M.distinct_orders!=null&&!C.order_unique)defs.push(['Distinct '+M.order_label,M.distinct_orders.toLocaleString(),'all data, unfiltered']);
defs.forEach(d=>{const t=el('div',{class:'tile'});t.appendChild(el('div',{class:'k'},d[0]));t.appendChild(el('div',{class:'v'},d[1]));const dd=el('div',{class:'d'});if(d[2].startsWith('__CH__')){const [,c,l]=d[2].split('__').slice(1);const v=parseFloat(c);const sp=el('span',{class:'delta '+(v>=0?'up':'down')},(v>=0?'▲ ':'▼ ')+pct(v,true));dd.appendChild(sp);dd.appendChild(document.createTextNode(' vs prior, '+l));}else dd.textContent=d[2];t.appendChild(dd);host.appendChild(t);});}
// ---------- controls ----------
function buildControls(){const f=$('#filters');
if(C.has_time){const lab=el('label',{},'Period');const sel=el('select',{id:'preset','aria-label':'Date range'});[['all','All time'],['12','Last 12 '+C.grain.toLowerCase()+'s'],['6','Last 6 '+C.grain.toLowerCase()+'s'],['3','Last 3 '+C.grain.toLowerCase()+'s']].forEach(o=>sel.appendChild(el('option',{value:o[0]},o[1])));
sel.addEventListener('change',()=>{const n=C.periods.length;st.from=sel.value==='all'?0:Math.max(0,n-parseInt(sel.value));st.to=n-1;render();});lab.appendChild(sel);f.appendChild(lab);}
C.dims.forEach((d,i)=>{const lab=el('label',{},d.label);const sel=el('select',{'data-dim':i,'aria-label':d.label});sel.appendChild(el('option',{value:-1},'All'));d.values.forEach((v,j)=>sel.appendChild(el('option',{value:j},v)));sel.addEventListener('change',()=>{st.sel[i]=parseInt(sel.value);render();});lab.appendChild(sel);f.appendChild(lab);});
const rst=el('button',{type:'button'},'Reset filters');rst.addEventListener('click',()=>{st.from=0;st.to=C.periods.length-1;st.sel.fill(-1);sync();render();});f.appendChild(rst);}
function sync(){const p=$('#preset');if(p){const n=C.periods.length,span=st.to-st.from+1;p.value=(st.from===0&&st.to===n-1)?'all':String(span);if(!p.value)p.value='all';}document.querySelectorAll('select[data-dim]').forEach(s=>{s.value=st.sel[+s.dataset.dim];});}
const tableToggles=new Map();
function card(id,title,sub,tableFn){const c=$('#'+id);if(!c)return;const b=c.querySelector('button.tg');if(b&&!b.dataset.b){b.dataset.b=1;b.addEventListener('click',()=>{const t=c.querySelector('.tview');t.classList.toggle('hidden');c.querySelector('.cv').classList.toggle('hidden');b.textContent=t.classList.contains('hidden')?'Table view':'Chart view';});}}
function render(){const rows=slice(-1);const pts=series(rows);tiles(rows,pts);
if(C.has_time){lineChart($('#c-trend .cv'),pts);dataTable($('#c-trend .tview'),[C.grain,M.metric,M.rows_label],pts.map(p=>[p.label+(p.partial?' (partial)':''),fmt(p.v),p.n.toLocaleString()]));}
C.dims.forEach((d,i)=>{const items=byDim(i);barChart($(`#c-dim${i} .cv`),items,i);dataTable($(`#c-dim${i} .tview`),[d.label,M.metric,M.rows_label],items.map(t=>[t.name,fmt(t.v),t.n.toLocaleString()]));});}
// ---------- init ----------
document.title=M.title;$('#theme').addEventListener('click',()=>{const r=document.documentElement;const cur=r.getAttribute('data-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');const nx=cur==='dark'?'light':'dark';r.setAttribute('data-theme',nx);try{localStorage.setItem('dp-theme',nx);}catch(e){}render();drawStatic();});
try{const t=localStorage.getItem('dp-theme');if(t)document.documentElement.setAttribute('data-theme',t);}catch(e){}
function drawStatic(){if(S.hist)histChart($('#c-hist .cv'),S.hist);}
buildControls();document.querySelectorAll('.card button.tg').forEach(b=>{const c=b.closest('.card');b.addEventListener('click',()=>{const t=c.querySelector('.tview'),v=c.querySelector('.cv');t.classList.toggle('hidden');v.classList.toggle('hidden');b.textContent=t.classList.contains('hidden')?'Table view':'Chart view';});});
let rt;window.addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(()=>{render();drawStatic();},120);});
render();drawStatic();
if(S.hist){const rows=S.hist.counts.map((c,i)=>[fmt(S.hist.edges[i])+' – '+fmt(S.hist.edges[i+1]),c.toLocaleString()]);dataTable($('#c-hist .tview'),['Range','Rows'],rows);}
})();
"""


def _card(cid: str, title: str, subtitle: str = "") -> str:
    return (f"<div class='card' id='{cid}'><div class='card-h'><div><h2>{html.escape(title)}</h2>"
            f"<div class='muted'>{html.escape(subtitle)}</div></div><button type='button' class='tg'>Table view</button></div>"
            f"<div class='cv'></div><div class='tview hidden'></div></div>")


def build_dashboard_html(path: Path, ctx: PackageContext) -> Path:
    a = ctx.analysis
    f = a.fields
    cube = build_cube(ctx)
    static = _static_sections(ctx)
    metric_label = label(f.metric) if f.metric else "Records"
    order_label = label(f.order).replace(" Id", "") if f.order else "records"
    meta = {
        "title": f"{metric_label} Dashboard - {ctx.run_id}", "metric": metric_label, "agg": f.metric_agg if f.metric else "sum",
        "rows_label": "Orders" if (f.order and cube["order_unique"]) else "Rows", "row_unit": "order" if (f.order and cube["order_unique"]) else "row",
        "distinct_orders": int(ctx.frame[f.order].nunique()) if f.order else None, "order_label": order_label,
    }
    payload = {"meta": meta, "cube": cube, "static": {"hist": static.get("hist")}}
    o = ctx.overall_dq
    dq_chip = ""
    if o.get("after") is not None:
        kind = "good" if o["after"] >= 95 else "warn" if o["after"] >= 85 else "bad"
        dq_chip = _chip(f"Data quality {o['after']:.1f}/100 ({o['rag']})", kind)
    period = ""
    ts = a.timeseries
    if ts.get("available"):
        period = f"{ts['first']:%d %b %Y} – {ts['last']:%d %b %Y}"
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{html.escape(meta['title'])}</title><style>{CSS}</style></head><body><div class='wrap'>",
        "<header class='top'><div>",
        f"<h1>{html.escape(metric_label)} dashboard</h1>",
        f"<div class='sub'>Run {html.escape(ctx.run_id)} · {html.escape(period)} · {a.n_rows:,} rows analysed · generated {html.escape(ctx.generated_at)}</div></div>",
        f"<div class='actions'>{dq_chip}<button type='button' id='theme' aria-label='Toggle light or dark theme'>Theme</button><button type='button' onclick='window.print()'>Print</button></div></header>",
        "<div class='filters' id='filters' role='group' aria-label='Filters'></div>",
        "<div class='grid tiles' id='tiles' aria-live='polite'></div>",
    ]
    if cube["has_time"]:
        parts.append(f"<div class='grid'>{_card('c-trend', f'{metric_label} by {cube['grain'].lower()}', 'Dashed segment / hollow marker = partial period, excluded from change figures. Hover or use arrow keys.')}</div>")
    if cube["dims"]:
        parts.append("<section><h2>Where the value comes from</h2><div class='muted' style='margin-bottom:6px'>Click a bar to filter the whole dashboard by that segment; click again to clear.</div><div class='grid cols-3'>")
        for i, d in enumerate(cube["dims"]):
            parts.append(_card(f"c-dim{i}", f"By {d['label']}", f"Top 10 of {len(d['values'])}"))
        parts.append("</div></section>")
    two = []
    if static.get("hist"):
        two.append(_card("c-hist", f"Distribution of {metric_label}", f"Row level, {static['hist']['note']}; dashed = median / mean (all data)"))
    if static.get("cross"):
        two.append(f"<div class='card'><div class='card-h'><div><h2>{html.escape(static['cross_title'])}</h2><div class='muted'>All data; darker = larger</div></div></div>{static['cross']}</div>")
    if two:
        parts.append(f"<section><h2>Shape of the data</h2><div class='grid cols-2'>{''.join(two)}</div></section>")
    parts.append(f"<section><h2>Key insights</h2><div class='card'><ul class='ins'>{static['insights']}</ul></div></section>")
    parts.append(f"<section><h2>Recommended actions</h2><div class='card'>{static['recs']}</div></section>")
    if static.get("rfm"):
        parts.append(f"<section><h2>Customer segments (RFM)</h2><div class='card'>{static['rfm']}</div></section>")
    if static.get("dq"):
        parts.append(f"<section><h2>Data quality</h2><div class='card'>{static['dq']}<div class='muted' style='margin-top:6px'>Score = 35% completeness + 25% validity + 20% uniqueness + 20% consistency. Green ≥ 95, amber ≥ 85. *Consistency after cleaning is enforced by the standardisation rules, not re-measured.</div></div></section>")
    if static.get("issues"):
        parts.append(f"<section><h2>Top data issues</h2><div class='card'>{static['issues']}<div class='muted' style='margin-top:6px'>Full list: data_issues_register.csv</div></div></section>")
    parts.append(f"<section><h2>KPI definitions</h2><div class='card'>{static['kpidefs']}</div></section>")
    parts.append("<footer>Generated by DataPilot AI. Figures are computed from the cleaned data; outliers are flagged, never removed. See methodology.md and analysis_workbook.xlsx (Reconciliation tab) for tie-outs.</footer>")
    parts.append("<div class='tt' id='tt' role='tooltip'></div></div>")
    parts.append(f"<script type='application/json' id='dp-data'>{_safe_json(payload)}</script><script>{JS}</script></body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")
    return path
