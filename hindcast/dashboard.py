#!/usr/bin/env python3
"""Dashboard (eine HTML-Datei) aus compare.py-rows.csv und den Kontrollzahlen der Jobs.

  python hindcast/dashboard.py --rows report/rows.csv --stats "stats/*.json" \
      --tiles model/variant_a/data/subregions/tile_meta.json --out report/dashboard.html

Eingebettet werden nur abgeleitete Kennzahlen pro Profil (keine Schichtdaten der SLF-Profile).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from datetime import datetime, timezone
from pathlib import Path

NUM = {"elev", "aspect", "slope", "tile", "obs_hs", "mod_hs", "hs_err", "grain_sim", "hard_bias", "hard_mae",
       "e_bias_mm", "rho_layer_bias", "rho_mean_bias", "top_grain_sim", "grain_sim_base", "top_grain_sim_base",
       "top_hard_bias", "dtw_grain_sim", "dtw_hard_mae"}
KEEP = ["profile_id", "experiment", "dtw_grain_sim", "dtw_hard_mae", "dpairs", "top_grain_sim", "grain_sim_base", "top_grain_sim_base", "top_hard_bias", "gpairs", "tpairs",
        "season", "month", "elev", "aspect", "slope", "kind", "tile", "forcing", "obs_hs", "mod_hs", "hs_err",
        "grain_sim", "hard_bias", "hard_mae", "e_bias_mm", "rho_layer_bias", "rho_mean_bias", "pwl", "crust",
        "obs_surface", "mod_surface", "t"]


def load_rows(path):
    out = []
    if not Path(path).exists():
        return out
    for r in csv.DictReader(open(path, encoding="utf-8")):
        o = {}
        for k in KEEP:
            v = r.get(k)
            if k in NUM:
                try:
                    v = float(v) if v not in (None, "") else None
                except ValueError:
                    v = None
            else:
                v = v or None
            o[k] = v
        out.append(o)
    return out


def main(a):
    rows = load_rows(a.rows)
    stats = []
    for f in sorted({x for pat in a.stats for x in glob.glob(pat)}):
        try:
            d = json.load(open(f))
            d["_file"] = Path(f).name
            stats.append(d)
        except Exception:
            pass
    tiles = {}
    if a.tiles and Path(a.tiles).exists():
        tiles = {int(k): v for k, v in json.load(open(a.tiles)).get("tiles", {}).items()}
    data = {"rows": rows, "stats": stats, "tiles": tiles, "model_ref": a.model_ref,
            "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "run_url": a.run_url}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"Dashboard: {len(rows)} Profile, {len(stats)} Kontrolldateien -> {a.out}")


TEMPLATE = r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Modellvalidierung SLF-Profile</title>
<style>
:root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--border:#e4e4e0;--grid:#ececea;
--text-primary:#191919;--text-secondary:#666666;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;
--neg:#257de0;--pos:#ec4647;--mid:#efefef;--seq0:#cce3fd;--seq1:#0e3d7e;--ok:#0aac23;--warn:#fbb315;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--surface-0:#111111;
--surface-1:#191919;--border:#2c2c2c;--grid:#262626;--text-primary:#efefef;--text-secondary:#9c9c9c;--s1:#338ced;
--s2:#e76624;--s3:#00a888;--s4:#d28e05;--neg:#338ced;--pos:#eb6263;--mid:#383838;--seq0:#1b2a3d;--seq1:#84b9f3}}
:root[data-theme="dark"]{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;--border:#2c2c2c;--grid:#262626;
--text-primary:#efefef;--text-secondary:#9c9c9c;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--neg:#338ced;
--pos:#eb6263;--mid:#383838;--seq0:#1b2a3d;--seq1:#84b9f3}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}
.sub{color:var(--text-secondary);font-size:13px}
.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:16px 0}
.filters label{display:flex;flex-direction:column;font-size:12px;color:var(--text-secondary);gap:4px}
select{font:inherit;padding:6px 8px;border:1px solid var(--border);border-radius:6px;background:var(--surface-1);color:var(--text-primary)}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12px;color:var(--text-secondary)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px;min-width:0}
.card p.note{margin:2px 0 8px;color:var(--text-secondary);font-size:12px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text-secondary);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--text-secondary);margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:500}
.scroll{overflow-x:auto}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:9;max-width:260px}
.badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11.5px;border:1px solid var(--border)}
.badge.ok::before{content:"✓ ";color:var(--ok)}.badge.warn::before{content:"! ";color:var(--warn)}.badge.crit::before{content:"✕ ";color:var(--crit)}
section{margin-top:22px}
footer{margin-top:28px;color:var(--text-secondary);font-size:12px}
</style>
</head>
<body>
<main>
<h1>Modellvalidierung: snow-mapper-v17 (Variant A) gegen SLF-Profile</h1>
<div class="sub" id="meta"></div>
<div class="filters">
 <label>Experiment<select id="fExp"></select></label>
 <label>Winter<select id="fSeason"></select></label>
 <label>Subregion<select id="fTile"></select></label>
 <label>Profiltyp<select id="fFlat"><option value="all">alle</option><option value="flat">Flachfeld</option><option value="slope">Hang</option></select></label>
</div>
<div class="kpis" id="kpis"></div>
<div class="grid">
 <div class="card"><h2>Schneehöhe Modell vs. Profil</h2><p class="note">cm; Diagonale = perfekte Übereinstimmung</p><div id="cScatter"></div><div class="legend" id="lScatter"></div></div>
 <div class="card"><h2>Kornform-Ähnlichkeit nach Monat</h2><p class="note">0 = völlig anders, 1 = gleich (relative Höhe, 40 Stützstellen)</p><div id="cGrain"></div><div class="legend" id="lGrain"></div></div>
 <div class="card"><h2>Schneehöhen-Bias nach Höhenlage</h2><p class="note">Modell − Profil, cm (Mittel)</p><div id="cHsElev"></div></div>
 <div class="card"><h2>Härte-Bias nach Höhenlage</h2><p class="note">Modell − Profil, Handhärte-Stufen (Mittel)</p><div id="cHardElev"></div></div>
 <div class="card"><h2>Schwachschichten und Krusten</h2><p class="note">Anteile der Profile</p><div id="cDetect"></div><div class="legend" id="lDetect"></div></div>
 <div class="card"><h2>Oberflächenklasse</h2><p class="note">Zeilen beobachtet, Spalten Modell; Zahl = Profile</p><div id="cConf"></div></div>
</div>
<section class="card"><h2>Experimente im Vergleich</h2><p class="note">Gleiche Profile, gleiche Filter (Winter, Subregion, Profiltyp); Klimatologie = häufigste beobachtete Kornform je Monat, Höhe und Schichthöhe</p><p class="note" id="expNote"></p><div class="scroll"><table id="tExp"></table></div></section>
<section class="card"><h2>Kornformen: beobachtet gegen Modell</h2><p class="note">Anteil je beobachteter Kornform (Zeile), welche Kornform das Modell dort hat (Spalte)</p>
 <div class="filters" style="margin:6px 0"><label>Bereich<select id="fZone"><option value="tpairs">oberste 50 cm (Oberfläche = 0)</option><option value="dpairs">ganzes Profil (Schicht-Ausrichtung)</option><option value="gpairs">ganzes Profil (relative Höhe, alt)</option></select></label></div>
 <div id="cGConf"></div></section>
<section class="card"><h2>Nach Subregion</h2><div class="scroll"><table id="tTile"></table></div></section>
<section class="card"><h2>Nach Monat</h2><div class="scroll"><table id="tMonth"></table></div></section>
<section class="card"><h2>Kontrolle</h2><p class="note">Was die Jobs geholt, gelesen, zugeordnet und gerechnet haben</p><div class="scroll"><table id="tProf"></table></div><div class="scroll" style="margin-top:12px"><table id="tModel"></table></div></section>
<footer>Beobachtungen: WSL-Institut für Schnee- und Lawinenforschung SLF, Schneeprofile der SLF-Beobachter. Modell: snow-mapper-v17 Variant A (SNOWPACK). Nur abgeleitete Kennzahlen.</footer>
</main>
<div id="tip"></div>
<script>
const D=/*DATA*/null;
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const tip=$("tip");
function showTip(e,html){tip.innerHTML=html;tip.style.display="block";const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8);tip.style.left=x+"px";tip.style.top=(e.clientY+14)+"px"}
function hideTip(){tip.style.display="none"}
const fmt=(v,d=1)=>v==null||isNaN(v)?"–":v.toFixed(d);
const mean=a=>{a=a.filter(v=>v!=null&&!isNaN(v));return a.length?a.reduce((s,v)=>s+v,0)/a.length:null};
const exps=[...new Set(D.rows.map(r=>r.experiment||"baseline"))].sort((a,b)=>a==="baseline"?-1:b==="baseline"?1:a.localeCompare(b));
const seasons=[...new Set(D.rows.map(r=>r.season))].sort();
const SCOL=["--s1","--s2","--s3","--s4"];
const scol=s=>css(SCOL[seasons.indexOf(s)%4]);
const tileName=t=>t==null?"–":(D.tiles[t]?`${t} ${D.tiles[t]}`:`${t}`);
$("meta").textContent=`Stand ${D.built} · Modell-Commit ${String(D.model_ref||"").slice(0,7)} · ${D.rows.length} Profile verglichen`;
$("fExp").innerHTML=exps.map(e=>`<option>${e}</option>`).join("");
$("fSeason").innerHTML=`<option value="all">alle</option>`+seasons.map(s=>`<option>${s}</option>`).join("");
const tiles=[...new Set(D.rows.map(r=>r.tile))].filter(t=>t!=null).sort((a,b)=>a-b);
$("fTile").innerHTML=`<option value="all">alle</option>`+tiles.map(t=>`<option value="${t}">${tileName(t)}</option>`).join("");
try{const s=JSON.parse(localStorage.getItem("hc-filter")||"{}");for(const k in s)if($(k))$(k).value=s[k]}catch(e){}
function rowsAllExp(){const s=$("fSeason").value,t=$("fTile").value,f=$("fFlat").value;
 return D.rows.filter(r=>(s==="all"||r.season===s)&&(t==="all"||String(r.tile)===t)&&
 (f==="all"||(f==="flat")===(!r.slope||r.slope<10)))}
function rows(){const s=$("fSeason").value,t=$("fTile").value,f=$("fFlat").value,x=$("fExp").value;
 return D.rows.filter(r=>(r.experiment||"baseline")===x&&(s==="all"||r.season===s)&&(t==="all"||String(r.tile)===t)&&
 (f==="all"||(f==="flat")===(!r.slope||r.slope<10)))}
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs,parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e}
function svg(host,w,h){host.innerHTML="";return el("svg",{viewBox:`0 0 ${w} ${h}`,role:"img"},host)}
function ticks(lo,hi,n=5){const st=Math.pow(10,Math.floor(Math.log10((hi-lo)/n||1)));const m=[1,2,5,10].find(m=>(hi-lo)/(st*m)<=n)*st;const out=[];for(let v=Math.ceil(lo/m)*m;v<=hi+1e-9;v+=m)out.push(+v.toFixed(6));return out}
function legend(host,items){host.innerHTML=items.map(([n,c])=>`<span><i style="background:${c}"></i>${n}</span>`).join("")}

function kpis(R){
 const hs=R.map(r=>r.hs_err).filter(v=>v!=null);
 const det=k=>{const h=R.filter(r=>r[k]==="hit").length,m=R.filter(r=>r[k]==="miss").length;return h+m?100*h/(h+m):null};
 const sf=R.filter(r=>r.obs_surface&&r.mod_surface);
 const K=[["Profile verglichen",R.length,0],["Schneehöhe MAE (cm)",mean(hs.map(Math.abs)),1],["Schneehöhe Bias (cm)",mean(hs),1],
  ["Kornform oberste 50 cm",mean(R.map(r=>r.top_grain_sim)),2],["… Klimatologie 50 cm",mean(R.map(r=>r.top_grain_sim_base)),2],
  ["Kornform ganzes Profil (Schicht-Ausrichtung)",mean(R.map(r=>r.dtw_grain_sim)),2],["… relative Höhe / Klimatologie",null,2],["Härte MAE (Stufen)",mean(R.map(r=>r.hard_mae)),2],
  ["Dichte-Bias Schicht (kg/m³)",mean(R.map(r=>r.rho_layer_bias)),0],["Schwachschicht erkannt (%)",det("pwl"),0],
  ["Kruste erkannt (%)",det("crust"),0],["Oberfläche richtig (%)",sf.length?100*sf.filter(r=>r.obs_surface===r.mod_surface).length/sf.length:null,0]];
 K.find(k=>k[0].startsWith("… relative"))[1]=null;
 const rel=mean(R.map(r=>r.grain_sim)),cl=mean(R.map(r=>r.grain_sim_base));
 $("kpis").innerHTML=K.map(([l,v,d])=>`<div class="kpi"><div class="v">${l.startsWith("… relative")?fmt(rel,2)+" / "+fmt(cl,2):fmt(v,d)}</div><div class="l">${l}</div></div>`).join("")}

function scatter(R){
 const W=520,H=360,m={l:44,r:12,t:10,b:34};const s=svg($("cScatter"),W,H);
 const P=R.filter(r=>r.obs_hs!=null&&r.mod_hs!=null);const mx=Math.max(50,...P.map(r=>Math.max(r.obs_hs,r.mod_hs)))*1.05;
 const x=v=>m.l+v/mx*(W-m.l-m.r),y=v=>H-m.b-v/mx*(H-m.t-m.b);
 for(const t of ticks(0,mx)){el("line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:css("--grid")},s);el("text",{x:m.l-6,y:y(t)+4,"text-anchor":"end"},s).textContent=t;
  el("text",{x:x(t),y:H-m.b+16,"text-anchor":"middle"},s).textContent=t}
 el("line",{x1:x(0),y1:y(0),x2:x(mx),y2:y(mx),stroke:css("--text-secondary"),"stroke-dasharray":"4 4","stroke-width":1},s);
 el("text",{x:(W+m.l)/2,y:H-4,"text-anchor":"middle"},s).textContent="Profil (cm)";
 const yl=el("text",{x:12,y:(H-m.b)/2,"text-anchor":"middle",transform:`rotate(-90 12 ${(H-m.b)/2})`},s);yl.textContent="Modell (cm)";
 for(const r of P){const c=el("circle",{cx:x(r.obs_hs),cy:y(r.mod_hs),r:4,fill:scol(r.season),"fill-opacity":.75,stroke:css("--surface-1"),"stroke-width":1},s);
  c.addEventListener("mousemove",e=>showTip(e,`<b>${r.t.slice(0,10)}</b> · ${fmt(r.elev,0)} m<br>Profil ${fmt(r.obs_hs,0)} cm · Modell ${fmt(r.mod_hs,0)} cm<br>${tileName(r.tile)}`));c.addEventListener("mouseleave",hideTip)}
 legend($("lScatter"),seasons.map(s=>[s,scol(s)]))}

const MONTHS=["09","10","11","12","01","02","03","04","05","06"],MN=["Sep","Okt","Nov","Dez","Jan","Feb","Mär","Apr","Mai","Jun"];
function grainLine(R){
 const W=520,H=300,m={l:40,r:14,t:10,b:30};const s=svg($("cGrain"),W,H);
 const x=i=>m.l+i/(MONTHS.length-1)*(W-m.l-m.r),y=v=>H-m.b-v*(H-m.t-m.b);
 for(const t of [0,.25,.5,.75,1]){el("line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:css("--grid")},s);el("text",{x:m.l-6,y:y(t)+4,"text-anchor":"end"},s).textContent=t}
 MN.forEach((n,i)=>{el("text",{x:x(i),y:H-m.b+16,"text-anchor":"middle"},s).textContent=n});
 const ser={};for(const sn of seasons){ser[sn]=MONTHS.map(mo=>{const rr=R.filter(r=>r.season===sn&&r.month&&r.month.slice(5)===mo);return{v:mean(rr.map(r=>r.grain_sim)),n:rr.length}})}
 for(const sn of seasons){const pts=ser[sn].map((p,i)=>p.v==null?null:[x(i),y(p.v)]);let d="";pts.forEach((p,i)=>{if(!p)return;d+=(d&&pts[i-1]?"L":"M")+p[0]+","+p[1]});
  if(d)el("path",{d,fill:"none",stroke:scol(sn),"stroke-width":2,"stroke-linejoin":"round"},s);
  pts.forEach(p=>{if(p)el("circle",{cx:p[0],cy:p[1],r:3,fill:scol(sn),stroke:css("--surface-1"),"stroke-width":1.5},s)})}
 const cross=el("line",{y1:m.t,y2:H-m.b,stroke:css("--text-secondary"),"stroke-width":1,visibility:"hidden"},s);
 const hit=el("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:"transparent"},s);
 hit.addEventListener("mousemove",e=>{const b=s.getBoundingClientRect();const px=(e.clientX-b.left)/b.width*W;const i=Math.max(0,Math.min(MONTHS.length-1,Math.round((px-m.l)/(W-m.l-m.r)*(MONTHS.length-1))));
  cross.setAttribute("x1",x(i));cross.setAttribute("x2",x(i));cross.setAttribute("visibility","visible");
  showTip(e,`<b>${MN[i]}</b><br>`+seasons.map(sn=>`<i style="display:inline-block;width:8px;height:8px;background:${scol(sn)};border-radius:2px"></i> ${sn}: ${fmt(ser[sn][i].v,2)} (n=${ser[sn][i].n})`).join("<br>"))});
 hit.addEventListener("mouseleave",()=>{cross.setAttribute("visibility","hidden");hideTip()});
 legend($("lGrain"),seasons.map(s=>[s,scol(s)]))}

const BANDS=[[0,1500],[1500,2000],[2000,2500],[2500,3000],[3000,4500]];
function biasBars(host,R,key,unit,d){
 const W=520,H=230,m={l:48,r:10,t:10,b:30};const s=svg($(host),W,H);
 const vals=BANDS.map(([a,b])=>{const rr=R.filter(r=>r.elev!=null&&r.elev>=a&&r.elev<b);return{v:mean(rr.map(r=>r[key])),n:rr.length,lab:a===0?"<1500":b>4000?"≥3000":`${a}–${b}`}});
 const ext=Math.max(1e-6,...vals.map(v=>Math.abs(v.v||0)))*1.15;const y=v=>m.t+(ext-v)/(2*ext)*(H-m.t-m.b);
 for(const t of ticks(-ext,ext,4)){el("line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:t===0?css("--text-secondary"):css("--grid")},s);el("text",{x:m.l-6,y:y(t)+4,"text-anchor":"end"},s).textContent=t}
 const bw=(W-m.l-m.r)/vals.length;
 vals.forEach((v,i)=>{const cx=m.l+bw*i+bw/2;el("text",{x:cx,y:H-m.b+16,"text-anchor":"middle"},s).textContent=v.lab;
  const g=el("g",{},s);el("rect",{x:m.l+bw*i,y:m.t,width:bw,height:H-m.t-m.b,fill:"transparent"},g);
  if(v.v!=null){const y0=y(0),y1=y(v.v);el("rect",{x:cx-bw*0.28,y:Math.min(y0,y1),width:bw*0.56,height:Math.max(1,Math.abs(y1-y0)),rx:3,fill:v.v>=0?css("--pos"):css("--neg")},g);
   el("text",{x:cx,y:v.v>=0?y1-5:y1+13,"text-anchor":"middle",style:"fill:var(--text-primary)"},g).textContent=fmt(v.v,d)}
  g.addEventListener("mousemove",e=>showTip(e,`<b>${v.lab} m</b><br>${fmt(v.v,d)} ${unit} (n=${v.n})`));g.addEventListener("mouseleave",hideTip)})}

function detect(R){
 const cats=[["hit","getroffen","--s1"],["miss","verpasst","--s2"],["false_alarm","Fehlalarm","--s3"],["correct_neg","korrekt keine","--mid"]];
 const W=520,H=130,m={l:110,r:10,t:8,b:8};const s=svg($("cDetect"),W,H);const rowsD=[["pwl","Schwachschicht"],["crust","Kruste"]];const bh=34;
 rowsD.forEach(([k,lab],i)=>{const tot=R.filter(r=>r[k]).length;const yy=m.t+i*(bh+24)+12;el("text",{x:m.l-8,y:yy+bh/2+4,"text-anchor":"end",style:"fill:var(--text-primary)"},s).textContent=lab;
  let x0=m.l;cats.forEach(([c,cl,col])=>{const n=R.filter(r=>r[k]===c).length;const w=tot?n/tot*(W-m.l-m.r):0;if(w<=0)return;
   const r=el("rect",{x:x0+1,y:yy,width:Math.max(0,w-2),height:bh,rx:3,fill:css(col)},s);
   r.addEventListener("mousemove",e=>showTip(e,`<b>${lab}: ${cl}</b><br>${n} von ${tot} (${fmt(100*n/tot,0)} %)`));r.addEventListener("mouseleave",hideTip);
   if(w>34)el("text",{x:x0+w/2,y:yy+bh/2+4,"text-anchor":"middle",style:`fill:${c==="correct_neg"?"var(--text-primary)":"#fff"}`},s).textContent=`${fmt(100*n/tot,0)}%`;x0+=w})});
 legend($("lDetect"),cats.map(([,cl,col])=>[cl,css(col)]))}

function confusion(R){
 const C=["powder","crust","wet","hard","faceted","thin","none"],DE={powder:"Pulver",crust:"Kruste",wet:"nass",hard:"hart",faceted:"kantig",thin:"dünn",none:"kein"};
 const cnt={};let mx=1;for(const r of R){if(!r.obs_surface||!r.mod_surface)continue;const k=r.obs_surface+"|"+r.mod_surface;cnt[k]=(cnt[k]||0)+1;mx=Math.max(mx,cnt[k])}
 const W=520,H=330,m={l:70,r:6,t:34,b:6};const s=svg($("cConf"),W,H);const cw=(W-m.l-m.r)/C.length,ch=(H-m.t-m.b)/C.length;
 const mix=(a,b,t)=>{const p=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));const A=p(a),B=p(b);return"rgb("+A.map((v,i)=>Math.round(v+(B[i]-v)*t)).join(",")+")"};
 C.forEach((c,j)=>{el("text",{x:m.l+cw*j+cw/2,y:m.t-10,"text-anchor":"middle"},s).textContent=DE[c]});
 C.forEach((o,i)=>{el("text",{x:m.l-8,y:m.t+ch*i+ch/2+4,"text-anchor":"end"},s).textContent=DE[o];
  C.forEach((p,j)=>{const n=cnt[o+"|"+p]||0;const t=Math.sqrt(n/mx);const r=el("rect",{x:m.l+cw*j+1,y:m.t+ch*i+1,width:cw-2,height:ch-2,rx:3,
   fill:n?mix(css("--seq0"),css("--seq1"),t):css("--surface-0"),stroke:i===j?css("--text-secondary"):"none","stroke-width":i===j?1.5:0},s);
   r.addEventListener("mousemove",e=>showTip(e,`beobachtet <b>${DE[o]}</b>, Modell <b>${DE[p]}</b><br>${n} Profile`));r.addEventListener("mouseleave",hideTip);
   if(n)el("text",{x:m.l+cw*j+cw/2,y:m.t+ch*i+ch/2+4,"text-anchor":"middle",style:`fill:${t>0.55?"#fff":"var(--text-primary)"}`},s).textContent=n})})}

function table(id,R,keyf,label,names){
 const g={};for(const r of R){const k=keyf(r);(g[k]=g[k]||[]).push(r)}
 const det=(rs,k)=>{const h=rs.filter(r=>r[k]==="hit").length,m=rs.filter(r=>r[k]==="miss").length;return h+m?100*h/(h+m):null};
 const hdr=`<tr><th>${label}</th><th>n</th><th>HS-Bias cm</th><th>HS-MAE cm</th><th>Kornform</th><th>Härte-Bias</th><th>Härte-MAE</th><th>E-Bias mm</th><th>ρ Schicht</th><th>ρ Mittel</th><th>Schwachschicht %</th><th>Kruste %</th><th>Oberfläche %</th></tr>`;
 $(id).innerHTML=hdr+Object.keys(g).sort().map(k=>{const rs=g[k];const sf=rs.filter(r=>r.obs_surface&&r.mod_surface);
  return`<tr><td>${names?names(k):k}</td><td>${rs.length}</td><td>${fmt(mean(rs.map(r=>r.hs_err)))}</td><td>${fmt(mean(rs.map(r=>r.hs_err==null?null:Math.abs(r.hs_err))))}</td><td>${fmt(mean(rs.map(r=>r.grain_sim)),2)}</td><td>${fmt(mean(rs.map(r=>r.hard_bias)),2)}</td><td>${fmt(mean(rs.map(r=>r.hard_mae)),2)}</td><td>${fmt(mean(rs.map(r=>r.e_bias_mm)),2)}</td><td>${fmt(mean(rs.map(r=>r.rho_layer_bias)),0)}</td><td>${fmt(mean(rs.map(r=>r.rho_mean_bias)),0)}</td><td>${fmt(det(rs,"pwl"),0)}</td><td>${fmt(det(rs,"crust"),0)}</td><td>${sf.length?fmt(100*sf.filter(r=>r.obs_surface===r.mod_surface).length/sf.length,0):"–"}</td></tr>`}).join("")}

function control(){
 const P=D.stats.filter(s=>s.listed!=null),M=D.stats.filter(s=>s.slopes!=null);
 const badge=(ok,warn)=>ok?'<span class="badge ok">ok</span>':warn?'<span class="badge warn">prüfen</span>':'<span class="badge crit">Fehler</span>';
 $("tProf").innerHTML=`<tr><th>Profile (Datei)</th><th>gelistet</th><th>gelesen</th><th>fehlerhaft</th><th>mit Schichten</th><th>Höhen aus Zeichnung</th><th>mit Schichtdichte</th><th>mit Korngrösse</th><th>Status</th></tr>`+
  P.map(s=>`<tr><td>${s._file}</td><td>${s.listed}</td><td>${s.read}</td><td>${s.failed}</td><td>${s.with_layers}</td><td>${s.heights_from_drawing}</td><td>${s.with_layer_density}</td><td>${s.with_grain_size}</td><td>${badge(s.read>0&&s.failed<=0.05*s.listed,s.read>0)}</td></tr>`).join("");
 $("tModel").innerHTML=`<tr><th>Modell (Winter/Subregion)</th><th>Profile</th><th>zugeordnet</th><th>Hänge</th><th>Antrieb ok</th><th>Läufe ok</th><th>fehlgeschl.</th><th>mit Modellprofil</th><th>Antrieb s</th><th>SNOWPACK s</th><th>ms/Hang/Tag</th><th>Status</th></tr>`+
  M.sort((a,b)=>String(a.experiment).localeCompare(String(b.experiment))||(a.season-b.season)||(a.tile-b.tile)).map(s=>`<tr><td>${s.experiment||"baseline"} · ${s.season}/${(s.season+1)%100} · ${tileName(s.tile)}</td><td>${s.profiles_in_period}</td><td>${s.profiles_matched}</td><td>${s.slopes}</td><td>${s.forcing_ok??"–"}/${s.weather_points}</td><td>${s.runs_ok??"–"}</td><td>${s.runs_failed??"–"}</td><td>${s.profiles_with_model??"–"}</td><td>${s.t_forcing_s??"–"}</td><td>${s.t_snowpack_s??"–"}</td><td>${s.ms_per_slope_day??"–"}</td><td>${badge(s.runs!=null&&s.runs_failed<=0.05*s.runs&&s.profiles_with_model>0,s.runs!=null)}</td></tr>`).join("")}

const FORMS=["PP","DF","RG","FC","FCxr","DH","SH","MF","IF"],DEC={a:"PP",b:"DF",c:"RG",d:"FC",e:"DH",f:"SH",g:"MF",h:"IF",i:"FCxr"};
function grainConf(R){
 const fld=$("fZone").value,cnt={};let tot={};
 for(const r of R){const x=r[fld]||"";for(let k=0;k<x.length;k+=2){const o=DEC[x[k]],m=DEC[x[k+1]];if(!o||!m)continue;cnt[o+"|"+m]=(cnt[o+"|"+m]||0)+1;tot[o]=(tot[o]||0)+1}}
 const rowsF=FORMS.filter(f=>tot[f]);const W=980,m={l:56,r:52,t:30,b:6},cw=(W-m.l-m.r)/FORMS.length,ch=30,H=m.t+m.b+ch*rowsF.length;
 const s=svg($("cGConf"),W,Math.max(H,60));if(!rowsF.length){el("text",{x:10,y:30},s).textContent="keine Daten";return}
 const mix=(a,b,t)=>{const p=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));const A=p(a),B=p(b);return"rgb("+A.map((v,i)=>Math.round(v+(B[i]-v)*t)).join(",")+")"};
 FORMS.forEach((f,j)=>{el("text",{x:m.l+cw*j+cw/2,y:m.t-10,"text-anchor":"middle"},s).textContent=f});
 el("text",{x:W-m.r+8,y:m.t-10},s).textContent="n";
 rowsF.forEach((o,i)=>{el("text",{x:m.l-8,y:m.t+ch*i+ch/2+4,"text-anchor":"end"},s).textContent=o;
  el("text",{x:W-m.r+8,y:m.t+ch*i+ch/2+4},s).textContent=tot[o];
  FORMS.forEach((q,j)=>{const n=cnt[o+"|"+q]||0,pc=n/tot[o];const r=el("rect",{x:m.l+cw*j+1,y:m.t+ch*i+1,width:cw-2,height:ch-2,rx:3,
   fill:n?mix(css("--seq0"),css("--seq1"),Math.min(1,pc*1.6)):css("--surface-0"),stroke:o===q?css("--text-secondary"):"none","stroke-width":o===q?1.5:0},s);
   r.addEventListener("mousemove",e=>showTip(e,`beobachtet <b>${o}</b> → Modell <b>${q}</b><br>${fmt(100*pc,0)} % (${n} Stützstellen)`));r.addEventListener("mouseleave",hideTip);
   if(pc>=0.05)el("text",{x:m.l+cw*j+cw/2,y:m.t+ch*i+ch/2+4,"text-anchor":"middle",style:`fill:${pc*1.6>0.55?"#fff":"var(--text-primary)"}`},s).textContent=fmt(100*pc,0)})})}
function expTable(){
 const A0=rowsAllExp();const ids={};for(const r of A0){(ids[r.experiment||"baseline"]=ids[r.experiment||"baseline"]||new Set()).add(r.profile_id)}
 const sets=Object.values(ids);const common=new Set(sets.length?[...sets[0]].filter(x=>sets.every(s=>s.has(x))):[]);
 const A=A0.filter(r=>common.has(r.profile_id));$("expNote").textContent=`nur Profile, die in allen Experimenten gerechnet wurden: ${common.size}`;const det=(rs,k)=>{const h=rs.filter(r=>r[k]==="hit").length,m=rs.filter(r=>r[k]==="miss").length,f=rs.filter(r=>r[k]==="false_alarm").length,c=rs.filter(r=>r[k]==="correct_neg").length;return[h+m?100*h/(h+m):null,f+c?100*f/(f+c):null]};
 $("tExp").innerHTML=`<tr><th>Experiment</th><th>n</th><th>HS-MAE cm</th><th>Kornform 50 cm</th><th>Klimatol. 50 cm</th><th>Kornform Schicht-Ausr.</th><th>Kornform rel. Höhe</th><th>Klimatol.</th><th>Härte-Bias</th><th>Härte-Bias 50 cm</th><th>ρ Schicht-Bias</th><th>Schwachschicht erkannt / Fehlalarm %</th><th>Kruste erkannt / Fehlalarm %</th><th>Oberfläche %</th></tr>`+
 exps.map(e=>{const rs=A.filter(r=>(r.experiment||"baseline")===e);const sf=rs.filter(r=>r.obs_surface&&r.mod_surface);const pw=det(rs,"pwl"),cr=det(rs,"crust");
  return`<tr><td>${e}</td><td>${rs.length}</td><td>${fmt(mean(rs.map(r=>r.hs_err==null?null:Math.abs(r.hs_err))))}</td><td>${fmt(mean(rs.map(r=>r.top_grain_sim)),3)}</td><td>${fmt(mean(rs.map(r=>r.top_grain_sim_base)),3)}</td><td>${fmt(mean(rs.map(r=>r.dtw_grain_sim)),3)}</td><td>${fmt(mean(rs.map(r=>r.grain_sim)),3)}</td><td>${fmt(mean(rs.map(r=>r.grain_sim_base)),3)}</td><td>${fmt(mean(rs.map(r=>r.hard_bias)),2)}</td><td>${fmt(mean(rs.map(r=>r.top_hard_bias)),2)}</td><td>${fmt(mean(rs.map(r=>r.rho_layer_bias)),0)}</td><td>${fmt(pw[0],0)} / ${fmt(pw[1],0)}</td><td>${fmt(cr[0],0)} / ${fmt(cr[1],0)}</td><td>${sf.length?fmt(100*sf.filter(r=>r.obs_surface===r.mod_surface).length/sf.length,0):"–"}</td></tr>`}).join("")}
function render(){const R=rows();try{localStorage.setItem("hc-filter",JSON.stringify({fExp:$("fExp").value,fSeason:$("fSeason").value,fTile:$("fTile").value,fFlat:$("fFlat").value,fZone:$("fZone").value}))}catch(e){}
 kpis(R);scatter(R);grainLine(R);biasBars("cHsElev",R,"hs_err","cm",1);biasBars("cHardElev",R,"hard_bias","Stufen",2);detect(R);confusion(R);
 grainConf(R);expTable();table("tTile",R,r=>String(r.tile),"Subregion",k=>tileName(+k));table("tMonth",R,r=>r.month||"–","Monat")}
["fExp","fSeason","fTile","fFlat","fZone"].forEach(id=>$(id).addEventListener("change",render));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",render);
render();control();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--stats", nargs="*", default=[])
    ap.add_argument("--tiles")
    ap.add_argument("--model-ref", default="")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
