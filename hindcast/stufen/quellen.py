"""Adapter: jede Quelle -> Liste von schema.Ziel. Koordinaten bleiben im Rechenschritt.

    sf        Secrets SF1..SFn (hindcast/surf_obs.py). Neue Winter = neue Secrets, sonst nichts.
    profil    SLF-Schneeprofile als JSONL (hindcast/sds_profiles.py, Feld `layers`).
    app_typ   App-Meldungen mit Schneeart (Supabase `reports.subtype`, Meldeformular).
    app_zone  App-Zonen und Schnellmeldungen (Parser der App: variant_a/community.py).

App-Meldungen kommen als Export (app_export(), verschlüsselt abgelegt), nie direkt aus der Live-Datenbank
in ein Training: so ist jeder Trainingslauf mit genau denselben Daten wiederholbar.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import schema as S

UTC = timezone.utc
SIDES = ("north", "south", "flat")


def season_of(t: datetime) -> int:
    return t.year if t.month >= 9 else t.year - 1


def _hour(t: datetime) -> datetime:
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    t = t.astimezone(UTC)
    return (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)


def _hid(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ SF
def sf(season: int | None = None):
    import surf_obs as SO
    out = []
    for r in SO.load():
        t = _hour(datetime.fromisoformat(r["t"][:16]))
        if season is not None and season_of(t) != season:
            continue
        for side in SIDES:
            g, gm = S.grob_aus("sf", r.get(side)) if r.get(side) else (None, None)
            if gm is None:
                continue
            out.append(S.Ziel(quelle="sf", id="sf_" + _hid(r["t"], f"{r['lat']:.4f}", f"{r['lon']:.4f}", side),
                              t=t, lat=r["lat"], lon=r["lon"], side=side, grob=g, grob_menge=gm,
                              extra={"obs": r[side]}))
    return out


# ------------------------------------------------------------------ Profile
def profil(path, season: int | None = None):
    out = []
    for line in open(path, encoding="utf-8"):
        p = json.loads(line)
        if not p.get("t") or p.get("lat") is None or p.get("lon") is None:
            continue
        t = _hour(datetime.fromisoformat(p["t"][:16]))
        if season is not None and season_of(t) != season:
            continue
        g, why = S.profil_grob(p.get("layers"), p.get("hs"))
        if g is None:
            continue
        out.append(S.Ziel(quelle="profil", id="pr_" + _hid(p.get("id"), p["t"]), t=t, lat=p["lat"], lon=p["lon"],
                          side=S.side_von(p.get("aspect"), p.get("slope")), grob=g, grob_menge=(g,),
                          extra={"warum": why, "aspect": p.get("aspect"), "slope": p.get("slope"),
                                 "hs": p.get("hs"), "unter": _unter(p.get("layers"))}))
    return out


def _unter(layers):
    """Kurzbeschreibung der obersten 30 cm für die Untergrund-Prüfung: (krustendicke, weich darunter)."""
    L = list(reversed(layers or []))
    crust = soft = 0.0
    i = 0
    while i < len(L) and not S._hard(L[i]) and S._thick(L[i]) + soft < 30:
        soft += S._thick(L[i]); i += 1
    top_soft = soft
    soft = 0.0
    while i < len(L) and S._hard(L[i]):
        crust += S._thick(L[i]); i += 1
    while i < len(L) and (L[i].get("hardness") or 5) <= 2.0 and not S._hard(L[i]):
        soft += S._thick(L[i]); i += 1
    return {"locker_oben": round(top_soft, 1), "kruste": round(crust, 1), "weich_unter_kruste": round(soft, 1)}


# ------------------------------------------------------------------ App
ASPECT_DEG = {"N": 0, "NO": 45, "NE": 45, "O": 90, "E": 90, "SO": 135, "SE": 135, "S": 180,
              "SW": 225, "W": 270, "NW": 315}
APP_SELECT = "id,user_id,location,elevation_m,subtype,primary_categories,condition_data,captured_at,created_at"


def _ts(s):
    if not s:
        return None
    s = re.sub(r"(\.\d{1,6})\d*", r"\1", str(s).replace("Z", "+00:00"))
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _geo(g):
    if isinstance(g, dict):
        c = g.get("coordinates")
        return (float(c[1]), float(c[0])) if c and len(c) >= 2 else None
    m = re.search(r"POINT\s*\(\s*([-\d.eE]+)\s+([-\d.eE]+)", str(g or ""), re.I)
    if m:
        return float(m.group(2)), float(m.group(1))
    try:                                       # (E)WKB wie in der App
        from variant_a.community import parse_geo
        ll = parse_geo(g)
        return (ll[0], ll[1]) if ll else None
    except Exception:                          # noqa: BLE001
        return None


def app_export(url, key, since, until, sess=None):
    """Öffentliche Meldungen [since, until) aus Supabase holen (Rohdaten; nur verschlüsselt ablegen)."""
    import requests
    s = sess or requests.Session()
    rows, off = [], 0
    while True:
        r = s.get(f"{url}/rest/v1/reports", timeout=60, headers={"apikey": key, "Authorization": f"Bearer {key}"},
                  params={"select": APP_SELECT, "and": f"(created_at.gte.{since},created_at.lt.{until})",
                          "order": "created_at.asc", "limit": "1000", "offset": str(off)})
        r.raise_for_status()
        part = r.json()
        rows += part
        if len(part) < 1000:
            return rows
        off += 1000


def app(rows, season: int | None = None):
    """App-Meldungen -> Ziele. Schneeart (subtype) als app_typ, Zonen / Schnellmeldungen als app_zone."""
    out = []
    zone_rows = []
    for r in rows:
        cd = r.get("condition_data") or {}
        if cd.get("demoFit") or cd.get("activity"):
            continue
        t = _ts(r.get("captured_at")) or _ts(r.get("created_at"))
        ll = _geo(r.get("location"))
        if t is None or ll is None:
            continue
        t = _hour(t)
        if season is not None and season_of(t) != season:
            continue
        rid = str(r.get("id"))
        sub = r.get("subtype")
        if sub in S.FEIN:
            asp = ASPECT_DEG.get(str(cd.get("exposition") or cd.get("aspect") or "").upper())
            g, gm = S.grob_aus("app_typ", sub)
            out.append(S.Ziel(quelle="app_typ", id="at_" + _hid(rid), t=t, lat=ll[0], lon=ll[1],
                              side=S.side_von(asp, 30.0 if asp is not None else None), grob=g, grob_menge=gm,
                              fein=sub, holdout=S.holdout_von(rid), extra={"uid_h": _hid(r.get("user_id"))}))
        if cd.get("zones") or cd.get("quick"):
            zone_rows.append(r)
    if zone_rows:
        out += _zonen(zone_rows)
    return out


def _zonen(rows):
    """Zonen / Schnellmeldungen über den Parser der App (gleiche Regeln wie live)."""
    try:
        from variant_a import community as C
    except Exception:                          # noqa: BLE001
        return []
    out = []
    for o in C.observations(rows):
        g, gm = S.grob_aus("app_zone", o.kind)
        if gm is None:
            continue
        t = _hour(o.t)
        out.append(S.Ziel(quelle="app_zone", id="az_" + _hid(o.rid), t=t, lat=o.lat, lon=o.lon,
                          side=S.side_von(o.aspect, o.slope), grob=g, grob_menge=gm,
                          fein=S.fein_aus("app_zone", o.kind), w=float(o.w), holdout=bool(o.holdout),
                          extra={"uid_h": _hid(o.uid)}))
    return out


def lade(quelle: str, season: int | None, pfad=None):
    """Einstieg für kombi.py run: Ziele einer Quelle."""
    if quelle == "sf":
        return sf(season)
    if quelle == "profil":
        return profil(pfad, season)
    if quelle == "app":
        rows = json.loads(Path(pfad).read_text(encoding="utf-8"))
        return app(rows, season)
    raise SystemExit(f"unbekannte Quelle {quelle}")


# ------------------------------------------------------------------ alte Merkmalszeilen
def aus_kombi(row: dict, region: int | None) -> dict:
    """Merkmalszeile aus kombi.py (Lauf vor dem Stufenmodell, nur SF) ins Schema v1 heben."""
    r = dict(row)
    r.setdefault("quelle", "sf")
    if "grob" not in r:
        g, gm = S.grob_aus("sf", r.get("obs"))
        r["grob"], r["grob_menge"] = g, (list(gm) if gm else None)
    r.setdefault("fein", None)
    r.setdefault("w", 1.0)
    r.setdefault("holdout", False)
    if r.get("region") is None and region is not None:
        r["region"] = region
    r.setdefault("schema", S.SCHEMA_VERSION)
    return r
