#!/usr/bin/env python3
"""Inkrementeller Scraper für gipfelbuch.ch/verhaeltnisse.

Ablauf:
  1. GET /verhaeltnisse/uebersicht  -> Session-Cookie + CSRF-Token (dvf_csrf_token)
  2. POST /conditions/list          -> JSON mit Metadaten (limit/offset wie beim Button
                                       "Weitere Resultate anzeigen")
  3. Upsert in SQLite (Primary Key = Bericht-ID); stoppt, sobald eine ganze Seite
     nur noch bekannte IDs enthält.
  4. Optional (--details): Volltext der neuen Berichte von der Detailseite holen.

Aufruf:
  python gipfelbuch_scraper.py --db gipfelbuch.db                # täglicher Lauf
  python gipfelbuch_scraper.py --db gipfelbuch.db --details      # inkl. Volltext
  python gipfelbuch_scraper.py --db gipfelbuch.db --backfill 5000  # ältere Berichte, langsam
  python gipfelbuch_scraper.py --db gipfelbuch.db --export out.jsonl
"""
import argparse
import html
import json
import re
import sqlite3
import sys
import time

import httpx
from bs4 import BeautifulSoup

BASE = "https://www.gipfelbuch.ch"
UA = "snow-mapper-research/1.0 (kontakt: DEINE@MAIL.CH)"  # <- anpassen
PAGE = 66          # so viel lädt der Button pro Klick
DELAY = 1.5        # Sekunden zwischen Requests

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY,
  ident TEXT, url TEXT,
  datum_raw TEXT, datum TEXT,
  typ TEXT, land TEXT, region TEXT, region_group TEXT,
  gipfel TEXT, hoehe_m INTEGER, route TEXT,
  autor TEXT, quick INTEGER, quick_name TEXT,
  has_gps INTEGER, has_image INTEGER, preview_image TEXT,
  preview_text TEXT,
  beschreibung TEXT, ausblick TEXT, besonderes TEXT,
  details_fetched INTEGER DEFAULT 0,
  scraped_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def make_client(transport=None):
    return httpx.Client(
        base_url=BASE, headers={"User-Agent": UA}, timeout=30,
        follow_redirects=True, transport=transport,
    )


def init_session(c):
    """Holt Cookie + CSRF-Token und die Default-Formularfelder der Übersicht."""
    r = c.get("/verhaeltnisse/uebersicht")
    r.raise_for_status()
    s = BeautifulSoup(r.text, "html.parser")
    tok = s.select_one("input[name=dvf_csrf_token]")
    if not tok:
        raise RuntimeError("CSRF-Token nicht gefunden - Seitenstruktur geändert?")
    return tok["value"]


def fetch_page(c, token, offset, limit=PAGE):
    data = {
        "dvf_csrf_token": token,
        "src_conditions": "",
        "src_conditions_region": "0",
        "src_conditions_type": "0",
        "filter_conditions_limit": str(limit),
        "filter_conditions_offset": str(offset),
        "dvForm_subm": "1",
        "conditions-offset": "0",
    }
    r = c.post("/conditions/list", data=data,
               headers={"X-Requested-With": "XMLHttpRequest"})
    r.raise_for_status()
    j = r.json()
    return j["items"], j.get("meta", {}).get("total")


def norm_item(it):
    name = html.unescape(it.get("point_name") or it.get("mainpoint") or "")
    m = re.match(r"(.+?)\s*\((\d+)\s*m\)\s*$", name)
    gipfel, hoehe = (m.group(1).strip(), int(m.group(2))) if m else (name, None)
    region = it.get("region") or ""
    land = region.split(" - ")[0].strip() if " - " in region else None
    datum_raw = str(it.get("datum") or "")
    d = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", datum_raw)
    iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", datum_raw)
    datum = (f"{d.group(3)}-{d.group(2)}-{d.group(1)}" if d
             else f"{iso.group(1)}-{iso.group(2)}-{iso.group(3)}" if iso else None)
    return {
        "id": int(it["id"]), "ident": it.get("ident"),
        "url": f"{BASE}/verhaeltnisse/{it.get('ident')}",
        "datum_raw": datum_raw, "datum": datum,
        "typ": it.get("type"), "land": land, "region": region,
        "region_group": it.get("region_group"),
        "gipfel": gipfel, "hoehe_m": hoehe,
        "route": html.unescape((it.get("routename") or "").strip()) or None,
        "autor": (it.get("autor") or "").strip(),
        "quick": it.get("quick"), "quick_name": it.get("quick_name"),
        "has_gps": int(bool(it.get("hasgps"))),
        "has_image": int(bool(it.get("hasimage"))),
        "preview_image": it.get("preview"),
        "preview_text": html.unescape(it.get("contentpreview") or ""),
    }


def upsert(db, rows):
    cols = list(rows[0].keys())
    sql = (f"INSERT INTO reports ({','.join(cols)}) VALUES ({','.join('?'*len(cols))}) "
           f"ON CONFLICT(id) DO UPDATE SET " +
           ",".join(f"{c}=excluded.{c}" for c in cols if c != "id"))
    db.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
    db.commit()


def parse_detail(html_text):
    s = BeautifulSoup(html_text, "html.parser")
    out = {}
    for g in s.select("div.label-group.vertical"):
        lab = g.find("label")
        if not lab:
            continue
        key = lab.get_text(strip=True)
        sib = lab.find_next_sibling()
        txt = (sib.get_text("\n", strip=True) if sib else
               g.get_text("\n", strip=True).replace(key, "", 1).strip())
        out[key] = txt
    return {
        "beschreibung": out.get("Verhältnis-Beschreibung"),
        "ausblick": out.get("Ausblick"),
        "besonderes": out.get("Besonderes/Persönliches"),
    }


def fetch_details(c, db, limit=None):
    q = "SELECT id, url FROM reports WHERE details_fetched=0 ORDER BY id DESC"
    if limit:
        q += f" LIMIT {int(limit)}"
    for rid, url in db.execute(q).fetchall():
        r = c.get(url.replace(BASE, ""))
        if r.status_code == 200:
            d = parse_detail(r.text)
            db.execute("UPDATE reports SET beschreibung=?, ausblick=?, besonderes=?, "
                       "details_fetched=1 WHERE id=?",
                       (d["beschreibung"], d["ausblick"], d["besonderes"], rid))
            db.commit()
        time.sleep(DELAY)


def run(db_path, details=False, backfill=0, max_pages=50, transport=None, delay=DELAY):
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    c = make_client(transport)
    token = init_session(c)
    known = {r[0] for r in db.execute("SELECT id FROM reports")}
    offset, new_total = 0, 0
    for _ in range(max_pages):
        items, total = fetch_page(c, token, offset)
        if not items:
            break
        rows = [norm_item(i) for i in items]
        fresh = [r for r in rows if r["id"] not in known]
        upsert(db, rows)          # upsert: Änderungen an bestehenden Berichten werden übernommen
        known.update(r["id"] for r in rows)
        new_total += len(fresh)
        print(f"offset {offset}: {len(rows)} Berichte, {len(fresh)} neu (total online: {total})",
              file=sys.stderr)
        offset += PAGE
        if not fresh and not backfill:
            break                 # ganze Seite schon bekannt -> fertig
        if backfill and offset >= backfill:
            break
        time.sleep(delay)
    if details:
        fetch_details(c, db)
    print(f"fertig: {new_total} neue Berichte", file=sys.stderr)
    return new_total


def export_jsonl(db_path, out):
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    with open(out, "w", encoding="utf-8") as f:
        for row in db.execute("SELECT * FROM reports ORDER BY id DESC"):
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="gipfelbuch.db")
    ap.add_argument("--details", action="store_true", help="Volltext der Detailseiten holen")
    ap.add_argument("--backfill", type=int, default=0,
                    help="bis zu diesem Offset auch bekannte Seiten durchlaufen (ältere Berichte)")
    ap.add_argument("--max-pages", type=int, default=50)
    ap.add_argument("--export", help="DB als JSONL exportieren und beenden")
    a = ap.parse_args()
    if a.export:
        export_jsonl(a.db, a.export)
    else:
        run(a.db, a.details, a.backfill, a.max_pages)