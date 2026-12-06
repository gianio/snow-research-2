#!/usr/bin/env python3
"""Inkrementeller Scraper für gipfelbuch.ch/verhaeltnisse - standardmässig nur Skitouren.

Ablauf:
  1. GET /verhaeltnisse/uebersicht  -> Session-Cookie + CSRF-Token (dvf_csrf_token)
  2. POST /conditions/list          -> JSON mit Metadaten (Filter Routenart = Skitour)
  3. Upsert in SQLite (Primary Key = Bericht-ID); stoppt, sobald eine ganze Seite
     nur noch bekannte IDs enthält (oder älter als --since ist).
  4. Für neue Berichte die Detailseite holen: Schnee oben/unten, Gruppe, Bewertung,
     Lawinen-Einschätzung und Volltext (steht nicht in der Liste).

Drosselung (alles über den RateLimiter, für Liste UND Detailseiten):
  - fester Mindestabstand zwischen zwei Requests (--delay, Default 4 s)
  - immer nur ein Request gleichzeitig
  - bei 429/503: Retry-After respektieren, sonst exponentiell warten (60 s, 120 s, ...)
  - harte Budgets pro Lauf: --max-requests und --max-minutes; danach sauber beenden.
    Der nächste Lauf macht dort weiter (details_fetched=0 bleibt offen).

Aufruf:
  python gipfelbuch_scraper.py                                   # täglicher Lauf
  python gipfelbuch_scraper.py --since 2024-11-01                # Backfill bis Datum
  python gipfelbuch_scraper.py --since 2024-11-01 --no-details   # nur Liste (schnell)
  python gipfelbuch_scraper.py --details-only --max-minutes 300  # offene Details abarbeiten
  python gipfelbuch_scraper.py --export out.jsonl
  python gipfelbuch_scraper.py --type 0                          # alle Routenarten

Kontakt für den User-Agent: Umgebungsvariable GIPFELBUCH_CONTACT (z. B. deine Mail).

Routenart-Werte: 0 alle, 1 Skitour, 2 Schneeschuhtour, 4 Eisklettern, 20 Freeride,
3 Klettertour, 9 Klettersteig, 5 Wanderung, 8 Hochtour, 11 Bike, 12 Canyoning, 99 Anderer.
"""
import argparse
import html
import json
import os
import re
import sqlite3
import sys
import time

import httpx
from bs4 import BeautifulSoup

BASE = "https://www.gipfelbuch.ch"
CONTACT = os.environ.get("GIPFELBUCH_CONTACT", "").strip()
UA = f"snow-mapper-research/1.1 (+https://github.com/gianio/snow-research-2; {CONTACT or 'kontakt via github'})"
PAGE = 66          # so viel lädt der Button pro Klick
DELAY = 4.0        # Sekunden zwischen Requests (Mindestabstand)
TYPE_SKITOUR = "1"

COLUMNS = {
    "ident": "TEXT", "url": "TEXT",
    "datum_raw": "TEXT", "datum": "TEXT",
    "typ": "TEXT", "ist_skitour": "INTEGER",
    "land": "TEXT", "region": "TEXT", "region_group": "TEXT",
    "gipfel": "TEXT", "hoehe_m": "INTEGER", "route": "TEXT",
    "autor": "TEXT", "quick": "INTEGER", "quick_name": "TEXT",
    "has_gps": "INTEGER", "has_image": "INTEGER", "preview_image": "TEXT",
    "preview_text": "TEXT",
    # aus der quickinfo-bar der Detailseite
    "schnee_oben": "TEXT", "schnee_unten": "TEXT",
    "gruppe": "TEXT", "personen_auf_route": "TEXT", "ziel": "TEXT",
    "bewertung_n": "INTEGER", "bewertung_text": "TEXT",
    "lawinen": "TEXT", "quick_extra": "TEXT",
    # Freitext
    "beschreibung": "TEXT", "ausblick": "TEXT", "besonderes": "TEXT",
    # 0 = offen, 1 = geholt, -1 = Seite existiert nicht mehr (404/410)
    "details_fetched": "INTEGER DEFAULT 0",
    "scraped_at": "TEXT DEFAULT CURRENT_TIMESTAMP",
}


class BudgetExhausted(Exception):
    """Request- oder Zeitbudget des Laufs aufgebraucht -> sauber beenden."""


class ServerSaysStop(Exception):
    """Server bremst dauerhaft (wiederholt 429/503) -> Lauf abbrechen."""


class RateLimiter:
    """Ein Request zur Zeit, fester Mindestabstand, Backoff, Budgets."""

    def __init__(self, client, delay=DELAY, max_requests=None, max_minutes=None,
                 max_retries=5, sleep=time.sleep, clock=time.monotonic):
        self.c = client
        self.delay = delay
        self.max_requests = max_requests
        self.deadline = clock() + max_minutes * 60 if max_minutes else None
        self.max_retries = max_retries
        self.sleep, self.clock = sleep, clock
        self.count = 0
        self._last = None
        self.on_forbidden = None   # Callback, z. B. CSRF-Token erneuern

    def _check_budget(self):
        if self.max_requests is not None and self.count >= self.max_requests:
            raise BudgetExhausted(f"max-requests ({self.max_requests}) erreicht")
        if self.deadline is not None and self.clock() >= self.deadline:
            raise BudgetExhausted("max-minutes erreicht")

    def _wait_turn(self):
        if self._last is not None:
            gap = self.delay - (self.clock() - self._last)
            if gap > 0:
                self.sleep(gap)

    def request(self, method, url, ok=(200,), **kw):
        refreshed = False
        for attempt in range(self.max_retries + 1):
            self._check_budget()
            self._wait_turn()
            try:
                r = self.c.request(method, url, **kw)
            except httpx.TransportError as e:   # Verbindung abgebrochen, Timeout, DNS ...
                self._last = self.clock()
                self.count += 1
                # erster Fehler: kurz neu versuchen (oft nur tote Verbindung), danach Backoff
                # (der normale Mindestabstand kommt durch _wait_turn ohnehin dazu)
                wait = 0 if attempt == 0 else 60 * 2 ** (attempt - 1)
                print(f"  Verbindungsfehler ({type(e).__name__}), "
                      f"{'neuer Versuch' if not wait else f'warte {wait}s'}", file=sys.stderr)
                if wait:
                    self.sleep(wait)
                continue
            self._last = self.clock()
            self.count += 1
            if r.status_code in (429, 503):
                ra = r.headers.get("Retry-After", "")
                wait = int(ra) if ra.isdigit() else 60 * 2 ** attempt
                print(f"  {r.status_code} vom Server, warte {wait}s", file=sys.stderr)
                self.sleep(wait)
                continue
            if r.status_code == 403 and self.on_forbidden and not refreshed:
                print("  403 - erneuere Session/CSRF-Token", file=sys.stderr)
                kw = self.on_forbidden(kw)
                refreshed = True
                continue
            if r.status_code in ok:
                return r
            r.raise_for_status()
            return r
        raise ServerSaysStop("Server bremst dauerhaft (429/503/Verbindungsabbrüche) - Lauf abgebrochen, später neu starten")


def init_db(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY)")
    have = {r[1] for r in db.execute("PRAGMA table_info(reports)")}
    for name, typ in COLUMNS.items():          # fügt fehlende Spalten hinzu (Migration)
        if name not in have:
            db.execute(f"ALTER TABLE reports ADD COLUMN {name} {typ}")
    db.commit()
    return db


def make_client(transport=None):
    return httpx.Client(
        base_url=BASE, headers={"User-Agent": UA}, timeout=30,
        follow_redirects=True, transport=transport,
        # Keine Keep-Alive-Verbindungen: der Server schliesst offene Verbindungen nach
        # wenigen Sekunden; bei 4 s Abstand träfe sonst jeder Request eine tote Verbindung.
        limits=httpx.Limits(max_keepalive_connections=0),
    )


def init_session(rl):
    """Holt Cookie + CSRF-Token von der Übersichtsseite."""
    r = rl.request("GET", "/verhaeltnisse/uebersicht")
    s = BeautifulSoup(r.text, "html.parser")
    tok = s.select_one("input[name=dvf_csrf_token]")
    if not tok:
        raise RuntimeError("CSRF-Token nicht gefunden - Seitenstruktur geändert?")
    return tok["value"]


class LoginFailed(Exception):
    """Anmeldung abgelehnt (falsche Daten oder Formular geändert)."""


def login(rl, email, password):
    """Meldet die Session mit dem eigenen gipfelbuch-Konto an (wie das Login-Fenster der Seite).
    Die Cookies bleiben im Client, alle folgenden Requests laufen angemeldet."""
    r = rl.request("POST", "/meta/login", data={"var1": "", "var2": "", "var3": "", "var4": ""},
                   headers={"X-Requested-With": "XMLHttpRequest"})
    s = BeautifulSoup(r.text, "html.parser")
    form = s.select_one("form#loginform")
    if not form:
        raise LoginFailed("Login-Formular nicht gefunden - Seitenstruktur geändert?")
    data = {}
    for i in form.find_all("input"):
        k = i.get("name")
        if not k or i.get("type") == "button":
            continue
        v = email if k == "email_login" else password if k == "password_login" else (i.get("value") or "")
        data.setdefault(k, []).append(v)           # mehrfache Felder (dvForm_mandatory[])
    data = {k: v[0] if len(v) == 1 else v for k, v in data.items()}
    r = rl.request("POST", "/meta/login", data=data, headers={"X-Requested-With": "XMLHttpRequest"})
    if r.text.strip() == "META OK" or "META REDIRECT" in r.text:
        print("  angemeldet", file=sys.stderr)
        return True
    if os.environ.get("GIPFELBUCH_DEBUG"):
        # Nur Status und Anfang der Antwort, Passwort wird nie ausgegeben
        print(f"  [debug] HTTP {getattr(r, 'status_code', '?')}, Antwort: {r.text[:400]!r}",
              file=sys.stderr)
    raise LoginFailed("Anmeldung abgelehnt - E-Mail/Passwort prüfen")


def fetch_page(rl, token, offset, type_id=TYPE_SKITOUR, region_id="0", limit=PAGE):
    data = {
        "dvf_csrf_token": token,
        "src_conditions": "",
        "src_conditions_region": str(region_id),
        "src_conditions_type": str(type_id),
        "filter_conditions_limit": str(limit),
        "filter_conditions_offset": str(offset),
        "dvForm_subm": "1",
        "conditions-offset": "0",
    }
    r = rl.request("POST", "/conditions/list", data=data,
                   headers={"X-Requested-With": "XMLHttpRequest"})
    j = r.json()
    items = [i for i in j["items"] if "id" in i]   # "keine Einträge"-Platzhalter ausfiltern
    return items, j.get("meta", {}).get("total")


def parse_date(text):
    d = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", text or "")
    if d:
        return f"{d.group(3)}-{d.group(2)}-{d.group(1)}"
    iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", text or "")
    return f"{iso.group(1)}-{iso.group(2)}-{iso.group(3)}" if iso else None


def norm_item(it):
    name = html.unescape(it.get("point_name") or it.get("mainpoint") or "")
    m = re.match(r"(.+?)\s*\((\d+)\s*m\)\s*$", name)
    gipfel, hoehe = (m.group(1).strip(), int(m.group(2))) if m else (name, None)
    region = it.get("region") or ""
    land = region.split(" - ")[0].strip() if " - " in region else None
    datum_raw = str(it.get("datum") or "")
    typ = it.get("type")
    return {
        "id": int(it["id"]), "ident": it.get("ident"),
        "url": f"{BASE}/verhaeltnisse/{it.get('ident')}",
        "datum_raw": datum_raw, "datum": parse_date(datum_raw),
        "typ": typ, "ist_skitour": int(typ == "Skitour"),
        "land": land, "region": region, "region_group": it.get("region_group"),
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


def _icon_id(div):
    use = div.find("use")
    if not use:
        return None
    href = use.get("xlink:href") or use.get("href") or ""
    return href.split("#")[-1] or None


def parse_quickinfo(soup):
    """Liest die Icon-Leiste. Jedes Feld wird über die ID seines SVG-Icons erkannt."""
    out = {"schnee_oben": None, "schnee_unten": None, "gruppe": None,
           "personen_auf_route": None, "ziel": None, "bewertung_n": None,
           "bewertung_text": None, "lawinen": None}
    extra = {}
    bar = soup.select_one(".quickinfo-bar")
    if not bar:
        return out, extra
    for div in bar.find_all("div", recursive=False):
        icon = _icon_id(div)
        span = div.find("span")
        lines = span.get_text("\n", strip=True).split("\n") if span else []
        txt = " ".join(lines) if span else None
        if icon == "schnee":
            joined = " | ".join(lines)
            mo = re.search(r"Oben:\s*([^|]+)", joined)
            mu = re.search(r"Unten:\s*([^|]+)", joined)
            out["schnee_oben"] = mo.group(1).strip() if mo else None
            out["schnee_unten"] = mu.group(1).strip() if mu else None
            if not (mo or mu):
                extra["schnee"] = txt
        elif icon == "gruppe":
            out["gruppe"] = txt
        elif icon == "personenroute":
            out["personen_auf_route"] = txt
        elif icon == "ziel-erreicht":
            out["ziel"] = txt
        elif icon == "lawinen":
            out["lawinen"] = txt
        elif icon and icon.startswith("smiley"):
            n = re.sub(r"\D", "", icon)
            out["bewertung_n"] = int(n) if n else None
            out["bewertung_text"] = txt
        else:
            extra[icon or "unbekannt"] = txt   # nichts verlieren, falls neue Icons auftauchen
    return out, extra


def parse_detail(html_text):
    s = BeautifulSoup(html_text, "html.parser")
    fields = {}
    for g in s.select("div.label-group.vertical"):
        lab = g.find("label")
        if not lab:
            continue
        key = lab.get_text(strip=True)
        sib = lab.find_next_sibling()
        fields[key] = (sib.get_text("\n", strip=True) if sib else
                       g.get_text("\n", strip=True).replace(key, "", 1).strip())
    quick, extra = parse_quickinfo(s)
    title = s.title.get_text() if s.title else ""
    # Echte Berichtsseite? (Sperr-/Fehlerseiten kommen teils mit HTTP 200 ohne Inhalt)
    valid = bool(s.select_one(".quickinfo-bar") or fields or "Verhältnisse" in title)
    return {
        "_valid": valid,
        **quick,
        "quick_extra": json.dumps(extra, ensure_ascii=False) if extra else None,
        "beschreibung": fields.get("Verhältnis-Beschreibung"),
        "ausblick": fields.get("Ausblick"),
        "besonderes": fields.get("Besonderes/Persönliches"),
        "_datum_title": parse_date(title),
    }


def fetch_details(rl, db, since=None, max_details=None, relogin=None):
    """Holt offene Detailseiten (neueste zuerst). Bricht bei Budget-Ende sauber ab.
    `relogin`: Funktion, die neu anmeldet (einmal versucht, wenn eine leere Seite kommt)."""
    q = "SELECT id, url FROM reports WHERE details_fetched=0"
    args = []
    if since:
        q += " AND (datum IS NULL OR datum >= ?)"
        args.append(since)
    q += " ORDER BY id DESC"
    if max_details:
        q += f" LIMIT {int(max_details)}"
    done, invalid_streak = 0, 0
    for rid, url in db.execute(q, args).fetchall():
        r = rl.request("GET", url.replace(BASE, ""), ok=(200, 404, 410))
        if r.status_code == 200:
            d = parse_detail(r.text)
            if not d.pop("_valid"):
                # keine Berichtsseite (Sperrseite o. ä.): offen lassen, nach 3x in Folge abbrechen
                invalid_streak += 1
                print(f"  Detailseite {rid} ohne Berichtsinhalt (bleibt offen)", file=sys.stderr)
                if relogin and invalid_streak == 1:
                    print("  Session evtl. abgelaufen - melde neu an", file=sys.stderr)
                    relogin()
                    relogin = None          # nur einmal pro Lauf
                if invalid_streak >= 3:
                    raise ServerSaysStop("3 Detailseiten in Folge ohne Inhalt - vermutlich gesperrt, "
                                         "Lauf abgebrochen, später mit --details-only fortsetzen")
                continue
            invalid_streak = 0
            datum_title = d.pop("_datum_title")
            cols = list(d.keys())
            db.execute(
                f"UPDATE reports SET {','.join(c_+'=?' for c_ in cols)}, details_fetched=1, "
                f"datum=COALESCE(datum, ?) WHERE id=?",
                [d[k] for k in cols] + [datum_title, rid])
        else:
            db.execute("UPDATE reports SET details_fetched=-1 WHERE id=?", (rid,))
        db.commit()
        done += 1
        if done % 100 == 0:
            print(f"  {done} Detailseiten geholt ({rl.count} Requests)", file=sys.stderr)
    return done


def crawl_list(rl, db, token, since=None, max_pages=50, type_id=TYPE_SKITOUR, start_offset=0):
    known = {r[0] for r in db.execute("SELECT id FROM reports")}
    offset, new_total = start_offset, 0
    for _ in range(max_pages):
        items, total = fetch_page(rl, token, offset, type_id)
        if not items:
            break
        rows = [norm_item(i) for i in items]
        fresh = [r for r in rows if r["id"] not in known]
        upsert(db, rows)          # Upsert: nachträgliche Änderungen werden übernommen
        known.update(r["id"] for r in rows)
        new_total += len(fresh)
        oldest = min((r["datum"] for r in rows if r["datum"]), default=None)
        print(f"offset {offset}: {len(rows)} Berichte, {len(fresh)} neu, "
              f"ältester {oldest} (total online: {total})", file=sys.stderr)
        offset += PAGE
        if since:
            if oldest and oldest < since:
                break             # Stichtag erreicht
        elif not fresh:
            break                 # ganze Seite schon bekannt -> fertig
    return new_total


def run(db_path, details=True, since=None, max_pages=None, type_id=TYPE_SKITOUR,
        delay=DELAY, max_requests=None, max_minutes=None, max_details=None,
        details_only=False, start_offset=0, transport=None, sleep=time.sleep, credentials=None):
    if max_pages is None:
        max_pages = 2000 if since else 50   # Backfill braucht viele Seiten
    db = init_db(db_path)
    rl = RateLimiter(make_client(transport), delay=delay, max_requests=max_requests,
                     max_minutes=max_minutes, sleep=sleep)
    new_total, n_details, status = 0, 0, "fertig"
    relogin = None
    try:
        if credentials and (details or details_only):
            login(rl, *credentials)
            relogin = lambda: login(rl, *credentials)
        if not details_only:
            token = init_session(rl)

            def refresh(kw):
                if "data" in kw:
                    kw["data"]["dvf_csrf_token"] = init_session(rl)
                return kw
            rl.on_forbidden = refresh
            new_total = crawl_list(rl, db, token, since, max_pages, type_id, start_offset)
        if details or details_only:
            n_details = fetch_details(rl, db, since, max_details, relogin)
    except LoginFailed as e:
        status = f"Login fehlgeschlagen ({e})"
    except BudgetExhausted as e:
        status = f"Budget erreicht ({e}) - nächster Lauf macht weiter"
    except ServerSaysStop as e:
        status = str(e)
    open_ = db.execute("SELECT COUNT(*) FROM reports WHERE details_fetched=0").fetchone()[0]
    total = db.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    print(f"{status}: {new_total} neue Berichte, {n_details} Detailseiten, "
          f"{rl.count} Requests | DB: {total} Berichte, {open_} Details offen",
          file=sys.stderr)
    return new_total


def reset_empty_details(db_path):
    """Setzt Berichte, die als geholt markiert sind, aber keinerlei Detailinhalt haben,
    wieder auf offen (Folge von Sperrseiten mit HTTP 200 in älteren Läufen)."""
    db = init_db(db_path)
    n = db.execute(
        "UPDATE reports SET details_fetched=0 WHERE details_fetched=1 AND beschreibung IS NULL "
        "AND gruppe IS NULL AND ziel IS NULL AND bewertung_n IS NULL AND schnee_oben IS NULL "
        "AND schnee_unten IS NULL").rowcount
    db.commit()
    return n


def export_jsonl(db_path, out):
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    with open(out, "w", encoding="utf-8") as f:
        for row in db.execute("SELECT * FROM reports ORDER BY id DESC"):
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="gipfelbuch.db")
    ap.add_argument("--type", default=TYPE_SKITOUR, help="Routenart-ID (1=Skitour, 0=alle)")
    ap.add_argument("--since", help="YYYY-MM-DD: Liste bis zu diesem Datum zurück durchlaufen")
    ap.add_argument("--no-details", action="store_true", help="Detailseiten nicht holen")
    ap.add_argument("--details-only", action="store_true",
                    help="keine Liste, nur offene Detailseiten abarbeiten")
    ap.add_argument("--delay", type=float, default=DELAY,
                    help=f"Mindestabstand zwischen Requests in s (Default {DELAY})")
    ap.add_argument("--max-requests", type=int, help="Request-Budget pro Lauf")
    ap.add_argument("--max-minutes", type=float, help="Zeitbudget pro Lauf")
    ap.add_argument("--max-details", type=int, help="max. Detailseiten pro Lauf")
    ap.add_argument("--max-pages", type=int,
                    help="max. Listenseiten pro Lauf (Default 50, mit --since 2000)")
    ap.add_argument("--start-offset", type=int, default=0,
                    help="Liste ab diesem Offset beginnen (Backfill nach Abbruch fortsetzen)")
    ap.add_argument("--export", help="DB als JSONL exportieren und beenden")
    ap.add_argument("--login", action="store_true",
                    help="mit eigenem Konto anmelden (GIPFELBUCH_EMAIL, Passwort aus "
                         "GIPFELBUCH_PASSWORD oder Abfrage)")
    ap.add_argument("--reset-empty-details", action="store_true",
                    help="als geholt markierte, aber leere Detailseiten wieder auf offen setzen und beenden")
    a = ap.parse_args()
    if a.delay < 1.0:
        sys.exit("--delay unter 1 s ist nicht vorgesehen")
    if (a.details_only or a.reset_empty_details or a.export) and not os.path.exists(a.db):
        sys.exit(f"Datenbank {a.db} nicht gefunden - Pfad mit --db angeben "
                 f"(z. B. --db gipfelbuch.db) oder zuerst die Liste holen")
    if os.path.dirname(a.db):
        os.makedirs(os.path.dirname(a.db), exist_ok=True)
    if a.reset_empty_details:
        print(f"{reset_empty_details(a.db)} Berichte wieder offen", file=sys.stderr)
    elif a.export:
        export_jsonl(a.db, a.export)
    else:
        creds = None
        if a.login:
            import getpass
            email = os.environ.get("GIPFELBUCH_EMAIL") or input("gipfelbuch E-Mail: ").strip()
            pw = os.environ.get("GIPFELBUCH_PASSWORD") or getpass.getpass("gipfelbuch Passwort: ")
            creds = (email, pw)
        run(a.db, details=not a.no_details, since=a.since, max_pages=a.max_pages,
            type_id=a.type, delay=a.delay, max_requests=a.max_requests,
            max_minutes=a.max_minutes, max_details=a.max_details,
            details_only=a.details_only, start_offset=a.start_offset, credentials=creds)
