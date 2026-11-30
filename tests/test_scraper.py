"""Offline-Tests mit MockTransport - es geht kein Request an gipfelbuch.ch."""
import os, sys, sqlite3
import httpx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gipfelbuch_scraper as g

OVERVIEW = '<input name="dvf_csrf_token" value="tok123">'
DETAIL = """<html><title>Piz Test 28.11.2026</title><body>
<div class="quickinfo-bar">
 <div><svg><use xlink:href="#schnee"/></svg><span>Oben: Pulver<br>Unten: Bruchharsch</span></div>
 <div><svg><use xlink:href="#smiley4"/></svg><span>gut</span></div>
</div>
<div class="label-group vertical"><label>Verhältnis-Beschreibung</label><div>30 cm Pulver</div></div>
</body></html>"""

def item(i, datum):
    return {"id": i, "ident": f"{i}-skitour-x", "datum": datum, "type": "Skitour",
            "point_name": "Piz Test (3000m)", "region": "CH - Graubünden"}

def make_handler(pages, calls, fail_first_429=False):
    state = {"429": fail_first_429}
    def h(req):
        calls.append((req.method, req.url.path))
        if req.url.path == "/verhaeltnisse/uebersicht":
            return httpx.Response(200, text=OVERVIEW)
        if req.url.path == "/conditions/list":
            if state["429"]:
                state["429"] = False
                return httpx.Response(429, headers={"Retry-After": "7"})
            body = dict(x.split("=") for x in req.content.decode().split("&"))
            off = int(body["filter_conditions_offset"])
            assert body["src_conditions_type"] == "1"
            return httpx.Response(200, json={"items": pages.get(off, []), "meta": {"total": 999}})
        if req.url.path.startswith("/verhaeltnisse/"):
            return httpx.Response(200, text=DETAIL)
        return httpx.Response(404)
    return h

def test_since_backfill_and_details(tmp_path):
    P = g.PAGE
    pages = {0: [item(10, "28.11.2026"), item(9, "01.06.2025")],
             P: [item(8, "01.01.2025"), item(7, "01.10.2024")],
             2 * P: [item(6, "01.01.2023")]}
    calls, sleeps = [], []
    db = str(tmp_path / "t.db")
    g.run(db, since="2024-11-01", transport=httpx.MockTransport(make_handler(pages, calls, True)),
          sleep=sleeps.append)
    con = sqlite3.connect(db)
    ids = sorted(r[0] for r in con.execute("SELECT id FROM reports"))
    assert ids == [7, 8, 9, 10]                       # Seite 3 nicht mehr geholt
    assert 7 in sleeps                                # Retry-After respektiert
    row = con.execute("SELECT schnee_oben, schnee_unten, bewertung_n, beschreibung, details_fetched "
                      "FROM reports WHERE id=10").fetchone()
    assert row == ("Pulver", "Bruchharsch", 4, "30 cm Pulver", 1)
    # id 7 ist älter als since -> keine Detailseite
    assert con.execute("SELECT details_fetched FROM reports WHERE id=7").fetchone()[0] == 0

def test_budget_stops_cleanly_and_resumes(tmp_path):
    pages = {0: [item(i, "28.11.2026") for i in range(20, 10, -1)]}
    calls = []
    db = str(tmp_path / "t.db")
    t = httpx.MockTransport(make_handler(pages, calls))
    g.run(db, max_requests=5, transport=t, sleep=lambda s: None)
    assert len(calls) == 5
    con = sqlite3.connect(db)
    open1 = con.execute("SELECT COUNT(*) FROM reports WHERE details_fetched=0").fetchone()[0]
    assert open1 == 8   # 1 Session + 2 Listenseiten + 2 Details
    g.run(db, details_only=True, transport=t, sleep=lambda s: None)
    assert con.execute("SELECT COUNT(*) FROM reports WHERE details_fetched=0").fetchone()[0] == 0

def test_min_delay_between_requests():
    t = [0.0]
    slept = []
    def sleep(s): slept.append(s); t[0] += s
    c = httpx.Client(base_url="https://x", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    rl = g.RateLimiter(c, delay=2.0, sleep=sleep, clock=lambda: t[0])
    for _ in range(3):
        rl.request("GET", "/")
    assert slept == [2.0, 2.0]

def test_transport_error_is_retried():
    n = {"i": 0}
    def h(req):
        n["i"] += 1
        if n["i"] == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200)
    slept = []
    c = httpx.Client(base_url="https://x", transport=httpx.MockTransport(h))
    rl = g.RateLimiter(c, delay=4, sleep=slept.append, clock=lambda: 0.0)
    assert rl.request("GET", "/").status_code == 200
    assert slept == [4.0]        # erster Fehler: nur kurzer Neuversuch, kein 60-s-Backoff

def test_start_offset(tmp_path):
    P = g.PAGE
    pages = {0: [item(10, "28.11.2026")], P: [item(9, "01.06.2025")], 2 * P: [item(8, "01.01.2024")]}
    calls = []
    db = str(tmp_path / "t.db")
    g.run(db, since="2024-11-01", start_offset=P, details=False,
          transport=httpx.MockTransport(make_handler(pages, calls)), sleep=lambda s: None)
    ids = sorted(r[0] for r in sqlite3.connect(db).execute("SELECT id FROM reports"))
    assert ids == [8, 9]

def test_empty_detail_page_stays_open_and_stops(tmp_path):
    pages = {0: [item(i, "28.11.2026") for i in range(30, 25, -1)]}
    calls = []
    base = make_handler(pages, calls)
    def h(req):
        if req.url.path.startswith("/verhaeltnisse/") and req.url.path != "/verhaeltnisse/uebersicht":
            calls.append((req.method, req.url.path))
            return httpx.Response(200, text="<html><title>Bitte warten</title><body></body></html>")
        return base(req)
    db = str(tmp_path / "t.db")
    g.run(db, transport=httpx.MockTransport(h), sleep=lambda s: None)
    con = sqlite3.connect(db)
    # nichts darf als geholt gelten; nach 3 leeren Seiten wird abgebrochen
    assert con.execute("SELECT COUNT(*) FROM reports WHERE details_fetched=0").fetchone()[0] == 5
    assert sum(1 for m, p in calls if p.startswith("/verhaeltnisse/") and "uebersicht" not in p) == 3

def test_reset_empty_details(tmp_path):
    db = str(tmp_path / "t.db")
    con = g.init_db(db)
    con.execute("INSERT INTO reports (id, details_fetched) VALUES (1, 1)")
    con.execute("INSERT INTO reports (id, details_fetched, beschreibung) VALUES (2, 1, 'Pulver')")
    con.commit()
    assert g.reset_empty_details(db) == 1
    assert con.execute("SELECT id FROM reports WHERE details_fetched=0").fetchall() == [(1,)]

LOGINFORM = """<form id="loginform" action="/meta/login" method="POST">
<input type="hidden" name="dvf_csrf_token" value="ltok"><input type="text" name="email_login">
<input type="password" name="password_login"><input type="button" name="anmelden" value="Anmelden">
<input type="hidden" name="dvForm_subm" value="1"></form>"""

def login_handler(pages, calls, good_pw="geheim"):
    base = make_handler(pages, calls)
    state = {"in": False}
    def h(req):
        if req.url.path == "/meta/login":
            body = req.content.decode()
            calls.append(("LOGIN", body))
            if "email_login" not in body:
                return httpx.Response(200, text=LOGINFORM)
            ok = f"password_login={good_pw}" in body and "dvf_csrf_token=ltok" in body
            state["in"] = ok
            return httpx.Response(200, text="META OK" if ok else LOGINFORM)
        if req.url.path.startswith("/verhaeltnisse/") and "uebersicht" not in req.url.path:
            calls.append(("GET", req.url.path))
            return httpx.Response(200, text=DETAIL if state["in"] else "<title>Login</title>")
        return base(req)
    return h

def test_login_then_details(tmp_path):
    pages = {0: [item(i, "28.11.2026") for i in range(40, 30, -1)]}
    calls = []
    db = str(tmp_path / "t.db")
    g.run(db, transport=httpx.MockTransport(login_handler(pages, calls)), sleep=lambda s: None,
          credentials=("a@b.ch", "geheim"))
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM reports WHERE details_fetched=1").fetchone()[0] == 10
    assert any(c[0] == "LOGIN" and "email_login=a%40b.ch" in c[1] for c in calls)

def test_wrong_password_fetches_nothing(tmp_path):
    pages = {0: [item(i, "28.11.2026") for i in range(40, 30, -1)]}
    calls = []
    db = str(tmp_path / "t.db")
    g.run(db, transport=httpx.MockTransport(login_handler(pages, calls)), sleep=lambda s: None,
          credentials=("a@b.ch", "falsch"))
    assert not any(c[0] == "GET" for c in calls)     # keine Detailseite ohne Login
