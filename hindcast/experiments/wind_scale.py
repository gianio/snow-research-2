"""10-m-Wind für SNOWPACK skalieren (Teil C, Punkt 3).

B (37 SwissMetNet-Stationen >= 1500 m): ICON-Wind / gemessen = 0.75, auf Gipfeln 0.68, bei mehr als
10 m/s 0.58. Zu schwacher Wind heisst in SNOWPACK: zu wenig turbulenter Wärmeaustausch (kalte
Oberfläche bei Windstille), zu lockerer Neuschnee, keine Winderosion. Faktor wind (Standard 1.0)
auf den Wind im SMET; mit Höhe wächst er bis wind_top (bei 3000 m), unter 1500 m bleibt er wind."""


def edits(params):
    f = float(params.get("wind", 1.0))
    top = float(params.get("wind_top", f))
    return [("variant_a/forcing.py",
             "{max(0.2,vw or 0.2):.2f}",
             "{max(0.2,(vw or 0.2)*(%.3f + (%.3f - %.3f) * min(1.0, max(0.0, (elev - 1500.0) / 1500.0)))):.2f}"
             % (f, top, f))]
