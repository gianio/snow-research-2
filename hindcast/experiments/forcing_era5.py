"""Antrieb nur aus dem ERA5-Archiv (25 km): keine ICON-Modelle, nur der Rückfall.
(Das Höhenprofil der Temperatur kommt weiterhin aus ICON seamless.)"""
EDITS = [(
    "variant_a/config.py",
    '''FORCING_MODELS = ("meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_d2")''',
    '''FORCING_MODELS = ()''',
)]
