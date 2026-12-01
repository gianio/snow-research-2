"""Antrieb nur aus ICON-D2 (2 km), auch wo ICON-CH1/CH2 vorhanden wären."""
EDITS = [(
    "variant_a/config.py",
    '''FORCING_MODELS = ("meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_d2")''',
    '''FORCING_MODELS = ("icon_d2",)''',
)]
