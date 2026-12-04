"""Shared style for every paper figure (2026-12-03). Importing it applies the rc settings.
Times text (Times New Roman if installed, else TeX Gyre Termes / Nimbus Roman, the metric clones), STIX math, 7 pt,
TrueType fonts embedded (pdf.fonttype 42, as IEEE / RSS PDF checks want). Figures are full text width, TEXTW = 7.16 in.
All figures are written to OUT = <this folder>/figures."""
import glob
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silence the Times New Roman -> Nimbus Roman fallback notes
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "figures")
TEXTW = 7.16                                    # in, two-column text width
DPI = 300

for _f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
    font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Sans"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})

INK, MUTED, GRID = "#222222", "#777777", "#e4e4e4"
# arm colours shared by the pogo and car figures (the user's 2026-12-02 coding): ours red, PPO-based orange, RMA blue, FADA teal
RED, RED2, ORG, ORG2, BLU, TEAL = "#d7301f", "#ef6548", "#e08214", "#f2a93b", "#2f6fd0", "#2a9d8f"
