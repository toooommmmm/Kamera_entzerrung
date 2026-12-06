"""Reduzierte Version von auswertung/bahnen_einfach.png für Präsentationen (englisch, ohne Titel).

  python praesentation_bahnen.py   -> auswertung/bahnen_einfach_praesentation.png

Gleicher Fit wie `python strahl.py fit` (Modell E0, Standardeinstellungen).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import daten
import einfach
import modell
import strahl

HIER = os.path.dirname(os.path.abspath(__file__))


def main():
    referenzen = daten.lade_referenzen(os.path.join(HIER, "referenzen.csv"))
    messungen = daten.lade_messungen(os.path.join(HIER, "messungen.csv"))
    clips, _ = modell.sammle_clips(os.path.join(HIER, "punkte"), referenzen, messungen, 3.0, 0.0, 0.10, 0.25)
    m, zeilen, _ = einfach.fit_einfach(clips, 2, -1, duese_masse=(strahl.DUESE_L, strahl.DUESE_H),
                                       mit_video_aufprall=True, mit_log_aufprall=False)

    gruppen = modell.winkel_gruppen(clips)
    th_min, th_max = min(gruppen), max(gruppen)
    norm = plt.Normalize(th_min, th_max)
    cmap = plt.cm.viridis

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for c in clips:
        f = cmap(norm(c["theta"]))
        pts = [z for z in zeilen if z["clip"] == c["clip"] and z["art"] in ("duese", "strahl")]
        if pts:
            ax.plot([p["x"] for p in pts], [p["z"] for p in pts], "o", ms=4, color=f)
        video = [p for p in c["punkte"] if p["typ"] == "aufprall"]
        if video:
            ax.plot([video[0]["x"]], [video[0]["z"]], "v", ms=7, color=f, mec="k", mew=0.5)

    for th in gruppen:
        f = cmap(norm(th))
        xl, _ = m.aufprall(th)
        x0 = m.x_start(th) if hasattr(m, "x_start") else 0.0
        xs = np.linspace(x0, xl, 200)
        zs, ss = m.z(xs, th), m.sigma_z(xs, th)
        ax.plot(xs, zs, "-", color=f, lw=1.5)
        ax.fill_between(xs, zs - ss, zs + ss, color=f, alpha=0.2, lw=0)

    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Horizontal distance x [m]", fontsize=12)
    ax.set_ylabel("Height above ground z [m]", fontsize=12)
    ax.grid(alpha=0.3)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, pad=0.02)
    cb.set_label("Nozzle angle θ [°]", fontsize=12)

    grau = "0.4"
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=5, color=grau, label="Measured jet points"),
        Line2D([], [], ls="", marker="v", ms=7, color=grau, mec="k", mew=0.5, label="Measured impact"),
        Line2D([], [], color=grau, lw=1.5, label="Model fit"),
        Patch(color=grau, alpha=0.3, lw=0, label="±1σ uncertainty"),
    ], fontsize=10, loc="lower left")

    fig.tight_layout()
    pfad = os.path.join(HIER, "auswertung", "bahnen_einfach_praesentation.png")
    fig.savefig(pfad, dpi=200)
    print("Gespeichert:", pfad)


if __name__ == "__main__":
    main()
