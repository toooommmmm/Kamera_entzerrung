"""Präsentationsplot: empirisches Modell E0 gegen einen Wurf mit quadratischem Luftwiderstand.

  python praesentation_vergleich_ballistik.py   -> auswertung/vergleich_ballistik_praesentation.png

Ballistisches Modell (wie der Ballistik-Zweig in zielmodell.py der ROS-Node, aber v0 und k hier
auf ALLEN Schüssen gefittet): Start an der Düse von E0, v(0) = v0 (cos θ, sin θ),
    ẍ = −k|v|vx,  z̈ = −g − k|v|vz      (RK4, dt = 1 ms)
Fit: gewichtete kleinste Quadrate (σ_eff aus dem E0-Fit) über alle Strahl- und Aufprallpunkte.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

import daten
import einfach
import modell
import strahl

HIER = os.path.dirname(os.path.abspath(__file__))
G = 9.81
DT = 1e-3
T_MAX = 4.0
WINKEL_AUSWAHL = (-3, 7, 15, 25)


def bahnen(m, thetas, v0, k):
    """RK4 für alle Winkel gleichzeitig -> x, z mit Form (Schritte, len(thetas))."""
    th = np.radians(np.asarray(thetas, np.float64))
    x, z = (np.asarray(a, np.float64) for a in m.duese(np.degrees(th)))
    vx, vz = v0 * np.cos(th), v0 * np.sin(th)

    def f(vx, vz):
        v = np.hypot(vx, vz)
        return -k * v * vx, -G - k * v * vz

    xs, zs = [x], [z]
    for _ in range(int(T_MAX / DT)):
        a1x, a1z = f(vx, vz)
        b2x, b2z = vx + 0.5 * DT * a1x, vz + 0.5 * DT * a1z
        a2x, a2z = f(b2x, b2z)
        b3x, b3z = vx + 0.5 * DT * a2x, vz + 0.5 * DT * a2z
        a3x, a3z = f(b3x, b3z)
        b4x, b4z = vx + DT * a3x, vz + DT * a3z
        a4x, a4z = f(b4x, b4z)
        x = x + DT / 6 * (vx + 2 * b2x + 2 * b3x + b4x)
        z = z + DT / 6 * (vz + 2 * b2z + 2 * b3z + b4z)
        vx = vx + DT / 6 * (a1x + 2 * a2x + 2 * a3x + a4x)
        vz = vz + DT / 6 * (a1z + 2 * a2z + 2 * a3z + a4z)
        xs.append(x)
        zs.append(z)
        if np.all(z < -0.5):
            break
    return np.array(xs), np.array(zs)


def aufprall_ballistik(x, z):
    """Erster Nulldurchgang von z (absteigend) -> x."""
    i = np.nonzero((z[:-1] >= 0) & (z[1:] < 0))[0]
    if not len(i):
        return np.nan
    i = i[0]
    return x[i] + (x[i + 1] - x[i]) * z[i] / (z[i] - z[i + 1])


def main():
    referenzen = daten.lade_referenzen(os.path.join(HIER, "referenzen.csv"))
    messungen = daten.lade_messungen(os.path.join(HIER, "messungen.csv"))
    clips, _ = modell.sammle_clips(os.path.join(HIER, "punkte"), referenzen, messungen, 3.0, 0.0, 0.10, 0.25)
    m, zeilen, _ = einfach.fit_einfach(clips, 2, -1, duese_masse=(strahl.DUESE_L, strahl.DUESE_H),
                                       mit_video_aufprall=True, mit_log_aufprall=False)

    pts = [z for z in zeilen if z["art"] in ("strahl", "aufprall")]
    px = np.array([p["x"] for p in pts])
    pz = np.array([p["z"] for p in pts])
    pth = np.array([p["theta"] for p in pts])
    ps = np.array([p["sigma_eff"] for p in pts])
    thetas = np.unique(pth)
    spalte = np.searchsorted(thetas, pth)

    def residuen(p):
        X, Z = bahnen(m, thetas, *p)
        zm = np.array([np.interp(px[i], X[:, spalte[i]], Z[:, spalte[i]]) for i in range(len(px))])
        return (zm - pz) / ps

    # Kontrolle gegen zielmodell.py (alte Werte: −3° -> 6.03 m, 25° -> 10.45 m)
    X, Z = bahnen(m, [-3, 25], 19.43009865845326, 0.13499472491142855)
    print("Kontrolle alte v0/k: Aufprall −3° %.2f m, 25° %.2f m" %
          (aufprall_ballistik(X[:, 0], Z[:, 0]), aufprall_ballistik(X[:, 1], Z[:, 1])))

    fit = least_squares(residuen, [19.4, 0.135], bounds=([1.0, 0.0], [60.0, 2.0]), x_scale=[1.0, 0.01])
    v0, k = fit.x
    dof = len(px) - 2
    chi2 = float(fit.fun @ fit.fun) / dof
    J = fit.jac
    cov = np.linalg.inv(J.T @ J) * max(chi2, 1.0)
    chi2_e0 = float(np.mean([(p["residuum"] / p["sigma_eff"]) ** 2 for p in pts]) * len(pts) / (len(pts) - 6))
    print(f"Ballistik auf allen Schüssen: v0 = {v0:.2f} ± {np.sqrt(cov[0, 0]):.2f} m/s, "
          f"k = {k:.4f} ± {np.sqrt(cov[1, 1]):.4f} 1/m, χ²_red = {chi2:.2f}  (E0: χ²_red ≈ {chi2_e0:.2f})")

    # Aufprall-RMS beider Modelle gegen die geklickten Aufprallpunkte
    X, Z = bahnen(m, thetas, v0, k)
    land_bal = {th: aufprall_ballistik(X[:, j], Z[:, j]) for j, th in enumerate(thetas)}
    d_e0, d_bal = [], []
    for c in clips:
        video = [p for p in c["punkte"] if p["typ"] == "aufprall"]
        if video:
            d_e0.append(m.aufprall(c["theta"])[0] - video[0]["x"])
            d_bal.append(land_bal[c["theta"]] - video[0]["x"])
    print(f"Aufprall-RMS gegen Klicks ({len(d_e0)} Schüsse): E0 {np.sqrt(np.mean(np.square(d_e0))) * 100:.0f} cm, "
          f"Ballistik {np.sqrt(np.mean(np.square(d_bal))) * 100:.0f} cm")
    for th in thetas:
        print(f"  θ = {th:5.1f}°: Aufprall E0 {m.aufprall(th)[0]:6.2f} m, Ballistik {land_bal[th]:6.2f} m")

    # Plot
    gruppen = modell.winkel_gruppen(clips)
    auswahl = []
    for w in WINKEL_AUSWAHL:
        th = min(gruppen, key=lambda g: abs(g - w))
        if th not in auswahl:
            auswahl.append(th)
    norm = plt.Normalize(min(gruppen), max(gruppen))
    cmap = plt.cm.viridis

    fig, ax = plt.subplots(figsize=(10, 5.5))
    Xa, Za = bahnen(m, auswahl, v0, k)
    for j, th in enumerate(auswahl):
        f = cmap(norm(th))
        for c in gruppen[th]:
            cp = [z for z in zeilen if z["clip"] == c["clip"] and z["art"] in ("duese", "strahl")]
            ax.plot([p["x"] for p in cp], [p["z"] for p in cp], "o", ms=4, color=f)
            video = [p for p in c["punkte"] if p["typ"] == "aufprall"]
            if video:
                ax.plot([video[0]["x"]], [video[0]["z"]], "v", ms=7, color=f, mec="k", mew=0.5)
        xl = m.aufprall(th)[0]
        xs = np.linspace(m.x_start(th), xl, 200)
        zs, ss = m.z(xs, th), m.sigma_z(xs, th)
        ax.plot(xs, zs, "-", color=f, lw=1.8)
        ax.fill_between(xs, zs - ss, zs + ss, color=f, alpha=0.2, lw=0)
        bis = np.argmax(Za[:, j] < 0) + 1 if np.any(Za[:, j] < 0) else len(Za)
        ax.plot(Xa[:bis, j], Za[:bis, j], "--", color=f, lw=1.8)
        ax.annotate(f"θ = {th:g}°", (xs[0], zs[0]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=11, color=f if th < 20 else "0.25")

    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Horizontal distance x [m]", fontsize=12)
    ax.set_ylabel("Height above ground z [m]", fontsize=12)
    ax.set_xlim(left=-1.7)
    ax.grid(alpha=0.3)
    grau = "0.4"
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=5, color=grau, label="Measured jet points"),
        Line2D([], [], ls="", marker="v", ms=7, color=grau, mec="k", mew=0.5, label="Measured impact"),
        Line2D([], [], color=grau, lw=1.8, label="Empirical model (E0)"),
        Line2D([], [], color=grau, lw=1.8, ls="--", label="Ballistic model with drag"),
    ], fontsize=10, loc="lower left")
    fig.tight_layout()
    pfad = os.path.join(HIER, "auswertung", "vergleich_ballistik_praesentation.png")
    fig.savefig(pfad, dpi=200)
    print("Gespeichert:", pfad)


if __name__ == "__main__":
    main()
