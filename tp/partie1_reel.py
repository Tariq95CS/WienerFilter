"""
Partie 1.2 -- Extraction de l'ECG fœtal sur signaux RÉELS.

Données : base DaISy (De Moor, KU Leuven), fichier foetal_ecg.dat
    colonne 0     : temps (la colonne fournie est incohérente, voir rapport)
    colonnes 1-5  : 5 voies abdominales
    colonnes 6-8  : 3 voies thoraciques (références maternelles)
    fe = 250 Hz, 2500 échantillons = 10 s

Pour utiliser les données Moodle : adapter load_data() (chemin, colonnes, fe).

Sans vérité terrain, la performance est mesurée par :
  * la réduction de la composante maternelle (dB) : puissance de y puis de eps
    dans des fenêtres de ±40 ms autour des QRS maternels (détectés sur le thorax)
  * la détection des battements fœtaux sur eps et la régularité du rythme obtenu
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from tpfilters import wiener_fir, wiener_fir_miso, nlms  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})

FS = 250.0
ABD = [0, 1, 2, 3, 4]      # indices (après retrait de la colonne temps)
THO = [5, 6, 7]
CH_ABD = 0                 # voie abdominale étudiée en détail (voie 1)
CH_REF = 5                 # référence thoracique pour le cas SISO (voie 6)
M, DELAY = 16, 8           # 16 coefficients, décalages -8..+7 (filtre non causal)


def load_data(path=os.path.join(HERE, "data", "foetal_ecg.dat")):
    d = np.loadtxt(path)
    return d[:, 1:]


def highpass(X, fc=1.0):
    b, a = butter(2, fc / (FS / 2), "high")
    return filtfilt(b, a, X, axis=0)


def r_peaks(s, rel=0.5, min_dist_s=0.4):
    s = s if s.max() > -s.min() else -s
    p, _ = find_peaks(s, height=rel * s.max(), distance=int(min_dist_s * FS))
    return p


def maternal_mask(pm, n, half_ms=40):
    h = int(half_ms * 1e-3 * FS)
    m = np.zeros(n, bool)
    for p in pm:
        m[max(0, p - h): p + h + 1] = True
    return m


def maternal_reduction_db(y, e, mask):
    return 10 * np.log10(np.mean(y[mask] ** 2) / np.mean(e[mask] ** 2))


def foetal_peaks(e, pm):
    """Pics fœtaux sur eps : seuil relatif sur le signal redressé, distance min 0.3 s."""
    s = e if np.percentile(e, 99.5) > -np.percentile(e, 0.5) else -e
    thr = 0.45 * np.percentile(s, 99.5)
    p, _ = find_peaks(s, height=thr, distance=int(0.3 * FS))
    return p


def nlms_delayed(x, d, M, mu, delay, eps, w0=None):
    """NLMS avec retard sur d pour autoriser des coefficients non causaux."""
    dd = np.concatenate([np.zeros(delay), d[:len(d) - delay]]) if delay else d
    y, e, w, W = nlms(x, dd, M, mu, eps=eps, w0=w0)
    if delay:
        e = np.concatenate([e[delay:], np.zeros(delay)])
        y = np.concatenate([y[delay:], np.zeros(delay)])
    return y, e, w, W


def main():
    out = {"fe_Hz": FS, "M": M, "delay": DELAY}
    raw = load_data()
    N = raw.shape[0]
    t = np.arange(N) / FS
    D = highpass(raw)

    # --- Fig : les 8 voies ------------------------------------------------
    fig, ax = plt.subplots(8, 1, figsize=(8, 8), sharex=True)
    for k in range(8):
        ax[k].plot(t, D[:, k], lw=0.6, color="C1" if k < 5 else "C0")
        ax[k].set_ylabel(f"{'abd' if k < 5 else 'tho'} {k + 1}", fontsize=8)
        ax[k].tick_params(labelsize=7)
    ax[0].set_title("DaISy : 5 voies abdominales (orange), 3 thoraciques (bleu) — après passe-haut 1 Hz")
    ax[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1r_donnees.png"))
    plt.close(fig)

    pm = r_peaks(D[:, CH_REF])
    out["n_battements_maternels"] = int(len(pm))
    out["FC_maternelle_bpm"] = round(float(60 * FS / np.mean(np.diff(pm))), 1)
    mask = maternal_mask(pm, N)

    # --- Tableau : réduction maternelle par voie et par configuration ------
    configs = [("SISO tho6, M=16 causal", "siso", 16, 0),
               ("SISO tho6, M=16, décalages ±8", "siso", 16, 8),
               ("MISO tho6-8, M=16 causal", "miso", 16, 0),
               ("MISO tho6-8, M=16, décalages ±8", "miso", 16, 8)]
    table = {}
    for name, kind, Mi, dl in configs:
        row = []
        for ch in ABD:
            y = D[:, ch]
            if kind == "siso":
                _, _, e, _ = wiener_fir(D[:, CH_REF], y, Mi, delay=dl)
            else:
                _, _, e, _ = wiener_fir_miso(D[:, THO], y, Mi, delay=dl)
            row.append(round(maternal_reduction_db(y, e, mask), 1))
        table[name] = row
    out["reduction_maternelle_dB"] = table

    # influence de M (voie 1, MISO, décalages M/2)
    sweep = {}
    for Mi in [2, 4, 8, 16, 24, 32, 48]:
        _, _, e, _ = wiener_fir_miso(D[:, THO], D[:, CH_ABD], Mi, delay=Mi // 2)
        sweep[Mi] = round(maternal_reduction_db(D[:, CH_ABD], e, mask), 1)
    out["reduction_vs_M_voie1"] = sweep

    # --- Résultat détaillé, voie abdominale 1 -----------------------------
    y = D[:, CH_ABD]
    _, yw_s, e_s, _ = wiener_fir(D[:, CH_REF], y, M, delay=DELAY)
    _, yw_m, e_m, _ = wiener_fir_miso(D[:, THO], y, M, delay=DELAY)
    pf = foetal_peaks(e_m, pm)
    rr = np.diff(pf) / FS
    out["n_battements_foetaux"] = int(len(pf))
    out["FC_foetale_bpm"] = round(float(60 / np.mean(rr)), 1)
    out["FC_foetale_min_max"] = [round(float(60 / rr.max()), 1), round(float(60 / rr.min()), 1)]
    out["RR_foetal_cv_%"] = round(float(100 * np.std(rr) / np.mean(rr)), 2)

    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, y, lw=0.6, color="0.5", label="y : abdominale 1")
    ax[0].plot(t, yw_m, lw=0.6, color="C0", label="$y_w$ : composante maternelle estimée (MISO)")
    ax[0].plot(t[pm], y[pm], "kv", ms=4, label="QRS maternels")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[1].plot(t, e_s, lw=0.6, color="C3")
    ax[1].set_title(f"ε SISO (réf. thoracique 6) — réduction maternelle "
                    f"{table['SISO tho6, M=16, décalages ±8'][0]} dB", fontsize=9)
    ax[2].plot(t, e_m, lw=0.6, color="C2")
    ax[2].plot(t[pf], e_m[pf], "r^", ms=4, label="battements fœtaux détectés")
    ax[2].set_title(f"ε MISO (réf. 6, 7, 8) — réduction maternelle "
                    f"{table['MISO tho6-8, M=16, décalages ±8'][0]} dB ; "
                    f"FC fœtale ≈ {out['FC_foetale_bpm']} bpm", fontsize=9)
    ax[2].legend(fontsize=7, loc="upper right")
    ax[2].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1r_wiener_voie1.png"))
    plt.close(fig)

    # zoom
    sl = (t >= 3) & (t < 6)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(t[sl], y[sl], lw=0.6, color="0.6", label="abdominale 1 (brute)")
    ax.plot(t[sl], e_m[sl], lw=0.9, color="C2", label="ECG fœtal extrait (MISO)")
    sel = pf[(t[pf] >= 3) & (t[pf] < 6)]
    ax.plot(t[sel], e_m[sel], "r^", ms=5)
    selm = pm[(t[pm] >= 3) & (t[pm] < 6)]
    ax.plot(t[selm], y[selm], "kv", ms=5)
    ax.set_xlabel("t (s)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1r_zoom.png"))
    plt.close(fig)

    # --- NLMS sur données réelles (SISO, voie 1, réf. 6) --------------------
    x = D[:, CH_REF]
    Px = np.mean(x ** 2)
    eps = M * Px
    res_n = {}
    _, _, e_w, _ = wiener_fir(x, y, M, delay=DELAY)
    for mu in [0.05, 0.2, 0.5]:
        _, e1, w1, _ = nlms_delayed(x, y, M, mu, DELAY, eps)
        _, e2, _, _ = nlms_delayed(x, y, M, mu, DELAY, eps, w0=w1)   # 2e passage
        h2 = t >= 5
        res_n[str(mu)] = {
            "passe1_2e_moitie": round(maternal_reduction_db(y[h2], e1[h2], mask[h2]), 1),
            "passe2": round(maternal_reduction_db(y, e2, mask), 1),
        }
    out["nlms_reel"] = res_n
    out["wiener_siso_ref"] = round(maternal_reduction_db(y, e_w, mask), 1)
    _, e1, _, _ = nlms_delayed(x, y, M, 0.2, DELAY, eps)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True, sharey=True)
    ax[0].plot(t, e_w, lw=0.6, color="C3")
    ax[0].set_title("Wiener SISO (bloc, 10 s)", fontsize=9)
    ax[1].plot(t, e1, lw=0.6, color="C0")
    ax[1].set_title("NLMS SISO μ=0.2 (un seul passage, démarre à w=0)", fontsize=9)
    ax[1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1r_nlms.png"))
    plt.close(fig)

    with open(os.path.join(RES, "partie1_reel.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
