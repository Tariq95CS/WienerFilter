"""
Partie 2 -- Suppression d'une perturbation secteur (50 Hz) sur un ECG.

Méthodes comparées :
  (a) filtre réjecteur (notch) IIR déterministe du 2nd ordre centré sur 50 Hz
  (b) filtre de Wiener en annulation de bruit (Widrow) : la référence x(n) est
      une mesure du secteur (même fréquence que la perturbation, mais amplitude
      et phase inconnues) ; d(n) = ECG + perturbation ; l'ECG est l'erreur
      eps(n) = d(n) - (w * x)(n)
  (c) en complément : version adaptative LMS du même montage

Scénarios :
  S1 : 50.0 Hz pur, amplitude constante
  S2 : fréquence secteur dérivée à 50.4 Hz (le notch reste réglé sur 50 Hz)
  S3 : 50 Hz modulé en amplitude (±50 %, 0.2 Hz)  -> non-stationnarité
  S4 : 50 Hz + harmonique 3 (150 Hz) ; la référence secteur contient 5 % de H3
Signaux : ECG synthétique (fe = 500 Hz, vérité terrain exacte) et ECG réel
(voie thoracique 7 de DaISy, fe = 250 Hz) auquel on ajoute la perturbation.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter, freqz, butter, filtfilt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from tpfilters import synth_ecg, wiener_fir, lms, notch_iir, snr_db  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})

F0 = 50.0
T_SKIP = 1.0                 # on ignore la 1re seconde (transitoires) dans les mesures


def interference(t, fm, A, am=0.0, h3=0.0, phi=0.7, phi3=1.9):
    env = 1 + am * np.sin(2 * np.pi * 0.2 * t)
    return A * env * (np.cos(2 * np.pi * fm * t + phi)
                      + h3 * np.cos(2 * np.pi * 3 * fm * t + phi3))


def mains_reference(t, fm, h3=0.0):
    """Référence secteur mesurée : amplitude/phase différentes de la perturbation.
    Avec h3 > 0, la référence contient aussi un peu d'harmonique 3."""
    return np.cos(2 * np.pi * fm * t) + h3 * np.cos(2 * np.pi * 3 * fm * t + 0.4)


def residual_amp(err, fs, f):
    """Amplitude de la composante à f dans err (projection sur cos/sin)."""
    n = np.arange(len(err))
    c = np.exp(-2j * np.pi * f / fs * n)
    return 2 * np.abs(np.mean(err * c))


def evaluate(clean, out, fs, fm):
    k = int(T_SKIP * fs)
    return {"SNR_dB": round(snr_db(clean[k:], out[k:]), 2),
            "residu_fm": round(float(residual_amp(out[k:] - clean[k:], fs, fm)), 4)}


NOTCH_R = (0.99, 0.95)
MU = 0.1


def run_methods(clean, d, t, fs, fm, ref_h3=0.0):
    x = mains_reference(t, fm, h3=ref_h3)
    res, sig = {}, {}
    for r in NOTCH_R:
        b, a = notch_iir(F0, fs, r)
        sig[f"notch r={r}"] = lfilter(b, a, d)
    for M in (2, 6):
        _, _, eM, _ = wiener_fir(x, d, M)
        sig[f"Wiener M={M}"] = eM
    _, el, _, _ = lms(x, d, 2, MU)
    sig[f"LMS M=2 μ={MU}"] = el
    for k, v in sig.items():
        res[k] = evaluate(clean, v, fs, fm)
    res["entrée (non filtrée)"] = evaluate(clean, d, fs, fm)
    return res, sig


def main():
    out = {}
    # ------------------------------------------------------------------ ECG synthétique
    fs = 500.0
    rng = np.random.default_rng(3)
    t, ecg, pk = synth_ecg(fs, 10.0, 70, amp=1.0, rng=rng)
    ecg = ecg + 0.005 * rng.standard_normal(len(t))
    A = 0.3
    scen = {
        "S1 50 Hz": dict(fm=50.0, am=0.0, h3=0.0),
        "S2 50.4 Hz": dict(fm=50.4, am=0.0, h3=0.0),
        "S3 AM": dict(fm=50.0, am=0.5, h3=0.0),
        "S4 H3": dict(fm=50.0, am=0.0, h3=0.3),
    }
    out["synthetique"] = {}
    keep = {}
    for name, p in scen.items():
        d = ecg + interference(t, p["fm"], A, am=p["am"], h3=p["h3"])
        res, sig = run_methods(ecg, d, t, fs, p["fm"], ref_h3=0.05 if p["h3"] else 0.0)
        out["synthetique"][name] = res
        keep[name] = (d, sig)

    # Fig : S1 -- signal bruité et sorties
    d, sig = keep["S1 50 Hz"]
    sl = (t >= 2) & (t < 3.5)
    fig, ax = plt.subplots(4, 1, figsize=(8, 6.5), sharex=True, sharey=True)
    ax[0].plot(t[sl], d[sl], lw=0.6, color="0.5", label="ECG + 50 Hz")
    ax[0].plot(t[sl], ecg[sl], lw=0.8, color="C2", label="ECG propre")
    for a_, key, c in zip(ax[1:], ["notch r=0.99", "notch r=0.95", "Wiener M=2"],
                          ["C0", "C1", "C3"]):
        a_.plot(t[sl], ecg[sl], lw=1.4, color="C2", alpha=0.5)
        a_.plot(t[sl], sig[key][sl], lw=0.7, color=c, label=key)
    for a_ in ax:
        a_.legend(fontsize=7, loc="upper right")
        a_.set_ylabel("mV")
    ax[-1].set_xlabel("t (s)")
    ax[0].set_title("S1 : perturbation 50 Hz stationnaire (A = 0.3 mV)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_s1_temporel.png"))
    plt.close(fig)

    # Fig : début du signal (transitoires) S1
    sl0 = t < 1.0
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(t[sl0], ecg[sl0], color="C2", lw=1.4, alpha=0.6, label="ECG propre")
    ax.plot(t[sl0], sig["notch r=0.99"][sl0], color="C0", lw=0.7, label="notch r=0.99")
    ax.plot(t[sl0], sig[f"LMS M=2 μ={MU}"][sl0], color="C4", lw=0.7, label=f"LMS M=2 μ={MU}")
    ax.plot(t[sl0], sig["Wiener M=2"][sl0], color="C3", lw=0.7, label="Wiener M=2")
    ax.set_xlabel("t (s)")
    ax.set_title("Régime transitoire (première seconde)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_transitoire.png"))
    plt.close(fig)

    # Fig : S2 -- dérive de fréquence
    d, sig = keep["S2 50.4 Hz"]
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True, sharey=True)
    for a_, key, c in zip(ax, ["notch r=0.99", "Wiener M=2"], ["C0", "C3"]):
        a_.plot(t[sl], ecg[sl], lw=1.4, color="C2", alpha=0.5, label="ECG propre")
        a_.plot(t[sl], sig[key][sl], lw=0.7, color=c, label=key)
        a_.legend(fontsize=7, loc="upper right")
        a_.set_ylabel("mV")
    ax[0].set_title("S2 : secteur à 50.4 Hz, notch réglé sur 50 Hz")
    ax[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_s2_derive.png"))
    plt.close(fig)

    # Fig : S3 -- modulation d'amplitude : Wiener (bloc) vs LMS
    d, sig = keep["S3 AM"]
    sl3 = (t >= 4) & (t < 9)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True, sharey=True)
    for a_, key, c in zip(ax, ["Wiener M=2", f"LMS M=2 μ={MU}"], ["C3", "C4"]):
        a_.plot(t[sl3], sig[key][sl3] - ecg[sl3], lw=0.5, color=c,
                label=f"{key} : sortie − ECG propre")
        a_.legend(fontsize=7, loc="upper right")
        a_.set_ylabel("mV")
    ax[0].set_title("S3 : 50 Hz modulé ±50 % à 0.2 Hz — erreur résiduelle")
    ax[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_s3_am.png"))
    plt.close(fig)

    # Fig : S4 -- spectre de l'erreur résiduelle (sortie - ECG propre)
    d, sig = keep["S4 H3"]
    k0 = int(T_SKIP * fs)
    win = np.hanning(len(t) - k0)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for key, c in [("entrée", "0.6"), ("notch r=0.99", "C0"), ("Wiener M=2", "C1"),
                   ("Wiener M=6", "C3")]:
        s_ = d if key == "entrée" else sig[key]
        F = np.fft.rfftfreq(len(win), 1 / fs)
        P = 20 * np.log10(np.abs(np.fft.rfft((s_[k0:] - ecg[k0:]) * win)) + 1e-9)
        ax.plot(F, P, lw=0.8, color=c, label=key)
    ax.set_xlim(0, 200)
    ax.set_ylim(-60, None)
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("dB")
    ax.set_title("S4 : spectre de l'erreur (sortie − ECG propre), 50 Hz + harmonique 150 Hz")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_s4_spectres.png"))
    plt.close(fig)

    # Fig : réponses fréquentielles des notch
    fig, ax = plt.subplots(figsize=(7, 3))
    for r, c in [(0.99, "C0"), (0.95, "C1")]:
        b, a = notch_iir(F0, fs, r)
        fr, H = freqz(b, a, 4096, fs=fs)
        ax.plot(fr, 20 * np.log10(np.abs(H) + 1e-12), c, label=f"notch r={r}")
    ax.axvline(50.4, color="k", ls=":", lw=0.8)
    ax.text(50.8, -35, "50.4 Hz", fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_ylim(-45, 3)
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("|H| (dB)")
    ax.legend(fontsize=8)
    ax.set_title("Filtres réjecteurs du 2nd ordre (fe = 500 Hz)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_notch_reponse.png"))
    plt.close(fig)

    out["notch_attenuation_50.4Hz_dB"] = {}
    for r in NOTCH_R:
        b, a = notch_iir(F0, fs, r)
        _, H = freqz(b, a, [50.4], fs=fs)
        out["notch_attenuation_50.4Hz_dB"][str(r)] = round(float(20 * np.log10(abs(H[0]))), 1)
        out.setdefault("notch_bande_3dB_Hz", {})[str(r)] = round((1 - r) * fs / np.pi, 2)

    # ------------------------------------------------------------------ ECG réel
    fsr = 250.0
    raw = np.loadtxt(os.path.join(HERE, "data", "foetal_ecg.dat"))[:, 7]
    b, a = butter(2, 1 / (fsr / 2), "high")
    clean = filtfilt(b, a, raw)
    tr = np.arange(len(clean)) / fsr
    Ar = 0.3 * np.max(np.abs(clean))
    out["reel"] = {}
    keep_r = {}
    for name, fm in [("S1 50 Hz", 50.0), ("S2 50.4 Hz", 50.4)]:
        d = clean + interference(tr, fm, Ar)
        res, sig = run_methods(clean, d, tr, fsr, fm)
        out["reel"][name] = res
        keep_r[name] = (d, sig)
    d, sig = keep_r["S2 50.4 Hz"]
    slr = (tr >= 3) & (tr < 5)
    fig, ax = plt.subplots(3, 1, figsize=(8, 5), sharex=True, sharey=True)
    ax[0].plot(tr[slr], d[slr], color="0.5", lw=0.6, label="thoracique 7 + 50.4 Hz")
    ax[1].plot(tr[slr], clean[slr], color="C2", lw=1.4, alpha=0.5, label="original")
    ax[1].plot(tr[slr], sig["notch r=0.99"][slr], color="C0", lw=0.7, label="notch r=0.99")
    ax[2].plot(tr[slr], clean[slr], color="C2", lw=1.4, alpha=0.5, label="original")
    ax[2].plot(tr[slr], sig["Wiener M=2"][slr], color="C3", lw=0.7, label="Wiener M=2")
    for a_ in ax:
        a_.legend(fontsize=7, loc="upper right")
    ax[0].set_title("ECG réel (DaISy, thoracique 7, fe = 250 Hz) + secteur à 50.4 Hz")
    ax[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_reel.png"))
    plt.close(fig)

    with open(os.path.join(RES, "partie2_50hz.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
