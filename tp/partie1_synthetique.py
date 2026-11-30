r"""
Partie 1.1 -- Extraction de l'ECG fœtal sur signaux SYNTHÉTIQUES.

Modèle (cf. schéma du sujet) :
    x(n)  = m(n) + b_x(n)                    ECG thoracique (référence maternelle)
    y(n)  = (h * m)(n) + f(n) + b_y(n)       ECG abdominal
            \___ y_p(n) ___/  \__ e(n) ___/
    h : « processus inconnu » de type MA (propagation thorax -> abdomen)
    f : ECG fœtal = perturbation non corrélée à x

Le filtre de Wiener w estime y_p à partir de x ; l'erreur
    eps(n) = y(n) - (w * x)(n)
est l'estimation de l'ECG fœtal (+ bruit).

Usage : python3 partie1_synthetique.py   -> figures dans figures/, chiffres dans results/
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from tpfilters import synth_ecg, wiener_fir, lms, nlms, snr_db, xcorr_biased  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
FS = 500.0
DUR = 20.0
H_TRUE = np.array([0.9, 0.0, -0.35, 0.2, 0.1, -0.05])   # processus inconnu (MA)
SIG_X, SIG_Y = 0.01, 0.01                              # bruits de mesure (mV)
A_FOETAL = 0.2                                          # amplitude R fœtale (mV)
M_DEFAULT = 8


def make_signals(seed=1, sig_x=SIG_X, sig_y=SIG_Y, a_f=A_FOETAL, h=H_TRUE,
                 resp_mod=0.0):
    rng = np.random.default_rng(seed)
    t, m, pk_m = synth_ecg(FS, DUR, 75, amp=1.0, hrv=0.03, rng=rng)
    _, f, pk_f = synth_ecg(FS, DUR, 140, amp=a_f, hrv=0.02, t0=0.11, rng=rng)
    yp = lfilter(h, [1.0], m)
    if resp_mod:
        # couplage modulé par la respiration (0.25 Hz) : système non stationnaire
        yp = yp * (1 + resp_mod * np.sin(2 * np.pi * 0.25 * t))
    x = m + sig_x * rng.standard_normal(len(t))
    y = yp + f + sig_y * rng.standard_normal(len(t))
    return dict(t=t, m=m, x=x, y=y, yp=yp, f=f, pk_m=pk_m, pk_f=pk_f)


def main():
    out = {}
    S = make_signals()
    t, x, y, f = S["t"], S["x"], S["y"], S["f"]
    out["snr_entree_dB"] = snr_db(f, y)          # f vs y : la mère « bruite » le fœtus

    # --- Fig 1 : signaux -------------------------------------------------
    sl = (t >= 2) & (t < 6)
    fig, ax = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True)
    ax[0].plot(t[sl], x[sl], lw=0.8)
    ax[0].set_title("x(n) : ECG thoracique (référence maternelle)")
    ax[1].plot(t[sl], y[sl], lw=0.8, color="C1")
    ax[1].set_title("y(n) : ECG abdominal = h * m + f + bruit")
    ax[2].plot(t[sl], f[sl], lw=0.8, color="C2")
    ax[2].set_title("f(n) : ECG fœtal vrai (inaccessible en pratique)")
    for a in ax:
        a.set_ylabel("mV")
    ax[-1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_signaux.png"))
    plt.close(fig)

    # --- Wiener, ordre par défaut ----------------------------------------
    w, yw, e, mmse = wiener_fir(x, y, M_DEFAULT)
    out["M"] = M_DEFAULT
    out["w"] = w.round(4).tolist()
    out["snr_sortie_wiener_dB"] = snr_db(f, e)
    out["corr_wiener"] = float(np.corrcoef(f, e)[0, 1])
    out["mmse_theorique"] = float(mmse)
    out["mse_empirique"] = float(np.mean(e ** 2))
    out["puissance_f_plus_bruit"] = float(np.mean(f ** 2) + SIG_Y ** 2)

    fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    ax[0].plot(t[sl], y[sl], lw=0.7, color="0.6", label="y : abdominal")
    ax[0].plot(t[sl], yw[sl], lw=0.8, color="C0", label="$y_w$ : sortie Wiener (part maternelle)")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_ylabel("mV")
    ax[1].plot(t[sl], f[sl], lw=1.2, color="C2", label="f vrai")
    ax[1].plot(t[sl], e[sl], lw=0.7, color="C3", label=r"$\varepsilon = y - y_w$ (estimation)")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_ylabel("mV")
    ax[1].set_xlabel("t (s)")
    ax[1].set_title(f"Wiener M={M_DEFAULT} : SNR fœtal {out['snr_entree_dB']:.1f} dB -> "
                    f"{out['snr_sortie_wiener_dB']:.1f} dB")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_wiener_resultat.png"))
    plt.close(fig)

    from scipy.signal import freqz
    from scipy.linalg import toeplitz
    _, rxx = xcorr_biased(x, x, M_DEFAULT - 1)
    out["cond_R"] = float(np.linalg.cond(toeplitz(rxx[M_DEFAULT - 1:])))
    out["snr_borne_dB"] = float(10 * np.log10(np.mean(f ** 2) / SIG_Y ** 2))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].stem(np.arange(len(H_TRUE)), H_TRUE, linefmt="C2-", markerfmt="C2o",
               basefmt=" ", label="h vrai")
    ax[0].plot(np.arange(M_DEFAULT), w, "C3x", ms=8, mew=2, label="w Wiener")
    ax[0].set_xlabel("indice k")
    ax[0].set_title("Réponses impulsionnelles")
    ax[0].legend(fontsize=8)
    fr, Hh = freqz(H_TRUE, 1, 1024, fs=FS)
    _, Hw = freqz(w, 1, 1024, fs=FS)
    ax[1].plot(fr, np.abs(Hh), "C2", label="|H| vrai")
    ax[1].plot(fr, np.abs(Hw), "C3--", label="|W| Wiener")
    ax[1].set_xlim(0, 60)
    ax[1].set_xlabel("f (Hz)")
    ax[1].set_title("Gains (bande utile de l'ECG)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_coefficients.png"))
    plt.close(fig)

    # --- Influence de l'ordre M -------------------------------------------
    Ms = np.arange(1, 41)
    snrM, mmseM, mseM = [], [], []
    for M in Ms:
        _, _, eM, mm = wiener_fir(x, y, M)
        snrM.append(snr_db(f, eM))
        mmseM.append(mm)
        mseM.append(np.mean(eM ** 2))
    out["snr_vs_M"] = {int(M): round(float(s), 2) for M, s in zip(Ms, snrM)}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(Ms, snrM, "o-", ms=3)
    ax[0].axvline(len(H_TRUE), color="k", ls="--", lw=0.8)
    ax[0].text(len(H_TRUE) + 0.5, min(snrM), "longueur de h", fontsize=8)
    ax[0].set_xlabel("ordre M")
    ax[0].set_ylabel("SNR fœtal en sortie (dB)")
    ax[1].semilogy(Ms, mmseM, "o-", ms=3, label="MMSE théorique $\\sigma_y^2 - p^T w$")
    ax[1].semilogy(Ms, mseM, "x", ms=4, label="MSE empirique")
    ax[1].axhline(out["puissance_f_plus_bruit"], color="C2", ls="--", lw=0.8,
                  label="$\\sigma_f^2 + \\sigma_b^2$ (borne)")
    ax[1].set_xlabel("ordre M")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_ordre.png"))
    plt.close(fig)

    # --- Influence du bruit ------------------------------------------------
    sigmas = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
    snr_noise = {}
    for s in sigmas:
        Sn = make_signals(sig_x=s, sig_y=s)
        _, _, en, _ = wiener_fir(Sn["x"], Sn["y"], M_DEFAULT)
        snr_noise[s] = (snr_db(Sn["f"], Sn["y"]), snr_db(Sn["f"], en))
    out["snr_vs_bruit"] = {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in snr_noise.items()}

    # --- LMS / NLMS --------------------------------------------------------
    mus_lms = [0.01, 0.05, 0.2]
    mus_nlms = [0.02, 0.1, 0.5]
    Px = float(np.mean(x ** 2))
    EPS = M_DEFAULT * Px          # régularisation du NLMS (énergie moyenne de u)
    out["Px"] = Px
    out["mu_max_trace"] = 2 / (M_DEFAULT * Px)
    out["max_norme_u2"] = float(np.max(np.convolve(x ** 2, np.ones(M_DEFAULT))))
    win = int(2 * FS)

    def running_snr(ref, est):
        num = np.convolve(ref ** 2, np.ones(win), "same")
        den = np.convolve((ref - est) ** 2, np.ones(win), "same")
        return 10 * np.log10(num / den)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    out["lms"] = {}
    out["nlms"] = {}
    half = t >= DUR / 2
    for mu in mus_lms:
        _, el, _, _ = lms(x, y, M_DEFAULT, mu)
        ax[0].plot(t, running_snr(f, el), lw=0.8, label=f"LMS μ={mu}")
        out["lms"][str(mu)] = round(snr_db(f[half], el[half]), 2)
    for mu in mus_nlms:
        _, el, _, _ = nlms(x, y, M_DEFAULT, mu, eps=EPS)
        ax[1].plot(t, running_snr(f, el), lw=0.8, label=f"NLMS μ={mu}")
        out["nlms"][str(mu)] = round(snr_db(f[half], el[half]), 2)
    out["wiener_2e_moitie"] = round(snr_db(f[half], e[half]), 2)
    for a in ax:
        a.axhline(out["snr_sortie_wiener_dB"], color="k", ls="--", lw=0.8, label="Wiener")
        a.set_xlabel("t (s)")
        a.legend(fontsize=7, loc="lower right")
    ax[0].set_ylabel("SNR fœtal glissant (dB)")
    ax[0].set_title("Convergence LMS")
    ax[1].set_title("Convergence NLMS")
    ax[0].set_ylim(-20, max(out["snr_sortie_wiener_dB"] + 5, 25))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_lms_convergence.png"))
    plt.close(fig)

    # trajectoire des coefficients NLMS
    _, _, _, Wn = nlms(x, y, M_DEFAULT, 0.1, eps=EPS)
    fig, ax = plt.subplots(figsize=(7, 3))
    for k in range(4):
        ax.plot(t, Wn[:, k], lw=0.8, color=f"C{k}", label=f"$w_{k}$")
        ax.axhline(w[k], color=f"C{k}", ls="--", lw=0.6)
    ax.set_xlabel("t (s)")
    ax.set_title("NLMS μ=0.1 : coefficients (tirets : solution de Wiener)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_nlms_coeffs.png"))
    plt.close(fig)

    # --- Cas non stationnaire (couplage modulé par la respiration) -------
    Sr = make_signals(resp_mod=0.3)
    _, _, er_w, _ = wiener_fir(Sr["x"], Sr["y"], M_DEFAULT)
    _, er_n, _, _ = lms(Sr["x"], Sr["y"], M_DEFAULT, 0.2)
    out["non_stationnaire"] = {
        "wiener": round(snr_db(Sr["f"][half], er_w[half]), 2),
        "lms_0.2": round(snr_db(Sr["f"][half], er_n[half]), 2),
    }
    sl2 = (t >= 12) & (t < 16)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, sharey=True)
    ax[0].plot(t[sl2], Sr["f"][sl2], color="C2", lw=1.2, label="f vrai")
    ax[0].plot(t[sl2], er_w[sl2], color="C3", lw=0.7, label="Wiener (bloc)")
    ax[1].plot(t[sl2], Sr["f"][sl2], color="C2", lw=1.2, label="f vrai")
    ax[1].plot(t[sl2], er_n[sl2], color="C0", lw=0.7, label="LMS μ=0.2")
    for a in ax:
        a.legend(fontsize=8, loc="upper right")
        a.set_ylabel("mV")
    ax[0].set_title("Couplage thorax→abdomen modulé à 0.25 Hz (±30 %)")
    ax[1].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p1s_non_stationnaire.png"))
    plt.close(fig)

    for k in ("snr_entree_dB", "snr_sortie_wiener_dB", "corr_wiener",
              "mmse_theorique", "mse_empirique", "puissance_f_plus_bruit", "cond_R",
              "snr_borne_dB", "Px", "mu_max_trace", "max_norme_u2"):
        out[k] = round(float(out[k]), 5)
    with open(os.path.join(RES, "partie1_synthetique.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
