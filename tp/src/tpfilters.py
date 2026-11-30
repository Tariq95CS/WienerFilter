"""
TP Filtrage adaptatif des signaux ECG -- bibliothèque de fonctions.

Contenu :
  - xcorr_biased      : intercorrélation biaisée (équivalent MATLAB xcorr(y, x, 'biased'))
  - wiener_fir        : filtre de Wiener RIF (une référence), implémenté entièrement
  - wiener_fir_miso   : filtre de Wiener RIF à plusieurs références (MISO)
  - lms, nlms         : filtres adaptatifs LMS et LMS normalisé
  - notch_iir         : filtre réjecteur (notch) déterministe du 2nd ordre
  - synth_ecg         : générateur d'ECG synthétique (modèle à gaussiennes P, Q, R, S, T)
  - snr_db            : rapport signal / erreur en dB
"""
import numpy as np
from scipy.linalg import toeplitz, solve
from scipy.signal import lfilter


# ---------------------------------------------------------------------------
# Corrélations
# ---------------------------------------------------------------------------
def xcorr_biased(y, x, maxlag):
    """r_yx(k) = (1/N) * sum_n y(n) x(n-k), pour k = -maxlag..maxlag.

    Convention identique à MATLAB : rxy = xcorr(y, x, maxlag, 'biased').
    Retourne (lags, r).
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    N = len(x)
    full = np.correlate(y, x, mode="full") / N   # indices : lag = -(N-1)..(N-1)
    mid = N - 1
    lags = np.arange(-maxlag, maxlag + 1)
    return lags, full[mid - maxlag: mid + maxlag + 1]


# ---------------------------------------------------------------------------
# Filtre de Wiener
# ---------------------------------------------------------------------------
def wiener_fir(x, d, M, delay=0):
    """Filtre de Wiener RIF d'ordre M (M coefficients).

    x : entrée de référence (ex. ECG thoracique maternel, ou référence secteur)
    d : signal désiré / mesuré (ex. ECG abdominal)
    M : nombre de coefficients
    delay : nombre de retards « non causaux » autorisés. Les coefficients
            couvrent les décalages k = -delay .. M-1-delay.

    Equations normales (Wiener-Hopf) :  R w = p
        R(i,j) = r_xx(i-j)            -> matrice de Toeplitz
        p(i)   = r_dx(i - delay)      =  E[ d(n) x(n - i + delay) ]

    Retourne : w (M,), y_w (estimation de d), e = d - y_w, mmse théorique.
    """
    x = np.asarray(x, float)
    d = np.asarray(d, float)
    _, rxx = xcorr_biased(x, x, M - 1)
    rxx = rxx[M - 1:]                       # lags 0..M-1
    _, rdx = xcorr_biased(d, x, M)          # lags -M..M
    k = np.arange(M) - delay                # décalages couverts
    p = rdx[k + M]
    R = toeplitz(rxx)
    w = solve(R, p, assume_a="pos")
    # filtrage : y_w(n) = sum_i w_i x(n - i + delay)
    yw = lfilter(w, [1.0], x)
    if delay > 0:
        yw = np.concatenate([yw[delay:], np.zeros(delay)])
    e = d - yw
    mmse = np.mean(d ** 2) - p @ w          # sigma_d^2 - p^T w
    return w, yw, e, mmse


def wiener_fir_miso(X, d, M, delay=0):
    """Filtre de Wiener RIF à K références (X : tableau N x K).

    Vecteur d'observation u(n) = [x_1(n+delay) .. x_1(n-M+1+delay), ..., x_K(...)]
    R est une matrice de Toeplitz par blocs (K*M x K*M) construite à partir
    des inter-corrélations r_{x_a x_b}(k).
    """
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] < X.shape[1]:
        X = X.T
    d = np.asarray(d, float)
    N, K = X.shape
    L = M + delay
    R = np.zeros((K * M, K * M))
    p = np.zeros(K * M)
    for a in range(K):
        _, rda = xcorr_biased(d, X[:, a], L)
        p[a * M:(a + 1) * M] = rda[np.arange(M) - delay + L]
        for b in range(K):
            # E[x_a(n-i) x_b(n-j)] = r_{x_a x_b}(j - i)
            _, rab = xcorr_biased(X[:, a], X[:, b], M - 1)
            i, j = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
            R[a * M:(a + 1) * M, b * M:(b + 1) * M] = rab[(j - i) + M - 1]
    W = solve(R, p, assume_a="pos")
    yw = np.zeros(N)
    for a in range(K):
        ya = lfilter(W[a * M:(a + 1) * M], [1.0], X[:, a])
        if delay > 0:
            ya = np.concatenate([ya[delay:], np.zeros(delay)])
        yw += ya
    e = d - yw
    mmse = np.mean(d ** 2) - p @ W
    return W.reshape(K, M), yw, e, mmse


# ---------------------------------------------------------------------------
# Filtres adaptatifs LMS / NLMS
# ---------------------------------------------------------------------------
def lms(x, d, M, mu, w0=None):
    """LMS : w(n+1) = w(n) + mu * e(n) * u(n).  Retourne y, e, w final, historique w."""
    x = np.asarray(x, float)
    d = np.asarray(d, float)
    N = len(x)
    w = np.zeros(M) if w0 is None else np.array(w0, float)
    u = np.zeros(M)
    y = np.zeros(N)
    e = np.zeros(N)
    W = np.zeros((N, M))
    for n in range(N):
        u[1:] = u[:-1]
        u[0] = x[n]
        y[n] = w @ u
        e[n] = d[n] - y[n]
        w = w + mu * e[n] * u
        W[n] = w
    return y, e, w, W


def nlms(x, d, M, mu, eps=1e-6, w0=None):
    """LMS normalisé : pas mu / (eps + ||u||^2), 0 < mu < 2."""
    x = np.asarray(x, float)
    d = np.asarray(d, float)
    N = len(x)
    w = np.zeros(M) if w0 is None else np.array(w0, float)
    u = np.zeros(M)
    y = np.zeros(N)
    e = np.zeros(N)
    W = np.zeros((N, M))
    for n in range(N):
        u[1:] = u[:-1]
        u[0] = x[n]
        y[n] = w @ u
        e[n] = d[n] - y[n]
        w = w + mu * e[n] * u / (eps + u @ u)
        W[n] = w
    return y, e, w, W


# ---------------------------------------------------------------------------
# Filtre réjecteur déterministe
# ---------------------------------------------------------------------------
def notch_iir(f0, fs, r):
    """Notch du 2nd ordre : zéros sur le cercle unité en ±w0, pôles en r·e^{±jw0}.

    H(z) = (1 - 2cos(w0) z^-1 + z^-2) / (1 - 2 r cos(w0) z^-1 + r^2 z^-2)
    normalisé pour un gain unité en continu. Bande à -3 dB ~ (1-r)·fs/π Hz.
    """
    w0 = 2 * np.pi * f0 / fs
    b = np.array([1.0, -2 * np.cos(w0), 1.0])
    a = np.array([1.0, -2 * r * np.cos(w0), r ** 2])
    b = b * (np.sum(a) / np.sum(b))
    return b, a


# ---------------------------------------------------------------------------
# ECG synthétique
# ---------------------------------------------------------------------------
# (amplitude, position dans le cycle en fraction de RR, largeur en fraction de RR)
_PQRST = [
    (0.12, -0.20, 0.025),   # P
    (-0.10, -0.035, 0.010),  # Q
    (1.00, 0.000, 0.012),   # R
    (-0.22, 0.035, 0.010),  # S
    (0.28, 0.28, 0.045),    # T
]


def synth_ecg(fs, duration, hr_bpm, amp=1.0, hrv=0.03, t0=0.0, rng=None,
              waves=_PQRST):
    """ECG synthétique : somme de gaussiennes P, Q, R, S, T par battement.

    hr_bpm : fréquence cardiaque moyenne ; hrv : variabilité relative du RR.
    Les largeurs ne sont pas proportionnelles au RR pour le QRS (QRS ~ fixe),
    afin que l'ECG fœtal ait des complexes plus étroits que le maternel.
    Retourne (t, ecg, positions des pics R en échantillons).
    """
    rng = np.random.default_rng() if rng is None else rng
    N = int(round(fs * duration))
    t = np.arange(N) / fs
    ecg = np.zeros(N)
    rr0 = 60.0 / hr_bpm
    tr = t0 + 0.3 * rr0
    peaks = []
    while tr < duration + rr0:
        rr = rr0 * (1 + hrv * rng.standard_normal())
        for a, mu, sig in waves:
            # positions/largeurs définies pour un RR de référence de 0.8 s :
            # les ondes P et T suivent le RR, le QRS varie moins (racine carrée)
            k = rr / 0.8 if abs(mu) > 0.1 else np.sqrt(rr0 / 0.8)
            c, s = tr + mu * 0.8 * k, sig * 0.8 * k
            ecg += amp * a * np.exp(-0.5 * ((t - c) / s) ** 2)
        if tr < duration:
            peaks.append(int(round(tr * fs)))
        tr += rr
    return t, ecg, np.array(peaks)


def snr_db(ref, est):
    """SNR = 10 log10( ||ref||^2 / ||ref - est||^2 )."""
    ref = np.asarray(ref, float)
    est = np.asarray(est, float)
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2))
