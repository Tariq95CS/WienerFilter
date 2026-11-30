# TP Wiener Filter : filtrage adaptatif des signaux ECG

**Auteur :** HEND Tarek, étudiant de Dr. BERANGER

**Cadre :** ENSEA, spécialisation EVE 2026/27, cours « Caractérisation des signaux physiologiques »

**D'après le TP de :** Aymeric Histace et Laurence Hafemeister

Ce dépôt contient un notebook Python qui applique le **filtre de Wiener**, les filtres adaptatifs **LMS / NLMS** et un **filtre réjecteur (notch)** à des signaux ECG, pour :

1. **extraire l'ECG d'un fœtus** d'un enregistrement abdominal, en utilisant l'ECG thoracique de la mère comme référence ;
2. **supprimer une perturbation secteur à 50 Hz** sur un ECG.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `TPWienerFilter.ipynb` | Notebook principal : théorie, fonctions, expériences, figures et interprétations |
| `ecgfoetus.dat` | 2 voies à 250 Hz pendant 10 s : colonne 1 = ECG thoracique (mère), colonne 2 = ECG abdominal (mère + fœtus) |
| `ecg.mat` | ECG réel à 500 Hz pendant 100 s, avec une perturbation secteur réelle (variable `ECG_m`) |

## Installation

```bash
pip install numpy scipy matplotlib seaborn pooch tqdm
```

`pooch` sert à télécharger l'ECG d'exemple de `scipy.datasets.electrocardiogram`. Placez `ecgfoetus.dat` et `ecg.mat` dans le même dossier que le notebook, puis lancez **Exécuter tout**.

## Méthodes

### Modèle

```
y(n) = (h * x)(n) + e(n)
```

- `x` : la référence (ECG thoracique de la mère, ou mesure du secteur) ;
- `y` : la mesure (ECG abdominal, ou ECG pollué) ;
- `h` : un « processus inconnu » de type MA ;
- `e` : le signal recherché (ECG fœtal, ou ECG propre).

Le filtre estime la part de `y` corrélée à `x`. Le signal utile est l'**erreur** `ε = y − y_w`.

### Filtres implémentés

| Filtre | Fonction | Principe |
|---|---|---|
| Wiener RIF | `wiener_fir(x, d, M, delay)` | Résout les équations de Wiener-Hopf `R w = p`, avec `R` la matrice de Toeplitz d'autocorrélation. Le paramètre `delay` autorise des coefficients non causaux |
| Wiener multi-références | `wiener_fir_miso(X, d, M, delay)` | Plusieurs références ; `R` est une matrice de Toeplitz par blocs |
| LMS | `lms(x, d, M, mu)` | `w(n+1) = w(n) + µ e(n) u(n)` |
| NLMS | `nlms(x, d, M, mu, eps)` | Pas normalisé par l'énergie de l'entrée, `µ / (ε + ‖u‖²)` |
| Notch | `scipy.signal.iirnotch` | Réjecteur du 2nd ordre à 50 Hz, facteur de qualité Q = 20 |

Le filtre de Wiener et les filtres LMS / NLMS sont codés à la main avec NumPy et SciPy (corrélations, matrice de Toeplitz, résolution du système).

## Résultats

### 1. Parasite 50 Hz simulé sur un ECG aléatoire (construit à partir de `scipy.datasets.electrocardiogram`)

| Méthode | SNR |
|---|---|
| Entrée (ECG + 50 Hz) | 5,6 dB |
| Notch Q = 20 | 35,5 dB |
| **Wiener M = 2** | **56,1 dB** |
| LMS M = 2 | 23,4 dB |
| NLMS M = 2 | 28,6 dB |

### 2. Extraction de l'ECG fœtal (`ecgfoetus.dat`)

| Méthode | Réduction de la composante maternelle | Rythme fœtal détecté |
|---|---|---|
| **Wiener M = 16 (8 coefficients non causaux)** | **16,0 dB** | 22 battements, 134 bpm |
| LMS M = 16 | 13,9 dB | 23 battements, 137 bpm |
| NLMS M = 16 | 9,5 dB | 21 battements, 125 bpm |

### 3. Parasite 50 Hz réel (`ecg.mat`, secteur mesuré à 49,93 Hz)

| Méthode | Réduction du 50 Hz | Déformation de l'ECG hors 45-55 Hz |
|---|---|---|
| **Notch Q = 20** | **49,5 dB** | 0,14 % |
| Wiener M = 2 | 38,9 dB | **0,06 %** |
| LMS M = 2 | 27,4 dB | 0,71 % |
| NLMS M = 2 | 39,9 dB | 1,02 % |

## Conclusions

- Le **filtre de Wiener à référence** est optimal quand le système est stationnaire : il retire uniquement ce qui est corrélé à la référence, sans déformer le signal utile.
- Les filtres **LMS / NLMS** convergent vers la même solution de façon adaptative. Ils sont moins précis sur des signaux courts, mais suivent un système qui varie dans le temps.
- Le **notch** ne nécessite pas de référence et fonctionne bien s'il est centré sur la vraie fréquence. En revanche, il déforme l'ECG autour de 50 Hz et devient inefficace si le secteur dérive.
- Sur un enregistrement réel, le parasite n'est pas parfaitement stable : un notch bien centré ou un filtre NLMS font aussi bien que le Wiener calculé sur tout le signal.

## Références

- [scipy.signal.iirnotch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.iirnotch.html)
- [scipy.signal.find_peaks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)
- [scipy.signal.welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
- [scipy.datasets.electrocardiogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.datasets.electrocardiogram.html)
- [scipy.io.loadmat](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.loadmat.html)
- B. Widrow et al., « Adaptive noise cancelling: principles and applications », *Proceedings of the IEEE*, 63(12), 1975.
