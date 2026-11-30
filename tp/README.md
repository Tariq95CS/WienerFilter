# TP Filtrage adaptatif des signaux ECG (ENSEA EVE)

Python 3 + NumPy, SciPy, Matplotlib.

```
pip install numpy scipy matplotlib
python3 partie1_synthetique.py   # ECG fœtal, signaux synthétiques  -> figures/p1s_*.png
python3 partie1_reel.py          # ECG fœtal, base DaISy             -> figures/p1r_*.png
python3 partie2_50hz.py          # suppression du 50 Hz             -> figures/p2_*.png
```

Les chiffres de chaque partie sont écrits dans `results/*.json`.

| Fichier | Contenu |
| --- | --- |
| `src/tpfilters.py` | xcorr biaisé, Wiener RIF (SISO et MISO, coefficients non causaux), LMS, NLMS, notch IIR, ECG synthétique |
| `partie1_synthetique.py` | Wiener / LMS / NLMS sur signaux simulés (ordre, bruit, pas, non-stationnarité) |
| `partie1_reel.py` | Wiener SISO / MISO et NLMS sur DaISy, détection des battements fœtaux |
| `partie2_50hz.py` | Notch vs Wiener vs LMS, 4 scénarios + ECG réel |
| `data/foetal_ecg.dat` | DaISy : colonne temps + 5 voies abdominales + 3 thoraciques, fe = 250 Hz |

Données Moodle : adapter `load_data()` et `FS` dans `partie1_reel.py`.

Remarque : la colonne temps de `foetal_ecg.dat` indique 500 Hz, mais le rythme
maternel (RR ≈ 176 échantillons) n'est plausible qu'à 250 Hz, valeur retenue.
