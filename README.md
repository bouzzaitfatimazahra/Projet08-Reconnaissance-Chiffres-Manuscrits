# Reconnaissance de chiffres manuscrits — Projet 08 (Machine Learning)

[![Ouvrir TP1–TP2 dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bouzzaitfatimazahra/Projet08-Reconnaissance-Chiffres-Manuscrits/blob/main/TP1_TP2_Code.ipynb)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Statut](https://img.shields.io/badge/statut-terminé-success)

> **Problématique :** peut-on reconnaître un chiffre de 0 à 9 à partir d'une petite image 8 × 8 en niveaux de gris ?

Projet réalisé dans le cadre du module **Machine Learning**, Licence Génie Digital et Intelligence Artificielle,
**Faculté des Sciences et Techniques de Settat** (Université Hassan Iᵉʳ), année 2026/2027.

<p align="center"><img src="exemples.png" width="85%" alt="Exemples d'images du jeu Digits"></p>

---

## Résultats en bref

| Modèle | Réglage retenu | Accuracy CV (train) | Accuracy test | F1 macro | Erreurs / 360 |
|---|---|:---:|:---:|:---:|:---:|
| KNN | k = 3 | 0,9875 | **0,9861** | 0,9859 | 5 |
| **SVM** | noyau poly, degré 3, C = 1 | **0,9916** | **0,9861** | **0,9860** | 5 |
| Random Forest | 300 arbres, max_features = log2 | 0,9763 | 0,9750 | 0,9746 | 9 |

| Clustering (k = 10) | Silhouette | ARI vs vrais chiffres | ARI sur pixels bruts |
|---|:---:|:---:|:---:|
| K-Means | 0,139 | 0,534 | 0,667 |
| **Ward** | 0,125 | **0,664** | **0,794** |

**À retenir**
- Le **SVM polynomial** est recommandé : il est ex æquo avec KNN sur le test, a le meilleur rappel sur le chiffre le plus difficile (le 8) et c'est le plus stable sur des découpages répétés.
- Les confusions principales (8 → 1, 9 → 7) sont les mêmes en supervisé et en non supervisé.
- Pour le clustering, **la standardisation dégrade les résultats** : elle donne un poids énorme à des pixels de bord presque toujours vides.

<p align="center"><img src="confusion.png" width="100%" alt="Matrices de confusion"></p>
<p align="center"><img src="synthese.png" width="100%" alt="Synthèse des modèles"></p>

---

## Contenu du dépôt

```
Projet08-Reconnaissance-Chiffres-Manuscrits/
├── README.md                     ← ce fichier
├── requirements.txt              ← bibliothèques nécessaires
├── TP1_TP2_Code.ipynb            ← exploration, prétraitement, création de digits_data.npz
├── TP3_TP5_Code.ipynb            ← modèles supervisés, clustering, analyse (TP3, TP4, TP5)
├── digits_data.npz               ← données découpées et mises à l'échelle (produites par TP1–TP2)
├── Rapport_Projet08_Digits.pdf   ← rapport complet
└── *.png                         ← figures utilisées dans ce README
```

## Démarche

<p align="center"><img src="pipeline.png" width="95%" alt="Protocole expérimental"></p>

1. **TP1 — Exploration** : dimensions, types, valeurs manquantes, doublons, équilibre des classes, distribution des pixels.
2. **TP2 — Prétraitement** : découpage stratifié 80/20 (`random_state = 42`), `MinMaxScaler` ajusté **sur le train uniquement**, sauvegarde vérifiée dans `digits_data.npz`.
3. **TP3 — Supervisé** : KNN, SVM et Random Forest optimisés par validation croisée stratifiée à 5 plis, puis évalués une seule fois sur le test.
4. **TP4 — Clustering** : K-Means et classification hiérarchique de Ward (k = 8, 10, 12), silhouette, PCA, profils des clusters.
5. **TP5 — Analyse** : erreurs visuelles, test de McNemar, intervalles bootstrap, stabilité sur 5 découpages, limites.

## Reproduire les résultats

**En local**
```bash
git clone https://github.com/bouzzaitfatimazahra/Projet08-Reconnaissance-Chiffres-Manuscrits.git
cd Projet08-Reconnaissance-Chiffres-Manuscrits
pip install -r requirements.txt
jupyter notebook
```
Exécuter `TP1_TP2_Code.ipynb`, puis `TP3_TP5_Code.ipynb`, de haut en bas. Toutes les graines aléatoires sont fixées à 42.

**Sur Google Colab** : cliquer sur le badge « Open in Colab » en haut de cette page. Le notebook TP3–TP5 télécharge automatiquement `digits_data.npz` s'il n'est pas présent.

## Données

Jeu **Digits** de scikit-learn (`load_digits`) : 1 797 images 8 × 8, valeurs de 0 à 16, 10 classes.
Il s'agit de la partie test du corpus UCI *Optical Recognition of Handwritten Digits* (Alpaydin & Kaynak, 1998),
licence **CC BY 4.0**, DOI [10.24432/C50P49](https://doi.org/10.24432/C50P49). Usage pédagogique.

## Équipe

- Khadija GRINE
- Khadija HAFIDI
- Fatima Zahra BOUZZAIT

**Encadrant :** Pr. Haytham ETTAZI

## Références principales

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- Cortes, C., & Vapnik, V. (1995). *Support-vector networks*. Machine Learning, 20(3).
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1).
- Ward, J. H. (1963). *Hierarchical grouping to optimize an objective function*. JASA, 58(301).

La liste complète figure dans le rapport ([Rapport_Projet08_Digits.pdf](Rapport_Projet08_Digits.pdf)).
