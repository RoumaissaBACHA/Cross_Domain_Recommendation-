# Des livres aux films : recommandation inter-domaines en démarrage à froid

Projet de Master en intelligence artificielle consacré à la recommandation de films à partir des préférences de lecture, sans historique de films disponible pour le nouvel utilisateur.

Le projet comprend un notebook expérimental et une application web interactive permettant de comparer les recommandations produites par plusieurs modèles.

## 1. Objectif et méthodologie

Le domaine source est **Books** et le domaine cible est **Movies_and_TV**, issus du jeu de données [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).

Le prétraitement consiste à supprimer les doublons, conserver les notes supérieures ou égales à 4, identifier les utilisateurs communs aux deux domaines et appliquer un filtrage 5-core itératif. Les utilisateurs sont répartis en trois ensembles disjoints : entraînement (70 %), validation (10 %) et test (20 %).

Pour un utilisateur en démarrage à froid, seuls ses livres sont utilisés pour établir son profil. Ses films appréciés sont réservés à l'évaluation.

| Données après prétraitement | Nombre |
| :--- | ---: |
| Utilisateurs communs | 46 885 |
| Livres | 57 312 |
| Films et séries | 45 826 |
| Interactions positives Books | 620 257 |
| Interactions positives Movies_and_TV | 738 888 |
| Utilisateurs d'entraînement | 32 819 |
| Utilisateurs de validation | 4 688 |
| Utilisateurs de test | 9 378 |
| Films classables (catalogue d'entraînement) | 45 794 |

### Méthodes comparées

- **Popularité** : classe les films selon leur nombre d'interactions positives dans le train.
- **kNN inter-domaines** : exploite les co-occurrences entre les livres et les films appréciés par les mêmes utilisateurs. Une correction des associations et de l'effet de popularité est étudiée.
- **CMF (Collective Matrix Factorization)** : apprend un espace latent commun aux livres et aux films.
- **EMCDR (Embedding and Mapping for Cross-Domain Recommendation)** : apprend deux espaces latents distincts, puis une fonction de transfert du profil livres vers le profil films. Les variantes linéaire, MLP et MLP avec affinage BPR sont comparées dans le notebook.

Le classement est évalué sur l'intégralité du catalogue de films classables (full ranking), avec **Recall@10/20**, **NDCG@10/20** et **HR@10/20**. Les hyperparamètres sont sélectionnés d'après le NDCG@20 sur la validation.

## 2. Organisation du projet

```text
projet_cdr/
├── README.md
├── cdr.ipynb                   # Prétraitement, entraînement et validation
├── plateforme.zip              # Code de la démonstration web
├── rapportRS.pdf               # Article scientifique
└── cdr_data/                   # Données et artefacts générés par le notebook
    ├── raw/                    # Fichiers Amazon téléchargés
    └── amazon_maxNone_k5_t4.0_s42/
        ├── R_books.npz
        ├── R_movies.npz
        ├── users.npy
        ├── books.npy
        ├── movies.npy
        ├── split.npz
        ├── log.json
        ├── titres.json         # Généré au lancement, si absent
        └── resultats/
            ├── cmf_best.pt
            ├── emcdr_best.pt
            ├── baselines.csv
            ├── knn_grille_val.csv
            ├── cmf_grille_val.csv
            ├── cmf_foldin_val.csv
            ├── emcdr_pretrain_val.csv
            ├── emcdr_mapping_val.csv
            └── autres sorties (statistiques, scores, figures)
```

Le dossier `cdr_data/` est généré localement ou sur Colab ; il n'est pas nécessaire de le versionner dans GitHub.

L'archive `plateforme.zip` contient :

```text
backend/
└── app.py                      # API FastAPI et chargement des modèles
frontend/
└── index.html                  # Interface web
titres.py                       # Récupération des titres et images
LANCER_DANS_COLAB.py            # Cellule de lancement Colab
```

## 3. Prérequis

- Un compte [Google Colab](https://colab.research.google.com/).
- Une connexion Internet pour récupérer les données Amazon et les métadonnées.
- Pour l'entraînement, un runtime GPU est recommandé (T4 si disponible).
- Pour la démonstration, les modèles exportés sont chargés sur CPU ; il n'est pas nécessaire de les réentraîner.

Bibliothèques utilisées : Python, NumPy, pandas, SciPy, PyArrow, PyTorch, Matplotlib, requests, huggingface_hub, FastAPI et Uvicorn.

## 4. Étape 1 : exécuter le notebook

1. Télécharger `cdr.ipynb` et `plateforme.zip` depuis le dépôt.
2. Ouvrir Google Colab et importer `cdr.ipynb` avec **Fichier → Importer le notebook**.
3. Dans **Exécution → Modifier le type d'exécution**, sélectionner un GPU pour l'entraînement.
4. Vérifier les paramètres de la première cellule :

   ```python
   SYNTHETIC = False
   MAX_USERS = None
   USE_DRIVE = False
   SEED, K_CORE, POS_THRESHOLD = 42, 5, 4.0
   ```

   Le mode synthétique est réservé aux tests rapides du code. Les résultats scientifiques reposent sur les données Amazon réelles.

5. Exécuter les cellules dans l'ordre jusqu'à la fin de l'étape 5 (EMCDR), puis le diagnostic MSE. Le notebook effectue le téléchargement des fichiers de notes si nécessaire, le prétraitement, le découpage, l'entraînement, le réglage sur validation et l'export des résultats.
6. L'étape 5 crée `sauvegarde_resultats.zip`. Le télécharger depuis le panneau **Fichiers** de Colab (menu du fichier → Télécharger), ou exécuter :

   ```python
   from google.colab import files
   files.download("sauvegarde_resultats.zip")
   ```

L'archive contient le contenu du cache `amazon_maxNone_k5_t4.0_s42` : matrices, identifiants, découpage, modèles et résultats. Elle ne contient pas le code de la plateforme. Conserver également `plateforme.zip`.

> Le notebook fourni est configuré avec `RUN_TEST = False`. Les résultats enregistrés concernent la validation ; aucune performance de test finale n'est présentée dans cette version.

## 5. Étape 2 : lancer la plateforme dans Google Colab

Si les modèles ont déjà été entraînés et que les deux archives sont disponibles, cette étape peut être exécutée dans un nouveau notebook Colab **sans relancer l'entraînement**.

### A. Importer les deux archives

Dans le panneau **Fichiers** de Colab, téléverser les fichiers suivants dans `/content` :

- `plateforme.zip` : application web.
- `sauvegarde_resultats.zip` : données traitées, modèles et métriques exportés à l'étape 1.

Dans une cellule, préparer le dossier attendu par la plateforme :

```python
%cd /content
!mkdir -p cdr_data/amazon_maxNone_k5_t4.0_s42
!unzip -o -q sauvegarde_resultats.zip -d cdr_data/amazon_maxNone_k5_t4.0_s42
```

**Autre cas :** si le projet complet est déjà extrait ou que `cdr_data/` est présent dans la session du notebook d'entraînement, cette extraction n'est pas nécessaire. Il suffit de se placer dans le dossier contenant à la fois `cdr_data/` et `plateforme.zip`.

Vérifier que le cache contient bien `split.npz`, `R_books.npz`, `R_movies.npz` et les deux checkpoints dans `resultats/`.

### B. Exécuter le fichier de lancement

Le fichier `LANCER_DANS_COLAB.py` est inclus dans `plateforme.zip`. Son contenu est une cellule Colab (elle contient des commandes `!`, propres à IPython).

Pour afficher le contenu de cette cellule :

```python
from zipfile import ZipFile
with ZipFile("plateforme.zip") as z:
    print(z.read("LANCER_DANS_COLAB.py").decode("utf-8"))
```

Copier le contenu affiché dans une nouvelle cellule Colab et l'exécuter. Le script :

1. Extrait `plateforme.zip` dans le dossier `app/`.
2. Installe FastAPI et Uvicorn.
3. Recherche le cache Amazon contenant le fichier `split.npz`.
4. Génère `titres.json` si nécessaire, en récupérant les titres et images des produits depuis les métadonnées Amazon.
5. Démarre le serveur Uvicorn sur le port 8000 et affiche un lien Colab.

**Cliquer sur le lien affiché pour ouvrir l'application.** Le premier lancement peut être long à cause de la récupération des métadonnées. Les métadonnées servent à l'affichage des titres et des images, pas à l'entraînement des modèles.

La plateforme reste accessible tant que la session Colab et le serveur restent actifs. En cas de réinitialisation du runtime, réimporter les archives et relancer la cellule. Si possible, conserver aussi `titres.json` dans le dossier du cache pour éviter une nouvelle récupération.

## 6. Utilisation de l'application web

1. Rechercher un ou plusieurs livres appréciés et les ajouter à l'étagère virtuelle, ou sélectionner un lecteur de validation.
2. Choisir de recevoir **10 ou 20 films**.
3. Cliquer sur **Recommander des films**.
4. Comparer côte à côte les listes CMF, EMCDR (MLP avec affinage BPR), kNN et Popularité.
5. Cliquer sur **Afficher les résultats exportés** pour consulter les métriques issues des CSV du notebook.

Pour un lecteur de validation, le badge « Vu » indique qu'un film recommandé appartient aux interactions positives observées et réservées à l'évaluation. L'absence de badge ne signifie pas que le film est détesté. Le profil manuel ne dispose pas de vérité terrain, donc ses recommandations ne constituent pas une mesure de performance.

## 7. Résultats expérimentaux

Les valeurs ci-dessous sont les NDCG@20 de validation enregistrés dans les sorties du notebook fourni (une seule graine, résultats arrondis).

| Méthode | NDCG@20 |
| :--- | ---: |
| Popularité | 0,0289 |
| kNN corrigé final | 0,0347 |
| CMF | 0,0345 |
| EMCDR linéaire | 0,0322 |
| EMCDR MLP | 0,0323 |
| EMCDR MLP + BPR | 0,0323 |

Les deux meilleures valeurs sont très proches ; la comparaison doit être confirmée par une évaluation finale sur test et des répétitions. Le tableau de la plateforme affiche les CSV disponibles : la grille kNN exportée contient les configurations intermédiaires, tandis que le meilleur kNN final apparaît dans les sorties du notebook. Les résultats non mesurés ne sont pas remplacés par des valeurs fictives.

## 8. Publication et reproductibilité

Pour un dépôt GitHub léger, versionner `README.md`, `cdr.ipynb`, `plateforme.zip` (ou ses sources extraites) et `rapportRS.pdf` si sa diffusion est autorisée. Les tableaux agrégés et figures sans identifiants individuels peuvent être copiés dans un dossier `resultats/`.



Exemple de contenu pour un fichier `.gitignore` :

```gitignore
cdr_data/
sauvegarde_resultats.zip
projet_cdr.zip
app/
.ipynb_checkpoints/
__pycache__/
.venv/
*.pt
```

## 9. Références

- [Amazon Reviews 2023 — McAuley Lab](https://amazon-reviews-2023.github.io/)
- Singh, A. P. et Gordon, G. J. (2008). *Relational Learning via Collective Matrix Factorization*. KDD. [DOI](https://doi.org/10.1145/1401890.1401969)
- Man, T. et al. (2017). *Cross-Domain Recommendation: An Embedding and Mapping Approach*. IJCAI. [Article](https://www.ijcai.org/proceedings/2017/343)
- Rendle, S. et al. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI. [Article](https://proceedings.mlr.press/r7/rendle09a.html)

