# RS-CDR — Recommandation inter-domaines en démarrage à froid

**BACHA Roumaissa, ELIDRISSY Nouhaila et QASSIMI Sara**  
Master IA2I — FST, Université Cadi Ayyad, Maroc

Notre projet vise à recommander des films et des séries à un utilisateur à partir de ses préférences de lecture, sans utiliser son historique de films. Il compare CMF et EMCDR sur Amazon Reviews 2023, ainsi que les méthodes de référence Popularité et kNN inter-domaines.

## 1. Contenu du dépôt

```text
├── .gitignore
├── README.md
├── entrainement_CDR.ipynb         # Données, prétraitement, entraînement, validation et MSE
├── evaluation_metriques_CDR.ipynb # Évaluation finale des modèles sans réentraînement
└── plateforme.zip                # Application web et script de lancement Colab
```

**Les dossiers de données, les checkpoints et les archives de sauvegarde ne sont pas inclus dans GitHub.** Ils sont générés automatiquement lors de l'exécution du notebook d'entraînement. Ce choix permet de garder le dépôt léger et de ne pas diffuser les historiques individuels.

Pour reproduire le projet depuis zéro, suivre les étapes ci-dessous dans l'ordre.

## 2. Prérequis

- Ouvrir [Google Colab](https://colab.research.google.com/) avec un compte Google.
- Télécharger le dépôt avec **Code → Download ZIP** sur GitHub, puis décompresser cette archive sur son ordinateur.
- Choisir un environnement GPU dans **Exécution → Modifier le type d'exécution** (Tesla T4 si disponible).
- Disposer d'une connexion Internet et de suffisamment de mémoire et d'espace temporaire Colab. Le téléchargement des deux fichiers de notes et les recherches d'hyperparamètres peuvent prendre du temps.

Le notebook utilise Python, pandas, NumPy, SciPy, PyTorch, PyArrow, requests, Matplotlib et huggingface_hub. La plateforme installe FastAPI et Uvicorn lors de son lancement.

## 3. Étape 1 — Prétraitement et entraînement

1. Dans Colab, choisir **Fichier → Importer le notebook**, puis ouvrir `entrainement_CDR.ipynb` depuis le dossier décompressé.
2. Activer le GPU. Dans une cellule au début du notebook, vérifier que le répertoire courant est `/content` :

   ```python
   %cd /content
   ```

3. Utiliser les paramètres suivants dans la première cellule de configuration :

   ```python
   SYNTHETIC = False
   MAX_USERS = None
   USE_DRIVE = False
   SEED, K_CORE, POS_THRESHOLD = 42, 5, 4.0
   ```

   Le mode synthétique est réservé au dépannage et ne reproduit pas les résultats de notre article. `USE_DRIVE = False` permet de travailler sans monter Google Drive.

4. Exécuter les cellules de l'étape 1 jusqu'à l'étape 5 (EMCDR), puis la cellule **MSE des mappings sur les users train**. Conserver `RUN_TEST = False` dans l'étape 3 : l'évaluation finale est traitée séparément dans le second notebook.

   Le notebook télécharge automatiquement les données de notes **Books** et **Movies_and_TV** depuis [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (avec repli sur Hugging Face), construit les matrices et le découpage, entraîne les modèles sur le train et sélectionne les configurations sur la validation.

   Ne pas exécuter la cellule de lancement de la plateforme avant d'avoir téléversé `plateforme.zip`. Le montage de Google Drive à la fin du notebook n'est pas nécessaire pour cette procédure.

5. À la fin de l'étape 5, le message suivant s'affiche :

   ```text
   Archive créée : sauvegarde_resultats.zip
   ```

   Télécharger cette archive sur l'ordinateur depuis le panneau **Fichiers** de Colab ou avec une nouvelle cellule :

   ```python
   from google.colab import files
   files.download("/content/sauvegarde_resultats.zip")
   ```

   **Conserver cette sauvegarde.** Elle contient notamment les matrices, les identifiants, le découpage, les deux checkpoints et les résultats exportés. Elle est nécessaire pour l'évaluation et la démonstration dans une nouvelle session, mais elle n'est pas à publier sur GitHub.

### Contrôles attendus

| Données après prétraitement | Books | Movies_and_TV |
|---|---:|---:|
| Utilisateurs communs | 46 885 | 46 885 |
| Items | 57 312 | 45 826 |
| Interactions positives (notes ≥ 4) | 620 257 | 738 888 |

Le split par utilisateurs est de 32 819 en train, 4 688 en validation et 9 378 en test. Le catalogue d'évaluation comprend 45 794 films connus dans le train. Les films des utilisateurs froids sont masqués à l'inférence ; seuls leurs livres servent à construire leur profil.

## 4. Étape 2 — Reproduire les métriques de validation et de test

Cette étape réutilise les poids issus de l'étape 1. **Aucun réentraînement des modèles n'est nécessaire.**

1. Ouvrir `evaluation_metriques_CDR.ipynb` dans Colab en activant un GPU.
2. Dans une nouvelle session, téléverser `sauvegarde_resultats.zip` dans le panneau **Fichiers**, à la racine `/content`. Si le dossier de données de l'étape 1 est déjà présent dans cette session, le notebook peut le réutiliser.
3. Vérifier dans la première cellule que les chemins sont les suivants :

   ```python
   ROOT = Path('/content')
   TAG = 'amazon_maxNone_k5_t4.0_s42'
   D = ROOT / 'cdr_data' / TAG
   OUT = D / 'resultats'
   ```

   Ne pas ajouter un second dossier `cdr_data` ni modifier ROOT vers Google Drive. Le fichier ZIP doit porter exactement le nom `sauvegarde_resultats.zip`. Le notebook extrait lui-même les fichiers nécessaires si le cache n'existe pas.

4. Exécuter les cellules dans l'ordre jusqu'à la validation. Le notebook affiche les six métriques (Recall, NDCG et HR à K = 10 et 20), puis un contrôle avec les scores de référence.

5. Pour reproduire le test final, uniquement si le contrôle validation affiche **Contrôle : OK**, passer à la section **Test final** et remplacer :

   ```python
   RUN_FINAL_TEST = False
   ```

   par :

   ```python
   RUN_FINAL_TEST = True
   ```

   Exécuter cette cellule, puis la dernière cellule d'export. Elle calcule aussi le test de Wilcoxon apparié sur NDCG@20 avec correction de Holm.

   > Si le contrôle validation signale un écart, ne pas lancer le test ni désactiver l'assertion : vérifier la configuration, les checkpoints et l'environnement logiciel. Les références sont celles de notre exécution ; un nouvel entraînement peut produire de légères différences selon le GPU ou la version de PyTorch.

6. Télécharger `cdr_metriques_completes.zip` (proposé par la dernière cellule). Après exécution complète du test, il contient :

   - `val_metriques.csv` : métriques de validation ;
   - `audit_validation.csv` : contrôle de reproduction ;
   - `test_metriques.csv` : métriques du test ;
   - `test_wilcoxon_holm.csv` : tests statistiques ;
   - `manifest.json` : paramètres et informations d'exécution.

Le ZIP de métriques est distinct de la sauvegarde des modèles. Il contient les tableaux agrégés, pas les checkpoints nécessaires à la plateforme.

## 5. Étape 3 — Lancer l'application web

### Option A : dans la session du notebook d'entraînement

Si les données traitées et les checkpoints sont toujours dans Colab, téléverser simplement `plateforme.zip` dans `/content`, puis exécuter la cellule de lancement située à la fin de `entrainement_CDR.ipynb` (elle commence par `!unzip -o -q plateforme.zip -d app`). Cliquer sur le lien affiché. Le lancement ne réentraîne pas les modèles.

### Option B : dans un nouveau notebook Colab

Cette option permet de démontrer l'application sans relancer l'entraînement.

1. Créer un nouveau notebook Colab (CPU suffisant pour l'application).
2. Téléverser dans le panneau **Fichiers** les deux archives :
   - `plateforme.zip`, récupérée sur GitHub ;
   - `sauvegarde_resultats.zip`, générée et téléchargée à l'étape 1.
3. Exécuter cette cellule pour reconstruire le dossier attendu :

   ```python
   %cd /content
   !mkdir -p cdr_data/amazon_maxNone_k5_t4.0_s42
   !unzip -o -q sauvegarde_resultats.zip -d cdr_data/amazon_maxNone_k5_t4.0_s42
   ```

4. Afficher le script de lancement inclus dans `plateforme.zip` :

   ```python
   from zipfile import ZipFile
   with ZipFile("/content/plateforme.zip") as z:
       print(z.read("LANCER_DANS_COLAB.py").decode("utf-8"))
   ```

5. Copier **tout le code affiché** dans une nouvelle cellule Colab et l'exécuter. Il extrait l'application, installe FastAPI et Uvicorn, récupère les titres et couvertures si nécessaire, puis démarre le serveur.
6. Cliquer sur le lien de la plateforme affiché par Colab.

Le premier lancement peut prendre du temps : le script `titres.py` parcourt les métadonnées Amazon en flux pour retrouver les titres et images des livres et films. Les métadonnées servent uniquement à l'affichage. La plateforme fonctionne tant que la session Colab reste active. Le fichier `titres.json` peut être conservé dans le cache pour éviter une nouvelle récupération.

### Utiliser l'interface

- Choisir des livres appréciés et les ajouter à l'étagère virtuelle, ou sélectionner un lecteur de validation.
- Choisir 10 ou 20 recommandations et cliquer sur **Recommander des films**.
- Comparer les listes produites par CMF, EMCDR (MLP+BPR), kNN final et Popularité.
- Afficher les résultats exportés par le notebook.

Pour un lecteur de validation, le badge **« Vu »** indique un film réellement aimé, retrouvé dans les recommandations. Pour un profil manuel, la vérité terrain n'est pas disponible ; l'absence de badge ne représente donc pas une erreur.

## 6. Résultats expérimentaux de référence

Les modèles ont été évalués sur le catalogue complet de films classables (full ranking), sans échantillonnage des candidats lors de l'évaluation. Les résultats ci-dessous proviennent de notre exécution avec la graine 42 ; ils sont arrondis à quatre décimales.

| Méthode | NDCG@20 validation | NDCG@20 test | Recall@20 test | HR@20 test |
|---|---:|---:|---:|---:|
| Popularité | 0,0289 | 0,0289 | 0,0292 | 0,1736 |
| kNN final | **0,0347** | 0,0333 | 0,0323 | 0,2260 |
| CMF | 0,0345 | **0,0341** | **0,0337** | **0,2388** |
| EMCDR linéaire | 0,0322 | 0,0329 | 0,0319 | 0,2290 |
| EMCDR MLP | 0,0323 | 0,0328 | 0,0319 | 0,2252 |
| EMCDR MLP+BPR | 0,0323 | 0,0328 | 0,0319 | 0,2252 |

CMF obtient le meilleur NDCG@20 au test (+17,8 % par rapport à Popularité). L'analyse Wilcoxon avec correction de Holm confirme les différences significatives de CMF et des deux mappings EMCDR par rapport à Popularité, mais ne permet pas de départager CMF et EMCDR au seuil de 5 %. Les résultats portent sur une seule graine d'entraînement.

### Diagnostic MSE du mapping EMCDR (train)

| Prédiction du facteur Films | MSE |
|---|---:|
| Vecteur moyen | 0,05157 |
| EMCDR linéaire | 0,04983 |
| EMCDR MLP | 0,04849 |
| EMCDR MLP+BPR | 0,04849 |

La MSE mesure l'écart entre les facteurs Films prédits par le mapping et les facteurs Films appris, et non une erreur de prédiction des notes. Les résultats détaillés à K = 10 et 20 peuvent être reproduits avec le notebook d'évaluation.

## 7. Dépannage rapide

| Problème | Solution |
|---|---|
| `FileNotFoundError: Archive attendue absente` | Vérifier que `sauvegarde_resultats.zip` est bien dans `/content`, avec ce nom exact. |
| `CUDA` indisponible | Activer un GPU Colab avant l'entraînement et l'évaluation. |
| `StopIteration` lors du lancement du site | Vérifier que l'archive de sauvegarde a été extraite dans `/content/cdr_data/amazon_maxNone_k5_t4.0_s42/` et contient `split.npz`. |
| Mémoire GPU insuffisante | Réduire `EVAL_BATCH` si nécessaire pour le classement, sans modifier le protocole ni le catalogue. |
| Session Colab réinitialisée | Réimporter le ZIP de sauvegarde précédemment téléchargé et le réutiliser, plutôt que de refaire tout l'entraînement. |

## 8. Références

- Singh, A. P. et Gordon, G. J. (2008). *Relational Learning via Collective Matrix Factorization*. KDD. [DOI](https://doi.org/10.1145/1401890.1401969)
- Man, T., Shen, H., Jin, X. et Cheng, X. (2017). *Cross-Domain Recommendation: An Embedding and Mapping Approach*. IJCAI. [Article](https://www.ijcai.org/proceedings/2017/343)
- Ben Jaafar, C., M’rhar, K. et Qassimi, S. (2024). *Knowledge Transfer for Cross-Domain Book Recommender System*. ICDTA, pp. 274–283. [DOI](https://doi.org/10.1007/978-3-031-68675-7_27)
- Rendle, S. et al. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI. [Article](https://proceedings.mlr.press/r7/rendle09a.html)
