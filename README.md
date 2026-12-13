# cbir-engine — Recherche d'images par le contenu (CBIR)

Moteur de recherche d'images par le contenu (*Content-Based Image Retrieval*)
fondé sur les descripteurs visuels classiques — couleur, texture, contours,
forme — implémentés **from scratch, en bibliothèque standard Python
uniquement** : aucune dépendance externe, pas même Pillow ou NumPy. La
lecture/écriture PNG est faite à la main (`zlib` + `struct`, filtres
None/Sub/Up/Average/Paeth), le format natif de démonstration est PPM/PGM.

**Auteur / mainteneur :** Sofiane, étudiant en licence informatique à
l'Université Paris Cité ([@x0Sofiane](https://github.com/x0Sofiane)).
Projet personnel de portfolio, licence MIT.

## Principe

On ne cherche pas une image par son nom, mais par **ressemblance visuelle** :
chaque image indexée est résumée par un ensemble de descripteurs numériques ;
une image requête est décrite de la même façon, puis comparée à toutes les
images de l'index. Les plus proches (plus petite distance) sont renvoyées.

```
image ──► descripteurs ──► fusion pondérée ──► distance ──► top-k
              ▲                                            ▲
index JSON ───┴── descripteurs précalculés ────────────────┘
```

## Descripteurs

### Histogrammes de couleur (RGB et HSV)

- **RGB quantifié** : chaque canal est découpé en 4 intervalles de [0, 255],
  soit 4³ = **64 cases**. La case d'un pixel `(r, g, b)` quantifié est
  `(r·4 + g)·4 + b`.
- **HSV quantifié** : teinte 12 × saturation 4 × valeur 4 = **192 cases**.
  La teinte sépare mieux les couleurs perçues que les canaux RGB corrélés.

Les deux sont normalisés L1 : `h_i ← h_i / Σ_j h_j` (somme = 1), ce qui rend
la comparaison indépendante de la taille de l'image. Limite connue : un
histogramme global ignore la disposition spatiale des couleurs.

### LBP — Local Binary Patterns (texture)

Pour chaque pixel intérieur de l'image en niveaux de gris, on compare ses
8 voisins au pixel central :

```
code = Σ_{p=0..7} s(voisin_p − centre) · 2^p,   s(x) = 1 si x ≥ 0, sinon 0
```

On ne retient que les motifs **uniformes** (au plus 2 transitions 0/1 en
parcourant le code circulairement), rangés selon leur nombre de bits à 1
(0 à 8) ; les motifs non uniformes partagent une 10ᵉ case. L'histogramme
(**10 cases**, normalisé L1) décrit la micro-texture : zones plates, coins,
arêtes, points. Invariant aux changements monotones d'éclairage, car seuls
des signes de différences comptent.

### GLCM — matrice de co-occurrence (texture)

Les niveaux de gris sont quantifiés sur 16 niveaux. Pour un décalage
`(dx, dy)`, `P[i][j]` est la probabilité qu'un pixel de niveau `i` ait un
voisin au décalage donné de niveau `j` (matrice symétrisée et normalisée).
Cinq caractéristiques en sont extraites, moyennées sur 4 directions
(0°, 45°, 90°, 135°) pour une invariance approximative à la rotation :

| Caractéristique | Formule | Interprétation |
|---|---|---|
| Contraste | `Σ (i−j)² · P[i][j]` | variations locales d'intensité |
| Énergie | `Σ P[i][j]²` | uniformité de la texture |
| Homogénéité | `Σ P[i][j] / (1 + \|i−j\|)` | proximité des niveaux voisins |
| Corrélation | `Σ (i−μ_i)(j−μ_j)P[i][j] / (σ_i σ_j)` | dépendance linéaire |
| Dissimilarité | `Σ \|i−j\| · P[i][j]` | écart moyen des niveaux |

### Orientation des contours

Gradient de Sobel en chaque pixel ; l'orientation `θ = atan2(Gy, Gx) mod π`
(un contour n'a pas de sens) est accumulée dans **8 secteurs**, pondérée par
la magnitude `√(Gx² + Gy²)`, puis normalisée L1. Distingue par exemple des
rayures horizontales d'un damier.

### Moments de Hu (forme)

À partir des moments centraux normalisés `η_pq = μ_pq / μ_00^(1+(p+q)/2)`,
les 7 invariants de Hu sont invariants (en théorie) à la translation, à
l'échelle et à la rotation. Exemples : `h₁ = η₂₀ + η₀₂`,
`h₂ = (η₂₀ − η₀₂)² + 4η₁₁²`. Comme leurs valeurs sont minuscules
(10⁻⁵ à 10⁻¹²), on applique la transformée `−signe(h)·log₁₀|h|`.

## Fusion pondérée et métriques

Chaque descripteur a un poids configurable (défauts : `color_rgb` 1,0 ;
`color_hsv` 0,7 ; `lbp` 1,0 ; `edge_orientation` 0,5 ; `glcm` 0,5 ;
`hu` 0,3 ; un poids à 0 désactive le descripteur). La fusion dépend de la
métrique :

- **`intersection`** et **`chi_square`** (métrique par défaut) ne concernent
  que les descripteurs histogrammes (valeurs ≥ 0) : chaque bloc est
  normalisé L1 puis pondéré pour que le vecteur fusionné somme à 1. Les
  blocs GLCM/Hu, à valeurs signées et échelles hétérogènes, en sont exclus —
  choix assumé et documenté. Un bloc vide (image unie, aucun contour) voit
  son poids redistribué sur les blocs présents.
- **`euclidean`** et **`cosine`** utilisent tous les descripteurs : racine
  carrée sur les histogrammes (atténue les cases dominantes), mise à
  échelle bornée des GLCM/Hu (sans quoi le contraste GLCM, jusqu'à ~50,
  écraserait l'énergie, entre 0 et 1), puis normalisation L2 de chaque bloc
  et multiplication par `√poids`.

Toutes les métriques sont ramenées à une **distance** (plus petit = plus
proche) :

```
intersection : d = 1 − Σ min(a_i, b_i)
chi_square   : d = ½ Σ (a_i − b_i)² / (a_i + b_i)     (termes nuls ignorés)
euclidean    : d = √( Σ (a_i − b_i)² )
cosine       : d = 1 − (a·b) / (‖a‖ ‖b‖)
```

Remarque : en mode euclidien/cosinus, chaque bloc fusionné a une norme fixe
(`√poids`), donc tous les vecteurs fusionnés ont la même norme et les deux
métriques produisent **exactement le même classement** — c'est visible dans
le benchmark ci-dessous, ce n'est pas un bug.

## Architecture

```
cbir/
├── image_io.py     PNG (zlib/struct) et PPM/PGM, classe Image
├── descriptors.py  histogrammes RGB/HSV, LBP, GLCM, contours, Hu
├── metrics.py      distances + fusion pondérée
├── index.py        index persistant JSON, recherche top-k (balayage exact)
├── dataset.py      génération du jeu synthétique déterministe
├── benchmark.py    précision@k, MAP, temps (leave-one-out)
├── api.py          API JSON + page de démo (http.server)
└── cli.py          interface en ligne de commande
tests/              unittest : descripteurs, métriques, index, CLI, API
```

L'index JSON stocke les descripteurs bruts de chaque image ; la fusion est
recalculée à la requête, donc on peut changer poids et métrique sans
réindexer. La recherche est un balayage linéaire exact, adapté à quelques
milliers d'images.

## Utilisation

Prérequis : Python ≥ 3.10, rien d'autre.

```bash
# 1. Générer le jeu de démonstration synthétique (6 classes, graine fixe)
python -m cbir generate-dataset --output dataset --per-class 20 --size 64 --seed 42

# 2. Indexer un répertoire d'images (étiquette = nom du dossier parent)
python -m cbir index --input dataset --output index.json

# 3. Rechercher par image d'exemple ou par identifiant indexé
python -m cbir query --index index.json --image dataset/red_circles/red_circles_000.ppm --k 5
python -m cbir query --index index.json --id red_circles/red_circles_000.ppm --metric cosine
python -m cbir query --index index.json --id red_circles/red_circles_000.ppm \
    --weights '{"lbp": 2, "hu": 0}' --json

# 4. Inspecter les descripteurs d'une image
python -m cbir describe --image dataset/blue_squares/blue_squares_000.ppm

# 5. Benchmark reproductible (génère le dataset s'il est absent)
python -m cbir benchmark --dataset dataset --output benchmark.json

# 6. API web + page de démo
python -m cbir serve --index index.json --port 8000
# puis ouvrir http://127.0.0.1:8000/
```

Exemple de sortie réelle (requête `red_circles_000`, métrique par défaut) :

```
  1. red_circles/red_circles_014.ppm               red_circles          distance=0.0364
  2. red_circles/red_circles_010.ppm               red_circles          distance=0.0505
  3. red_circles/red_circles_017.ppm               red_circles          distance=0.0639
  4. orange_dots/orange_dots_017.ppm               orange_dots          distance=0.0678
  5. orange_dots/orange_dots_019.ppm               orange_dots          distance=0.0703
```

### API

| Route | Description |
|---|---|
| `GET /` | page de démo (envoi d'une image PNG/PPM/PGM) |
| `GET /api/health` | `{"status": "ok", "images": N}` |
| `GET /api/stats` | nombre d'images par classe, métriques disponibles |
| `GET /api/images` | identifiants et étiquettes indexés |
| `POST /api/query` | `{"image_base64": "…", "k": 5, "metric": "chi_square"}` ou `{"id": "…", …}` → top-k avec distances et scores |

Aucune authentification : c'est un outil local de démonstration.

## Jeu de démonstration

Aucune image sous copyright : 6 classes **procédurales** (`red_circles`,
`blue_squares`, `green_triangles`, `yellow_stripes`, `purple_checker`,
`orange_dots`) générées par `cbir/dataset.py` avec positions, tailles,
nuances et bruit aléatoires mais **déterministes** (graine 42 par défaut :
deux générations produisent des fichiers identiques octet pour octet, ce que
vérifie un test). Le dataset et l'index sont exclus du dépôt par `.gitignore`
et régénérables en une commande.

## Résultats du benchmark (mesurés, non embellies)

Protocole : 120 images (6 classes × 20, 64×64, graine 42), chaque image
sert de requête contre les 119 autres (*leave-one-out*) ; un résultat est
pertinent s'il partage l'étiquette de la requête. Précision@k = fraction de
pertinents dans les k premiers ; MAP = moyenne des précisions moyennes.
Mesures du 13 décembre 2026, Python 3.12.3, machine de développement
(les temps sont indicatifs et dépendent de la machine ; les scores de
qualité sont déterministes et reproductibles avec la commande ci-dessus).

Indexation : **5,19 s pour 120 images (43,2 ms/image)**.

| Métrique | P@1 | P@5 | P@10 | MAP | Requête moy. |
|---|---|---|---|---|---|
| intersection | 1,0000 | 0,9483 | 0,8800 | **0,8189** | 8,3 ms |
| chi_square | 1,0000 | **0,9600** | **0,9008** | 0,7972 | 6,2 ms |
| euclidean | 0,9833 | 0,9133 | 0,7950 | 0,7062 | 13,4 ms |
| cosine | 0,9833 | 0,9133 | 0,7950 | 0,7062 | 15,3 ms |

Précision@5 par classe (chi_square) : `blue_squares` 0,97 ;
`green_triangles` 1,00 ; `orange_dots` 0,98 ; `purple_checker` 0,93 ;
`red_circles` 0,95 ; `yellow_stripes` 0,93.

Lecture honnête de ces chiffres : les classes synthétiques sont très
séparables par la couleur, donc ces scores **ne prédisent rien** sur des
photos réelles. Le fait intéressant est comparatif : les métriques
d'histogrammes (intersection, chi-carré) battent l'euclidien/cosinus sur
ce jeu, malgré l'ajout des blocs GLCM/Hu dans ces derniers — le fond clair
commun domine les histogrammes et les caractéristiques de texture/forme
ajoutent du bruit autant que du signal ici. D'où le choix de `chi_square`
comme métrique par défaut.

## Tests

```bash
python -m unittest discover -s tests -v
```

39 tests (descripteurs sur images connues : image unie, damier, rayures ;
invariance des moments de Hu à la translation ; métriques et fusion ;
index et persistance JSON ; déterminisme du dataset ; CLI de bout en bout ;
API HTTP sur port éphémère). Résultat à la livraison : **39 tests, OK**
(~2,4 s). CI GitHub Actions sur Python 3.10 → 3.13, avec smoke test CLI.

## Limites

- **Pas de deep learning** : descripteurs classiques, donc pas de
  compréhension sémantique (un chat roux et un renard resteront « proches »
  en couleur/texture). C'est un choix pédagogique assumé.
- **Descripteurs globaux** : pas de découpage spatial ni de points d'intérêt
  (SIFT/ORB) ; sensibles à la position et à la taille relative des objets,
  et au fond dominant.
- **Rotation/échelle** : invariance seulement partielle (LBP non invariant à
  la rotation dans cette version, GLCM moyennée sur 4 directions, Hu
  théoriquement invariant mais calculé sur l'intensité brute).
- **Formats** : PNG 8 bits non entrelacé et PPM/PGM uniquement ; pas de
  JPEG/WebP (décodage JPEG from scratch hors périmètre). L'alpha PNG est
  ignoré.
- **Passage à l'échelle** : balayage linéaire exact et index JSON ; au-delà
  de quelques milliers d'images, il faudrait un index approximatif
  (LSH, IVF, HNSW) et un stockage binaire.
- **Vitesse** : Python pur sans NumPy, ~43 ms/image à l'indexation en
  64×64 ; les grandes images coûteraient proportionnellement plus (pas de
  redimensionnement préalable implémenté).
- **Benchmark synthétique** : classes procédurales faciles ; les scores ne
  valent que comme comparaison entre métriques/poids, pas comme promesse
  sur données réelles.

## Feuille de route

- [ ] Histogrammes spatiaux (découpage en grille 2×2 / 3×3) et LBP
      multi-échelle invariant à la rotation.
- [ ] Redimensionnement préalable configurable à l'indexation.
- [ ] Évaluation sur un jeu réel libre de droits (ex. sous-ensemble
      d'images du domaine public) avec le même protocole.
- [ ] Recherche approximative (LSH) et index SQLite optionnel.
- [ ] Retour de pertinence (*relevance feedback* type Rocchio) dans la démo.
- [ ] Comparaison optionnelle avec des embeddings pré-entraînés, en gardant
      le cœur stdlib comme référence.

## Licence

MIT — voir [LICENSE](LICENSE). Copyright © 2026 Sofiane.
