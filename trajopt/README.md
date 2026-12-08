# TrajOpt — Prédiction & Optimisation de Trajectoire

Système avancé de prédiction et d'optimisation de trajectoire basé sur l'apprentissage par renforcement.

## Installation

### Prérequis

- Python 3.10+
- [Poetry](https://python-poetry.org/docs/#installation)

### Installation avec Poetry

```bash
# Cloner le repo et naviguer dans le dossier
cd trajopt

# Installer les dépendances
poetry install

# Activer l'environnement virtuel
poetry shell
```

### Commandes utiles

```bash
# Ajouter une dépendance
poetry add <package>

# Ajouter une dépendance de dev
poetry add --group dev <package>

# Mettre à jour les dépendances
poetry update

# Lancer les tests
poetry run pytest

# Lancer le linter
poetry run ruff check .
```

## Circuits d'entraînement

La bibliothèque `utils/track_library.py` décrit douze circuits, du plus simple
au plus exigeant. Chaque tracé est écrit comme une **suite de lignes droites et
de virages** (rayon, angle, sens), la façon dont les circuits sont publiés : les
rayons de courbe et les longueurs de ligne droite sont donc réels, et c'est la
limite d'adhérence du moteur physique qui fixe la vitesse au point de corde.

| Circuit | Longueur | Virages | Rayon min. | Largeur | Tags |
|---|---|---|---|---|---|
| `indianapolis_oval` | 4022 m | 4 | 256 m | 15,0 m | oval, high-speed, easy |
| `brands_hatch_indy` | 1929 m | 8 | 14 m | 11,0 m | short, hairpin, medium |
| `red_bull_ring` | 4318 m | 10 | 28 m | 13,0 m | permanent, high-speed, easy |
| `monza` | 5794 m | 11 | 28 m | 13,0 m | permanent, high-speed, chicane |
| `spa_francorchamps` | 7004 m | 19 | 22 m | 13,0 m | permanent, high-speed, long |
| `silverstone` | 5891 m | 17 | 25 m | 13,0 m | permanent, high-speed, medium |
| `catalunya` | 4675 m | 14 | 28 m | 13,0 m | permanent, technical, medium |
| `hockenheim` | 4573 m | 13 | 20 m | 13,0 m | permanent, hairpin, medium |
| `zandvoort` | 4258 m | 13 | 22 m | 12,0 m | permanent, narrow, hard |
| `hungaroring` | 4381 m | 14 | 25 m | 12,0 m | permanent, low-speed, hard |
| `interlagos` | 4309 m | 16 | 28 m | 12,0 m | technical, anticlockwise, hard |
| `monaco_street` | 3255 m | 17 | 10 m | 9,0 m | street, narrow, hairpin, hard |

### Ce que ces tracés sont, et ne sont pas

- Ce sont des **reconstructions schématiques** : la séquence de virages, leurs
  rayons, leur sens et les longueurs de ligne droite viennent de la géométrie
  publiée, et la longueur du tour est à moins de 1 % de la longueur réelle. Le
  plan est ressemblant, pas relevé au géomètre.
- La largeur est **uniforme** par circuit (`Track` ne modélise pas de largeur
  variable) ; la valeur retenue est représentative du circuit réel.
- Les circuits en **huit** (Suzuka) sont absents : leur plan se croise, alors que
  la surface roulable est construite comme un anneau (contour extérieur, bord
  intérieur en trou).
- `monaco_street` est un tracé **original** dans le caractère de Monaco, pas une
  reconstruction : le plan réel repasse à moins de 7 m de la ligne droite des
  stands, ce qui fusionne les deux brins sur une piste de 9 m de large. Ce qui
  est conservé, c'est le problème de conduite — 9 m de large, dix-sept virages
  lents, une épingle de 10 m de rayon, une chicane.

### Géométrie relevée

Les virages de ces reconstructions sont trop larges, et il en manque : sur
neuf circuits, l'optimum du simulateur y bat les GT3 réelles de 4 à 12 %
(voir « Face aux temps réels »). Par défaut (`paths.geometry: surveyed`), huit
circuits sont donc pris dans leur **relevé** (`utils/surveyed_tracks.py`) :
les lignes médianes OpenStreetMap et les largeurs satellite de la TUM
racetrack-database, copiées dans `data/surveyed/` avec leur licence (LGPL v3)
et leur provenance.
Les circuits gardent leur nom, si bien que les circuits d'évaluation retenus
hors de l'entraînement le restent, quelle que soit la géométrie. Les autres
(l'ovale d'exemple, Brands Hatch Indy, Monaco) restent schématiques.
Catalunya et Zandvoort n'ont pas de relevé du tracé couru aujourd'hui.
`paths.geometry=schematic` rend les tracés schématiques, ceux des runs
antérieurs aux relevés.

`Track` n'a qu'une largeur par circuit : un circuit relevé prend la médiane
des largeurs mesurées le long du tour.

| Circuit | Relevé | Longueur | Largeur médiane (min-max) | Optimum schématique | Optimum relevé | Tour réel | Écart |
|---|---|---|---|---|---|---|---|
| `indianapolis_oval` | `IMS.csv` | 4022 m | 15,3 m (15,3-15,3) | 54,22 s | 54,29 s | - | - |
| `red_bull_ring` | `Spielberg.csv` | 4316 m | 10,8 m (10,2-13,7) | 80,39 s | 88,41 s | 87,92 s | +0,6 % |
| `monza` | `Monza.csv` | 5791 m | 9,0 m (7,5-12,4) | 98,58 s | 108,35 s | 104,77 s | +3,4 % |
| `spa_francorchamps` | `Spa.csv` | 7001 m | 9,2 m (7,9-16,4) | 127,47 s | 141,11 s | 133,72 s | +5,5 % |
| `silverstone` | `Silverstone.csv` | 5887 m | 13,8 m (11,3-17,8) | 111,57 s | 119,34 s | 116,57 s | +2,4 % |
| `hockenheim` | `Hockenheim.csv` | 4570 m | 12,9 m (7,4-18,4) | 85,29 s | 97,37 s | 97,35 s | +0,0 % |
| `hungaroring` | `Budapest.csv` | 4377 m | 10,0 m (7,6-16,1) | 92,63 s | 103,50 s | 102,82 s | +0,7 % |
| `interlagos` | `SaoPaulo.csv` | 4305 m | 11,7 m (8,9-17,9) | 82,91 s | 91,12 s | 94,41 s | −3,5 % |

Les tours de référence relevés sont versionnés avec les autres
(`surveyed_laps` dans `data/reference_laps.json`), et
`tests/test_surveyed_tracks.py` tient chaque optimum entre −4 % et +8 % du
tour réel. Le plancher, c'est ce qu'un pilote parfait sans transitoire peut
gagner sur un vrai, plus l'écart entre séries. Le plafond laisse la place à ce
que la voiture ne modélise pas encore : le dénivelé (Spa, Interlagos), le
dévers et un appui qui compte vraiment.

### Génération

Les fichiers JSON sont un produit de build, pas une source versionnée :

```bash
poetry run python -m utils.track_library --out data/tracks
poetry run python -m utils.track_library --out data/tracks/surveyed --geometry surveyed
```

`mode=optimize` les régénère de lui-même s'ils manquent, dans `data/tracks/`
ou, pour la géométrie relevée, dans `data/tracks/surveyed/`.

## Entraînement multi-circuits

Un seul modèle est entraîné sur un **ensemble** de circuits : chaque worker
détient tout l'ensemble et **tire un circuit à chaque épisode**, de sorte que la
politique s'ajuste à une distribution de tracés plutôt qu'à un tour appris par
cœur. La ligne optimale, elle, est propre au circuit : l'export produit un
`data/optimal_traj_<circuit>.npy` par tracé.

```bash
# Tous les circuits de la bibliothèque (défaut)
poetry run python main.py

# Progression : d'abord les circuits rapides et larges
poetry run python main.py paths.tracks=easy
poetry run python main.py paths.tracks=hard

# Une sélection explicite, ou un seul circuit comme avant
poetry run python main.py "paths.tracks=[monza,spa_francorchamps]"
poetry run python main.py paths.tracks=null   # uniquement paths.track
```

Un tirage uniforme l'est **en épisodes, pas en pas** : un épisode qui boucle
dure un tour, un épisode qui échoue s'arrête au virage manqué. Sur `easy`, la
graine 0 boucle Indianapolis dès 200 000 pas et sort à la Würth Kurve du Red
Bull Ring jusqu'à la fin ; Indianapolis prend alors ≈ 70 % des 2 M pas. Le
tirage par défaut (`training.track_sampling=failure`) tire donc plus souvent
les circuits que la politique rate : après chaque rollout, le poids d'un
circuit vaut `track_sampling_floor + (1 − track_sampling_floor) × taux
d'échec`, mesuré sur ses `track_sampling_window` derniers épisodes ; un circuit
bouclé à chaque fois garde le plancher (0,25) pour ne pas être oublié.
TensorBoard trace le taux de tours et la part de tirage de chaque circuit
(`tracks/<circuit>/*`). Sur trois graines de `easy`, le taux de tours de
l'entraînement finit entre 0,80 et 0,89 au lieu de 0,52 à 0,61, l'écart moyen
à Indianapolis passe de +41,4 % à +34,5 %, et le Red Bull Ring est bouclé une
fois sur trois au lieu de jamais. `training.track_sampling=uniform` rétablit
le tirage uniforme.

Les effets sur trois graines de `easy` donnés ici et dans « Tâche
d'apprentissage » (tirage selon l'échec, recuit du bruit, choix de la
politique exportée) datent d'avant les relevés : tracés schématiques, écarts
à la référence d'avant la ligne en trois passes. Ils restent à remesurer sur
la géométrie par défaut.

Par défaut, `hungaroring` et `silverstone` sont **tenus à l'écart** de
l'entraînement (`paths.eval_tracks`, `paths.hold_out_eval_tracks`) et servent
à l'évaluation : ce qu'elle mesure est la conduite d'un circuit jamais vu.

Deux réglages suivent désormais la longueur du circuit au lieu d'être fixés
(`conf/env/default.yaml`) :

- `max_steps: null` — le budget d'épisode est exprimé en tours
  (`max_steps_lap_factor`, 3 tours au rythme de référence). Les 1500 pas réglés
  sur l'ovale de 607 m ne couvrent que 2 km des 7 km de Spa : chaque épisode y
  serait tronqué au tiers du tour.
- `num_checkpoints: null` — un checkpoint tous les `checkpoint_spacing` mètres
  (150 m). Quatre checkpoints font 150 m d'écart sur l'ovale mais 1,75 km à Spa.

`gamma` vaut 0,999, un horizon de 50 s : à 0,995 il était de 10 s, alors qu'un
tour de la bibliothèque dure une à deux minutes.

## Tâche d'apprentissage

**Observation** (31 dimensions, `envs/rl_environment.py`) : l'état de la
voiture (vitesse, vitesse latérale, lacet, dérive, braquage), sa position sur
la piste (écart latéral, erreur de cap, distances aux bords), quatre points de
la ligne médiane à 20, 50, 80 et 100 m en coordonnées polaires, la **courbure
moyenne de douze tronçons de piste jusqu'à 250 m devant**, et les commandes
précédentes. La courbure lointaine est ce qui permet de freiner à temps :
une GT3 lancée à 75 m/s freine sur ≈ 140 m, et au point de freinage des sept
plus longs freinages de la bibliothèque, les quatre points polaires n'avaient
pas bougé d'un dixième de degré. La progression absolue autour du tour a été
retirée : elle ne veut rien dire d'un circuit à l'autre.

**Actions** : une **pédale** dans [-1, 1], accélérateur au-dessus de zéro et
frein en dessous, et une **commande de braquage** exprimée en part du braquage
que la vitesse autorise. Avec deux axes accélérateur/frein, la politique
gaussienne appuyait sur les deux à la fois et freinait au hasard un pas sur
dix : la politique déterministe de l'export, qui ne freinait jamais, n'était
pas celle qui avait appris. En part du braquage maximal à l'arrêt, les trois
quarts de la course de commande étaient morts à 60 m/s.

**Bruit d'exploration** : l'écart en est resté un, plus discret. Avec le
tirage selon l'échec, la graine 0 bouclait le Red Bull Ring 18 fois sur 20
avec son bruit (écart-type 0,34 à 2 M pas, encore en baisse) et jamais sans :
le bruit faisait une part du freinage, la politique bruitée entrait à Remus à
26 m/s, sa moyenne à 37, et la moyenne sortait à chaque épingle.
`training.action_std_final` (0,05 par défaut) plafonne l'écart-type de
chaque action à partir de `action_std_anneal_start` (la moitié du lancement),
par un plafond qui descend géométriquement jusqu'à cette valeur à la fin ; sous
le plafond, PPO garde le sien (`train/std_cap`). Sur trois graines de `easy`,
avec le tirage selon l'échec, les tours exportés passent de +34,5 % à
**+24,8 %** (±2,2) à Indianapolis, et le Red Bull Ring de 1 graine sur 3 à 2
(+24,5 %). La graine 0 boucle alors le Red Bull Ring depuis 17 départs
aléatoires sur 20 sans bruit, contre 0 avant. Indianapolis ne se dégrade plus
en fin de lancement (+22 à +25 %, quand il remontait jusqu'à +30 à +46 %).
Mais le recuit fige ce qui est appris : la graine 1, qui n'avait pas encore
appris le Red Bull Ring à mi-lancement, ne l'apprend plus.
`training.action_std_anneal_lap_rate=0.5` fait attendre le recuit, à partir de
`action_std_anneal_start`, que chaque circuit boucle la moitié de ses
`track_sampling_window` derniers épisodes. Il descend ensuite de ce point à la
fin du lancement, et ne commence pas si ce n'est jamais le cas. Sur trois
graines, le Red Bull Ring est alors bouclé par les trois, mais 6 points plus
lentement (Indianapolis +33,2 %, Red Bull Ring +28,3 %) : l'option reste
désactivée par défaut.
`training.action_std_final=null` rend le bruit à PPO.

**Récompense** : la progression le long de la piste (0,1 par mètre), moins un
**coût par seconde** (0,5), plus les checkpoints et le bonus de tour. Un tour
rapporte donc d'autant plus qu'il est rapide, et rouler sous 5 m/s coûte plus
qu'il ne rapporte. Un épisode qui couvre moins de 10 m en 5 s s'arrête
comme un échec, au lieu de laisser la voiture stationner jusqu'à la fin du
budget.

**Mesure** : TensorBoard reçoit, par rollout, le taux de tours complets, la
part de checkpoints, le temps au tour et la cause de fin des épisodes
(`laps/*`), la santé de la physique (`physics/*`) et, tous les `eval_freq`
pas, un tour déterministe depuis la ligne sur chaque circuit d'entraînement et
chaque circuit tenu à l'écart, avec son écart à la référence quasi statique
(`eval/*` pour les premiers, `eval/held_out/*` pour les seconds). La meilleure
politique **sur les circuits d'entraînement** est gardée dans
`saved_model/best/` et c'est elle qui est exportée ; les circuits tenus à
l'écart mesurent la généralisation et ne choisissent rien. Choisie sur deux
circuits inconnus qu'elle ne bouclait pas, d'après la part qu'elle en
parcourait, la politique exportée le 27-10 ne bouclait plus l'un des circuits
sur lesquels elle s'entraînait, que la dernière politique bouclait. Le
classement : les tours bouclés, puis la part de checkpoints, puis l'écart
moyen des tours bouclés, même quand un circuit ne l'est pas encore. Bloquée
au même virage du Red Bull Ring à chaque évaluation, une politique gardait
sinon sa première, à 100 000 pas, et exportait Indianapolis à +137 % quand
les suivantes le bouclaient à +25 %.

Un tour depuis la ligne ne dit pas si la politique sait conduire : un tour
est chaotique, et un même lancement boucle le Red Bull Ring à une évaluation
et pas à la suivante. Avec `training.eval_starts`, chaque évaluation conduit
aussi chaque circuit depuis autant de **départs aléatoires**, tirés comme à
l'entraînement (n'importe où sur le tour, à n'importe quelle vitesse) et les
mêmes à chaque évaluation, pour que deux évaluations ne diffèrent que par leur
politique ; leur part bouclée est journalisée (`start_lap_rate`). Le classement
devient : les tours bouclés depuis la ligne, puis la part de départs bouclés
sur le circuit le moins sûr, **jusqu'à** `training.eval_start_lap_rate`, puis la
part de checkpoints, puis l'écart moyen. Au-delà du seuil, l'écart décide :
classer chaque départ reviendrait à suivre le bruit de dix départs. Par
défaut, dix départs par circuit, comptés jusqu'à 0,8. Rejouée sur les points
de sauvegarde de six lancements de `easy` (trois graines, avec et sans un
recuit qui attend les tours), cette sélection exporte des politiques qui
bouclent 0,80 et 0,78 de dix autres départs, contre 0,68 et 0,58 avec le seul
tour depuis la ligne, pour un écart plus large de 0,6 et 0,4 point. Classés
d'abord sans seuil, les départs exportaient, sur la graine qui ne boucle
jamais le Red Bull Ring, la politique de 100 000 pas à +72 % : la plus sûre
à Indianapolis, parce que la plus lente. Les tours
depuis la ligne sont conduits seuls, les départs ensemble, d'une seule passe
du réseau par pas : une ligne d'un lot diffère au dernier bit de la même
ligne passée seule, et l'export rejoue au bit près le tour qui a choisi sa
politique. L'évaluation et l'export conduisent la moyenne de la politique sans
passer par `predict` de SB3, sur un seul fil : 2,2 fois plus vite pour les
mêmes tours. Ni l'un ni l'autre ne touche à l'entraînement : un lancement
évalué ou non entraîne la même politique au bit près, si bien que rejouer ses
points de sauvegarde mesure ce qu'une autre sélection y aurait choisi.

À la fin d'un entraînement, l'export conduit un tour depuis la ligne sur
chaque circuit, ceux tenus à l'écart compris, et écrit dans le répertoire
Hydra du lancement un **rapport par circuit** : `report.md` et `report.json`
(tour complet, checkpoints, temps au tour, temps de référence, écart, vitesse
de pointe) et une figure `speed_<circuit>.png` qui superpose la vitesse du
tour exporté et celle de la référence le long de la ligne médiane — c'est là
qu'on voit où le temps se perd. La figure de tous les tours exportés,
`exported_laps.png`, y est enregistrée aussi ; elle ne s'ouvre dans une
fenêtre que pour un lancement seul, parce qu'une fenêtre bloque le processus
jusqu'à sa fermeture (`show_plots=false` pour un lancement sans surveillance,
jamais sous `--multirun`). Les composantes de la récompense (progression,
temps, bords, jalons, pénalité de fin) sont aussi enregistrées pas à pas dans
la télémétrie.

Une conclusion demande plusieurs graines : deux entraînements de même
configuration et de même graine, à un changement de physique minime près, ont
fini l'un à 85 % de tours bouclés, l'autre à 50 %. Avec un répertoire
de sortie par lancement pour qu'elles ne s'écrasent pas, puis un compte rendu
par circuit sur toutes les graines (`aggregate.md`, `aggregate.json`) :

```bash
poetry run python main.py --multirun training.seed=0,1,2 \
    'paths.optimal_trajectory=${hydra:runtime.output_dir}/optimal_traj.npy'
poetry run python -m utils.report multirun/<date>/<heure>
```

## Référence d'optimalité

`utils/lap_sim.py` calcule le **temps au tour quasi statique** d'une ligne : la
voiture est à tout instant sur l'une de ses trois limites — l'adhérence en
virage, la pleine charge dans la limite de motricité, le plein freinage dans
la limite d'adhérence des deux essieux — et le profil de vitesse est le plus
rapide qui les respecte toutes (plafond en virage, passe avant en
accélération, passe arrière en freinage). Il reprend le modèle de charge du
moteur physique : appui sur sa répartition, transferts de tangage et de
roulis, sensibilité à la charge, boîte, rupteur, couple de freinage. Les tests
le recoupent avec le moteur dynamique : 130,0 m contre 129,8 m pour freiner de
290 à 100 km/h, 8,99 s contre 9,00 s pour le 0-200 km/h, 1,64 g contre 1,62 g
d'adhérence latérale à 90 km/h.

La ligne de référence est la **ligne à courbure minimale** : chaque point de
la ligne médiane se déplace le long de sa normale, à une demi-voie plus 0,5 m
des bords, de façon à minimiser la somme des carrés des courbures (programme
quadratique sous contraintes de boîte, résolu par Newton projeté). Ce
programme ne mesure la courbure que sur des points également espacés ; dans un
virage serré, ils s'écartent à l'extérieur et se resserrent à l'intérieur, ce
qui tire la ligne vers la corde. Il est donc résolu trois fois, chaque passe
autour de la ligne précédente rééchantillonnée (Heilmeier et al., 2019) : sur
une épingle de 10 m de rayon et 12 m de large, une seule passe tournait à
5,6 m, plus serré que la voiture ne braque. Le temps
quasi statique est optimiste pour sa ligne (pilote parfait, aucun transitoire)
et la ligne à courbure minimale n'est pas tout à fait la plus rapide : c'est un
ordre de grandeur fiable de ce que le simulateur permet, pas un record. Le
compromis classique avec la ligne la plus courte (Braghin et al., 2008) ne
l'améliorait pas pour cette voiture : à tous les poids essayés, il était plus
lent sur l'ovale, Brands Hatch, le Red Bull Ring, Monza et Monaco (mesuré avec
une seule passe).

| Circuit | Longueur | Ligne médiane | Ligne à courbure min. | Gain |
|---|---|---|---|---|
| `oval` | 607 m | 16,22 s | 15,71 s | 3,2 % |
| `indianapolis_oval` | 4022 m | 55,85 s | 54,22 s | 3,0 % |
| `brands_hatch_indy` | 1929 m | 45,79 s | 38,45 s | 19,1 % |
| `red_bull_ring` | 4318 m | 91,30 s | 80,39 s | 13,6 % |
| `monza` | 5794 m | 110,20 s | 98,58 s | 11,8 % |
| `spa_francorchamps` | 7004 m | 141,97 s | 127,47 s | 11,4 % |
| `silverstone` | 5891 m | 123,85 s | 111,57 s | 11,0 % |
| `catalunya` | 4675 m | 102,79 s | 88,77 s | 15,8 % |
| `hockenheim` | 4573 m | 99,12 s | 85,29 s | 16,2 % |
| `zandvoort` | 4258 m | 99,37 s | 86,23 s | 15,2 % |
| `hungaroring` | 4381 m | 104,93 s | 92,63 s | 13,3 % |
| `interlagos` | 4309 m | 95,05 s | 82,91 s | 14,6 % |
| `monaco_street` | 3255 m | 98,58 s | 83,31 s | 18,3 % |

Ces temps sont versionnés dans `data/reference_laps.json` et recalculés par
`tests/test_reference_laps.py` : un changement de physique ou de voiture fait
échouer la suite tant que le fichier n'est pas régénéré.

```bash
poetry run python -m utils.lap_sim   # réécrit data/reference_laps.json
```

Le tableau donne des tours lancés. Un tour de l'environnement, lui, part de
la ligne à `min_speed` (5 m/s) : l'évaluation et l'export le mesurent contre
la référence **partie de la même vitesse** (`reference_lap(...,
start_speed=...)`), qui ne s'arrête pas avant la ligne d'arrivée. Ce départ
coûte de 2,1 s (Spa, 1,6 %) à 5,9 s (Indianapolis, 10,8 %) ; mesuré contre un
tour lancé, il passait pour du pilotage, et l'objectif de 5 % sur l'ovale
était hors d'atteinte.

### Face aux temps réels

La référence dit jusqu'où le simulateur laisse aller la voiture, pas si une
GT3 va aussi vite. `data/real_laps.json` donne, pour chaque circuit qu'une GT3
a couru, son meilleur tour de qualification de 2024, avec sa source
(`utils/real_laps.py`). Le rapport de chaque run les place à côté des circuits
(`real_lap_s`), avec l'écart de l'optimum lancé du simulateur
(`optimum_vs_real_pct`, négatif quand le simulateur est plus rapide).

| Circuit | Tour réel | Séance | Optimum du modèle | Écart |
|---|---|---|---|---|
| `red_bull_ring` | 87,92 s | DTM, qualification de la course 2 | 80,39 s | −8,6 % |
| `monza` | 104,77 s | GTWC Endurance, Q3 | 98,58 s | −5,9 % |
| `spa_francorchamps` | 133,72 s | 24 Heures de Spa, Superpole | 127,47 s | −4,7 % |
| `silverstone` | 116,57 s | British GT, qualification | 111,57 s | −4,3 % |
| `catalunya` | 99,09 s | GTWC Sprint, Q1 | 88,77 s | −10,4 % |
| `hockenheim` | 97,35 s | GTWC Sprint, Q1 | 85,29 s | −12,4 % |
| `zandvoort` | 92,78 s | DTM, qualification | 86,23 s | −7,1 % |
| `hungaroring` | 102,82 s | GT Open, qualification | 92,63 s | −9,9 % |
| `interlagos` | 94,41 s | WEC LMGT3, qualification | 82,91 s | −12,2 % |

Un tour quasi statique (pilote parfait, aucun transitoire) devrait être 1 à 3 %
plus rapide que le réel ; l'optimum l'est de 4 à 12 %. Sur les tracés relevés
(« Géométrie relevée »), la même voiture tourne de −3,5 à +5,5 % des tours
réels. L'écart vient donc de la **forme schématique** des circuits, aux virages
trop larges et parfois manquants, pas de la voiture.

## Modèle véhicule

`physics/physics_engine.py` est un modèle bicyclette plan : deux essieux, et
pour chacun un seul budget d'adhérence, partagé entre force longitudinale et
force latérale (cercle de friction). Il représente :

- la **propulsion** : tout le couple va à l'essieu arrière ;
- le **transfert de charge longitudinal** `m·a·h/L`, qui suit l'accélération
  avec un retard du premier ordre de 50 ms (`CHASSIS_RESPONSE_S`), le temps
  que la caisse plonge ;
- le **transfert de charge latéral** `m·a_y·h/t`, de la roue intérieure vers
  la roue extérieure de chaque essieu, réparti entre les essieux selon leur
  raideur en roulis `k·t²/2`, avec le même retard ; la roue intérieure peut
  décoller ;
- la **sensibilité à la charge** : le μ de chaque pneu baisse quand sa charge
  dépasse sa charge statique (appui aérodynamique, transferts), si bien qu'un
  essieu qui transfère de la charge perd de l'adhérence. La force μ·Fz plafonne
  à son pic au lieu de redescendre au-delà ;
- l'**ABS et l'antipatinage** : aucun essieu ne reçoit une demande
  longitudinale supérieure à son adhérence ;
- une **boîte** qui engage le rapport donnant le plus de couple à la roue, et
  un **rupteur** qui coupe le moteur sans toucher à la vitesse ;
- sous 3 m/s, la **bicyclette cinématique** : les pneus roulent là où ils
  pointent (lacet `v·tan δ / L`), seule sous 1 m/s et mélangée au modèle
  dynamique entre 1 et 3 m/s. Un angle de dérive divise par la vitesse
  d'avance et ne veut plus rien dire à l'arrêt.

Il ne représente pas les centres de roulis (l'axe de roulis est au sol, tout le
transfert passe par les ressorts), les barres antiroulis à part des ressorts,
l'aéro sensible à l'assiette, la dynamique de direction ni le temps de passage
des rapports. La sensibilité à la charge est donc un paramètre effectif, calé
sur des mesures. Le carrossage et le pincement, sans effet sur un pneu de
modèle bicyclette, ont été retirés de la configuration ; du centre de gravité,
seule la hauteur est lue, et des inerties, seule celle de lacet.

### Intégration

`step_dynamics` avance d'un pas de contrôle (50 ms) en **sous-pas d'au plus
5 ms** (`PHYSICS_DT`), commandes tenues. Les pneus sont très raides
(≈ 100 kN/rad par essieu) et le mode latéral qu'ils fixent est rapide à basse
vitesse : en un seul pas d'Euler de 50 ms, il était instable sous ≈ 4 m/s
(rayon spectral 7 à 1 m/s) et oscillait d'un pas à l'autre jusqu'à 8 m/s. À
200 Hz, le rayon spectral reste sous 0,9 de 1 à 88 m/s, sans oscillation, et
diviser le sous-pas par deux ne déplace plus le temps au tour de référence.

Les garde-fous (vitesse latérale, lacet, position, NaN) ne font pas partie du
modèle : chaque déclenchement est compté, remonté dans l'`info` de fin
d'épisode (`physics_clamps`, `physics_diverged`) et tracé dans TensorBoard
(`physics/clamped_episodes`, `physics/diverged_episodes`). Une intégration
qui diverge termine l'épisode au lieu de figer la voiture. Ces deux courbes
doivent rester à zéro.

Le moteur et l'environnement calculent sur des flottants Python : sur des
scalaires, chaque appel numpy coûtait plus que l'arithmétique qu'il porte.
Un pas d'environnement complet tient à ≈ 2 300 pas/s par worker, sous-pas
compris.

### Calibration GT3

La voiture par défaut (`conf/vehicle/default.yaml`) est une GT3 actuelle
(homologations 2019-2026). Aucune GT3 ne publie son aéro, son centre de
gravité ni sa courbe de couple : ce qui n'est pas sourcé est estimé, et
signalé comme tel dans le fichier.

| Grandeur | Valeur | Origine |
|---|---|---|
| Masse en course | 1 420 kg | BoP 2025, médiane 1 315 kg [1][2], + pilote 85 kg + 30 l |
| Empattement, voie | 2,66 m, 1,70 m | médiane de sept GT3 ; Ferrari 296, Huracán EVO2 |
| Moteur | 4,2 l, ≈ 400 kW, rupteur 9 250 tr/min | Porsche 911 GT3 R (992) [3], ramené au niveau BoP (estim.) |
| Rapports | 3,154 à 1,097, pont 3,789 | Porsche 911 GT3 R (991.2), seule boîte GT3 publiée [4] |
| Pneu arrière | rayon en charge 0,35 m | Michelin 31/71-18, Pirelli 325/705-18 |
| Aéro | SCx 1,1 m², SCz 2,8 m², 40 % avant | SCx : vitesses de pointe [5] ; SCz : 870 kg à 250 km/h pour la 296 Challenge [6] (estim.) |
| Adhérence | μ0 1,95, −36 % par doublement de charge, force tenue au-delà de 1,9 fois la charge statique | freinage Brembo [7] et virage (estim.), calés ensemble |
| CdG, répartition | 0,35 m, 45/55 | estim. ; hauteur à la borne basse de 0,35-0,45 m |
| Raideur en roulis | 50/50 | estim. (ressorts de roue, barres antiroulis comprises) |

`tests/test_gt3_envelope.py` vérifie que la voiture reste dans l'enveloppe
mesurée :

| Manœuvre | Modèle | Référence |
|---|---|---|
| Vitesse de pointe | 292 km/h | 284-304 km/h, LMGT3 au Mans 2024-2026 [5] |
| 0-200 km/h | 9,1 s | 10,2 s pour la 992 GT3 de route [8] |
| Freinage à 290 km/h | 2,44 g | 2,0-2,5 g, IMSA GTD 2025 [7] |
| Virage à 90 km/h | 1,62 g | ≈ 1,6 g (estim.) |
| Virage à 230 km/h | 1,93 g | 2 à 2,5 g (estim.) |

Le freinage et le virage tirent la sensibilité à la charge en sens contraires.
En virage lent, la roue intérieure avant est presque délestée : le transfert
latéral coûte ≈ 19 % d'adhérence, que μ0 doit rendre ; mais un μ0 plus élevé
fait aussi freiner plus fort à haute vitesse. Cette calibration ne tient
l'enveloppe qu'à trois conditions :

- une sensibilité forte (−36 % par doublement), qui limite le gain des pneus
  très chargés au freinage ;
- un CdG à la borne basse de son estimation ;
- un frein arrière qui **plafonne au-dessus de ≈ 230 km/h** : à 290 km/h, les
  pneus arrière tiendraient 16 à 19 kN et le frein n'en donne que 14. Avec un
  couple ample, le test mesurerait 2,8 g. Avec un freinage limité par la seule
  adhérence, aucune calibration de ce pneu ne tient toute l'enveloppe.

1. [SRO, BoP GT World Challenge America, Austin 2025](https://www.gt-world-challenge-america.com/documents/notice/1438/f8ff82bd4e7af413592def5ffa0eb6.pdf)
2. [FIA, BoP GT3 de la FIA GT World Cup 2025](https://api.fia.com/system/files/documents/2025-11-14_fia_bop_gt3_gtwc_v4_0.pdf)
3. [Porsche, dossier de presse de la 911 GT3 R (992)](https://newsroom.porsche.com/pdf/74b6d8d9-3614-45c0-b195-81b6bb85aee9)
4. [Fiche technique de la Porsche 911 GT3 R (991)](https://www.theracersgroup.com/racecars/porsche-911-gt3-r-991/)
5. [FIA WEC, vitesses de pointe des 24 Heures du Mans 2024](https://fiawec.alkamelsystems.com/Results/13_2024/04_LE%20MANS/541_FIA%20WEC/202406151600_Race/24_Hour%2024/14_BestTopSpeed_Race_Hour%2024.PDF)
6. [Motor Sport, aéro de la Ferrari 296 Challenge](https://www.motorsportmagazine.com/special-article/race-to-road-ferrari/90/ferrari-296-challenge-how-its-aero-and-electronics-make-690bhp-approachable/)
7. [Brembo, données de freinage IMSA à Sebring](https://www.brembo.com/en/motorsport/wec/brembo-brake-facts-sebring)
8. [FastestLaps, Porsche 911 GT3 (992)](https://fastestlaps.com/tests/c5gu9ulf5bum)

## Structure du projet

```
trajopt/
├── conf/           # Configuration Hydra : chemins, véhicule, environnement, entraînement
├── configs/        # Exemple de spécification véhicule en JSON et son schéma
├── controllers/    # Pure-pursuit de référence, test de validité de l'environnement
├── data/           # Circuits générés, trajectoires exportées, modèle entraîné
├── envs/           # Environnement Gymnasium
├── models/         # Modèle de prédiction (ébauche)
├── physics/        # Moteur physique
├── rl/             # Entraînement PPO et export des tours
├── tests/          # Tests pytest
├── utils/          # Circuits (track_library.py), géométrie, télémétrie, journaux
├── main.py         # Point d'entrée Hydra : mode=optimize ou mode=simulate
└── schemas.py      # Validation Pydantic des circuits et du véhicule
```

Chaque lancement écrit son répertoire Hydra dans `outputs/`, ses courbes dans
`tb_logs/` et la télémétrie de l'export dans `telemetry/` ; aucun n'est versionné.
