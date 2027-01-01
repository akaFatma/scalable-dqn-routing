# What's implemented so far

## Environnement

- Le graphe est un Watts–Strogatz connecté, construit avec `k=4`, `p=0.1` et
  la graine 42.
- Chaque arête non orientée reçoit une latence de base entière entre 1 et 5,
  avec la graine 100. La même latence s'applique dans les deux directions.
- Un épisode correspond au routage d'un seul paquet. La source et la destination
  sont tirées uniformément, avec destination différente de la source.
- Au début de l'épisode, une charge uniforme U(0, 1) est tirée une fois par
  arête. Elle reste fixe et est partagée dans les deux sens. Le délai vaut
  `latence_de_base × (1 + charge)`.
- L'état contient le nœud courant et la destination en one-hot, la charge des
  liens voisins (−1 pour les nœuds non voisins) et le nombre de décisions
  normalisé par 64.
- Une action valide fait avancer le paquet et reçoit `−délai / 10`. Une action
  invalide laisse le paquet sur place et reçoit −2. La livraison ou la limite
  de 64 décisions termine l'épisode; aucune pénalité supplémentaire n'est
  appliquée à la limite.
- L'environnement ne simule ni files d'attente, ni trafic de plusieurs paquets,
  ni congestion.

## Variantes

| Variante | Changement |
|---|---|
| V0 | DQN de base : N sorties, une par nœud, sans masque d'action. |
| V1 | Masque les actions qui ne mènent pas à un voisin pendant l'exploration, le choix glouton et le calcul de la cible. |
| V2 | Trie les voisins par identifiant et utilise un emplacement d'action par voisin; la largeur de sortie dépend du degré maximal. |
| V3 | Comme V2, mais remplace les one-hot du nœud courant et de la destination par des embeddings appris de dimension fixe. |
| V4 | Comme V1, avec une tête Dueling : une valeur d'état et un avantage par action. |
| V5 | Comme V1, avec un choix hiérarchique : une zone, puis un voisin de cette zone. |
| V6 | Comme V1, avec un réseau de neurones sur graphe (GNN). |

Les variantes V0 à V5 utilisent un MLP, V6 un GNN. Toutes utilisent DQN vanilla, mémoire de rejeu uniforme,
réseau cible, perte Huber et RMSProp. Les masques sont appliqués selon la
définition de chaque variante.

## Protocole

- Budget : 300 000 décisions par exécution, avec 32 environnements indépendants
  traités en lot.
- Entraînement : graines de modèle 1, 2 et 3. Les épisodes d'entraînement
  commencent aux graines 10000 et suivantes.
- Validation : 200 épisodes fixes, graine 2000, à chaque point de sauvegarde.
- Test : 1 000 épisodes fixes, graine 1000, identiques pour toutes les variantes.
- Références : Dijkstra statique utilise les latences de base; l'oracle utilise
  les délais réels de l'épisode.
- Les résultats ci-dessous sont la moyenne ± l'écart-type entre graines
  (trois graines). Les figures sont dans [`results/figures/`](results/figures/)
  et les données agrégées dans [`results/comparaison_variantes.csv`](results/comparaison_variantes.csv).

## Comment lire les métriques

- **Écart oracle** : moyenne appariée de
  `délai_agent / délai_oracle − 1`, calculée sur les épisodes où le paquet est
  livré. 0 % correspond à l'oracle; une valeur plus petite est préférable.
- **Taux de livraison** : part des épisodes où le paquet atteint sa destination
  avant la limite de 64 décisions. Une forte valeur est préférable.
- **Délai moyen** : moyenne du délai total des seuls paquets livrés. Il faut la
  lire avec le taux de livraison : une variante peut afficher un délai bas en
  ne livrant qu'une petite fraction des paquets.
- **Écart à Dijkstra statique** : comparaison appariée avec la route qui minimise
  seulement les latences de base. Une valeur négative signifie que l'agent a
  fait mieux que cette référence sur ces épisodes.
- **Paramètres** : nombre de poids du réseau Q entraîné.
- **Temps d'entraînement** : durée moyenne sauvegardée par exécution. Le
  chronomètre inclut les validations périodiques mais s'arrête avant le test
  final de 1 000 épisodes.

## Résultats finaux

### Écart à l'oracle et taux de livraison

| N | Variante | Écart oracle (%) | Livraison (%) |
|---:|---|---:|---:|
| 10 | V0 | 1.48 ± 0.43 | 100.00 ± 0.00 |
| 10 | V1 | 1.03 ± 0.05 | 100.00 ± 0.00 |
| 10 | V2 | 1.05 ± 0.12 | 100.00 ± 0.00 |
| 10 | V3 | 1.01 ± 0.14 | 100.00 ± 0.00 |
| 10 | V4 | 1.08 ± 0.05 | 100.00 ± 0.00 |
| 10 | V5 | 1.06 ± 0.09 | 100.00 ± 0.00 |
| 10 | V6 | 0.95 ± 0.10 | 100.00 ± 0.00 |
| 20 | V0 | 3.16 ± 1.58 | 99.87 ± 0.23 |
| 20 | V1 | 1.49 ± 0.19 | 100.00 ± 0.00 |
| 20 | V2 | 1.50 ± 0.09 | 100.00 ± 0.00 |
| 20 | V3 | 1.73 ± 0.09 | 100.00 ± 0.00 |
| 20 | V4 | 1.81 ± 0.39 | 100.00 ± 0.00 |
| 20 | V5 | 1.59 ± 0.17 | 100.00 ± 0.00 |
| 20 | V6 | 1.35 ± 0.21 | 100.00 ± 0.00 |
| 50 | V0 | 30.11 ± 11.93 | 25.57 ± 6.40 |
| 50 | V1 | 3.40 ± 1.78 | 99.47 ± 0.21 |
| 50 | V2 | 13.59 ± 4.86 | 87.93 ± 2.25 |
| 50 | V3 | 22.95 ± 5.59 | 87.53 ± 5.40 |
| 50 | V4 | 3.71 ± 2.85 | 99.03 ± 0.81 |
| 50 | V5 | 5.58 ± 1.30 | 95.93 ± 2.99 |
| 50 | V6 | 1.31 ± 0.25 | 99.97 ± 0.06 |

À N=10 et N=20, les sept variantes restent proches de l'oracle et livrent
presque tous les paquets. À N=50, V0 se dégrade nettement : son taux de
livraison moyen tombe à environ 26 %. V1 conserve près de 99.5 % de livraison
et un écart oracle d'environ 3.4 %. V2 et V3 n'émettent pas d'action invalide,
mais livrent moins de paquets que V1; leurs actions valides peuvent encore
former des boucles jusqu'à la limite de l'épisode. V4 reste équivalent à V1, V5 livre
un peu moins de paquets, et V6 obtient les meilleurs résultats.

Le délai moyen seul peut donner une impression trompeuse à N=50 : V0 a un délai
moyen parmi les paquets livrés d'environ 13.57, mais la plupart des paquets ne
sont pas livrés. Il faut toujours le présenter avec le taux de livraison et
l'écart à l'oracle.

### Taille du modèle et durée

| N | V0 paramètres / min | V1 paramètres / min | V2 paramètres / min | V3 paramètres / min |
|---:|---:|---:|---:|---:|
| 10 | 21 898 / 2.54 | 21 898 / 2.60 | 20 613 / 6.84 | 22 309 / 9.87 |
| 20 | 27 028 / 2.58 | 27 028 / 2.62 | 23 173 / 6.95 | 22 469 / 9.08 |
| 50 | 42 418 / 2.92 | 42 418 / 3.02 | 30 853 / 7.52 | 22 949 / 8.89 |

V2 et surtout V3 limitent la croissance du nombre de paramètres. Dans cette
implémentation, leur extraction des caractéristiques prend plus de temps que
V0/V1. Le temps réel dépend aussi de l'ordinateur utilisé.

## Figures

![Comparaison des variantes](results/figures/comparaison_variantes.png)

- [Courbes d'apprentissage](results/figures/courbes_apprentissage.png)
- [Paramètres et temps d'entraînement](results/figures/cout_variantes.png)
- [Transfert de V6 vers d'autres tailles](results/figures/transfert_tailles_v6.png)
- [Transfert de V6 vers d'autres topologies](results/figures/transfert_topologies_v6.png)

## Fichiers de résultats

Chaque `results/<variante>_N<n>_seed<graine>_final.json` contient les métriques
finales et la courbe de validation d'une exécution. `results/comparaison_variantes.csv`
regroupe les statistiques agrégées. Les poids `.pt` peuvent être chargés pour
reprendre ou examiner un modèle, mais ne sont pas nécessaires pour lire les
comparaisons.

## Décision hiérarchique à partir de V1

La variante `zones` garde les observations et le masque des voisins de V1. Pour un réseau
de N routeurs, le nœud d'identifiant i appartient à la zone ⌊3i/N⌋. Ce découpage
déterministe suit l'ordre de l'anneau initial de Watts–Strogatz. Après le recâblage,
deux nœuds de la même zone peuvent être éloignés. La partition est identique pour
chaque graine de modèle d'une même taille.

Le MLP partagé produit trois scores de zone et N scores de nœud. Le choix glouton
prend la meilleure zone contenant un voisin direct, puis le meilleur voisin dans
cette zone. Pendant l'exploration, un seul tirage epsilon déclenche le choix uniforme
d'une zone accessible, puis d'un de ses voisins. Cela peut changer les probabilités
d'exploration des voisins par rapport à V1.

L'apprentissage utilise la moyenne de deux pertes Huber. Le score de la zone choisie
vise le meilleur score cible de ses voisins valides dans l'état courant. Cette décision
interne ne coûte aucun saut. Le score du voisin choisi vise la récompense du saut plus
la meilleure valeur cible de zone accessible dans l'état suivant, actualisée par gamma.
La cible d'un saut terminal est sa récompense.

Cette variante correspond à V5 dans le notebook et dans `results/`. Pour l'entraîner,
mettre `A_ENTRAINER = ['v5']` dans la section 9. Les exécutions terminées sont réutilisées.

### Mesures de la comparaison V1 et zones

Moyenne ± écart-type sur trois graines. Les temps V1 proviennent des résultats de l’équipe et les temps Zones de cette machine.

| N | Variante | Livraison (%) | Délai des livraisons | Écart oracle (%) | Paramètres | Temps moyen (min) |
|---:|---|---:|---:|---:|---:|---:|
| 10 | V1 | 100.00 ± 0.00 | 6.48 ± 0.00 | 1.03 ± 0.05 | 21898 | 2.60 |
| 10 | Zones | 100.00 ± 0.00 | 6.48 ± 0.01 | 1.06 ± 0.09 | 22285 | 8.05 |
| 20 | V1 | 100.00 ± 0.00 | 9.22 ± 0.02 | 1.49 ± 0.19 | 27028 | 2.62 |
| 20 | Zones | 100.00 ± 0.00 | 9.23 ± 0.02 | 1.59 ± 0.17 | 27415 | 17.55 |
| 50 | V1 | 99.47 ± 0.21 | 14.59 ± 0.26 | 3.40 ± 1.78 | 42418 | 3.02 |
| 50 | Zones | 95.93 ± 2.99 | 14.72 ± 0.36 | 5.58 ± 1.30 | 42805 | 9.66 |

À 50 nœuds, le taux moyen de livraison passe de 99,47 % avec V1 à 95,93 % avec les zones, avec davantage de variation entre les trois graines. Le délai moyen des paquets livrés passe de 14,59 à 14,72. Ce découpage fixe en trois zones ne montre donc pas de gain de passage à l’échelle dans ces essais. Les neuf entraînements Zones ont cumulé 1 h 45 min 47 s sur CPU.
