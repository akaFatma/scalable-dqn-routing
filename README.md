# Routage DQN — Sujet 1

Le projet est organisé autour d'un notebook autonome :
[colab_training.ipynb](colab_training.ipynb). Il embarque la configuration et
le code d'environnement, des variantes DQN, des références Dijkstra, de
l'entraînement, de l'évaluation et des figures. Les commentaires du notebook
sont en français. Il n'a pas besoin de cloner un dépôt.

## Exécuter le notebook

Ouvrir `colab_training.ipynb` dans Jupyter ou Google Colab, choisir un runtime
CPU, puis exécuter les cellules dans l'ordre. Le comportement par défaut lance
une exécution de démonstration. Pour toute l'étude (4 variantes × 3 tailles ×
3 graines), régler `LANCER_ETUDE_COMPLETE = True` dans la cellule de lancement.
Les résultats déjà terminés sont réutilisés.

Google Colab inclut PyTorch. Sur un ordinateur local, installer une version CPU
de PyTorch avant l'exécution; le notebook installe Gymnasium, NetworkX,
PyYAML et Matplotlib dans sa première cellule.

Les résultats sauvegardés sont lus depuis `results/`. Après les entraînements,
les cellules d'analyse produisent un tableau CSV et des figures PNG dans
`results/figures/`. Dans Colab, la dernière cellule peut télécharger une archive
des résultats.

## Résumé des résultats

Les 36 exécutions sont terminées. Les comparaisons, la description de ce qui est
implémenté et les graphiques se trouvent dans
[IMPLEMENTATION.md](IMPLEMENTATION.md). Les métriques détaillées par exécution
sont dans `results/*_final.json`.
