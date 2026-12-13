# Sujet 1 · Version réseau v2 — Routage de paquets par DQN

**Master SIQ · Intelligence artificielle**  
Zitouni Rania, Salhi Fatma, Hasnaoui Sarah, Bousdjira Nadine et Chekman Meyssem

Le projet compare sept variantes de DQN pour choisir le prochain saut d’un paquet dans des réseaux de 10, 20 et 50 nœuds. Le [rapport](rapport.pdf) présente le protocole et les résultats. La soutenance est disponible en [PDF](soutenance.pdf) et en [PowerPoint](soutenance.pptx).

## Exécuter le notebook sur un PC

1. Ouvrir un terminal dans ce dossier, au même niveau que `colab_training.ipynb` et `results/`. Utiliser un environnement Python 3, par exemple Python 3.11.
2. Installer JupyterLab et les dépendances dans cet environnement. Le calcul se fait sur CPU.

   ```sh
   python -m pip install jupyterlab torch numpy "gymnasium>=1.0" "networkx>=3.2" "matplotlib>=3.8" pandas
   ```

3. Ouvrir le notebook avec la commande suivante.

   ```sh
   python -m jupyterlab colab_training.ipynb
   ```

4. Choisir le noyau Python de cet environnement et exécuter toutes les cellules dans l’ordre. Conserver `A_ENTRAINER = []` en section 9 pour réutiliser les expériences fournies. La section 7 vérifie les variantes et la section 10 régénère les tableaux et les figures. La dernière cellule crée `resultats.zip`.

Au démarrage, le notebook doit afficher **9 / 9 exécutions pour chacune des sept variantes**. Si le compteur affiche zéro, vérifier que le dossier `results/` fourni est bien placé à côté du notebook.

## Consulter les résultats

Le dossier [results](results/) contient 63 évaluations finales (7 variantes × 3 tailles × 3 graines) et 9 évaluations du transfert de V6. Le [tableau comparatif](results/comparaison_variantes.csv) et les [figures](results/figures/) peuvent aussi être consultés directement.

## Exécution sur Google Colab

Importer `colab_training.ipynb` dans Colab et choisir un environnement CPU. La première cellule récupère le dépôt GitHub et ses résultats. Cette option nécessite une connexion au dépôt. Pour une session temporaire, régler `UTILISER_DRIVE = False` dans la section 1 avant de tout exécuter. Avec la valeur par défaut `True`, Colab demande à monter Google Drive pour y conserver les résultats. L’exécution locale décrite ci-dessus utilise directement les fichiers de cette remise.
