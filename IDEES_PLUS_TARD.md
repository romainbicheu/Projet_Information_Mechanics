# Idées pour plus tard

La présentation actuelle est une version **précoce** du projet : on reste simple.
Ce fichier garde les pistes d'expériences et d'améliorations pour les étapes suivantes.

## Expériences à faire

Classées par rapport intérêt / effort. Les 1 à 5 réutilisent du code existant.

### 1. GAP vs Flatten sur le motif piège (slide 10) ⭐
- **Question :** l'erreur « damier large » vient-elle vraiment du pooling global ?
- **Protocole :** mêmes données à 4 classes et même réseau que le notebook, avec Flatten à la place
  de GAP. Tester les 3 motifs hors distribution (gauche V / droite H, damier de barres, grille).
- **Attendu :** avec Flatten, plus de « damier large » à 98 %.
- **Intérêt :** passer de « on observe un échec » à « on a prouvé sa cause ». Clarifie aussi
  la différence modèle 1 (Flatten, 3 classes) / notebook (GAP, 4 classes).

### 2. Mur temporaire : quand la rencontre a-t-elle lieu ? (slides 8–9)
- **Protocole :** mur seulement dans les couches 1..k, puis retiré. Faire varier k.
- **Attendu :** la précision revient seulement si L − k ≥ ⌈d/(2c)⌉.
- **Intérêt :** relie directement le mur et la loi de profondeur.
  ~10 lignes à changer dans `experience_mur.py`.

### 3. Mur avec une porte : l'information contourne-t-elle l'obstacle ?
- **Protocole :** percer le mur d'un trou d'un pixel, à quelques lignes des points.
- **Attendu :** le réseau retrouve d s'il a assez de couches ; la profondeur nécessaire
  augmente avec la longueur du détour.
- **Intérêt :** démonstration très visuelle d'un *chemin* avec une vitesse limite.
  Pourrait devenir une slide « L'information contourne le mur ».

### 4. Plusieurs graines pour la propagation et l'angle (slides 8 et 11)
- `propagation_sys818.py` : `seeds=(0,1,2)` ; `model2.py` : 5 graines.
- Lève deux limites. Confirme ou non la courbe symétrique « 8 puis 6 » de la slide 8.

### 5. Élagage guidé par β (slide 3, implication 03)
- Le modèle d'angle a 8 filtres : en retirer 1, 2, … par β croissant, norme croissante
  ou hasard, et mesurer l'erreur d'angle.
- Justifie (ou réfute) l'idée « orienter l'élagage par le rôle mécanique ».

### 6. Effet du niveau de bruit sur β et dc (slide 11)
- Régénérer `dataset2` à 4–5 niveaux de bruit, puis mesurer erreur d'angle, β et énergie dc.
- Plus long (un entraînement par niveau). Règle aussi l'incohérence 4,1° / 2,2°.

### 7. (Optionnel) Entraîner le réseau *avec* le mur
- Le mur pourrait-il servir de repère pour mesurer d autrement ?
- Plus difficile à interpréter : à garder pour la toute fin.

## Améliorations du diaporama pour une version plus complète

- Slide 8 : ajouter une courbe du mur temporaire (si expérience 2).
- Slide 10 : ajouter une ligne « avec Flatten : … » (si expérience 1).
- Nouvelle slide après la 9 : « L'information contourne le mur » (si expérience 3).
- Slide 11 : mettre à jour les limites levées par les graines supplémentaires.
- Slides 7 et 10 : ajouter des barres de couleur et des légendes aux figures
  (il faut le code d'origine, absent du dépôt).

## Dépôt / reproductibilité

- Récupérer et ajouter le code manquant : attributions (slide 7 : r = 0,91, 89–100 %, 26,6°),
  motif hors distribution (slide 10), bruit de l'angle (slide 11 : 2,2° → 4,8°).
- Faire sauvegarder les figures de `propagation_sys818.py` dans un fichier au lieu de seulement
  les afficher (`plt.show()`), pour que la slide 8 soit reproductible.
- README : tableau « slide → script → résultat », et distinction modèle 1 (3 classes) /
  notebook (4 classes).
- Décider du sort de `experience_profondeur.py` / `resultats_profondeur/` (présentée ou non).



A faire : 
Remplacer ou ajouter des images :
- Slide 2 : figures/diapo/fig_decomposition_filtre.png, et fig_propagation_pixel.png
  si tu as la place.
- Slide 5 : les vignettes fig_motifs_4classes.png, fig_angle_exemples.png et fig_deux_points.png.
- Slide 6 : fig_beta_init_vs_entraine.png.
- Slide 9 : resultats_mur/exemple_d6_w3.png, avec les chiffres sur 3 graines (100 % sans mur, ~99 % avec le mur témoin, ~12 % avec le mur au milieu, le réseau répondant
  « d = 10 » par défaut).                                                                                                                                               
Corriger le texte :                                                                 Harmoniser les chiffres : confiance de 98, 99 ou 100 % ; erreur d'angle de 4,1° ou   2,2° ; dc à 54 % ou 36 %.
- Corriger l'affichage : θ qui s'affiche « 0 » sur la slide 7 ; ⌈d/(2c)⌉ au lieu de
  [d/(2c)] ; fractions au lieu de ÷.
- Ne plus utiliser β pour le niveau de bruit.                                       Titre de la slide 12 : « résultats clés » au lieu de « étapes clés ».                Écrire « 4 classes » clairement sur la slide 5.

Sur la slide 11 : remplacer les « prochaines étapes » par 3 ou 4 idées tirées du
fichier, par exemple le test GAP contre Flatten, le mur temporaire, les graines      pplémentaires et l'élagage guidé paresultats_mur/ et IDEES_PLUS_TARD.md sont nouveaux et pas encore suivis par git. Dis-moi si tu veux que je les commite.                                            Slide 2 : figures/diapo/fig_decompo
- Slide 5 : les vignettes fig_motifs_4classes.png, fig_angle_exemples.png et fig_deux_points.png.