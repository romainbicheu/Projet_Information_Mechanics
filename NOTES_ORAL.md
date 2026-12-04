# Notes pour l'oral SYS818 — Mécanique de l'information dans les CNN

Fiche de révision : le message de chaque slide, les définitions à connaître,
les questions probables et ce qu'il faut répondre.

---

## 0. Le fil rouge en 30 secondes

> Un filtre de convolution se décompose en une partie **symétrique**, qui étale l'information sur
> place, et une partie **antisymétrique**, qui la déplace. L'information avance donc à une
> **vitesse limite** de c pixels par couche. Conséquences testées sur 3 tâches :
> 1. selon la tâche, l'entraînement pousse les filtres vers « étaler » ou vers « déplacer » (β) ;
> 2. l'information suit des chemins de même orientation ;
> 3. pour comparer deux points éloignés de d, il faut au moins ⌈d/(2c)⌉ couches, et le mur prouve
>    que la rencontre est nécessaire ;
> 4. le pooling global efface la disposition spatiale, d'où des erreurs très confiantes.

---

## 1. Définitions à savoir par cœur

| Terme | Définition simple | Formule / détail |
|---|---|---|
| **F** | un noyau de convolution (ex. 3×3) | poids appris |
| **f_s** (symétrique) | moyenne de F sur les 8 symétries du carré (rotations de 90°, miroirs) | 3 valeurs libres en 3×3 : centre, bords, coins |
| **f_a** (antisymétrique) | le reste : f_a = F − f_s | 6 valeurs libres sur 9 |
| **Diffuser** | f_s étale l'information de façon égale dans toutes les directions, sans déplacer son centre | ex. filtre de flou |
| **Déplacer** | f_a pousse l'information dans une direction | ex. filtre de gradient (Sobel) |
| **β** | part de déplacement du filtre | β = ‖f_a‖ / ‖F‖ ∈ [0, 1] ; ‖F‖² = ‖f_s‖² + ‖f_a‖² (Pythagore, parties orthogonales) |
| **w** | largeur du noyau | 3, 5 ou 7 |
| **c** | vitesse limite : nombre maximal de pixels parcourus par couche | c = (w − 1)/2 → 1, 2, 3 |
| **Champ récepteur** | zone de l'image qu'un neurone « voit » | grandit de c pixels de chaque côté à chaque couche |
| **L\*(d)** | profondeur minimale pour comparer deux points distants de d | L\* = ⌈d/(2c)⌉ |
| **⌈x⌉** | partie entière supérieure | ⌈2,5⌉ = 3 |
| **ReLU** | max(0, x) : la non-linéarité (« rectifié » dans le titre) | |
| **GAP** | Global Average Pooling : moyenne de chaque carte sur toute l'image | efface les positions |
| **GMP** | Global Max Pooling : maximum de chaque carte | efface aussi les positions |
| **Flatten** | aplatit les cartes sans les moyenner | garde les positions |
| **DCT 3×3** | décomposition d'un noyau en fréquences ; dc = composante constante (la somme) | |
| **Σ** | somme des poids du filtre (sa « masse ») | |
| **Attribution A_k** | contribution d'un canal à la décision | gradient × activation, sommé sur l'image |
| **Flux Φ_ik** | part de l'information du canal i (couche k−1) qui passe dans le canal k | trait du graphe slide 9 |
| **O** (structure) | orientation lue dans les **poids** | O = (Ey − Ex)/(Ey + Ex) ; +1 = détecteur de barres H |
| **S** (fonction) | orientation mesurée sur les **réponses** | S = (A_H − A_V)/(A_H + A_V) ; +1 = réagit aux barres H |
| **r(O, S)** | corrélation de Pearson entre O et S | 1 = la forme des poids prédit parfaitement le rôle |
| **Graine** | point de départ aléatoire de l'entraînement | plusieurs graines = résultat robuste |
| **Hors distribution** | image d'un type jamais vu à l'entraînement | |

Attention à la convention : une barre **horizontale** a un gradient **vertical**. Un filtre qui
dérive verticalement détecte donc des barres horizontales.

---

## 2. Slide par slide

**Slide 2 — Décomposition.** Un noyau = partie qui diffuse + partie qui déplace. β mesure la part
qui déplace. La vitesse limite c = (w−1)/2 vient de la taille du noyau. La petite figure montre deux
points qui s'étalent et se rencontrent à L = 3.

**Slide 3 — Propagation d'un pixel.** On envoie un seul pixel à travers des convolutions.
β = 0 : la tache grossit sur place, son centre (×) ne bouge pas. β = 1 : elle avance d'un pixel par
couche (+8 px en 8 couches = vitesse c = 1). β = 0,7 : entre les deux (+6 px). À gauche : un vrai
filtre appris (β = 0,86) décomposé.

**Slide 4 — Pourquoi ça intéresse l'imagerie médicale.**
01 profondeur pour relier deux régions éloignées (ex. hémisphères) ;
02 le pooling global peut produire des erreurs très confiantes ;
03 piste : élaguer les filtres selon leur rôle (prospectif, non testé).

**Slide 5 — Pipeline.** Haut : on analyse les **poids** (β, Σ, DCT, orientation). Gauche : on
analyse les **activations** (attributions, chemins). Fonctions du code du prof : `get_filter`,
`getSymAntiSymTF`, `getSobelTF`.

**Slides 6–7 — Les 3 tâches.** Motifs (classification 4 classes), angle (régression de
(cos θ, sin θ)), propagation (classer la distance d entre deux points).
Pourquoi (cos θ, sin θ) et pas θ : pour éviter le saut entre 359° et 0°.

### Slide 8 — Deux tâches, deux régimes mécaniques

**Ce qu'on voit.** β moyen par couche, avant (gris) et après (rouge) entraînement.
Motifs : 0,85→0,86 (couche 0), 0,82→0,70 (couche 1), 0,78→0,62 (couche 2). Angle : 0,78→0,90.

**Comment lire.** Le gris est le point de départ. Pour un filtre 3×3 aléatoire, β ≈ √(6/9) ≈ 0,82,
parce que 6 des 9 poids sont « antisymétriques ». Seul l'**écart** entre gris et rouge vient de
l'apprentissage.

**Ce qu'il faut dire.**
- Classification des motifs : la couche 0 garde un β élevé. Ce sont des **détecteurs de bords**
  (gradients), donc des filtres qui déplacent. Les couches 1 et 2 baissent : elles **additionnent**
  des cartes déjà orientées pour décider « il y a des barres H quelque part ». Additionner, c'est
  symétrique, donc β diminue.
- Régression d'angle : β augmente. Pour lire un angle, il faut des filtres qui ont une **direction**,
  donc antisymétriques.
- Message : β n'est pas fixé par l'architecture. Il est façonné par la **tâche** : détecter, puis
  intégrer pour classer ; déplacer pour mesurer une direction.

**Si on demande.**
- Pourquoi l'angle part de 0,78 et non 0,85 ? Seulement 8 filtres et une graine, donc
  l'initialisation fluctue autour de 0,82.
- Lien avec la slide 9 : la baisse de β en profondeur explique pourquoi r(O,S) chute après la
  couche 0. Les filtres profonds n'ont plus de gradient propre.

**Transition.** « On sait quel rôle ont les filtres. Est-ce que l'information suit vraiment ces
rôles ? »

### Slide 9 — Les attributions suivent l'orientation des filtres

**Ce qu'on voit.** Le réseau des motifs (graine 0), dessiné comme un graphe. Une colonne par couche
(16 canaux), puis le score de la classe (carré).
- **taille** d'un point : contribution du canal à la décision (gradient × activation) ;
- **couleur** : sélectivité S. Bleu = le canal réagit aux barres H, rouge = aux barres V,
  blanc = aux deux ;
- **trait** : flux d'information Φ d'un canal vers le suivant. Plus il est épais, plus le flux est
  fort.

**Comment lire.** À gauche (classe barres H), presque tous les gros points et gros traits sont
bleus. À droite (barres V), ils sont rouges. L'information emprunte un **chemin du bon type**. En
couche 0, on voit aussi de gros points blancs : des canaux non sélectifs (luminosité, contraste)
qui servent aux deux classes. C'est pour ça qu'on annonce le chiffre pour les couches 1 et 2.

**Les 4 résultats (attention : deux modèles différents).**
1. *Motifs, structure contre fonction.* O se lit dans les **poids** (le filtre dérive-t-il
   verticalement ou horizontalement ?). S se mesure sur les **réponses** (réagit-il plus aux barres
   H ou V ?). En couche 0, r(O,S) = 0,85 en moyenne sur 5 graines (0,76 à 0,90) : en regardant
   seulement les poids, on devine le rôle du filtre.
2. *Motifs, chemins.* Plus de 90 % de l'attribution positive des couches 1–2 passe par des canaux
   de la bonne orientation.
3. *Angle, ambiguïté.* Chaque filtre répond presque autant à θ qu'à θ + 180° (5 filtres sur 8 à
   plus de 95 %). Un trait seul n'indique pas son sens. C'est la **couche dense** qui tranche, parce
   qu'elle sait **où** le filtre s'est allumé : à droite ou à gauche du centre.
4. *Angle, preuves.*
   - Si on tourne de 180° les cartes juste avant la couche dense, 99 % des prédictions changent de
     sens (décalage médian de 176°). La dense lit donc bien le sens dans la position.
   - Si on retire un filtre, l'erreur passe de 4,4° à 5–8° pour la plupart des filtres, mais à
     15,6°, 19,4° et **23,7°** pour trois d'entre eux. Quelques filtres portent l'essentiel, ce qui
     justifie l'idée d'élagage de la slide 4.

**Si on demande.**
- Pourquoi r ≈ 0,5 sur tout le réseau ? Voir la slide 8 : plus loin, les filtres combinent des
  cartes déjà orientées. Un filtre qui additionne des canaux « H » est sélectif aux barres H sans
  avoir de gradient.
- Pourquoi le modèle d'angle utilise maxpool + Flatten et pas GAP ? Il faut garder la position,
  sinon on perd le sens (cf. slide 14).

**Transition.** « L'information suit des chemins. Combien de couches faut-il pour qu'elle aille
d'un point à un autre ? »

### Slide 10 — La profondeur minimale suit une loi exacte

**Le protocole.** Deux pixels sur une même ligne, à distance d de 1 à 10. Le réseau doit classer d.
L couches de convolution (16 canaux, largeur w), puis **Global Max Pooling**, puis dense. Le GMP
efface les positions, donc la seule façon de connaître d est qu'**un même neurone voie les deux
points**. Pour chaque d, L\*(d) est la plus petite profondeur qui donne au moins 90 % de précision.

**La loi.** Après L couches, un neurone voit c·L pixels de chaque côté. Le neurone placé au milieu
voit les deux points dès que 2·c·L ≥ d, donc **L\* = ⌈d/(2c)⌉**. C'est la petite figure du haut :
deux taches qui grandissent et se touchent à L = 3 pour d = 6, w = 3.

**Comment lire le graphique.**
- Points bleus, verts et rouges (filtres libres, w = 3, 5, 7) : ils tombent **exactement** sur
  l'escalier pointillé ⌈d/(2c)⌉, pour les 30 couples (d, w).
- Droite d/c : ce qu'il faudrait si un seul point devait aller jusqu'à l'autre. Elle est trop
  pessimiste, puisque les deux points avancent l'un vers l'autre.
- Losanges orange (filtres forcés symétriques, f_a = 0, w = 3) : toujours au-dessus des bleus, de
  0 à 3 couches, mais la croissance reste **linéaire**, pas en d².

**Pourquoi les symétriques ne donnent pas d².** On s'attendait à de la diffusion (une tache qui
grossit en √L, donc L ∝ d²). Mais la taille du champ récepteur ne dépend que de w, pas de la
symétrie. Le **bord** de la tache avance toujours de c par couche. Seul le signal au bord est plus
faible, d'où quelques couches de retard.

**Points fragiles.**
- Une seule graine.
- Profondeurs testées : 1 à 6, puis 8 et 10. Le « 8 » des symétriques à d = 9 veut donc dire « 7
  ou 8 ».
- La courbe orange qui redescend à d = 10 vient probablement du bruit d'une seule graine.

**Transition.** « La loi colle. Mais est-ce vraiment la rencontre qui est nécessaire ? On fait une
intervention. »

### Slide 11 — Le mur au milieu coupe le chemin causal

**Le protocole.** On garde le réseau entraîné **normalement**, sans mur. Au test seulement, on met
à zéro une bande verticale de c colonnes d'activations, après **chaque** couche. Comme un noyau ne
regarde que c colonnes de chaque côté, rien ne peut traverser la bande.
- **Mur au milieu** : entre les deux points. Le chemin est coupé.
- **Mur témoin** : même bande, même distance au point le plus proche, mais à l'extérieur. Le
  réseau subit la même perturbation, mais le chemin reste intact.
- On compare exactement les mêmes images (celles où les deux murs tiennent ; d = 1 est exclu, il
  n'y a pas de colonne entre les points). 3 graines.

**Résultat (w = 3).** Sans mur : 100 %. Mur témoin : ≈ 99 %. Mur au milieu : ≈ 0 % pour d = 2 à 9.

**Ce qu'il faut dire.** Une corrélation (la loi de la slide 10) ne prouve pas une cause. Le mur est
une **intervention** : on empêche la rencontre et on regarde ce qui se passe. Le témoin élimine
l'explication « on a simplement abîmé le réseau ». Conclusion : la rencontre des deux signaux est
**nécessaire** pour mesurer d.

**Si on demande.** Le témoin descend un peu à d = 2 (94 %) : la bande est alors collée au point et
rogne un côté de sa tache.

### Slide 12 — Ce que voit le réseau avec le mur

**Ce qu'on voit.** Un exemple (d = 6, w = 3, 6 couches). Pour chaque couche, l'activation maximale
sur les 16 canaux. Lignes : sans mur, mur témoin, mur au milieu.

**Comment lire.**
- *Sans mur* : deux taches grossissent d'un pixel par couche et **fusionnent vers la couche 3**,
  comme le prévoit ⌈6/2⌉ = 3. Prédiction : d = 6 (100 %).
- *Mur témoin* : la bande noire est à droite et les taches fusionnent quand même. Prédiction
  correcte.
- *Mur au milieu* : les deux taches grossissent mais restent séparées par la colonne noire jusqu'à
  la fin. Prédiction : **d = 10 avec 100 % de confiance**.

**Ce qu'il faut dire.** Sans rencontre, aucun neurone ne voit les deux points. Le réseau ne reçoit
aucun indice de distance et donne sa **réponse par défaut, « loin »**. Ce n'est pas une mauvaise
mesure : il n'y a pas de mesure du tout. Et il le dit avec 100 % de confiance, ce qui annonce la
slide 14.

### Slide 13 — Le résultat tient pour w = 3, 5 et 7

**Ce qu'on voit.** Précision selon d pour les 3 conditions et les 3 largeurs (moyenne de 3
graines). Le mur fait c = 1, 2 ou 3 colonnes ; la profondeur est choisie pour que toutes les
distances soient atteignables (L = 6, 4, 3).

**Comment lire.** Partout : gris et bleu à ~100 %, rouge à ~0 % pour les petites distances. Le
résultat ne dépend pas de la taille du noyau.

**La remontée à droite (question presque certaine).**
- w = 3 : 100 % à d = 10. w = 5 : 33 % à d = 9, 67 % à d = 10. w = 7 : 13 %, 39 %, 46 % pour
  d = 8, 9, 10.
- Ce n'est pas une mesure. Avec le mur, le réseau répond toujours « loin », **quelle que soit la
  vraie distance**. Quand la vraie distance est grande, cette réponse tombe juste. Précision globale
  avec le mur au milieu : 12 à 15 %, proche du hasard (10 %).
- Vérification : un point **seul**, ou deux points trop éloignés pour se rencontrer, sans mur,
  donnent la même réponse (« 10 » pour w = 3 et 5, « 8 » surtout pour w = 7).
- Pourquoi c'est plus étalé en w = 7 : en 3×3 et 5×5, la classe 10 est devenue la classe
  « fourre-tout » (confiance 100 %). En 7×7, aucune classe n'a ce rôle : le réseau hésite entre 8, 9
  et 10 (confiance moyenne 57 %). C'est le même échec, exprimé autrement.

**Transition.** « Le réseau répond "loin" avec 100 % de confiance alors qu'il ne voit rien. Ce
type de confiance trompeuse apparaît aussi en classification, à cause du pooling global. »

### Slide 14 — Le problème du Global Average Pooling

**Le rappel clé.** Dans le réseau des motifs, après la dernière convolution, le GAP fait la
moyenne de chaque canal sur toute l'image, puis la couche dense combine ces moyennes. Le score
d'une classe est donc **exactement la moyenne d'une carte de votes** sur l'image :
score_c = moyenne sur (x, y) de Σ_j w_jc · a_j(x, y). Les 4 cartes à droite de chaque image sont
ces cartes de votes. Déplacer des morceaux de l'image ne change pas leur moyenne : **la
disposition est perdue**.

**Ce qu'on voit.** Trois images jamais vues à l'entraînement :
1. moitié gauche barres V, moitié droite barres H ;
2. damier de blocs de barres H et V ;
3. barres H et V superposées (grille).

Les trois sont classées « damier large » (p = 0,98 à 0,99).

**Comment lire les cartes.** Chaque carte montre où l'image vote pour ou contre la classe.
Vérifie la palette : avec la palette `RdBu` de matplotlib, **bleu = vote positif, rouge = vote
négatif**. Sur l'image 1 :
- « barres V » vote **pour** sur la moitié V et fortement **contre** sur la moitié H ;
- « barres H » fait l'inverse ;
- en moyenne, les deux classes de barres s'annulent ou deviennent négatives. Ce sont les **votes
  négatifs croisés** : chaque classe de barres a appris à se méfier de l'autre orientation ;
- « damier large » a des votes faibles mais jamais très négatifs. C'est la classe la « moins
  mauvaise », et elle gagne.

**Pourquoi 98 % de confiance.** Le softmax compare les scores entre eux. Si toutes les classes sont
mauvaises mais que l'une l'est un peu moins, elle obtient presque 100 %. Le réseau n'a pas de
réponse « aucune des 4 ». C'est le même mécanisme que la réponse « loin » du mur.

**Ce qu'il faut dire.** Chaque moitié, prise seule, est bien reconnue (98 %). L'échec ne vient
donc pas des filtres, mais de la **moyenne globale** qui mélange les deux moitiés. En imagerie
médicale, c'est le risque d'une prédiction sûre d'elle sur une image inhabituelle (implication 02,
slide 4).

**Si on demande.**
- La grille (image 3) ressemble vraiment un peu à un damier, donc l'erreur y est plus
  compréhensible. L'image 1 est l'exemple le plus parlant.
- Comment prouver que c'est le GAP ? En remplaçant le GAP par un Flatten, qui garde les positions,
  et en refaisant le test. C'est la première des prochaines étapes.
- Le code qui produit cette figure n'est pas dans le dépôt : ne pas entrer dans le détail de la
  méthode de calcul des cartes.

**Slide 15 — Limites et suite.** Images synthétiques 32×32, réseaux peu profonds, une seule graine
pour l'angle. Suite : GAP contre Flatten, mur temporaire (pour savoir à quelle couche a lieu la
rencontre), élagage, 3D.

**Slide 16 — 4 résultats clés.** Rôle des couches (β) ; chemins orientés ; coût du pooling global ;
rencontre à mi-chemin.

---

## 3. Chiffres et leur source

| Chiffre | Valeur | Source |
|---|---|---|
| β motifs, couches 0/1/2 (init → entraîné) | 0,85→0,86 ; 0,82→0,70 ; 0,78→0,62 | notebook `analyse_filtres_SYS818.ipynb` |
| β angle (init → entraîné) | 0,78 → 0,90 | `model2.py` |
| r(O, S) couche 0 | 0,85 (0,76 à 0,90 selon la graine) | `resultats_chemins/resultats.json` |
| r(O, S) toutes couches | 0,51 ± 0,06 | idem |
| Attribution même orientation | > 90 % en moyenne (couches 1–2 et logit) | idem |
| Erreur d'angle | 4,4° moyenne, 2,9° médiane | `experience_chemins.py`, partie B |
| Pire ablation | 23,7° (filtre 4) | idem |
| Retournement des cartes | 99 % changent de sens | idem |
| Mur au milieu, précision globale (3 graines) | 12 % (w=3), 13 % (w=5), 15 % (w=7) | `resultats_mur/resultats.json` |
| Mur témoin | 99,3 % (w=3), 99,2 % (w=5), 99,9 % (w=7) | idem |
| Réponse par défaut avec le mur | d = 10 dans 90 % des cas (w=3) | idem |
| GAP hors distribution | « damier large » 98–99 % | code d'origine non retrouvé dans le dépôt |

---

## 4. Questions probables et réponses

**« Pourquoi β vaut déjà environ 0,8 avant l'entraînement ? »**
En 3×3, la partie symétrique n'a que 3 degrés de liberté sur 9. Pour un filtre aléatoire,
‖f_a‖²/‖F‖² ≈ 6/9, donc β ≈ √(2/3) ≈ 0,82. Ce qui compte, c'est le **changement** pendant
l'entraînement.

**« Pourquoi ⌈d/(2c)⌉ et pas d/c ? »**
Les deux points s'étalent l'un vers l'autre : chacun parcourt c pixels par couche, donc l'écart se
réduit de 2c par couche. On arrondit au-dessus car le nombre de couches est entier.

**« Avec des filtres symétriques, l'information ne devrait-elle pas aller plus lentement (en d²) ? »**
La partie symétrique étale l'information, mais le **bord** de la tache avance quand même de c par
couche. Seule l'intensité au bord est plus faible, d'où un retard de 1 à 3 couches, mais pas une loi
en d².

**« Le mur ne fait-il pas juste échouer le réseau parce qu'on le perturbe ? »**
Non : c'est le rôle du mur témoin. Même nombre de colonnes à zéro, même distance au point le plus
proche, mais à l'extérieur : précision ≈ 99 %. Seul le mur qui coupe le chemin fait échouer.

**« Pourquoi c colonnes de mur suffisent ? »**
Un noyau de largeur w ne regarde que c colonnes de chaque côté. Une bande de c colonnes à zéro après
**chaque** couche ne peut pas être sautée.

**« Pourquoi la précision remonte à d = 9–10 avec le mur ? »**
Sans rencontre, le réseau ne voit pas de signal de distance et répond par défaut « loin »
(d = 10 dans 90 % des cas pour w = 3 ; 8, 9 ou 10 un peu au hasard pour w = 7). Quand la vraie
distance est 9 ou 10, cette réponse tombe juste par hasard. Preuve : un point **seul**, ou deux
points trop éloignés pour se rencontrer, donnent la même réponse « loin ».

**« Pourquoi le 7×7 répond 8 ou 9 au lieu de 10 ? »**
En 3×3 et 5×5, la classe 10 est devenue la classe « fourre-tout » (« je ne vois rien »), avec une
confiance de 100 %. En 7×7, aucune classe n'a ce rôle : avec le mur, les scores de 8, 9 et 10 sont
presque égaux et la confiance moyenne n'est que de 57 %. C'est le même échec, exprimé autrement.

**« Comment calculez-vous l'attribution ? »**
Gradient × activation : de combien le score de la classe changerait si on supprimait ce canal
(approximation au premier ordre). Pour les traits Φ, on découpe l'entrée d'un canal en la part qui
vient de chaque canal de la couche d'avant.

**« Pourquoi r(O, S) est fort en couche 0 et faible ensuite ? »**
En couche 0, les filtres voient l'image : leur gradient dit directement ce qu'ils détectent. Plus
loin, ils combinent des cartes **déjà orientées** : un filtre qui additionne des canaux « H » est
sélectif aux barres H sans avoir lui-même de gradient. C'est cohérent avec la baisse de β en
profondeur (slide 8).

**« Pourquoi un filtre ne distingue pas θ et θ + 180° ? »**
Localement, une demi-droite à 30° ressemble à une demi-droite à 210° : c'est le même trait. Seule la
**position** du trait par rapport au centre donne le sens. C'est pourquoi on garde la position
(maxpool + Flatten, pas de GAP) dans le modèle d'angle.

**« Le GAP est donc mauvais ? »**
Non, il est très utile (moins de paramètres, invariance par translation). Mais il jette la
disposition spatiale : à éviter si la décision dépend de **où** sont les choses. Test prévu :
même réseau avec Flatten à la place du GAP.

**« Quel lien avec l'imagerie médicale ? »**
La loi L\* = ⌈d/(2c)⌉ donne un ordre de grandeur de la profondeur nécessaire pour relier deux
structures éloignées (en tenant compte des pooling, qui augmentent la vitesse). Le problème du GAP
montre comment obtenir une prédiction sûre d'elle mais absurde sur une image inhabituelle.

**« Ça marche sur de vrais réseaux / vraies images ? »**
Pas encore testé : c'est la première limite (images synthétiques, réseaux peu profonds). Les vrais
réseaux ont du pooling et du stride qui changent la vitesse c ; la loi devrait s'adapter mais il
faut le vérifier.

**« Quelle est la différence avec Grad-CAM ou d'autres méthodes d'explicabilité ? »**
Grad-CAM dit **où** le réseau regarde. Ici, on explique **comment** l'information circule
(vitesse, chemins, profondeur nécessaire), à partir de la forme des poids.

---

## 5. Points fragiles (à ne pas sur-vendre)

- r = 0,85 vaut pour la **couche 0** seulement ; sur tout le réseau, r ≈ 0,5.
- La plage « 89–100 % » (slide 16) est plus étroite que ce que donnent 5 graines (68–100 % au pire) ;
  « plus de 90 % en moyenne » est plus sûr.
- Chiffres du GAP (98 %, 98–99 %) : le code qui les produit n'est pas dans le dépôt.
- Modèle d'angle : une seule graine.
- Élagage (slide 4, implication 03) : idée, pas encore de résultat.
