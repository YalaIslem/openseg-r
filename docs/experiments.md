# Journal des expériences

Toutes les expériences de cette page portent sur le **dev** (80 paires : 20 par groupe).
Le test n'a pas été utilisé. Protocole : `docs/protocol.md`.

## Expérience A : seuil de confiance du détecteur (28/11/2026)

**Question.** Un seuil de boîte inférieur à 0,3 améliore-t-il l'IoU union, et l'optimum
est-il le même pour les quatre groupes ?

**Réglages.** Grounding DINO tiny + SAM 2.1 small ; textes de base (`bottle`, `can`,
`plastic bag`, `cigarette butt`) ; `text_threshold` = 0,3 ; seuils de boîte 0,10 / 0,15 /
0,20 / 0,30 / 0,40. CSV dans `results/dev/`, figure dans `results/figures/`.

**Hypothèses (écrites avant de lancer).**
- H1 : `can` s'améliore nettement à 0,2 ou moins.
- H2 : `bottle` change peu, avec un optimum proche de 0,3.
- H3 : `cigarette` reste mauvais quel que soit le seuil.
- H4 : `bag` ne s'améliore pas et peut baisser.

**Résultats (IoU union moyen).**

| Seuil | bottle | can | bag | cigarette | macro | Prédictions |
|---|---|---|---|---|---|---|
| 0,10 | 0,675 | 0,684 | 0,499 | 0,006 | 0,466 | 609 |
| 0,15 | 0,746 | 0,747 | 0,615 | 0,026 | 0,533 | 392 |
| 0,20 | 0,773 | 0,789 | 0,652 | 0,029 | 0,561 | 282 |
| 0,30 | 0,816 | 0,591 | 0,707 | 0,056 | 0,543 | 149 |
| 0,40 | 0,793 | 0,237 | 0,672 | 0,125 | 0,457 | 81 |

Référence oracle (boîtes de référence) : macro 0,860.

**Verdicts.**
- H1 : confirmée à 0,2 seulement (+0,198, IC 95 % [+0,05 ; +0,37]). À 0,15 et 0,10, l'IC contient 0.
- H2 : optimum à 0,3 confirmé ; « change peu » infirmé (−0,043 à 0,2, −0,141 à 0,1, significatifs).
- H3 : confirmée (maximum 0,125).
- H4 : confirmée (baisse significative à 0,15 et 0,10 ; à la limite à 0,2).

**Conclusion.** Sur le dev, aucun seuil global n'est significativement meilleur que 0,3 en
macro (0,20 : +0,018, IC [−0,03 ; +0,06]). Les groupes réagissent en sens opposés : `can`
gagne à 0,2 alors que `bottle` et `bag` perdent à tout seuil inférieur à 0,3. Un seuil unique
masque donc des effets contraires.

**Limites.**
- 20 paires par groupe, 20 intervalles calculés : un résultat isolé ou limite n'est pas retenu.
- Choisir un seuil par groupe sur le dev surestime le gain. Estimation dev optimiste :
  macro 0,592 (`can` à 0,2, les autres à 0,3). À confirmer sur le test.
- L'IoU union pénalise fortement les faux positifs : le rappel global monte de 0,34 (0,4) à
  0,88 (0,1) alors que l'IoU baisse. Le seuil optimal dépend de la métrique.
- `text_threshold` n'a pas été varié.
- `cigarette` : 15 mégots sur 44 ne sont jamais atteints par une boîte, même à 0,05.
  Le seuil n'est pas le levier pour ce groupe.

**Décision.** Seuil par défaut 0,3. Candidat par groupe : `can` à 0,2. La configuration
finale sera figée dans ce fichier avant le lancement du test.


## Expérience B : formulation du texte (pré-enregistrée avant exécution)

**Question.** Le texte de la requête change-t-il l'IoU union, et l'effet dépend-il du seuil ?

**Réglages.** Dev uniquement ; Grounding DINO tiny + SAM 2.1 small ; `text_threshold` = 0,3 ;
seuils de boîte 0,2 et 0,3 ; trois jeux de textes (`configs/prompts_B.json`) :
T1 mot seul, T2 mot qualifié, T3 mot en contexte (« a ... lying on the ground »).
La base correspond à T1 pour bottle et can, à T2 pour bag et cigarette : ces cellules
doivent reproduire les résultats de la base (contrôle de reproductibilité).

**Hypothèses.**
- H5 : bottle, « plastic bottle » ne s'améliore pas (24 % de bouteilles en verre dans la référence).
- H6 : cigarette, aucune formulation ne dépasse 0,15 d'IoU union (le blocage est la taille de l'objet).
- H7 : can, « soda can » donne de meilleurs scores que « can » ; l'écart entre 0,2 et 0,3 diminue.
  Réserve : 34 boîtes de conserve sur 263 annotations du groupe.
- H8 : T3 n'améliore aucun groupe ; le mot « ground » peut produire des boîtes sur le sol.

**Règles de décision.** Comparaison appariée de T2 et T3 à T1 à chaque seuil (IC 95 % bootstrap).
Un effet n'est retenu que si l'intervalle exclut 0 aux deux seuils avec le même signe
(environ 35 intervalles calculés : un résultat isolé peut être du hasard).
La formulation d'un groupe ne change que si cette règle est remplie.





## Expérience C : résultats (30/11/2026)

Oracle, dev, 80 paires. IoU union moyen (bottle / can / bag / cigarette ; macro ; part d'objets
segmentés avec IoU >= 0,5 ; temps médian SAM 2 par paire sur T4) :

| Modèle | bottle | can | bag | cigarette | macro | réussite | temps (s) |
|---|---|---|---|---|---|---|---|
| tiny | 0,901 | 0,943 | 0,888 | 0,679 | 0,853 | 0,980 | 0,305 |
| small | 0,911 | 0,947 | 0,895 | 0,687 | 0,860 | 0,986 | 0,271 |
| base+ | 0,926 | 0,948 | 0,921 | 0,695 | 0,873 | 0,993 | 0,444 |
| large | 0,920 | 0,953 | 0,900 | 0,697 | 0,868 | 0,959 | 0,849 |

Écart apparié à small, macro : tiny -0,007 [-0,01 ; -0,00], base+ +0,013 [+0,00 ; +0,03],
large +0,008 [-0,00 ; +0,02]. Base+ : bottle +0,015 [+0,01 ; +0,03], bag +0,027 [+0,00 ; +0,07].

**Verdicts.** C1 confirmée (écart maximal +0,013). C2 non confirmée (cigarette : +0,008 et +0,010, non significatifs).
C3 partielle : temps croissant de small à large, mais tiny (0,305 s) n'est pas plus rapide que small (0,271 s) ;
une seule mesure par modèle, non expliquée.

**Décision.** small est conservé. Écart à la règle pré-enregistrée : base+ la remplit de justesse
(borne basse proche de 0, un résultat limite parmi 15 intervalles), large n'est pas meilleur que base+,
et le gain (+0,013) est faible devant la perte du détecteur (0,317 entre l'oracle et le pipeline complet).
La règle n'avait pas d'effet minimal : pour les expériences suivantes, un effet n'est retenu que s'il exclut 0
**et** dépasse 0,02 en macro.

**Limites.** L'oracle isole SAM 2 du détecteur ; le résultat ne dit rien de l'effet de la taille avec des boîtes bruitées.
Temps mesurés sur T4 avec une seule exécution par modèle.

## Expérience D : détecteur, OWLv2 contre Grounding DINO (pré-enregistrée avant exécution)

**Question.** OWLv2 détecte-t-il mieux les déchets que Grounding DINO tiny, notamment les canettes
(rappel faible) et les mégots (15 objets sur 44 jamais atteints par une boîte) ?

**Réglages.** Dev, mode complet. OWLv2 `google/owlv2-base-patch16-ensemble` + SAM 2.1 small.
Textes de base de `configs/categories.json`. Seuils OWLv2 : 0,05 / 0,10 / 0,20 / 0,30
(l'échelle des scores diffère de celle de Grounding DINO).
Référence : le meilleur seuil de Grounding DINO sur le dev, l'expérience A (0,20, macro 0,561),
pour comparer un meilleur seuil à un meilleur seuil.

**Hypothèses.**
- D1 : le meilleur seuil d'OWLv2 est inférieur à 0,3.
- D2 : OWLv2 améliore l'IoU union du groupe cigarette par rapport à Grounding DINO (maximum 0,125 dans A et B).
- D3 : OWLv2 améliore le groupe can (précision et rappel).
- D4 : le temps du détecteur est rapporté sans hypothèse.

**Règle de décision.** OWLv2 est retenu comme détecteur final si le gain macro apparié face à
Grounding DINO (seuil 0,20) exclut 0 **et** vaut au moins 0,02. Sinon, Grounding DINO est conservé.

**Limites prévues.** Les textes sont ceux de la base, alors qu'OWLv2 est présenté avec des requêtes
du type « a photo of a ... » ; l'effet de ce style n'est pas testé. Choisir le meilleur seuil sur le dev
surestime le gain (les deux détecteurs en bénéficient de la même façon).

**Amendement à l'expérience D, avant toute exécution d'OWLv2.** Le post-traitement d'OWLv2 est écrit
dans `src/openseg/pipeline.py` (la fonction du processeur n'existe plus dans transformers 5.22.1).
Une suppression des non-maxima (NMS, IoU 0,5) est appliquée aux boîtes d'OWLv2, qui propose une boîte
par zone d'image ; Grounding DINO n'en utilise pas. La convention de remise à l'échelle des boîtes
(image carrée remplie ou image d'origine) est mesurée avant l'expérience, avec 40 paires du dev.
