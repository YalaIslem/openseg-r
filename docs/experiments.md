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



## Expérience D : résultats (02/12/2026)

Dev, 80 paires. OWLv2 `google/owlv2-base-patch16-ensemble` + SAM 2.1 small ; textes de base ; NMS (IoU 0,5) ;
boîtes en convention « image carrée remplie ». Toutes les valeurs viennent d'un GPU T4 : une première
exécution à 0,05 avait tourné sur CPU (session sans GPU), ses 37 paires ont été supprimées.

| Détecteur | Seuil | bottle | can | bag | cigarette | macro | Prédictions | Précision | Rappel | Temps détecteur médian (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Grounding DINO | 0,20 | 0,773 | 0,789 | 0,652 | 0,029 | 0,561 | 282 | 0,39 | 0,75 | 0,52 |
| Grounding DINO | 0,30 | 0,816 | 0,591 | 0,707 | 0,056 | 0,543 | 149 | 0,54 | 0,55 | 0,48 |
| OWLv2 | 0,05 | 0,671 | 0,657 | 0,622 | 0,082 | 0,508 | 629 | 0,18 | 0,76 | 2,21 |
| OWLv2 | 0,10 | 0,752 | 0,764 | 0,652 | 0,145 | 0,578 | 262 | 0,39 | 0,70 | 2,28 |
| OWLv2 | 0,20 | 0,700 | 0,626 | 0,687 | 0,068 | 0,520 | 113 | 0,76 | 0,59 | 2,27 |
| OWLv2 | 0,30 | 0,595 | 0,536 | 0,652 | 0,029 | 0,453 | 70 | 0,91 | 0,44 | 2,16 |

Écart apparié OWLv2 0,10 moins Grounding DINO 0,20 : bottle -0,021 [-0,10 ; +0,06], can -0,025 [-0,21 ; +0,17],
bag -0,000 [-0,07 ; +0,08], cigarette +0,116 [+0,01 ; +0,25], macro +0,018 [-0,05 ; +0,08].

**Verdicts.** D1 confirmée (meilleur seuil 0,10 ; 0,30 est le pire). D2 non tranchée : face à DINO à 0,20 le gain sur
cigarette est significatif, mais le meilleur résultat de DINO sur ce groupe était 0,125 (seuil 0,4) et le rappel
d'OWLv2 reste de 0,159 à son meilleur seuil. D3 infirmée. D4 : détecteur environ 4 à 5 fois plus lent.

**Décision.** Grounding DINO conservé : le gain macro (+0,018, IC [-0,05 ; +0,08]) n'exclut pas 0 et reste sous
le minimum de 0,02. Pas de détecteur par groupe (sélection après coup sur 20 paires).

**Observations.** À nombre de prédictions voisin (262 contre 282), précision et rappel des deux détecteurs sont proches :
le détecteur n'explique pas à lui seul l'écart à l'oracle (0,860).

**Limites.** Deux détecteurs seulement (Grounding DINO tiny, OWLv2 base). Les textes ne sont pas adaptés au style
d'OWLv2. Le meilleur seuil de chaque détecteur est choisi sur le dev, ce qui surestime légèrement chacun.






## Configuration finale (gelée le 02/12/2026, avant tout usage du test)

Fichier : `configs/final_config.json`. Grounding DINO tiny + SAM 2.1 small ; `text_threshold` 0,3 ;
textes de `configs/categories.json` (bottle, can, plastic bag, cigarette butt) ; seuil de boîte 0,3, sauf
`can` à 0,2 (expérience A : +0,198 [+0,05 ; +0,37], le gain dépasse l'intervalle de confiance).
Les expériences B (texte), C (taille de SAM 2) et D (détecteur) n'ont pas modifié la configuration
(règles de décision non remplies).

**Test : trois exécutions, déclarées à l'avance, toutes rapportées.**
1. Configuration finale.
2. Référence avec un seuil unique de 0,3 (vérifie si le choix par groupe se généralise).
3. Oracle (SAM 2 small, boîtes de référence).
Aucune modification de la configuration après lecture de ces résultats.

**Hypothèses.**
- T1 : le macro de la configuration finale sur le test est inférieur à l'estimation du dev (0,592, optimiste).
- T2 : le gain de can à 0,2 par rapport à 0,3 est plus faible sur le test que sur le dev (+0,198) et peut ne pas être significatif.
- T3 : le groupe cigarette reste sous 0,15 d'IoU union.

**Suite.** Robustesse (phase 5) sur le dev, configuration gelée.




## Test final : résultats (02/12/2026)

Test, 160 paires (40 par groupe), trois exécutions déclarées à l'avance. L'exécution « finale » a repris
3 paires déjà présentes dans son CSV (même configuration, vérifiée par le fichier de configuration associé).

IoU union moyen [IC 95 % bootstrap] :

| Configuration | bottle | can | bag | cigarette | macro |
|---|---|---|---|---|---|
| Finale (can à 0,2, sinon 0,3) | 0,769 | 0,786 | 0,787 | 0,045 | 0,597 [0,56 ; 0,63] |
| Seuil unique 0,3 | 0,769 | 0,639 | 0,787 | 0,045 | 0,560 [0,51 ; 0,60] |
| Oracle (boîtes de référence) | 0,918 | 0,931 | 0,934 | 0,711 | 0,873 [0,86 ; 0,88] |

Référence : la même configuration sur le dev donnait 0,592.

Configuration finale, comptes : bottle 62 objets / 81 prédictions / 53 corrects ; can 60 / 64 / 52 ;
bag 56 / 81 / 48 ; cigarette 104 / 90 / 18 (précision 0,20, rappel 0,17).

Écarts appariés : finale - seuil 0,3 : can +0,147 [+0,04 ; +0,27], macro +0,037 [+0,01 ; +0,07] (autres groupes : 0).
Oracle - finale : bottle +0,149 [+0,08 ; +0,23], can +0,144 [+0,06 ; +0,23], bag +0,147 [+0,07 ; +0,23],
cigarette +0,666 [+0,63 ; +0,69], macro +0,277 [+0,24 ; +0,31]. Le mégot représente 60 % de la perte
totale par rapport à l'oracle.

**Verdicts.** T1 infirmée (0,597 contre 0,592 estimé sur le dev). T2 confirmée en grandeur : +0,147 contre +0,198
sur le dev, toujours significatif. T3 confirmée (0,045).

**Conclusion.** Sur le test, le pipeline atteint un macro de 0,597 ; avec des boîtes parfaites SAM 2 atteint 0,873.
La perte vient de la détection, surtout du groupe cigarette (18 mégots sur 104 trouvés). Le seuil de 0,2
pour can, choisi sur le dev, est confirmé sur le test.

**Limites.** 40 paires par groupe. Les écarts par groupe entre dev et test (de -0,05 à +0,08) montrent le bruit
d'échantillonnage. L'oracle est une borne haute de SAM 2, pas une performance du système.
Le test n'est plus utilisé après cette étape.





## Phase 5 : robustesse (pré-enregistrée avant exécution)

**Question.** Comment l'IoU union évolue-t-il quand l'image est dégradée, et quelle dégradation est la plus nuisible ?

**Réglages.** Configuration finale gelée (`configs/final_config.json`), dev uniquement (80 paires), test non utilisé.
L'image est dégradée, les masques de référence ne changent pas (aucune dégradation géométrique).
Dégradations (`src/openseg/degrade.py`), 4 niveaux chacune, fixés ici avant de voir un résultat :
- blur : flou gaussien, écart-type 0,25 / 0,5 / 1 / 2 % du plus grand côté de l'image ;
- noise : bruit gaussien additif, écart-type 0,02 / 0,05 / 0,10 / 0,20 (échelle 0-1) ;
- dark : luminosité multipliée par 0,6 / 0,4 / 0,25 / 0,12 ;
- bright (surexposition) : luminosité multipliée par 1,5 / 2 / 3 / 5, avec saturation ;
- contrast : contraste multiplié par 0,7 / 0,5 / 0,3 / 0,15 autour de la moyenne.
Le niveau 0 (image intacte) est recalculé dans la même exécution ; il doit redonner la configuration
finale sur le dev (macro 0,592).

**Hypothèses.**
- R1 : au niveau 4, le flou est la dégradation qui fait le plus baisser le macro.
- R2 : pour chaque dégradation, le macro baisse de façon monotone avec le niveau, à bruit près.
- R3 : le groupe cigarette, déjà proche de 0, change peu en valeur absolue ; les baisses se voient
  surtout sur bottle, can et bag.
- R4 : le bruit au niveau 1 et le contraste au niveau 1 font baisser le macro de moins de 0,02.

**Règle de décision.** Un effet est retenu si l'écart macro apparié à l'image intacte a un intervalle
de confiance à 95 % qui exclut 0 **et** dépasse 0,02 en valeur absolue.

**Limites prévues.** Les niveaux sont des choix arbitraires. Les dégradations sont synthétiques (flou gaussien,
bruit additif) et ne reproduisent pas le flou de bougé ni la compression. Une seule graine de bruit par image.
20 paires par groupe.


## Phase 5 : robustesse, résultats (04/12/2026)

Dev, 80 paires, configuration finale gelée. L'exécution a été interrompue puis reprise (1142 lignes sur 1680
déjà écrites : les niveaux complets jusqu'à bright 1 plus 22 paires de bright 2). La configuration enregistrée est
identique et le bruit est déterministe par (image, dégradation, niveau). Contrôle : le niveau 0 redonne la
configuration finale du dev (écart maximal par paire 0,000000, macro 0,592).

Macro (IoU union) par niveau et écart apparié à l'image intacte [IC 95 %] :

| Dégradation | Niveau 1 | Niveau 2 | Niveau 3 | Niveau 4 |
|---|---|---|---|---|
| blur | 0,477 (-0,115 [-0,16 ; -0,07]) | 0,331 (-0,261 [-0,33 ; -0,20]) | 0,208 (-0,384 [-0,45 ; -0,31]) | 0,103 (-0,489 [-0,55 ; -0,42]) |
| noise | 0,588 (-0,004 [-0,01 ; +0,00]) | 0,596 (+0,004 [-0,01 ; +0,03]) | 0,586 (-0,006 [-0,03 ; +0,02]) | 0,564 (-0,028 [-0,06 ; +0,00]) |
| dark | 0,589 (-0,003 [-0,01 ; +0,00]) | 0,576 (-0,016 [-0,04 ; +0,00]) | 0,566 (-0,026 [-0,05 ; -0,00]) | 0,514 (-0,078 [-0,12 ; -0,04]) |
| bright | 0,559 (-0,033 [-0,06 ; -0,01]) | 0,516 (-0,076 [-0,13 ; -0,03]) | 0,446 (-0,147 [-0,21 ; -0,09]) | 0,322 (-0,271 [-0,34 ; -0,20]) |
| contrast | 0,584 (-0,008 [-0,02 ; +0,00]) | 0,583 (-0,009 [-0,02 ; +0,00]) | 0,567 (-0,026 [-0,05 ; -0,01]) | 0,515 (-0,077 [-0,11 ; -0,04]) |

Image intacte : 0,592.

**Effets retenus** (IC sans 0 et écart >= 0,02) : blur aux niveaux 1 à 4 ; bright aux niveaux 1 à 4 ; dark et contrast
aux niveaux 3 et 4 ; noise : aucun.

**Par groupe au niveau 4 (blur)** : bottle -0,661, can -0,694, bag -0,553, cigarette -0,048.

**Verdicts.** R1 confirmée (blur -0,489 au niveau 4, puis bright -0,271, dark -0,078, contrast -0,077, noise -0,028).
R2 confirmée (seule remontée : noise +0,008 au niveau 2, dans le bruit d'échantillonnage). R3 confirmée en valeur
absolue (cigarette : de -0,019 à -0,055, +0,033 pour le bruit) mais due à un effet de plancher : le groupe part de 0,056,
et le flou lui retire 86 % de son score. R4 confirmée (noise niveau 1 : -0,004 ; contrast niveau 1 : -0,008).

**Conclusion.** Le pipeline est très sensible au flou (le niveau le plus léger coûte déjà 0,115) et à la surexposition,
modérément à l'assombrissement et à la perte de contraste forts, et insensible au bruit aux niveaux testés.
À facteur multiplicatif comparable, la surexposition (x3 : -0,147) coûte bien plus que l'assombrissement
(x0,25 : -0,026). Explications possibles non testées : saturation des pixels, objets petits face au flou.

**Limites.** Niveaux arbitraires et dégradations synthétiques (pas de flou de bougé ni de compression). Le bruit était
peut-être trop doux. Le pipeline entier est mesuré : on ne sépare pas détecteur et SAM 2 (perspective : oracle sous flou).
20 paires par groupe.





## Phase 6 : analyse d'erreurs (pré-enregistrée avant exécution)

**Question.** De quels types sont les erreurs de la configuration finale, groupe par groupe ?

**Réglages.** Configuration finale gelée, lancée sur le test (160 paires) et sur le dev (80 paires). Cette exécution
supplémentaire sur le test est descriptive : elle ne sert à modifier aucun réglage. Pas de sélection des « pires paires » :
tous les objets de référence et tous les faux positifs sont classés par des règles fixées ici.

**Objets de référence non appariés (IoU de masque < 0,5)** :
A boîte juste (IoU de boîte >= 0,5) mais masque raté ; B boîte contenant >= 80 % de l'objet mais trop large ;
C boîte juste seulement parmi les boîtes à 0,05 ; D jamais trouvé. Évaluées dans cet ordre.

**Faux positifs** : F2 recouvre à >= 50 % (de la surface du masque) un objet du même groupe ; F1 recouvre à >= 50 %
un objet annoté d'une autre catégorie TACO (nom relevé) ; F3 sinon (fond, objets non annotés).

**Hypothèses.**
- E1 : pour cigarette, au moins 25 % des objets non appariés sont de classe D (référence dev : 15 mégots sur 44 jamais atteints à 0,05).
- E2 : la part d'objets appariés augmente avec la taille de l'objet (quartiles de la surface relative des boîtes de référence).
- E3 : pour bag, au moins la moitié des faux positifs sont de classe F1.
- E4 : pour cigarette, plus de la moitié des faux positifs sont de classe F3.
- E5 : la classe A représente moins de 15 % des objets non appariés (SAM 2 découpe bien quand la boîte est juste).

**Limites prévues.** Les seuils de classification (0,5 et 0,8) sont conventionnels. F3 peut contenir de vrais déchets non
annotés : un échantillon de 20 faux positifs F3 (graine fixée) sera inspecté visuellement, par un seul observateur.
La taille est confondue avec le groupe (les mégots sont les plus petits).


## Phase 6 : analyse d'erreurs, résultats (04/12/2026)

Configuration finale gelée, test (160 paires) et dev (80 paires). Contrôle : l'extraction reproduit l'IoU union
de chaque paire (écart maximal 0,000000 sur les deux sous-ensembles). Aucun réglage n'a été modifié.

**Objets de référence, test (282)** : OK / A / B / C / D
- bottle (62) : 53 / 0 / 1 / 7 / 1 ; can (60) : 52 / 0 / 1 / 4 / 3 ; bag (56) : 48 / 0 / 7 / 0 / 1 ;
  cigarette (104) : 18 / 2 / 11 / 39 / 34. Total : 171 / 2 / 20 / 50 / 39 (111 non appariés).
- Dev (147) : bottle 24 / 0 / 1 / 5 / 0 ; can 43 / 0 / 0 / 5 / 0 ; bag 22 / 0 / 2 / 1 / 0 ; cigarette 10 / 0 / 3 / 16 / 15.
  Total : 99 / 0 / 6 / 27 / 15 (48 non appariés).

**Faux positifs, test (145)** : F1 / F2 / F3
- bottle (28) : 20 / 5 / 3 ; can (12) : 10 / 1 / 1 ; bag (33) : 26 / 5 / 2 ; cigarette (72) : 49 / 0 / 23.
  Total : 105 / 11 / 29. Dev (72) : bottle 8 / 0 / 0 ; can 3 / 1 / 3 ; bag 15 / 1 / 2 ; cigarette 18 / 0 / 21 ; total 44 / 2 / 26.
- Catégories confondues (F1, test) : bag : Plastic film 6, Clear plastic bottle 5, Drink can 4 (sur 26) ;
  cigarette : Clear plastic bottle 8, Plastic straw 7, Unlabeled litter 5 (sur 49).

**Taille (test, quartiles de la surface relative de la boîte de référence)** : surface médiane 0,016 % / 0,088 % /
1,005 % / 6,994 % ; part d'objets appariés 0,07 / 0,54 / 0,90 / 0,92. Au sein du groupe cigarette : 0,08 (moitié
la plus petite) contre 0,27 (moitié la plus grande), non testé statistiquement.

**Verdicts.** E1 confirmée (D : 34 sur 86 mégots non appariés au test, 40 % ; dev 44 %). E2 confirmée, mais la taille est
confondue avec le groupe. E3 confirmée (bag : 79 % de F1 au test, 83 % au dev). E4 non tranchée (cigarette F3 : 32 % au test,
54 % au dev ; le sous-ensemble faisant foi n'avait pas été précisé). E5 confirmée (A : 2 sur 111 au test, 1,8 % ; 0 au dev).

**Conclusion.** Sur le test, 72 % des faux positifs recouvrent un objet annoté dans une autre catégorie TACO (surtout bouteilles,
films plastiques, pailles), et 20 % seulement du fond non annoté. Les objets non appariés viennent surtout de la détection
(classes C et D : 89 sur 111) ; le découpage (A) est presque toujours correct quand une boîte est juste (2 cas sur 111).
Les mégots concentrent 86 des 111 objets non appariés ; un tiers n'est jamais proposé par le détecteur, même à 0,05.

**Limites.** Les seuils de classification (0,5 et 0,8) sont conventionnels. F1 compte les chevauchements de >= 50 % de la
surface prédite avec un objet annoté d'une autre catégorie : ce sont parfois de vrais déchets correctement détectés.
La classe B regroupe boîtes trop larges et boîtes englobant plusieurs objets. L'examen visuel (galerie d'exemples,
échantillon de 20 faux positifs F3, un seul observateur) est consigné ci-dessous quand il est fait.




## Phase 6 : compléments (08/12/2026)

**Taille × groupe (test, part d'objets appariés ; IC de Wilson 95 %).** Tranches choisies après avoir vu les quartiles :
exploratoire.

| Surface relative de la boîte de référence | Mégots | Autres groupes |
|---|---|---|
| < 0,05 % | 10/89 = 0,11 [0,06 ; 0,19] | 0/3 |
| 0,05 à 0,2 % | 8/15 = 0,53 [0,30 ; 0,75] | 8/13 = 0,62 [0,36 ; 0,82] |
| 0,2 à 1 % | aucun objet | 49/56 = 0,88 [0,76 ; 0,94] |
| >= 1 % | aucun objet | 96/106 = 0,91 [0,83 ; 0,95] |

Chez les mégots, la part d'objets appariés passe de 0,11 à 0,53 avec la taille. Dans la seule tranche où les deux
groupes coexistent (0,05 à 0,2 %), les intervalles se recouvrent (0,53 contre 0,62) : la taille semble expliquer
l'essentiel de l'échec des mégots, mais cette tranche ne contient que 15 et 13 objets.

**Galerie d'exemples** (`results/figures/fig_error_gallery.png`, tirage au hasard, graine 0, 2 exemples par type ;
lecture sur capture, une seule personne, à confirmer). Ces exemples illustrent les types d'erreurs, ils ne les comptent pas.
- A : masque légèrement plus grand que la référence sur un mégot (IoU de boîte 0,60, de masque 0,44) : le seuil de 0,5 est
  très exigeant sur des objets de quelques dizaines de pixels.
- B : un sac blanc dont le masque englobe le plastique voisin ; un mégot avec une boîte d'IoU 0,0012 (boîte
  vraisemblablement très grande, non vérifié).
- D : objets à faible contraste avec le fond (mégot brun sur terre sombre, fragment blanc sur sol clair, bouteille camouflée
  dans la végétation, sac noir dans l'ombre).
- F1 : un gobelet transparent pris pour un sac (score 0,73), une paille et une bouteille en verre prises pour un mégot.
- F3 : un bloc de pierre blanc (score 0,50) : du fond ; une lanière de bois ou de carton dans du gravier : ambigu.

**Échantillon de 20 faux positifs F3** (`results/errors/f3_sample.csv`, `results/figures/fig_f3_sample.png`) : généré
(graine 1, sur 29 faux positifs F3 au test), **non étiqueté à ce jour**. L'hypothèse E4 reste non tranchée.

**Limites.** Les exemples ne sont pas représentatifs au sens statistique. Les observations visuelles sont celles d'une
seule personne. La classe B regroupe des boîtes trop larges et, probablement, des boîtes très grandes.



## Phase 6 : compléments, suite (09/12/2026)

**Boîtes de très grande taille parmi les faux positifs (test).** Boîtes de plus de 30 % de l'image : bottle 0 sur 28
(maximum 0,153), can 1 sur 12 (0,438), bag 3 sur 33 (0,988), cigarette 4 sur 72 (0,825) ; au total 8 sur 145 (5,5 %).
Ce tableau compte des faux positifs : il ne dit pas si la boîte du mégot `000095` (classe B, IoU de boîte 0,0012) en fait
partie. L'IoU union d'une paire contenant une telle boîte est probablement faible, non quantifié.

**Échantillon F3 : non étiqueté.** Décision : cette inspection n'est pas faite ; elle est mentionnée comme limite. L'hypothèse
E4 (faux positifs de mégot de classe F3) reste non tranchée : 32 % au test, 54 % au dev.


## Démo Gradio : essais manuels (09/12/2026)

`app/gradio_app.py`, configuration gelée, image réduite à 2000 px de grand côté, 50 boîtes au plus envoyées à SAM 2.
Essais : bouteille `plastic bottle` (score 0,95) ; canette `can` à 0,2 (0,42) ; texte vide (message d'aide, pas de calcul) ;
grande photo 5000x3333 (réduite, message affiché) ; flacon de liquide vaisselle `plastic bottle` (0,83).

**Texte sans rapport.** `elephant` sur une photo de bâtonnet (seuil 0,15) : 1 détection, score 0,29. `elephant` sur la photo
de bouteille (seuil 0,30) : 1 détection, score 0,34 ; `an elephant` : score 0,79. Un score n'est pas une probabilité.
Piste non vérifiée : le détecteur associe les boîtes à des mots du texte (mots relevés dans l'expérience B : `ground`, `soda`, `butt`).

**Limite.** Toutes les paires de l'évaluation contiennent au moins un objet du groupe demandé : le comportement quand l'objet
est absent n'a pas été mesuré. Une capture d'écran de chaque essai et une vidéo de secours existent hors dépôt.
