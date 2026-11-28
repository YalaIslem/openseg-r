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
