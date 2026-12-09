# OpenSeg-R : segmentation open-vocabulary de déchets en milieu naturel

Projet de Master 2 Traitement du Signal et des Images (ULCO). **Aucun entraînement** : on évalue des modèles
pré-entraînés, Grounding DINO (texte vers boîtes) puis SAM 2.1 (boîtes vers masques), sur des déchets du jeu TACO.

**Question.** Un système qui trouve des objets à partir d'un texte puis les découpe marche-t-il bien sur des déchets, et dans
quels cas se trompe-t-il ?

**Réponse courte.** Avec des boîtes parfaites, SAM 2 découpe bien (IoU 0,87). Le pipeline complet atteint 0,60 : la perte vient
de la détection, surtout des objets de moins de 0,1 % de l'image comme les mégots.

## Résultats sur le test (160 paires, 40 par groupe)

IoU union moyen, intervalle de confiance à 95 % par bootstrap sur le macro.

| Configuration | bottle | can | bag | cigarette | macro |
|---|---|---|---|---|---|
| Finale (seuil 0,3 ; can à 0,2) | 0,769 | 0,786 | 0,787 | 0,045 | **0,597** [0,56 ; 0,63] |
| Seuil unique 0,3 | 0,769 | 0,639 | 0,787 | 0,045 | 0,560 [0,51 ; 0,60] |
| Oracle (boîtes de référence) | 0,918 | 0,931 | 0,934 | 0,711 | 0,873 [0,86 ; 0,88] |

![Test final](results/figures/fig_test_final.png)

- Les trois premiers groupes sont à environ 0,15 de l'oracle ; le mégot est à 0,67 : **60 % de la perte totale**.
- Le seuil de 0,2 pour les canettes, choisi sur le dev, se confirme sur le test (+0,147 [+0,04 ; +0,27]).
- Le détecteur est le maillon faible : quand une boîte est juste, le masque est presque toujours bon
  (2 cas ratés sur 111 objets non appariés).

## Méthode

```
image + texte --> détecteur (Grounding DINO tiny) --> boîtes + scores --> SAM 2.1 small --> masques
                                                                       \--> IoU avec les masques TACO
```

Modèles : `IDEA-Research/grounding-dino-tiny`, `facebook/sam2.1-hiera-small`, via Hugging Face Transformers.

## Données et protocole

- TACO (annotations officielles, 1500 images, 60 catégories). Quatre groupes (`configs/categories.json`) : bottle, can, bag, cigarette.
  Le groupe « carton » est écarté (catégories trop hétérogènes).
- Unité d'évaluation : la paire (image, groupe). Découpage figé (`configs/split_v1.json`, graine 0) :
  dev = 20 paires par groupe (80), test = 40 par groupe (160), disjoints. Le test n'est utilisé qu'après gel de la configuration
  (`configs/final_config.json`).
- Métrique principale : IoU entre l'union des masques prédits et l'union des références ; une paire sans prédiction vaut 0.
  Accompagnement : appariement par instance (algorithme hongrois, seuil 0,5), précision, rappel.
  Détail et limites : [`docs/protocol.md`](docs/protocol.md).
- Chaque expérience est pré-enregistrée (hypothèses et règle de décision écrites avant exécution) dans
  [`docs/experiments.md`](docs/experiments.md).

## Expériences (dev)

| Expérience | Résultat |
|---|---|
| A. Seuil du détecteur | Aucun seuil global ne bat 0,3 en macro ; la canette gagne à 0,2, bouteille et sac perdent sous 0,3 |
| B. Formulation du texte | Écart non significatif entre « mot seul » et « mot qualifié » ; « a ... lying on the ground » dégrade tout (le détecteur place des boîtes sur le sol) |
| C. Taille de SAM 2 (oracle) | Au plus +0,013 de macro entre tiny, small, base+ et large ; small conservé |
| D. Détecteur : OWLv2 | Pas meilleur que Grounding DINO (+0,018 [-0,05 ; +0,08]) et 4 à 5 fois plus lent |

## Robustesse (dev, image dégradée, configuration gelée)

Macro de l'image intacte : 0,592. Le flou est la dégradation la plus nuisible (-0,115 dès le niveau le plus léger, -0,489 au niveau 4),
puis la surexposition (-0,271), l'assombrissement (-0,078) et la perte de contraste (-0,077) ; le bruit n'a pas d'effet détectable
(-0,028 [-0,06 ; +0,00]). Niveaux et limites : voir le journal.

![Robustesse](results/figures/fig_robustness.png)

## Analyse d'erreurs (test, configuration finale)

- Objets de référence non appariés : 111 sur 282, dont 89 viennent de la détection (50 trouvés seulement sous le seuil, 39 jamais trouvés) ;
  86 sont des mégots.
- Faux positifs : 145, dont 105 (72 %) recouvrent un objet annoté dans une autre catégorie TACO (bouteille, film plastique, paille…),
  29 (20 %) du fond, 11 un doublon du même groupe.
- La part d'objets appariés dépend fortement de la taille : 7 % dans le quart des plus petits objets, 90 % ou plus pour ceux de plus de 1 % de l'image.

![Exemples d'erreurs](results/figures/fig_error_gallery.png)

## Limites

- 40 paires par groupe au test : les intervalles par groupe sont larges ; les écarts de quelques centièmes ne sont pas interprétés.
- Beaucoup de « faux positifs » sont de vrais déchets d'une autre catégorie : la précision est sous-estimée pour un usage « trouver n'importe quel déchet ».
- L'oracle est un plafond (ses boîtes sont dérivées des masques), pas une performance réaliste.
- Deux détecteurs seulement (Grounding DINO tiny, OWLv2 base) ; les conclusions ne valent pas pour d'autres modèles.
- Le comportement quand l'objet est absent n'est pas mesuré (toutes les paires contiennent l'objet) ; un score n'est pas une probabilité.
- L'échantillon de 20 faux positifs sur du fond n'a pas été inspecté visuellement.
- Dégradations synthétiques ; la robustesse est mesurée sur le pipeline entier.
- Les images TACO ne sont pas redistribuées ici ; leur licence n'a pas été vérifiée.

## Démo

```
pip install gradio
python app/gradio_app.py
```

Image + texte en anglais + seuils : la page affiche l'image segmentée, les scores et les paramètres utilisés. Pour la démo,
l'image est réduite à 2000 px de grand côté (l'évaluation utilise la résolution d'origine).

## Reproduire (testé sur Google Colab, GPU T4, Python 3.13.16)

```
git clone https://github.com/YalaIslem/openseg-r.git && cd openseg-r
pip install -r requirements.txt            # torch et torchvision sont déjà présents sur Colab
git clone https://github.com/pedropro/TACO.git
python scripts/download_subset.py --annotations TACO/data/annotations.json --split configs/split_v1.json --out-dir data/taco
python scripts/evaluate.py --root data/taco --subset dev --mode full --out results_repro/dev_full_base.csv
python scripts/evaluate.py --root data/taco --subset test --final --mode full --box-threshold 0.3 --threshold-by-group '{"can": 0.2}' --out results_repro/test_final.csv
```

Un GPU est nécessaire. Les tests unitaires s'exécutent sans GPU : `python tests/test_metrics.py`, `test_split.py`, `test_degrade.py`,
`test_errors.py`, `test_render.py`.

## Structure

`src/openseg/` pipeline, données, métriques, dégradations, erreurs, rendu · `scripts/` téléchargement, évaluation, robustesse, analyse
d'erreurs, découpage · `configs/` catégories, découpage, configuration finale · `tests/` · `results/` CSV et figures ·
`docs/` protocole et journal des expériences · `app/` démo.

## Références

- TACO : Proença et Simões, *TACO: Trash Annotations in Context for Litter Detection* (arXiv 2003.06975).
- Grounding DINO (IDEA-Research), SAM 2 (Meta AI), OWLv2 (Minderer et al., arXiv 2306.09683), via Hugging Face Transformers.
