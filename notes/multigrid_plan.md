# Multigrille — plan de bataille

État : plan validé le 2026-08-15, **T1–T3 faits et mesurés** (voir §0), le reste
à écrire. Fait suite à la discussion du 2026-08-15.
À lire avec [`multipatch_plan.md`](multipatch_plan.md) (§ recollement des
patchs) et [`tensor_mesh_plan.md`](tensor_mesh_plan.md).

Décision structurante posée par Franck, qui commande tout le reste :

> **Mieux vaut plein d'opérateurs de transfert le plus efficaces possible qu'un
> seul opérateur général.**

Le corollaire est le seul qui rende ça tenable : un opérateur générique lent est
quand même écrit, mais **uniquement comme oracle de test**. C'est lui qui permet
d'écrire beaucoup de chemins rapides sans en valider aucun à la main.

---

## 0. Où en est ce plan (2026-08-15)

| étape | état |
|---|---|
| T1 `base.py` + `oracle.py` | **fait.** Reproduction d'un polynôme de degré ≤ p à 2.8e-17 (1D Q1), 3.3e-16 (2D Q1), 5.6e-16 (2D Q2) ; adjonction vérifiée ; zéro feuille dynamique ; aller-retour pytree |
| T2 noyaux 1D Lagrange | **fait.** Partition de l'unité à 1e-14 ; polynômes de degré ≤ p reproduits à 1e-13 (p = 1, 2, 3) ; injection `mat[::2] = I` |
| T3 `tensor.py` | **fait.** = oracle à **3.1e-15** (2D Q1/Q2, ratios 2 et 3) ; adjonction 1e-12 ; `restrict_primal ∘ prolong = Id` à 1e-13 |
| Q3 déplacement de `preconditioner.py` | **fait.** `solvers/preconditioners.py`, avec un module de compatibilité à l'ancien chemin (9 importateurs, aucun touché) |
| T4 `smoothers.py` | **fait.** ABC + `PreconditionerSmoother` (adaptateur des préconditionneurs existants) + `DampedJacobi` (diagonale colorée) + `Diagonal` + `BlockJacobi`. 11 tests : contraste haute/basse fréquence 0.006 vs 0.98, monotonie en `nu`, point fixe exact, régime **non linéaire** (FAS) convergent, refus explicites, zéro feuille dynamique, jittable |
| T5 MG 2 niveaux | **fait.** `transfer/hierarchy.py` (`Level`, `Hierarchy`) + `solvers/multigrid.py`. 9 tests. Poisson Q1, 25 → 81 ddl : **taux 0.046 par cycle V(2,2)** contre **0.515** pour 4 balayages Jacobi seuls (facteur 11) ; `solve` atteint 2.1e-11 en **9 cycles** ; la solution exacte est un point fixe ; cycle **jittable** (107 µs) |
| T6 multi-niveaux, taux plat en h | **fait.** `build_hierarchy_structured` + 4 tests. Grossier fixé à 4×4, niveaux empilés par-dessus : |
| T7 MG en préconditionneur de CG | **fait.** 4 tests. Itérations de CG jusqu'à 1e-10, **à solveur, tolérance et second membre fixés** : |
| T8 `nested.py` (GMSH emboîté) | **fait.** 15 tests de transfert + 4 de cycle. Transfert = oracle à **6.7e-16** (Q1) / **1.4e-15** (Q2) sur un maillage volontairement gauchi (ni aligné ni tensoriel) ; **aucune ligne de `multigrid.py` ne change** entre structuré et non structuré : |
| niveaux | cellules | ddl | V(2,2) | CG nu | CG + MG |
|---|---|---|---|---|---|
| 2 | 16 | 25 | 0.0700 | 10 | 7 |
| 3 | 64 | 81 | 0.0604 | 24 | 8 |
| 4 | 256 | 289 | 0.0563 | 49 | 9 |
| 5 | 1024 | 1089 | 0.0708 | 99 | **9** |

| T9 DG | **transfert fait** (`modal.py`, = oracle à 1e-12, adjoint exact, base modale **refusée** faute de la projection `M_K⁻¹`) ; **cycle mesuré**, 11 tests : |

| niveaux | ddl | Jacobi ponctuel | Chebyshev | bloc-cellule | **bloc-GS** |
|---|---|---|---|---|---|
| 2 | 256 | 0.613 | 0.640 | 0.524 | **0.354** |
| 3 | 1024 | 0.603 | 0.629 | 0.530 | **0.381** |

**La prédiction de Franck est vérifiée dans les deux sens** : les lisseurs
diagonaux calent en DG comme sur le conteneur, et le bloc-cellule est le bon
*type* de correctif — c'est le seul dont le taux soit **plat en h**. Et
**Kanschat (JCAM 218 (2008) 53–60, DOI 10.1016/j.cam.2007.04.032)** donne la
suite exacte : pour le DG à pénalité intérieure, il faut **l'inversion des
matrices de cellule ET les balayages de Gauss–Seidel**, aucun des deux ne
suffisant — le bloc-Jacobi n'est pas robuste, le Gauss–Seidel ponctuel se
dégrade avec le degré. Mesuré ici : chaque ingrédient vaut à peu près un tiers
(0.61 → 0.52 → 0.35).

⚠ **Deux bugs trouvés dans le code existant en faisant ça** :

* `BlockJacobiPreconditioner(uniform_mesh=True)` — **son défaut** — réplique le
  bloc d'une cellule partout. Exact à l'intérieur, **faux au bord** (les
  cellules de bord portent les termes de Dirichlet) : opérateur à **53 %** du
  vrai bloc-diagonal et cycle **divergent** (taux 21), là où le chemin général
  le reproduit à 1.2e-16. `BlockJacobiSmoother` force donc `uniform_mesh=False`.
* (Corrigé le 2026-11-01 : `BlockGaussSeidelPreconditioner` balaie maintenant
  par couleurs, voir `solvers/NOTES.md`.) `BlockGaussSeidelPreconditioner`
  **n'était pas un Gauss–Seidel** : sa docstring
  dit « itérations de Jacobi amorties » et son code applique le même opérateur
  bloc-diagonal à un résidu global. C'est un bloc-Jacobi multi-balayages. Le
  vrai GS (balayage **par couleurs**, chaque couleur voyant les précédentes
  déjà mises à jour) est écrit dans `BlockGaussSeidelSmoother`.

Reste ouvert : **0.35 n'est pas encore le régime du continu (0.05)**. Candidats,
par ordre : la constante de pénalité `σ = 10`, l'ordre des balayages (le papier
insiste sur l'ordonnancement aval, sans objet en régime elliptique), et les
blocs **autour d'un sommet** plutôt qu'autour d'une cellule — qui serviraient
**aussi au conteneur**. C'est une seule brique pour les deux chantiers.

### T9bis — Schwarz : le troisième tiers, mesuré (2026-08-16)

C'est le troisième candidat qui a payé, dans sa forme générale : un bloc coupé
**autour d'une face** contient le couplage `σ/h` qu'un bloc-cellule tranche en
deux. `SchwarzSmoother` (dans `solvers/smoothers.py`) prend une **règle** de
blocs — `face_patches` (les deux mailles d'une face, y compris une interface de
patchs) ou `cell_patches` (une maille et ses voisines) — extrait chaque bloc
**par sondage** de l'opérateur (aucune matrice assemblée, exact à 4e-16 contre
un assemblage dense) et balaye **couleur par couleur**.

| niveaux | ddl | Jacobi ponctuel | bloc-cellule | bloc-GS | **Schwarz face** | **Schwarz cell** |
|---|---|---|---|---|---|---|
| 2 | 256 | 0.613 | 0.524 | 0.354 | **0.116** | **0.027** |
| 3 | 1024 | 0.603 | 0.530 | 0.381 | **0.122** | **0.040** |
| | matvec/balayage | 1 | 1 | 2 | 4 | 7 |
| | CG + MG | — | — | 18 | 10 | 7 |

**Le régime du continu est atteint et le taux est plat en h.** Mais la nuance
qui doit rester écrite : *le taux n'est pas le coût*. Un balayage coûte un
matvec par couleur, et **en solveur autonome les quatre lisseurs tiennent dans
un facteur 1.4 en matvecs pour atteindre 1e-10** (143 / 177 / 171 / 178). Ce que
Schwarz achète, ce sont des **itérations** (24 → 7 en CG préconditionné), donc
des synchronisations et des vecteurs de Krylov — ce qui compte sur une machine
distribuée ou quand le grossier est trop gros, pas du temps CPU ici.

Deux choses apprises en l'écrivant, à ne pas re-découvrir :

* **Deux coloriages, pas un.** Le *sondage* exige que deux blocs d'une même
  couleur ne soient **pas couplés** (sinon la sonde de l'un fuit dans la colonne
  de l'autre, et le bloc extrait est faux sans que rien ne lève) ; le *balayage*
  exige seulement qu'ils soient **disjoints**. Sur SIPG : 10 couleurs contre 4.
  Le coloriage fin lisse mieux (0.078 contre 0.116) mais coûte 2.5× plus de
  matvecs — donc il est moins bon **par matvec** (0.938 contre 0.874).
* **L'additif ne sert à rien ici.** Un ddl appartient à autant de blocs que sa
  maille a de faces, donc la somme dépasse d'autant : `ω = 1` **diverge** (taux
  679), et la meilleure fenêtre trouvée (`ω = 0.25`, taux 0.43) reste pire que
  le bloc-Jacobi qui coûte le même matvec. L'additif est là pour une machine
  parallèle, pas pour un taux.
| T10a `patch.py`, recollement faible | **transfert fait** (8 tests), **cycle PAS au niveau.** Le transfert est bloc-diagonal et validé ; le cycle contracte mais **le taux se dégrade avec h** : |

| niveaux | n/patch | ddl | V(2,2) | V(4,4) | CG nu | CG + MG |
|---|---|---|---|---|---|---|
| 2 | 4 | 50 | 0.386 | 0.276 | 35 | 13 |
| 3 | 8 | 162 | 0.556 | 0.340 | 80 | 19 |
| 4 | 16 | 578 | 0.677 | 0.346 | 177 | 26 |

**Le critère « taux plat » n'est pas atteint sur le conteneur** — à comparer aux
0.05 plats du maillage unique. Deux causes testées et **éliminées** :

* **pas l'opérateur grossier** : Galerkin donne 0.4706 là où le rediscrétisé
  donne 0.4671. Le grossier ne rate rien. (Q6 reste donc ouverte, ce cas ne la
  tranche pas davantage.)
* **pas le transfert** : opérateurs par patch = oracle à 1e-13, adjonction
  vérifiée, prolongement d'une constante exact.

**C'est le lisseur.** La pénalité de Nitsche est en `sigma/h`, donc la diagonale
des lignes d'interface grandit contre celle des lignes de volume à mesure qu'on
raffine (écart 9.8 à 8 mailles/patch), et Jacobi amorti est **à sa limite de
stabilité** : `ω = 0.8` **diverge déjà** (taux 1.53), `ω = 1` explose (8.06),
et sous-relaxer est pire (0.54 à ω = 0.4). Doubler les balayages récupère
l'essentiel (0.28 / 0.34 / 0.35) — signature d'un lisseur trop faible, pas d'un
cycle faux.

### Le conteneur, avec Schwarz : le mode d'interface tombe (2026-08-16 au soir)

Aucun code de plus — `face_patches` lit les `traces`, donc un bloc contient les
ddl des **deux côtés** de l'interface, ce que l'expérience `b = 0` réclamait.
Hiérarchie `coarse = 4 / fine = 8` cellules par patch (162 ddl), V(2,2) :

| lisseur | taux | matvec/balayage | setup |
|---|---|---|---|
| Jacobi amorti 2/3 | 0.4671 | 1 | 11.1 s |
| **Schwarz face** | **0.0066** | 14 | 3.2 s |

**Soit 70× sur le taux** : le mode d'interface, qui survivait à tous les
lisseurs diagonaux, est effectivement traité par un bloc qui traverse
l'interface. Le diagnostic de la veille est confirmé de bout en bout.

⚠ **Il coûte 14 couleurs de balayage, pour une raison propre au CG-FEM** : les
mailles **partagent leurs nœuds**, donc les patchs de face se recouvrent bien
plus qu'en DG (4 couleurs là-bas).

### Traiter l'interface SEULE ne suffit pas — et ce n'est pas l'amortissement

D'où `interface_patches` : un bloc dense **seulement** sur les faces
d'interface, le volume retombant sur les singletons que `_prepare` ajoute
(un bloc 1×1 inversé *est* l'entrée de Jacobi). Deux couleurs au lieu de 14.
Mesuré, 162 ddl, V(2,2) :

| lisseur | 2 niv. (162 ddl) | 3 niv. (578 ddl) | couleurs |
|---|---|---|---|
| Jacobi amorti 2/3 | 0.4671 | 0.5377 | 1 |
| interface seule (volume Jacobi) | **0.2367** | **0.2311** | 2 |
| `face_patches` (blocs partout) | 0.0066 | — | 14 |

**C'est le taux PLAT qui était l'objectif, et l'interface seule l'obtient à deux
couleurs.** 0.2367 → 0.2311 pendant que Jacobi se dégrade (0.4671 → 0.5377, et
0.677 à 4 niveaux au tableau T10a) : le critère qui définit le multigrille est
récupéré, et il l'est par la seule brique qui traverse l'interface. La lecture
« par matvec les régimes s'alignent » n'était vraie qu'à **deux** niveaux, où le
problème est trop petit pour que la dégradation se voie — l'écart se creuse avec
`h`, et c'est tout l'intérêt.

Le diagnostic de la veille est donc juste, avec une précision : l'interface est
ce qui **fait dégrader le taux**, le volume est ce qui fixe sa **constante**
(0.23, la valeur d'un Jacobi qui ne dégrade plus). Descendre à 0.0066 demande
des blocs recouvrants partout — 14 couleurs — et c'est un choix de coût, plus un
choix de correction.

⚠ **Deux populations de blocs, deux amortissements** — le piège trouvé en
route. Avec un seul `omega`, l'interface seule **DIVERGE** (1.87) : les
singletons deviennent un Jacobi **non amorti**, dont le plan avait déjà mesuré
qu'il explose ici (8.06). Le compromis a une cuvette étroite (0.5 → 0.318,
**2/3 → 0.2373**, 0.8 → 0.337, 1 → 1.87), d'où `diagonal_damping` (2/3 par
défaut), replié dans l'inverse des singletons au setup. **Et il ne gagne rien**
(0.2367 contre 0.2373) : ce n'est pas l'amortissement des blocs exacts qui
limitait, c'est le Jacobi du volume — `diagonal_damping = 0.8` donne 0.334, soit
la sensibilité de Jacobi et de rien d'autre. Le réglage reste **nécessaire**
(sans lui ça diverge), il n'est simplement pas un levier.

⚠⚠ **NE PAS chronométrer un cycle non jitté** (piège payé le 2026-08-16 :
30 s et 402 s pour 5 cycles sur **162 ddl**, où l'algèbre est en microsecondes).
Ces chiffres mesurent le **dispatch eager** du résidu du conteneur, pas le
solveur : le rapport 402/30 ≈ 13 est exactement le rapport des couleurs
(14 contre 1), donc on compte des appels, pas leur coût. Toute conclusion en
temps se prend sur `jax.jit(mg.cycle)`, compilation chronométrée à part et
`block_until_ready` — c'est d'ailleurs la seule forme qui compte, le MG servant
de préconditionneur dans un graphe jitté.

⚠ Le sondage trace le résidu du CONTENEUR une fois par couleur ; imprimer au fil
de l'eau (`python -u`, une ligne par cas), deux runs ayant été tués en route
sans rien rendre.

**Suite** : un lisseur qui s'adapte au spectre (Chebyshev, qui demande λmax) ou
qui inverse le couplage d'interface (bloc-Gauss-Seidel). Les deux sont déjà au
tableau §4.3, et c'est Q4 qui se tranche ici : **le défaut par famille ne peut
pas être Jacobi ponctuel pour un conteneur**. Un test garde la mesure :
`ω = 1` doit cesser de diverger le jour où le conteneur sera réglé.

### Chebyshev écrit et mesuré : **ça ne suffit pas non plus**

`ChebyshevSmoother` est écrit et validé seul (8 tests) : il estime λmax par
itération de puissance **par niveau** (le piège de T6 ; les bornes vivent dans
le `SmootherState`, jamais sur l'objet), l'estimation couvre le spectre exact
sans le surestimer (2.156 pour un exact de 1.999, avec la marge de 1.1), et à
nombre de matvecs égal il amortit la haute fréquence **2.6 fois mieux** que
Jacobi (0.043 contre 0.111 à ν = 2) sans toucher le mode lisse.

Et pourtant, sur le conteneur : **0.482 contre 0.556** à trois niveaux, et
0.349 contre 0.340 en V(4,4). Le taux se dégrade toujours avec `h`.

### L'expérience qui tranche

Plutôt qu'une hypothèse de plus : `b = 0`, une erreur aléatoire, douze cycles,
et on regarde **où** vit ce qui reste.

| | erreur max |
|---|---|
| sur l'interface `x = 0.5` | **2.38e-02** |
| partout ailleurs | 9.81e-03 |

Identique des deux côtés de l'interface. **L'erreur qui survit au cycle est le
mode d'interface**, et c'est cohérent avec tout le reste : le transfert est
exact, l'opérateur grossier est variationnellement optimal, le lisseur amortit
bien la haute fréquence — mais **tous les lisseurs essayés sont diagonaux**,
donc structurellement aveugles au couplage entre les deux patchs, qui est
entièrement hors diagonale (c'est Nitsche).

**Conclusion mesurée** : il faut un lisseur dont les blocs **traversent
l'interface** — bloc-Gauss-Seidel sur les ddl des deux côtés, c'est-à-dire du
Schwarz additif avec recouvrement. Ce n'est donc pas un contretemps : c'est
l'item « Schwarz » du programme qui arrive par la porte que Q8 lui avait déjà
ouverte (un lisseur entre par l'ABC du §4.2, `patch.py` fournit le découpage).

**Prédiction à vérifier au prochain épisode (Franck, 2026-08-15)** : *le DG doit
se comporter comme Nitsche*. La pénalité SIPG a la même structure `σ/h` que
celle du recollement, donc la même dégradation de Jacobi ponctuel est à
attendre en DG — et le diagnostic ci-dessus s'y transposerait tel quel. Avec une
nuance qui se mesure : en DG une cellule **possède** ses ddl, donc
`BlockJacobiSmoother` (bloc = cellule) inverse le couplage local **pénalité
comprise**, là où le conteneur CG n'a que sa diagonale. Il se peut donc que le
DG soit déjà réglé par le lisseur bloc, sans Chebyshev. C'est le premier
tableau à produire, avant d'écrire quoi que ce soit.

**Ordre convenu pour la reprise** : (1) `ChebyshevSmoother` — c'est ce qui
débloque le conteneur, et il porte une estimation spectrale, donc **par niveau**
(le piège de T6, à ne pas refaire) ; (2) T9, DG/p-MG, avec le tableau
bloc-Jacobi contre Jacobi ponctuel ; (3) alors seulement `--precond mg` au banc.
| banc `--precond mg` | après T8 et T10, sinon 4 lignes vides |

| niveaux | ddl | CG nu | CG + Jacobi | CG + MG(V) | CG + MG(W) |
|---|---|---|---|---|---|
| 2 | 81 | 20 | 19 | 7 | 7 |
| 3 | 289 | 42 | 42 | 8 | 8 |
| 4 | 1089 | 86 | 86 | 9 | 8 |
| 5 | 4225 | 172 | 172 | **9** | 9 |

CG nu double à chaque raffinement (`O(1/h)`, attendu) ; **préconditionné par le
MG il reste à 9** pendant que les ddl sont multipliés par 52. C'est le chiffre
qui se traduira en temps.

⚠ **Jacobi ne change RIEN sur ces lignes (86 → 86), et ce n'est pas un
préconditionneur cassé.** Sur un maillage cartésien uniforme `diag(J)` est
constante, donc `M⁻¹ = c·I`, et CG est invariant par un scalaire — les espaces
de Krylov sont les mêmes. Le Jacobi ponctuel ne gagne quelque chose que là où la
diagonale varie : sous une application, sur un maillage gradué, en ordres
mixtes. (Cohérent avec le banc : 244 → 220 sur le carré, presque rien.)
Conclure « notre Jacobi est cassé » de cette colonne coûterait une journée.

| niveaux | grille fine | ddl | V(2,2) | W(2,2) | cycles → 1e-10 |
|---|---|---|---|---|---|
| 2 | 8² | 81 | 0.0518 | 0.0518 | 9 |
| 3 | 16² | 289 | 0.0553 | 0.0526 | 10 |
| 4 | 32² | 1089 | 0.0686 | 0.0534 | 11 |
| 5 | 64² | 4225 | 0.0712 | 0.0558 | 12 |

**Les ddl sont multipliés par 52, le taux passe de 0.052 à 0.071.** C'est la
propriété qui définit le multigrille, et c'est le seul test qui dise vraiment
que P et R sont bons : un prolongement faux converge quand même sur un petit
problème — le lisseur le porte — et décroche dès que `h` diminue.

Deux choses que ce tableau apprend et que celui de T5 ne pouvait pas dire :

* **W se sépare de V à partir de 3 niveaux**, exactement là où c'était prévu, et
  il est plus plat (0.0518 → 0.0558 contre 0.0518 → 0.0712). La légère
  dégradation du V avec Jacobi est le comportement attendu, pas un défaut.
* **Le nombre de cycles est quasi constant** (9 → 12) pendant que la taille
  explose. C'est ce chiffre-là, pas le taux, qui se traduira en temps.

⚠ **Défaut de conception de T4 révélé par le passage à 3 niveaux** :
`DampedJacobiSmoother` figeait la diagonale du niveau où il avait été construit
(il prenait le schéma en argument) ; appliquée à un niveau plus grossier, elle
est au mieux une erreur de forme. Le lisseur est une **configuration partagée par
toute la hiérarchie** : il ne peut rien porter qui dépende d'un niveau. La
diagonale se construit donc dans `build_inverse`, que le cycle appelle une fois
par niveau. Corrigé ; à re-vérifier sur chaque lisseur à venir (Chebyshev porte
une estimation spectrale, qui est exactement le même piège).

Deux constats de mesure à ne pas re-découvrir :

* **À deux niveaux, W ≡ V**, au chiffre près (0.0461 les deux) : les visites
  supplémentaires au niveau grossier résolvent un système déjà résolu. La
  question « W vaut-il mieux que V » n'existe qu'à partir de trois niveaux.
* **Galerkin (0.0446) et rediscrétisé (0.0461) se valent** sur ce Laplacien à
  coefficient constant — donc ce cas ne peut pas trancher Q6, et il ne faut pas
  lui faire dire qu'il l'a tranchée. Seul un coefficient appris ou fortement
  anisotrope le pourra.

⚠ `MG.solve` boucle côté Python (une synchronisation par cycle). C'est sans
importance tant que le MG sert de préconditionneur — c'est `cycle` qui entre dans
le graphe de CG, et il est jittable — mais un usage en solveur autonome sur un
gros cas voudra une boucle `lax.while_loop`.

Le Jacobi coloré du banc (diagonale exacte en quelques matvecs, valable en
CG-FEM **et** en DG **et** en multipatch) a été **promu** dans
`solvers/preconditioners.py` ; le banc l'importe désormais au lieu d'en garder
une copie (183 lignes dupliquées supprimées, banc rejoué à l'identique).
Vérification : `tests/test_jax/linear_approximation` → **415 passed, 3 skipped**.

**Ce que le chemin fusionné fait gagner** (prolongement seul, jitté,
`block_until_ready`, 20 passes) :

| cas | ddl | rapide | oracle | rapport |
|---|---|---|---|---|
| 2D Q1, n=4 | 25 → 81 | 11.2 µs | 83.3 µs | ×7.4 |
| 2D Q2, n=4 | 81 → 289 | 11.2 µs | 387.9 µs | ×34.6 |
| 2D Q2, n=8 | 289 → 1089 | 18.6 µs | 6709 µs | **×360** |

L'écart se creuse avec la taille — l'oracle résout une masse dense, le chemin
tensorisé fait deux contractions. C'est la justification chiffrée de « plein
d'opérateurs spécialisés plutôt qu'un général ».

⚠ **D11 a servi dès le premier opérateur.** `matrices` déclaré sans `static()`
était classé **dynamique** (c'est un tuple de tableaux, et la classification
automatique regarde la valeur) : les stencils d'interpolation devenaient des
paramètres. Le test « zéro feuille dynamique » l'a attrapé à la première
exécution. C'est exactement le piège « geler par règle, pas par liste », et il se
présente sur *chaque* opérateur à venir.

---

## 1. Ce qu'on veut couvrir

Le transfert dépend de **deux** choses, pas d'une : la base (nodale ou pas,
Lagrange ou spline) **et** le maillage (comment on connaît la relation
grossier→fin). D'où une matrice, et un fichier par case non triviale.

| base \ maillage | structuré (`Mesh`) | bloc-structuré (`BlockStructuredMesh`) | non structuré emboîté (GMSH) |
|---|---|---|---|
| **Lagrange** (nodale) | interpolation **tensorisée** : `reshape` + 1 matmul par direction | tensorisé **par patch** + interfaces | 4 matrices d'enfant **fixes** + `children_of` |
| **B-splines** | **insertion de nœuds** (subdivision), tensorisée | par patch + recollement (Q1) | sans objet |
| **Taylor / modale** (DG) | projection L² **locale**, `M_K⁻¹` | idem, par patch | idem |
| **p-transfert** (`p → p-1`) | même maillage, matrice `(nb_basis_p, nb_basis_{p-1})` bloc-diagonale — indépendant du maillage |
| RT / Nédélec | **hors v1** : le transfert conforme passe par les *moments* de face, pas par des valeurs. À ne pas improviser. |
| kernel / réseaux (`PatchwiseParametricBasis`) | **hors v1** : espaces non emboîtés, seul l'oracle a un sens. |

Deux lectures utiles de cette table :

* **En structuré, Lagrange et splines partagent toute la mécanique** (produit
  tensoriel, `reshape` + matmul par direction) et ne diffèrent que par le
  **noyau 1D**. Un fichier de noyaux, un fichier d'application : deux cases pour
  le prix d'une et demie.
* **Le non structuré emboîté n'est pas plus cher par cellule** que le structuré.
  L'emboîtement GMSH est exact (4e-16, cf. docstring de `mesh_hierarchy`), les
  `x̂` des enfants sont connus *a priori* et **identiques pour toutes les
  cellules**. Ce qui le sépare du structuré est l'**indexation**
  (`children_of` contre arithmétique d'indices) et l'impossibilité de fusionner
  les directions — pas le coût du noyau.

---

## 2. Décisions

**D1 — P/R ne vivent ni dans le maillage ni dans la base.** Ce sont des
propriétés d'un **couple d'espaces**, donc un paquet à part,
`linear_approximation/transfer/`, au même niveau que `basis/`, `meshes/`,
`variables/`. Le MG en FEM, en DG et le SL le partagent ; il ne peut pas vivre
sous `galerkin/dg/`.

**D2 — Aucun `locate` en production.** Les trois hiérarchies sont emboîtées par
construction, donc `(cellule fine, x̂)` est connu sans recherche.
`mesh.locate` reste pour le **SL** (les pieds des caractéristiques sont des
points quelconques) et pour l'**oracle**.

**D3 — Chaque opérateur n'écrit que `prolong` et `restrict_primal`.**
`restrict_dual` est **dérivée** par `jax.linear_transpose(prolong)` : exacte,
gratuite, et elle garantit `A_H = Pᵀ A_h P` (propriété variationnelle). C'est ce
qui divise par deux le nombre de choses à écrire, et ce qui désamorce le piège
FEM du §6.

**D4 — Trois méthodes, pas deux.** `prolong`, `restrict_dual` (résidu, duale) et
`restrict_primal` (solution, primale). FAS a besoin des deux restrictions et
elles sont différentes ; si on ne les sépare pas dès le départ, FAS oblige à
tout rouvrir.

**D5 — La séparation est chez le constructeur de hiérarchie, pas dans `MG`.**
`MG(hierarchy, smoother, coarse_solver, cycle)` doit être **strictement
identique** dans les trois cas. Sinon « le non structuré est à part » contamine
le cycle V et on se retrouve avec trois MG.

**D6 — Le solveur grossier est un `AbstractNonlinearSolver`**
([`solvers/base.py:71`](../src/scimba_jax/linear_approximation/solvers/base.py)),
pas une nouvelle interface. Linéaire ou Newton selon la stratégie passée : **FAS
ne coûte alors aucune machinerie**, exactement comme le solve Galerkin est déjà
un Newton.

**D7 — `AbstractSmoother` est une ABC à part, mais ses implémentations linéaires
sont bâties sur les préconditionneurs existants.** Un lisseur n'est *pas* un
préconditionneur : il part d'un itéré `u` et fait `nu` balayages, là où un
préconditionneur applique `M⁻¹` à un vecteur ; et surtout **FAS a besoin de
lisseurs non linéaires** (balayages de Newton locaux sur `F(u) = b`), qu'aucune
signature `v → M⁻¹v` ne peut exprimer. D'où une ABC propre, avec une signature
unique qui couvre les deux régimes (§4). En revanche BlockJacobi,
BlockGaussSeidel et Chebyshev
([`galerkin/dg/preconditioner.py:73`](../src/scimba_jax/linear_approximation/galerkin/dg/preconditioner.py))
ne sont pas réécrits : les lisseurs linéaires les **enveloppent**.

**D8 — `MG` implémente `AbstractPreconditioner`.** MG comme préconditionneur de
CG est le mode qui gagne le plus souvent ; il doit donc s'utiliser partout où un
préconditionneur s'utilise, sans rien changer d'autre. Il est aussi utilisable
en solveur autonome.

**D9 — Marqueur de nodalité par règle, pas par `isinstance`.** Rien aujourd'hui
ne dit qu'une base est nodale (`basis_type ∈ {vec, scalar, field}` ne le dit
pas, et les nœuds de Lagrange sont enfermés dans
[`_lagrange_nodes_weights`](../src/scimba_jax/linear_approximation/basis/analytic_bases.py)).
Proposition : la base expose `ref_nodes -> (nb_basis, dim) | None`. **Une base
nodale est celle qui sait donner ses nœuds de référence** ; les autres tombent
sur la projection. Le SL demandera la même chose (Q2).

**D10 — Le coût est payé au SETUP.** Noyaux 1D, matrices d'enfant, `M_K⁻¹` :
calculés une fois, en NumPy, statiques. Par itération il ne reste que des
`reshape`/matmul/gather. Même principe que pour les préconditionneurs.

**D11 — `AbstractTransfer` et `AbstractSmoother` sont des `ScimbaPytree`, mais
tout est `static()` par défaut.** Les deux peuvent s'apprendre — un prolongement
appris, un `ω` de relaxation appris, un lisseur-réseau — et un objet qui n'est
pas un pytree ne peut pas porter de feuille dérivable ; le rendre pytree après
coup obligerait à rouvrir les deux ABC et tous leurs enfants. Mais, règle
CLAUDE.md : **statique par défaut**, l'utilisateur qui veut apprendre écrit sa
sous-classe et y déclare le champ dynamique. On ne rend rien dynamique « au cas
où ». Trois conséquences, toutes déjà payées ailleurs :

* **Jamais de `tree_flatten` à la main** — déléguer à `ScimbaPytree`. Un flatten
  qui classe les champs *par valeur* se trompe pendant la passe arrière, où JAX
  remplace les feuilles par des sentinelles `object()` ; c'est la cause des bugs
  du mapping appris et des variables DG.
* **Geler par règle, jamais par liste.** Un transfert porte un espace, donc un
  maillage : si la partition des paramètres est une liste de champs, le maillage
  reste atteignable et l'optimiseur apprendra la géométrie au lieu de l'opérateur
  (constaté : 1578 réels actifs pour un réseau de 337).
* **Un test qui vérifie qu'un transfert non appris a ZÉRO feuille dynamique.**
  Sans lui, D11 se dégrade silencieusement.

**D12 — L'opérateur grossier est REDISCRÉTISÉ par défaut**, pas `A_H = Pᵀ A_h P`.
Dans scimba un schéma se construit à partir d'un espace et d'un modèle physique,
donc rediscrétiser coûte presque rien — et c'est **obligatoire pour FAS**, où
`F_H` doit être un vrai opérateur non linéaire (`Pᵀ A_h P` n'a de sens que dans
le cas linéaire). Le Galerkin reste disponible en option dans le cas linéaire :
plus robuste quand la rediscrétisation dégrade (anisotropie forte, coefficient
appris), mais chaque application coûte `P` + `A_h` + `Pᵀ`, donc un niveau
grossier qui ne fait plus économiser grand-chose (Q6).

⚠ Ce qui s'apprend et ce qui ne s'apprend pas (déjà mesuré, cf. CLAUDE.md) : un
**scalaire nu** bouge très mal — un `ω` appris doit être borné par une sigmoïde,
pas laissé libre. Un opérateur **linéaire** appris est invisible à une loss de
projection. Un **réseau composé** avec l'existant (correction autour de
l'identité) marche. Donc la forme à viser pour un prolongement appris est
`P_appris = P_exact + N`, pas `P` remplacée.

---

## 3. Arborescence — quel fichier fait quoi

```
src/scimba_jax/linear_approximation/transfer/
    __init__.py     exports : AbstractTransfer, Hierarchy, build_hierarchy_*
    base.py         AbstractTransfer (ScimbaPytree, D11) : prolong,
                    restrict_primal, + restrict_dual DÉRIVÉE (D3).
                    AUCUNE mécanique de calcul ici.
    tensor.py       structuré (`Mesh`) — chemin fusionné : reshape
                    (n1,…,nd, out) + 1 matmul par direction, P jamais
                    assemblée. Porte aussi ses noyaux 1D (NumPy, au setup) :
                      lagrange_prolong_1d(order, n_coarse)
                      bspline_subdivision_1d(order, regularity, n_coarse)
                    Lagrange ET splines partagent la mécanique ; seul le
                    noyau 1D change. Fichier séparé pour les noyaux SEULEMENT
                    s'ils dépassent ~150 lignes.
    patch.py        bloc-structuré (`BlockStructuredMesh`) = tensor.py par
                    patch + traitement d'interface (Q1).
    nested.py       GMSH emboîté (`UnstructuredMesh`) : 4 matrices d'enfant
                    FIXES + parent_of/children_of de mapping/mesh_hierarchy.py.
                    gather → matmul → scatter.
    modal.py        axe 2 « non nodal » : projection L² LOCALE (DG), M_K
                    bloc-diagonale ⇒ M_K⁻¹ au setup. Se compose avec tensor.py
                    ou nested.py, qui fournissent l'indexation.
                    Porte aussi le p-transfert (p → p-1) : même mécanique
                    bloc-diagonale par cellule, seul le noyau change. À sortir
                    dans son fichier si ça grossit.
    oracle.py       locate + projection L² GLOBALE (variables.projector).
                    Lent, dense, exact. ⚠ tests uniquement — jamais importé
                    par MG, et c'est un test qui doit le vérifier.
    hierarchy.py    Hierarchy(spaces, transfers) + un constructeur par type
                    de maillage :
                      build_hierarchy_structured(space, n_levels)
                      build_hierarchy_patch(space, n_levels)
                      build_hierarchy_nested(mesh_hierarchy, basis_factory)
                    SEUL endroit qui branche sur le type de maillage (D5).

src/scimba_jax/linear_approximation/solvers/
    multigrid.py    MG (AbstractPreconditioner + solveur autonome),
                    cycles V/W/F, FAS.
    smoothers.py    AbstractSmoother (ScimbaPytree, D7/D11) + les exemples
                    du §4.3. C'est le fichier qui grossira au fur et à
                    mesure (FAS, lisseurs appris) ; il est donc à part de
                    multigrid.py dès le premier jour.
    preconditioners.py  remontée de galerkin/dg/preconditioner.py (Q3).

tests/test_jax/transfer/
    test_tensor_kernels.py      noyaux 1D contre évaluation directe.
    test_transfer_vs_oracle.py  CHAQUE opérateur rapide contre l'oracle, 1e-14.
    test_transfer_properties.py partition de l'unité (P·1 = 1), reproduction
                                exacte des polynômes de degré ≤ p, Pᵀ adjoint
                                (⟨P d_H, r_h⟩ = ⟨d_H, Pᵀ r_h⟩).
    test_pytree.py              aller-retour flatten/unflatten, et ZÉRO feuille
                                dynamique sur les transferts non appris (D11).
tests/test_jax/solvers/
    test_smoothers.py           chaque lisseur fait décroître la haute fréquence.
    test_multigrid.py           taux de convergence indépendant de h.

⚠ **Pas de nouveau banc d'essai.** Les mesures de T5–T10 se lisent dans le banc
qui existe :
`examples/examples_jax/fem/solve/classical_approach/benchmark_geometries_2d.py`
— six géométries (carré structuré, disque mappé, disque non structuré, trois
variantes à 5 patchs) × {DG, FEM} × `--precond {none, jacobi, cheb, block}`.
**Le MG y entre comme une cinquième valeur, `--precond mg`**, et rien d'autre ne
bouge : mêmes cas, mêmes tailles, même protocole, mêmes colonnes
(`compile`, `us/dof`, `ns/dof/iter`). C'est ce qui rend la comparaison
« MG contre Jacobi contre rien » lisible sans rejouer un protocole — et ça
respecte la règle « à solveur fixé ».
```

**Ce qui est réutilisé et ne doit pas être réécrit** (CLAUDE.md §infrastructure) :
`mapping/mesh_hierarchy.py` (niveaux GMSH + `parent_of`/`children_of`),
`UnstructuredMesh.from_macro_mesh`, `variables.projector` (oracle),
`AbstractPreconditioner` (lisseurs), `AbstractNonlinearSolver` (grossier),
`cg_lax`/`bicgstab_lax` (Krylov préconditionné par MG).

---

## 4. Contrats

### 4.1 Transfert

```python
class AbstractTransfer(ScimbaPytree, ABC):
    """Transfert entre DEUX espaces donnés. Un objet par couple de niveaux."""
    coarse: VariablesFE | VariablesDG = static()
    fine:   VariablesFE | VariablesDG = static()

    @abstractmethod
    def prolong(self, d_H) -> d_h: ...          # écrit par chaque opérateur

    @abstractmethod
    def restrict_primal(self, d_h) -> d_H: ...  # solution (FAS)

    def restrict_dual(self, r_h) -> r_H:        # résidu — JAMAIS surchargée
        return jax.linear_transpose(self.prolong, self._coarse_shape)(r_h)[0]


class Hierarchy:
    spaces:    list          # grossier → fin
    transfers: list          # transfers[k] relie spaces[k] et spaces[k+1]
```

### 4.2 Lisseur

```python
class AbstractSmoother(ScimbaPytree, ABC):
    """nu balayages qui font décroître la haute fréquence de l'erreur."""

    def setup(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None) -> state:
        """Une fois par niveau (D10) : blocs, diagonale, estimation spectrale."""

    @abstractmethod
    def smooth(self, state, u, b, nu):
        """nu balayages sur F(u) = b en partant de u. Retourne u.

        UNE signature pour les deux régimes, et c'est le point : un lisseur
        linéaire lit r = b - J u ; un lisseur non linéaire (FAS) lit
        r = b - F(u) et ne linéarise pas. Deux ABC seraient deux MG."""
```

### 4.3 Les lisseurs à écrire

Ils vivent tous dans `solvers/smoothers.py` et **s'ajouteront au fur et à
mesure** ; la liste de départ :

| classe | régime | s'appuie sur | note |
|---|---|---|---|
| `DampedJacobiSmoother(omega)` | linéaire | diagonale | la référence de la théorie MG ; `ω = 2/3` en 1D. Mesuré ×2.3 sur les patchs FEM |
| `BlockJacobiSmoother` | linéaire | `BlockJacobiPreconditioner` | naturel en DG (bloc = cellule) ; écrit, jamais mesuré en lisseur |
| `BlockGaussSeidelSmoother` | linéaire | `BlockGaussSeidelPreconditioner` | meilleur lisseur, moins parallèle |
| `ChebyshevSmoother(degree)` | linéaire | `ChebyshevPreconditioner` | demande `λ_max` ; **écarté sur CPU une fois, à re-mesurer sur GPU** |
| `KrylovSmoother(n_iter)` | linéaire | `cg_lax` / `bicgstab_lax` | repli robuste, cher — sert d'étalon |
| `NonlinearJacobiSmoother` | **FAS** | Newton local par bloc | arrive avec FAS, après T8 |
| `NonlinearGaussSeidelSmoother` | **FAS** | idem | idem |
| `LearnedSmoother` | les deux | `ScimbaPytree` dynamique (D11) | `ω` ou correction **bornée par sigmoïde** ; jamais un scalaire nu |

### 4.4 MG

**Non, `MG` ne prend pas le `VariablesDG`/`VariablesFE` fin en argument** : il
est déjà dans `hierarchy.spaces[-1]`. Le redonner crée deux chemins vers le même
objet, donc un jour deux objets — c'est exactement le piège déjà payé avec le
modèle partagé entre patchs, où `schemes[i].pde` est une copie figée qui renvoie
le coefficient initial après entraînement, sans que rien ne lève.

Ce dont `MG` a réellement besoin, en revanche, ce n'est pas *un* espace mais
**un opérateur par niveau** — les niveaux grossiers doivent savoir évaluer leur
propre résidu. D'où `Level`, et non `space` seul :

```python
class Level(NamedTuple):
    space          # VariablesFE | VariablesDG
    scheme         # Galerkin bâti sur `space` avec le MÊME modèle physique
    residual_fn    # (scheme_pytree, dofsl) -> F(u)       — NON LINÉAIRE
    jvp_fn         # (scheme_pytree, dofsl, v) -> J @ v   — linéarisé en u


class MG(AbstractPreconditioner):
    def __init__(self, hierarchy, smoother, coarse_solver,
                 cycle="V", nu_pre=2, nu_post=2, fas=False): ...
    def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None): ...  # → M_inv
    def solve(self, ...): ...                                             # autonome
```

**Les deux résidus sont prévus dès le départ, et c'est un seul cycle** (D4 + D6
sont faits pour ça) — seule l'équation de correction change :

| | équation résolue au niveau grossier | correction |
|---|---|---|
| MG linéaire | `J_H e_H = restrict_dual(b - J_h u_h)` | `u_h += P e_H` |
| **FAS** | `F_H(u_H) = restrict_dual(r_h) + F_H(restrict_primal(u_h))` | `u_h += P(u_H - restrict_primal(u_h))` |

Le drapeau `fas` choisit la ligne. Le linéaire n'utilise que `jvp_fn` et
`restrict_dual` ; FAS utilise en plus `residual_fn` et `restrict_primal` — les
deux restrictions de D4, et le solveur non linéaire de D6. Rien d'autre ne
diffère, ni le cycle, ni les transferts, ni les lisseurs (qui ont déjà une
signature valable dans les deux régimes, §4.2).

⚠ **Un seul modèle physique pour toute la hiérarchie.** Donner le *même* objet
modèle à `n_levels` schémas le fait aplatir `n_levels` fois : blocs identiques
dans une Gram, noyau exact, `nan` dès l'époque 0 — le bug du multipatch, à
l'identique. La hiérarchie possède **un** modèle ; chaque `Level` le garde
lisible en `aux_data`. Corollaire : après entraînement, lire `hierarchy.pde`,
jamais `levels[k].scheme.pde`.

---

## 5. Ordre des travaux

| # | tâche | critère de fin (mesuré, pas « ça tourne ») |
|---|---|---|
| T1 | `base.py` + `oracle.py` | l'oracle reproduit un polynôme de degré ≤ p à 1e-14 ; aller-retour pytree, zéro feuille dynamique (D11) |
| T2 | noyaux 1D Lagrange (dans `tensor.py`) | noyau 1D contre évaluation directe, 1e-15 |
| T3 | `tensor.py` + `build_hierarchy_structured` | = oracle à 1e-14 ; `P·1 = 1` ; Pᵀ adjoint à 1e-14 |
| T4 | `smoothers.py` : ABC + `DampedJacobi` + `BlockJacobi` | chaque lisseur **fait décroître la haute fréquence** seul, hors MG (spectre de l'erreur mesuré avant/après) |
| T5 | `multigrid.py`, 2 niveaux, grossier direct | taux de contraction mesuré, Poisson tensorisé |
| T6 | MG multi-niveaux, cycle V | **taux indépendant de h** sur 4 niveaux — c'est LE test qui dit que P et R sont bons |
| T7 | MG comme préconditionneur de CG (D8) | itérations CG plates en h ; comparé au Jacobi seul, **à optimiseur/solveur identiques** |
| T8 | `nested.py` + `build_hierarchy_nested` | = oracle à 1e-14 sur le disque GMSH ; taux plat en h |
| T9 | `modal.py` (DG Taylor) + p-transfert | = oracle ; p-MG DG à taux plat en p |
| T10a | noyaux 1D splines + `patch.py`, **recollement faible** | = oracle par patch ; `P` bloc-diagonal ; taux plat |
| T10b | `patch.py`, **recollement fort** (C⁰) | `P d_H` **continu à 1e-14** sur l'interface ; taux plat ; Q7 tranchée si les interfaces sont non conformes |
| T11 | FAS : `NonlinearJacobi`/`NonlinearGaussSeidel` + branche FAS du cycle | taux plat sur un cas non linéaire ; **le cycle est le même qu'en T6**, sinon le §4.4 a échoué |

Lisseurs supplémentaires (Chebyshev, Krylov, appris) : au fil de l'eau, chacun
mesuré contre `DampedJacobi` sur le même cas. FAS après T9, une fois le linéaire
plat (D6 le rend court).

---

## 6. Pièges identifiés d'avance

* **Ne jamais écrire `restrict_dual` à la main.** En FEM les nœuds sont
  partagés : un `scatter-add` écrit à la main double compte sans rien lever, et
  ça se présente comme « le MG converge mal » — trois jours. D3 l'interdit
  structurellement.
* **Lagrange non structuré : `.at[].set`, PAS `.at[].add`.** Un nœud fin sur une
  arête partagée est atteint par deux parents, avec **la même** valeur
  (l'interpolation est bien définie) : `set` est idempotent et correct, `add`
  double. Symétrique du piège précédent — et la restriction, elle, est bien une
  somme, d'où l'intérêt de ne pas l'écrire.
* **Splines : le prolongement n'est pas une interpolation.** L'inclusion
  `S_{p,r}(Ξ_H) ⊂ S_{p,r}(Ξ_h)` n'est vraie que si le raffinement conserve la
  régularité `r`. Insertion au milieu de chaque span, même multiplicité.
* **`M_K⁻¹` au setup**, jamais dans la boucle (D10).
* **Pas d'exposant sous `vmap`** (CLAUDE.md) : les noyaux 1D se calculent en
  NumPy au setup, donc le piège est évité *par construction* — à condition de ne
  pas déplacer ce calcul dans le tracé.
* **Le grossier à 50 000 ddl est le vrai problème**, pas le lisseur. Il ne se
  voit qu'à partir de T7 ; ne pas conclure sur le coût avant.
* **Comparer deux configurations avec deux solveurs différents fait perdre des
  jours** (CLAUDE.md). Tous les tableaux de T4–T9 à solveur fixé.
* **Modèle partagé entre patchs** (CLAUDE.md) : `hierarchy_block_structured` ne
  doit pas dupliquer un modèle sur N patchs.

---

## 7. Questions — tranchées le 2026-08-15

* **Q1 → les DEUX recollements.** `patch.py` traite le faible *et* le fort.
  Faible (Nitsche/mortier) : `P` bloc-diagonal par patch, rien aux interfaces —
  presque gratuit, donc écrit en premier (T10a). Fort (C⁰, dofs partagés) :
  `P d_H` doit **rester dans l'espace contraint**, donc les nœuds fins d'une
  interface doivent recevoir la même valeur des deux côtés. C'est vrai
  automatiquement si les deux patchs interpolent la même trace grossière
  (interfaces conformes) et **faux** dès que les ordres ou les raffinements
  diffèrent — il faut alors un côté maître, ou projeter la trace. Test dédié :
  `P d_H` continu à 1e-14 sur une interface à ordres mixtes (T10b).
* **Q2 → oui**, `basis.ref_nodes -> (nb_basis, dim) | None` (D9).
* **Q3 → oui**, `preconditioner.py` remonte hors de `galerkin/dg/` **avant** T4 :
  les lisseurs l'enveloppent et le MG sert au FEM.
* **Q4 → par défaut : `DampedJacobiSmoother` en FEM** (mesuré ×2.3 sur les
  patchs), **`BlockJacobiSmoother` en DG** (bloc = cellule, naturel). Les autres
  se mesurent contre celui-là, à cas et solveur fixés.
* **Q5 → grossier direct dense jusqu'à ~5 000 ddl** (fourchette 2 000–5 000).
  Au-delà : un niveau de plus, ou Krylov préconditionné. Conséquence à écrire
  dans le code, pas seulement ici : à 5 000 ddl la factorisation dense pèse
  ~200 Mo et ~4·10¹⁰ flops — **acceptable une fois au setup, jamais par
  cycle**. Donc `Factorisation`
  ([`galerkin/galerkin.py:127`](../src/scimba_jax/linear_approximation/galerkin/galerkin.py))
  est factorisée une fois et réutilisée à chaque descente. Si la factorisation
  se refait par cycle, le MG est plus lent que le CG et on cherchera ailleurs.
* **Q6 → les DEUX opérateurs grossiers**, comme pour Q1 : rediscrétisé *et*
  Galerkin `Pᵀ A_h P`, choisis par un argument de `MG`. Défaut rediscrétisé
  (D12, et FAS l'exige) ; le Galerkin se comparera à l'usage, là où la
  rediscrétisation est suspecte — coefficient appris, anisotropie forte.
* **Q8 → close, sans mécanisme *pour l'instant*.** Au-delà de ~5 000 ddl au
  niveau grossier on ne fait rien de spécial : **c'est simplement plus cher**.
  Pas de Krylov grossier, pas de niveau supplémentaire automatique.
  **La vraie réponse viendra de Schwarz** (prévu au programme après le
  tensorisé) : quand le grossier est trop gros pour un solve direct, on le
  couple à une décomposition de domaine. Deux points à garder en tête pour que
  ce couplage ne coûte rien le jour venu :
  - Schwarz comme **solveur grossier** entre par D6 (`AbstractNonlinearSolver`)
    sans toucher au cycle ;
  - Schwarz comme **lisseur** (blocs recouvrants, additif ou multiplicatif) entre
    par l'ABC du §4.2 — c'est un `SchwarzSmoother` de plus dans le tableau §4.3,
    et `patch.py` fournit déjà le découpage.

    Autrement dit, rien à prévoir maintenant : les deux portes existent déjà.

* **Q7 → le transfert n'invente aucune règle de maître : il relit celle du
  `DofMap`.** La question « qui possède ce dof d'interface » a déjà été tranchée
  par l'espace fin lui-même — c'est exactement ce que sa `connectivity` encode.
  Le prolongement écrit à travers la connectivité, donc l'appartenance est
  héritée et ne peut pas diverger de celle du schéma. Et si l'interface est non
  conforme, le `DofMap` ne peut de toute façon pas coller les dofs (il n'y a pas
  de nœud partagé) : le recollement y est nécessairement faible, donc c'est le
  cas T10a et la question ne se pose plus. Une règle de maître écrite à part
  aurait été une deuxième source de vérité sur la même question.

## 7bis. Questions encore ouvertes

Aucune. *(Q7 tranchée ci-dessus, Q8 refermée sans mécanisme.)*

---

## 8. Hors périmètre, explicitement

* **Le semi-lagrangien.** Il a besoin de `locate` / `find_cell_index` sur des
  points quelconques (les pieds des caractéristiques), là où le MG n'en a besoin
  nulle part (D2). **Séparé et remis à plus tard** : la seule brique réellement
  commune serait l'évaluation d'une base en des `x̂` donnés, et elle n'est pas
  assez grosse pour justifier de contraindre le design du MG maintenant.
* **RT / Nédélec** : transfert par moments de face, à ne pas improviser (§1).
* **Bases kernel / réseaux** : espaces non emboîtés, seul l'oracle a un sens.
