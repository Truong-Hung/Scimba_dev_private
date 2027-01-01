# Unifier les schémas en temps : un seul `TimeDiscreteScheme(spatial, tableau, dt, solver)`

Plan rédigé le 2026-11-10, à partir d'une lecture du code (aucune modification
faite). Objectif : **une seule API en temps pour FEM, DG, collocation (et VF)**,
**sans perte de performance**, avec **moins de lignes** qu'aujourd'hui.

---

## 1. Constat

### Ce qui est déjà commun
- La boucle RK (`lax.scan`, étages, `stage_transforms`, `stage_initial_guess`,
  adjoint en temps `time_adjoint`) est dans
  `time_discrete/abstract_time_discrete_linear_solver.py`
  (`AbstractTimeDiscreteLinearSolver`). Chaque méthode fournit trois points
  d'entrée : `_step_context`, `_stage_data`, `_solve_stage`.
- `ButcherTableau`, `initialize` / `solve(alpha0, t0, nt)` : communs.
- `TimeDiscreteGalerkinScheme` (`galerkin/time_discrete_galerkin_scheme.py`) :
  constructeur commun FEM/DG + projection de `u0`.
- **`GalerkinStage`** (même fichier) : l'étage écrit **au niveau opérateur**,
  `R(U) = M(U) - M(u_n) + a_ii dt A_i(U) + dt Σ_j w_j A_j(U_j)`, chaque terme
  étant l'assemblage de *son propre schéma* (`_assembly_scheme_pure`,
  `_jacobian_vector_product`, `_jacobian_scheme`, `_linearize_scheme`), résolu
  par `solve_with_implicit_diff` (adjoint inclus). C'est **déjà la bonne
  abstraction**, mais seul le DG l'utilise.

### Ce qui diverge (taille actuelle)

| Fichier | Lignes | Construction de l'étage |
|---|---|---|
| `galerkin/fem/time_discrete_fe_scheme.py` | 1263 | **niveau forme** : `_RKStageWeakForm` (masse + `a_ii dt a` + étages connus dans *une* forme faible), puis un `EllipticFEscheme` complet par étage ; variantes `MultiSpace` et `Container` ; Jacobien figé (`jacobian_steps/tol/newton`), opérateurs affines figés (`_linear_store`, `_pin_affine_stage`), masse condensée, `mass_weights` (DAE) |
| `galerkin/dg/time_discrete_dg_scheme.py` | 471 | **niveau opérateur** : `GalerkinStage` ; blocs d'étage pour préconditionneur (`_stage_blocks`) ; explicite par inversion des masses de cellule (`ExplicitTimeDiscreteDGscheme`) ; viscosité artificielle ; `scheme_cls` |
| `galerkin/time_discrete_galerkin_scheme.py` | 408 | socle + `GalerkinStage` |
| `collocation/time_discrete_collocation_scheme.py` | 317 | **niveau résidu** : `_RKStageResidual` (même composition que la forme FEM, en résidu fort), puis un `EllipticCollocationScheme` par étage |
| `finite_volume/time_discrete_fv_scheme.py` | 168 | explicite seul, son propre pas |
| **Total** | **≈ 2630** | |

Doublons concrets :
1. **Trois compositions de l'étage** (forme FEM, résidu collocation, opérateur
   DG) qui écrivent la même équation `M U_i + a_ii dt A(U_i) = M u_n − dt Σ w_j A(U_j)`.
2. **Deux conventions d'options du solveur** : DG à plat (`max_iter`, `tol`,
   `cg_solver`, `preconditioner`, `max_iter_linear`, `matrix_free`) **et**
   `solver=NewtonKrylov(...)` ; FEM via `**newton_kwargs` ; collocation via
   `**newton_kwargs`.
3. **Optimisations réservées au FEM** (Jacobien figé, opérateurs affines figés,
   masse condensée, `mass_weights`) alors qu'elles ne dépendent pas de la
   méthode.
4. **Variantes FEM `MultiSpace` / `Container`** qui ne font que changer
   l'espace : au niveau opérateur, c'est l'affaire du schéma spatial.
5. `scheme_cls` n'existe qu'en DG.

### Pourquoi c'est ainsi (galerkin/NOTES.md, « Why FEM and DG solve a stage differently »)
Le DG *devait* passer au niveau opérateur (le flux lit la trace brute hors de
`bilinear_form`). Le FEM a choisi le niveau forme pour réutiliser tel quel le
Newton et le relèvement Dirichlet d'`EllipticFEscheme`. La règle déjà écrite
dans `dg/NOTES.md` (« ce qui ne dépend pas de la méthode spatiale est écrit une
fois ; une sous-classe seulement pour une raison de performance ») pousse à
**généraliser `GalerkinStage`** à toutes les méthodes.

---

## 2. Cible

```python
spatial = EllipticFEscheme(model, variables)            # ou DG, collocation, VF
solver  = NewtonKrylov(tol=1e-10, cg_solver="cg", preconditioner=M)
scheme  = TimeDiscreteScheme(spatial, tableau, dt, solver=solver)
alpha0  = scheme.initialize(u0)
alpha_T, history = scheme.solve(alpha0, t0=0.0, nt=nt)
```

- **Un seul objet en temps**, une seule convention de solveur (`solver=`).
- Les spécificités restent des **options du schéma spatial** (flux, viscosité
  artificielle, périodicité, masse condensée) ou **du solveur** (Krylov,
  préconditionneur, réutilisation du Jacobien).
- Un modèle dépendant du temps reste `t -> forme faible / résidu`
  (`spatial_weak_form_factory` actuel) : le schéma spatial expose `at(t)`.

### Contrat du schéma spatial (`TimeSpatialScheme`, protocole)

| Méthode | FEM | DG | Collocation | VF |
|---|---|---|---|---|
| `at(t)` → schéma au temps `t` (données, bord) | reconstruit la forme | idem | idem | idem |
| `residual / jvp / linearize / jacobian` | existe | existe | existe | à exposer |
| `mass_scheme()` → schéma dont l'assemblage est `M(U)` | forme `mass_form` ou L² pondérée (`mass_weights`) | `_mass_scheme` existant | **évaluation aux points** `Φ α` (rectangulaire) | identité (moyennes de cellule) |
| `mass_solve(r)` optionnel (étage explicite) | masse condensée (diag) ou CG | blocs de cellule factorisés | moindres carrés | identité |
| `constraints(t)` → DOF imposés + valeurs | Dirichlet fort (relèvement) | aucun (bord par le flux) | aucun (bord comme résidu) | aucun |
| `project(u0)` | existe (`initialize`) | existe | existe | existe |
| `element_matrices` optionnel (blocs pour préconditionneur) | oui | oui | non | non |

Le seul point réellement nouveau est **`constraints(t)`** (Dirichlet fort FEM
au niveau opérateur) : voir §4.1.

### `GalerkinStage` → `RKStage` (générique)
- Garde son équation et `solve_with_implicit_diff`.
- Étages connus : `A_j(U_j)` **assemblé une fois par pas et mis en cache**
  (le DG explicite le fait déjà par identité de `dofsl_j`) — au niveau forme,
  le FEM réévalue `a(U_j, v)` dans `linear_form` à chaque assemblage de
  Newton : **gain attendu** sur les DIRK à plusieurs étages non linéaires.
- Étage explicite (`a_ii == 0`) : `mass_solve` si fourni, sinon Krylov sur `M`.
- Remonte de `TimeDiscreteFEscheme` (une seule fois, pour toutes les méthodes) :
  `jacobian_steps / jacobian_tol / jacobian_newton` (opérateur d'étage figé par
  `a_ii`), `linear_operator` (opérateur affine figé), `mass_weights`
  (composantes algébriques ; refus en étage explicite).
- Blocs d'étage `M + a_ii dt A` pour un préconditionneur `wants_operator`
  (`_stage_blocks` du DG) : générique dès que le schéma a `element_matrices`.

---

## 3. Phases

Chaque phase garde **tous les tests existants verts** et les mêmes nombres
(à l'arrondi) avant de passer à la suivante.

### Phase 0 — Mesures de référence (avant tout changement)
- Benchmarks : `benchmarks/benchmarks_jax/heat_time_convergence` (FEM et DG,
  explicites et DIRK), `dg_hyperbolic`, `time_operators`,
  `inverse_reaction` (adjoint en temps).
- Tests : `test_time_discrete_fe.py`, `_fe_container.py`, `_dg.py`,
  `_collocation.py`, `_fv.py`, `_inverse.py`, `_compiled_loop.py`,
  `test_explicit_stage_times.py`, `test_galerkin_warm_start.py`.
- Noter pour chaque cas : temps (min de 3, premier appel séparé), nombres de
  Newton / Krylov par pas, mémoire de pointe, état final.
- Cas de référence déjà chiffrés dans `galerkin/NOTES.md` : chaleur FE 1.0 ms,
  SDIRK3 + Schwarz 3.2 ms ; chaleur DG SIPG Q1 16² 3.7 ms, 64² 132 ms.

#### Fait le 2026-11-18 : `benchmarks/benchmarks_jax/time_unification/reference.py`
Un processus par cas (`nice -n 19`), état final (ou gradient) figé dans
`reference/<cas>.npz` ; `--compare` donne l'écart max à cet état. Reproductible
au bit d'un processus à l'autre (vérifié sur 6 cas). Les 3 cas `td_*` de
`notes/runs/torch_gap_2026-10-24/torch_gap.py` (ceux des NOTES) sont repris
tels quels. Charge 1,9 à 2,7 (le banc lui-même), temps à ±5 % de la passe
chargée.

| cas | 1er appel s | à chaud ms | RSS Mo |
|---|---|---|---|
| FE Q1 32², Euler implicite, 5 pas (`td_fe_heat`) | 0,24 | 0,89 | 372 |
| FE Q1 16², SDIRK3 + Schwarz figé, 5 pas | 0,48 | 3,14 | 368 |
| FE Q2 16², Crank-Nicolson, 5 pas | 0,33 | 1,39 | 373 |
| FE Q1 16², RK4 explicite, 20 pas | 0,57 | 5,85 | 374 |
| FE B-splines S^{2,1} 16², Pareschi-Russo, 5 pas | 0,77 | 3,98 | 435 |
| FE conteneur 2 patchs Q2 8², Dirichlet(t), 5 pas | 0,59 | 4,12 | 439 |
| DG SIPG Q1 16², Euler implicite, 5 pas | 2,16 | 3,69 | 432 |
| DG 32² / 64², idem | 2,25 / 2,51 | 20,1 / 134,6 | 471 / 634 |
| DG 16², Pareschi-Russo, 5 pas | 2,94 | 7,09 | 513 |
| DG 16², RK4 explicite (masses de cellule), 20 pas | 1,93 | 3,82 | 389 |
| collocation RBF 1D, Euler implicite, 10 pas | 0,19 | 0,22 | 311 |
| VF Burgers 200 mailles, Euler explicite, 50 pas | 0,12 | 0,13 | 260 |
| gradient FE (champ appris), 8 pas | 0,67 | 0,13 | 390 |
| gradient DG implicite, 8 pas | 1,75 | 0,18 | 375 |

- **À surveiller en phase 2** : le premier appel FE (0,2-0,8 s) est 4 à 9 fois
  plus court que le DG (1,9-2,9 s) ; faire passer le FE par `GalerkinStage`
  ne doit pas lui donner le coût de compilation du DG.
- Compteurs Newton / Krylov non relevés : ils ne sortent pas du `scan` en
  temps (il faudrait instrumenter le code). Critère retenu : mêmes états à
  l'arrondi, temps et mémoire non dégradés.
- `dg_hyperbolic`, `inverse_reaction` (benchopt) : couverts par les cas DG et
  gradient ci-dessus ; `time_operators` mesure la composition d'opérateurs NO,
  hors périmètre.
- Tests de la liste : 36 passés, 5 sautés (torch).

### Phase 1 — Convention de solveur unique (petit, sans risque)
- `solver=` partout (FEM, DG, collocation). Les options à plat et
  `**newton_kwargs` deviennent un **shim déprécié** qui construit le
  `NewtonKrylov`/`NewtonSolver` (avertissement), retiré plus tard.
- `scheme_cls` → disparaît à terme (le schéma spatial est passé directement).

#### Fait le 2026-11-18
- `solvers/newton.py` : `make_solver(solver, matrix_free, **options)` (la
  conversion était écrite trois fois dans `Galerkin.solve`, `solve_pure`,
  `solve_pure_batch`) et `deprecated_solver_options` (le shim, avec un
  `DeprecationWarning`).
- `TimeDiscreteGalerkinScheme._hold_solver` / `stage_solver` : le solveur
  d'étage et son préconditionneur pytree mis à part (enfant dynamique),
  ce que le FE faisait seul ; le DG en profite (son préconditionneur pytree
  était un attribut).
- FE : `solver=`, `verbose=`, `**options` dépréciées (plus de
  `newton_kwargs`). DG : `solver=` (défaut `NewtonKrylov(tol=1e-13)`, les
  défauts DG d'avant), options à plat dépréciées ; un `solver=` donné n'est
  plus réduit à cinq champs (`line_search`, `forcing`... étaient ignorés).
  Collocation : `solver=` (`GaussNewton`, `LinearLeastSquares`), seules les
  options de solveur (`max_iter`, `tol`) sont dépréciées, pas celles de la
  résolution (`matrix_regularization`, `matrix_free`...).
- Changement de comportement : `jacobian_newton > 0` sans `tol` comparait le
  résidu au seuil fixe `1e-10`, maintenant au `tol` du solveur.
- Appels du dépôt migrés (7 exemples, 5 benchs, 6 tests) ; climate
  (`continuous._solver` sans préconditionneur) passe encore par le shim.
- 15 cas de référence identiques au bit, temps et mémoire dans le bruit ;
  136 tests des schémas en temps passent avec les `DeprecationWarning` en
  erreur, 98 tests de `solve` / `solve_pure` / `solve_pure_batch` passent.

### Phase 2 — Le FEM passe par `GalerkinStage`
- `TimeDiscreteFEscheme._solve_stage` construit un `GalerkinStage` avec
  `mass_scheme` = schéma FEM de la masse (`mass_form` ou L² pondérée).
- Ajouter `constraints(t)` (§4.1).
- Porter dans `GalerkinStage` : opérateur figé par `a_ii`, affine figé,
  masse condensée (via `mass_solve`), `mass_weights`.
- **Supprimer** `_RKStageWeakForm`, `_RKStageWeakFormMultiSpace`,
  `_ProjectionWeakForm` si `project` suffit, et les variantes
  `TimeDiscreteFEschemeMultiSpace` / `Container` (l'espace multiple est porté
  par le schéma spatial).
- Critère : mêmes états à ~12 chiffres, mêmes nombres d'itérations, temps ≤
  référence sur `heat_time_convergence` FEM et SDIRK3 + Schwarz.

#### Mesuré le 2026-11-18 : pas fait tel quel (perte de performance)
Prototype hors `src` (sous-classe de `TimeDiscreteFEscheme`, contraintes
`(free, offset)` dans `GalerkinStage`, diff gardé dans le scratchpad de la
séance). États justes partout (1e-14 ; 8e-11 sur `td_fe_heat`, à la
tolérance Krylov), mêmes itérations Krylov à ±2. Coût à chaud :

| variante | fe_heat | fe_cn_q2 | sdirk+Schwarz | fe_rk4 | bspline_pr |
|---|---|---|---|---|---|
| référence (ms) | 0,94 | 1,56 | 3,03 | 5,47 | 3,76 |
| masse et spatial séparés | ×3,2 puis +31 % | +34 % | | | |
| opérateur combiné `M + a dt A` en une forme, second membre opérateur | +29 % | ≈ | +5 % | +13 % | +3 % |

Premier appel : meilleur partout une fois les trois schémas copiés du gabarit
unique (0,24 → 0,19 s, 0,56 → 0,37 s), mais à chaud la perte reste.

Pourquoi : au niveau forme, `M + a dt A`, `M(u_n)` et les étages connus sont
intégrés **en une passe** de quadrature, et le Dirichlet est traité dans le
schéma FE ; au niveau opérateur, `M(u_n)` est une application de blocs de plus
par pas et les contraintes deux opérations de plus par produit Krylov. Les
supprimer, c'est revenir à la forme d'étage. §4.2 sous-estimait ce coût sur
les petits opérateurs (Laplacien Q1).

Trouvé en route, à garder si on y revient :
- `_before_solve` ne doit rien calculer en eager (les contraintes à `t0`
  coûtaient ×2 à chaud) ;
- un préconditionneur `wants_operator` coupait `linearize` dans
  `GalerkinStage.solve` même quand l'étage ne fournit pas d'opérateur propre :
  le Schwarz figé passait au JVP maille par maille (×2,6) ;
- la somme des blocs `M + a dt A` dans `GalerkinStage.linearize` ne se
  déclenche pas en DG (structures de blocs différentes) : neutre.

Piste (1) chiffrée le même jour (cas `td_fe_nl_sdirk3` ajouté au banc,
diffusion `(1 + 10 u^2)`, Q1 32², SDIRK3, 16,3 ms) : un étage connu ajoute
0,02 ms à une linéarisation de 0,14 ms, soit au plus ~5 % du pas, 2-3 % une
fois payée la passe qui les assemble à part : non retenue.

Pistes sans perte : (1) côté FE, sortir les étages connus `a(U_j) - l_j` de
la forme d'étage et les assembler une fois par pas (aujourd'hui réévalués à
chaque assemblage de Newton : gain attendu sur les DIRK non linéaires à
plusieurs étages) ; (2) unifier l'**API** (phase 4) sans imposer un seul
algorithme d'étage : FE au niveau forme, DG au niveau opérateur, choisis par
le schéma spatial. Gain en lignes plus faible que prévu (§5).

### Phase 3 — Collocation au niveau opérateur
- `mass_scheme` = évaluation aux points de collocation (`Φ α`), résidu
  spatial = résidu fort aux points ; bord comme résidu supplémentaire au temps
  `t_i`.
- L'étage est rectangulaire : solveur Gauss–Newton / moindres carrés (celui
  d'`EllipticCollocationScheme.solve`), pas un Newton carré.
- **Supprimer** `_RKStageResidual`, `_CollocationModel`.

### Phase 4 — Un seul `TimeDiscreteScheme`
- `TimeDiscreteScheme(spatial, tableau, dt, solver, ...)` remplace
  `TimeDiscreteFEscheme`, `TimeDiscreteDGscheme`,
  `TimeDiscreteCollocationScheme` ; `ExplicitTimeDiscreteDGscheme` devient le
  cas `a_ii == 0` avec `mass_solve` par blocs.
- Les anciens noms restent des **alias minces** (construisent le schéma
  spatial puis `TimeDiscreteScheme`) le temps de migrer exemples et tests.
- VF : brancher `TimeDiscreteFVscheme` sur le même objet (masse identité,
  étages explicites) — optionnel, en dernier.

### Phase 5 — Nettoyage
- Exemples (`public/examples/examples_jax/*/time_dependent`), docs, NOTES
  (remplacer « Why FEM and DG solve a stage differently » par le contrat).
- Retirer les shims dépréciés.

---

## 4. Risques et points ouverts

### 4.1 Dirichlet fort FEM au niveau opérateur (le vrai point dur)
Aujourd'hui le relèvement est fait par `EllipticFEscheme` sur la forme d'étage.
Au niveau opérateur il faut : `U = U_libre + relèvement(g(t_i))`, résidu
d'étage restreint aux DOF libres, `M` et `A` assemblés avec la même
élimination. Proposition : `constraints(t)` renvoie `(mask, valeurs)` ;
`RKStage` impose les valeurs avant l'assemblage et annule les lignes
contraintes (identité sur ces lignes), comme le fait déjà
`reduced_galerkin_coefficients` avec son `mask`. Garder la symétrie de
l'opérateur d'étage (CG applicable).

### 4.2 Masse séparée = une passe d'assemblage de plus ?
Au niveau forme, masse et opérateur spatial sont intégrés **en une seule
passe** de quadrature. Au niveau opérateur, `M(U)` est une passe distincte.
Parade : `M` est linéaire et constante (géométrie fixe) → blocs stockés une
fois (`_mass_blocks` existe déjà côté FEM), `M(U)` = produit par blocs, coût
négligeable devant `A`. Géométrie apprise : recalcul par pas (déjà le cas en
DG, `learned_geometry`).

### 4.3 Préconditionneurs qui lisent l'opérateur
Le préconditionneur doit voir `M + a_ii dt A`, pas `A` seul (piège déjà
documenté côté DG). Générique via `element_matrices` des deux schémas.

### 4.4 Adjoint et `stage_initial_guess`
Inchangés : déjà portés par `solve_with_implicit_diff` et la boucle commune.
Vérifier `test_time_discrete_inverse.py` et `test_galerkin_warm_start.py` à
chaque phase.

### 4.5 Torch
`GalerkinStage.linearize` a été validé sur les deux backends (NOTES). Refaire
la mesure torch sur le FEM après la phase 2.

### 4.6 Hors périmètre
IMEX (rejeté aujourd'hui, reste rejeté) ; pas de temps adaptatif.

---

## 5. Gains attendus

- **Lignes** : estimation à la lecture, à confirmer par la mesure. Disparaissent
  ou fondent : `_RKStageWeakForm` (+ MultiSpace), variantes FEM
  `MultiSpace` / `Container`, `_RKStageResidual` + `_CollocationModel`, la
  plomberie d'options en double, les `_solve_stage` spécifiques. Ordre de
  grandeur : **−30 à −40 %** sur les ≈ 2630 lignes, `GalerkinStage` grossissant
  de ce qu'il récupère du FEM.
- **Performance** : identique à l'exécution si l'étage compile vers le même
  graphe (tout reste sous `jit` + `lax.scan`) ; **gain** probable sur les DIRK
  non linéaires (étages connus assemblés une fois par pas) et pour le DG et la
  collocation qui récupèrent le Jacobien figé et les opérateurs affines figés.
- **Cohérence** : le propagateur en temps est, partout, la composition des
  solves d'étage du schéma spatial (lecture R/P/C du papier).

## 6. Critères d'acceptation
- Tous les tests de temps verts, états finaux égaux à ~12 chiffres.
- Mêmes nombres de Newton / Krylov par pas.
- Temps ≤ référence (phase 0) sur chaque benchmark ; mémoire de pointe ≤ +5 %.
- Un exemple par méthode réécrit avec `TimeDiscreteScheme(spatial, ...)`.
