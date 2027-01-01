# Assemblage par blocs (TensorGalerkin) — plan de généralisation

État : décidé le 2026-09-11, **T0 à T5 faits le même jour, `"blocks"` PAR DÉFAUT partout depuis le soir** (option dans la
classe de base, pas de nouvelle classe ; non commité). Fait suite à la
mesure du 2026-09-11 (Qk, mémoire, CSR). À lire avec
[`multigrid_plan.md`](multigrid_plan.md) (§ lisseurs, opérateur grossier) et
[`block_structured_fem_dg_plan.md`](block_structured_fem_dg_plan.md).

Décision de Franck, qui commande tout :

> **Tant qu'on a de la mémoire, on fait blocs.**

Et le fil qui traverse les cinq étapes : **l'assemblage par blocs est une façon
de fabriquer `linearize_fn`**. `Galerkin.solve` a déjà la couture
(`cls._make_linearize_fn()` quand `solver.needs_linearize`) : « linéarise une
fois en `u`, rends un matvec ». `TensorGalerkinFEscheme.matvec(dofsl, route)`
est exactement cela. Donc pas de quatrième chemin à côté de `matrix_free` :
un **mode de linéarisation**, dont héritent Newton-Krylov, les
préconditionneurs et le multigrille.

---

## 0. Ce qui est acquis (T0 + T1, non commité)

**Pas de classe séparée** (Franck) : `EllipticFEscheme(..., linearization="jvp"|"blocks")`,
en `aux_data`. Méthodes : `element_matrices(sp, dofsl, chunk)` → `(E, k, o, k, o)`,
`block_operator(sp, dofsl)` → matvec, `_linearize_scheme` (dispatch),
`csr_pattern()` + `sparse_jacobian(dofsl)` → `(values, indices, indptr)`.
Couture : `local_variables(..., dofsl_is_gathered=True)` +
`VariablesFE.local_expansion_from_gathered`, aussi sur
`_assembly_local_boundary_face_pure`. Exact (2e-16 vs `_jacobian_scheme`) avec
Robin/Neumann (blocs de face ajoutés au bloc de la maille derrière),
`boundary_scale` mélangé (relèvement affine offset+pente par nœud), `out_dim=2`.
`NewtonKrylov.use_linearize=True` (nouveau défaut, comme `LinearKrylov`) :
l'opérateur de chaque pas de Newton vient de `linearize_fn` ; en `"jvp"` c'est
BIT-IDENTIQUE à l'ancien (0.0, même compte Krylov, même temps), donc aucun
exemple mesuré ne bouge. `TimeDiscreteFEscheme(linearization=...)` propage.
Test : `tests/test_jax/linear_approximation/test_fem_block_linearization.py`
(14 tests) ; exemple `compare_assembly_matrix_free_vs_blocks.py`.
**Validé sur les autres espaces** (Franck : « beaucoup de choses à valider ») :
B-spline scalaire p=2 C¹, RT0, RT1, Nédélec0, splines de Rham H(div)/H(curl)
p=2 — blocs = Jacobienne dense à **0.0** dans les 6 cas, solve blocs = solve jvp
à 1e-10. Il a fallu `VariablesVectorElement.local_expansion_from_gathered`
(le signe de face s'applique au coefficient rassemblé, comme `_gather`) —
sans elle le mode blocs plantait sur tout élément vectoriel.

Newton non linéaire (`A = 1 + 2u²`, 5 pas, CG 1e-12), solve complet chaud :
Q1 1 681 ddl 0.618 → **0.069 s** (×9) ; Q2 6 561 ddl 3.72 → **0.448 s** (×8.3) ;
solution à 3e-13 / 1e-14, même nombre de pas.

Mesuré (CPU, Laplacien, linéaire, CG et itérations identiques, solution
identique à 1e-15) :

⚠ **Les premiers chiffres (×4/×18/×27) étaient FAUX** : l'exemple capturait le
schéma par fermeture dans `jax.jit` → constantes dans le HLO lues dans le corps
de la boucle → matrix-free 2,9× trop lent (2 468 vs 840 ms à 40 401 ddl Q2).
Les blocs ne lisent le schéma qu'une fois : le biais ne touchait que la
référence. Corrigé (schéma en argument), CG seul à 400 it. : Q1 ×3,0, Q2 ×6,4,
Q3 ×5,2 ; CSR ×1,0 (ne gagne RIEN sur le MF).

**Solve complet** (`LinearKrylov` CG 1e-8, chaud, ~40 k ddl,
`compare_linearization_jvp_vs_blocks_geometries.py`) :

| | Q1 | Q2 |
|---|---|---|
| carré cartésien | ×4,1 (346 it.) | ×10,9 (481 it.) |
| disque non structuré (O-grid, degré 4) | ×19,8 (747 it.) | ×23,3 (945 it.) |

Le non structuré gagne PLUS : le jvp y refait l'inverse du mapping à chaque
produit (13 ms/it. contre 0,6). Froid : 13,7 s → 1,5 s.

Run de Franck 2026-09-11 (grilles jusqu'à 600², solve complet chaud, gain
froid entre parenthèses) :

| | 10 k | 40 k | 160 k | 360 k / 640 k | 1,44 M |
|---|---|---|---|---|---|
| carré Q1 | ×2,7 (1,0) | ×4,3 (2,0) | ×5,6 (4,5) | ×6,3 (4,7) | |
| carré Q2 | | ×11,1 (4,2) | ×13,1 (10,4) | ×15,6 (13,6) | ×13,8 (13,7) — 516 s → 37 s |
| disque non structuré Q1 | ×11,8 (2,3) | ×19,3 (9,0) | ×31,1 (19,7) — 115 s → 3,7 s | | |

Le gain froid rejoint le chaud dès ~160 k ddl : la compilation ne compte plus.

- **CSR est clos** : le produit par non-zéros scalaires paie `E·k²` scatter-add
  (~4 ns chacun, pas de SpMV natif dans XLA) là où les blocs paient un `einsum`
  dense + `E·k` scatter. `segment_sum` trié : pareil. Export LU externe seulement.
- **Mémoire, Q2 à 641 601 ddl** (temporaires XLA, hors arguments/sorties) :
  matrix-free 2 481 Mo (il déplie la quadrature de TOUT le maillage à chaque
  produit) ; assemblage en un seul `vmap` 4 039 Mo ; **tronçonné `chunk=512`
  (`lax.map` de `vmap`) 113 Mo, et 263 ms au lieu de 348**. Stocké
  `E·k²·8` = 104 Mo. CG sur les blocs : ~1 Mo.
  Le « +29 % » de l'ancienne docstring était ce transitoire.
- **Compression des blocs : sans objet.** Les blocs SONT la forme réduite
  (`q·d/k` fois plus petite que les intermédiaires du matrix-free). Si un jour
  ça compte : structurel (`K_e = Σ_ab G_e^{ab} K_ref^{ab}` sur mailles affines,
  assemblage partiel à la MFEM), exact — jamais lossy.
- **CSR pour LU sparse : fait** (`csr_pattern`, `sparse_jacobian` →
  `(values, indices, indptr)` prêt pour `scipy.sparse.csr_matrix` / `splu`).
  Q2 4×4 : CSR = dense à 0.0, `splu` = solve matrix-free à 1e-16. Le pattern est
  `numpy` (topologie, une fois) ; seules les valeurs sont `jnp`. **Le LU
  sparse lui-même est géré en externe** (Franck, 2026-09-11) : scimba exporte
  la matrice, n'appelle aucune factorisation.
- Non mesuré : GPU, Newton.

---

## 1. Les étapes

### T1 — option dans la classe de base, et le non-linéaire avec — **FAIT**

Voir §0. Reste de T1 : GPU non mesuré ; `EllipticFEschemeMultipleSpaces`
dérive de `Galerkin`, pas d'`EllipticFEscheme` → c'est T4.

### T2 — block-structuré et non structuré

- **Non structuré : FAIT, rien n'a été à changer** (vérifié 2026-09-11, test
  `..._unstructured_mesh_with_moved_nodes`) : `UnstructuredLagrangeDofMap`,
  nœuds intérieurs déplacés, blocs = dense à 0.0 en Q1 et Q2. Gain à 3 721 ddl,
  un solve linéaire complet à Krylov identique : Q1 0.128 → 0.027 s (×4.7),
  Q2 0.108 → 0.014 s (×7.7) — le même ordre que le cartésien, le mapping
  non affine étant payé une fois dans les blocs au lieu d'à chaque produit.
- **Block-structuré : FAIT (2026-09-11), exact, non chronométré.** Le conteneur
  suit ses patchs (`BlockStructuredScheme.linearization`, propriété lue sur
  les patchs, erreur s'ils divergent — l'option s'écrit à UN endroit).
  `BlockStructuredScheme.block_operator` = blocs par patch (hook
  `_patch_element_matrices` / `_patch_block_apply`, vmap par groupe) + **blocs
  de face** (`_face_group_blocks` : `jacrev` de `interface_flux_rows` sur les
  coefficients des DEUX mailles, via `dofsl_is_gathered=True` — le flag est
  passé à `interface_flux_rows` et accepté par `EllipticDGscheme.local_variables`,
  prêt pour T3) + **jvp de la colle** (`_interface_dofs`, `_finalise` : affines,
  sans quadrature, donc leur jvp au point de linéarisation EST l'opérateur —
  aucun risque de désaccord avec le résidu). `ConformingBlockStructuredFEscheme`
  a le sien (gather/scatter global, jvp de `_lift_global`/`_impose_global`).
  Test `test_block_structured_block_linearization.py` : 4 conteneurs (Nitsche
  2 patchs et O-grid scalé, C0 2 patchs et O-grid) = Jacobienne dense à
  2e-15 – 2e-14, solve = jvp à 1e-13 ; gmres passe.
  ⚠ Piège trouvé : `out.at[nodes].set(...)` dans un opérateur linéaire n'est
  PAS transposable (gmres passe par `custom_linear_solve`, qui transpose) →
  lignes Dirichlet écrites en mélange par masque `out + s·m·(x − out)`.
- Reste : chronométrer sur `benchmark_geometries_2d.py` (lignes 4-7), colonne
  « blocs » à côté de `jacobi`/matrix-free, mêmes `n`, mêmes itérations.

### T3 — DG — **FAIT (2026-09-11), exact, non chronométré**

- `EllipticDGscheme(..., linearization=)`, `element_matrices` → `(cellules
  (E,k,o,k,o), couplages)` avec couplage = `(lignes, colonnes, bloc)` ; volume +
  côté propre de chaque face + faces de bord (× scale) sommés dans le bloc
  diagonal, `(F, k,o,k,o)` gauche←droite et droite←gauche en couplages.
  Aucune fonction d'assemblage modifiée : `_CellDofs` répond à `dofsl[idx]`
  (la SEULE lecture d'un terme DG) depuis les coefficients des 1-2 mailles du
  terme → jacrev local. `PeriodicEllipticDGscheme.element_matrices` ajoute ses
  paires « wrap » comme couplages (sinon blocs FAUX en silence — même raison
  que ses deux overrides de J/JVP). `BlockStructuredDGscheme` : 3 hooks.
- Test `test_dg_block_linearization.py` (12) : Q1/Q2, Taylor, mixte scalé,
  1 maille, 1D, 3D, périodique 1D/2D, conteneur 2 patchs et O-grid scalé —
  tous à 0.0 – 2e-14 de la dense ; solve = jvp.
- `boundary_scale` dans J : la note ci-dessous était périmée, `boundary_batches`
  l'applique déjà partout (« three copies of one loop »).
- Ceci **clôt la note « Jacobienne sparse »** : bloc-local était l'option
  retenue contre coloriage et BᵀDB.

### T4 — systèmes (multi-space) — **FAIT côté FEM (2026-09-11), exact**

- `EllipticFEschemeMultipleSpaces(..., linearization=)` ; `element_matrices` →
  `blocks[eq][t]` de forme `(E, k_s, o_s, k_t, o_t)`, rectangulaires si ordres
  mixtes. Lecture interceptée au gather (`_GatheredSpace` : sur maillage
  partagé, chaque espace est lu dans la MÊME maille, donc le gather est
  toujours celui de cette maille) ; relèvement affine par espace ; lignes
  Dirichlet en masque. `_chunked_map` déplacé dans `galerkin.py` (partagé DG /
  multi-space). Test `test_multi_space_block_linearization.py` (4) : Q1+Q2 et
  Q2+Q2 couplés, **Stokes Taylor-Hood** (`EllipticSaddleScheme` hérite) — 0.0
  sur J ; solve = jvp à 1e-15 (8e-10 sur Stokes = tolérance BiCGStab).
- **Cross-mesh RETIRÉ (Franck, 2026-09-11)** : « un maillage par domaine, une
  base par variable ». Argument : 20 % de ddl en moins sur un bloc contre une
  quadrature qui n'intègre plus exactement les termes croisés, une Jacobienne
  sans bloc élémentaire, des transferts partout ; la même flexibilité existe
  par la base (ordre, famille, continuité, `out_dim` — Taylor-Hood). Sur 8
  exemples, un seul l'utilisait (DG, 30²/20² → 30²). `check_same_refinement`
  (`galerkin.py`) refuse deux raffinements à la construction, FEM et DG ;
  deux objets `Mesh` de même structure sont acceptés (« base/mapping peuvent
  différer, pas le raffinement »). 25 branchements `shared_mesh` /
  `local_evaluate_pure` supprimés ; exemples Stokes (saddle, splines) : les
  cas « pression sur maillage plus grossier/plus fin » retirés, la leçon
  inf-sup reste avec Q1/Q1.
- **`EllipticDGschemeMultipleSpaces` : FAIT (2026-09-11).** Sans réécrire
  ses assemblages par terme : chacun accepte `test_coeffs` (le test devient le
  CHAMP `Σ c_j φ_j`), et `_cell_rows` / `_face_rows` / `_boundary_rows` sont un
  `jacfwd` sur `c` — toutes les lignes d'une maille en une quadrature, le même
  truc que le mono-espace. Puis `_CellDofs` par espace + `blocks_and_rows`
  (helper générique dans `galerkin.py` : vjp → blocs par (sortie, entrée) +
  primal). `element_matrices_and_residual` → `(cells[eq][t], couplings[eq][t])`,
  `_block_apply`, `coo_from_blocks`, `_linearize_scheme`, option
  `linearization`. Q1+Q1 et Q1+Q2 : résidu, blocs, triplets à 1e-16 de la
  référence ; solve = jvp à 1e-15.

### T5 — multigrille — **FAIT (2026-09-11), exact, non chronométré**

- `Level.blocks` : les matrices élémentaires au point de linéarisation, enfant
  du pytree (tableaux, pas fermeture), assemblées à la construction quand le
  schéma dit `"blocks"` via `Galerkin._make_element_matrices_fn()` (jit par
  classe — un niveau s'assemble en eager sans la compilation op par op).
  `Level.matvec` = `_block_apply` si blocs, jvp sinon ; `Level.relinearised(u)`
  réassemble, et `MG.relinearise` l'utilise. `assemble_level_operator` : colonnes
  par produit de blocs (jit par classe, `shape` statique). Les conteneurs
  (Nitsche, DG, C0) exposent maintenant `element_matrices`/`_block_apply` (le
  `block_operator` n'est plus qu'un wrapper) pour être des niveaux en blocs.
- Le cycle, les lisseurs (`coloured_jacobi` sonde `level.matvec` : les ~30
  sondes deviennent 30 produits de blocs), le grossier : rien d'autre à
  toucher. Test `test_multigrid_block_linearization.py` (3) : FEM Q1 3 niveaux
  et DG Q2 2 niveaux — matvec fin et opérateur grossier = jvp à 2e-15, taux
  de contraction identiques (0.1050 FEM, 0.51 DG bloc-Jacobi) ; relinearise
  reconstruit les blocs au nouveau point (NL `1+10u²`). 165 tests MG/conteneurs/
  solveurs passent. Cycle chaud 3.2 → 2.3 ms sur 16² Q1 (mini, indicatif).
- **Lisseurs lus dans les blocs — FAIT (2026-09-11)**, après profil du setup
  (ligne 1 DG Q2 9 216 ddl, 3 niveaux) : `coo_from_blocks` (FE, DG, multi-space ;
  triplets `(values, rows, cols)` avec doublons, Dirichlet composé
  `Π(1−sᵢ)` — ⚠ un coin sur deux côtés comptait deux identités, taux 0.115 au
  lieu de 0.050) ; `Level.matvec` renvoie un `BlockMatvec` appelable qui PORTE
  ses blocs et sait `.coo()` ; `coloured_jacobi` lit la diagonale (rows==cols)
  sans sonde ; `SchwarzSmoother` extrait ses blocs denses par indexation numpy +
  un scatter (`_dense_blocks_from_coo`), plus de sondes ; `_group_by_colour` en
  numpy (36 compilations eager de 16 ms → 0) ; opérateur grossier = un scatter
  des triplets. Mesuré : setup lisseur Jacobi 1.83 → 0.34 s, Schwarz-cellule
  3.19 → 0.66 s, Schwarz-faces → 0.55 s ; grossier 1.0 → 0.15 s.
- **Plancher du setup, mesuré et structurel** : la colonne `setup` du bench
  reste ~égale (2.7 s jvp / 2.7 s blocs) parce que `hierarchy_for` compile
  `element_matrices` UNE FOIS PAR NIVEAU (DG 0.83 s, FEM 0.30 s — le même coût
  qu'une compilation du résidu, 0.58/0.24 : c'est le plancher), là où le jvp
  compilait ses sondes par niveau (0.6 s). Chaque niveau a son treedef (n_cells
  dans l'aux) → aucun partage d'exécutable possible tant que la géométrie est
  de la structure. Lever = « géométrie en données » (roadmap). Autre poste :
  le niveau fin compile `element_matrices` DEUX fois (setup eager + dans le
  jit du solve via `_linearize_scheme`) — 0.8 s de `comp` récupérables si le
  solveur reprenait l'opérateur du préconditionneur, avec un garde-fou sur le
  point de linéarisation (piège : opérateur périmé en Newton).
- Bench ligne 1 DG Q2 ~10k, jvp → blocs : solve none 0.62 → 0.10, mg-jacobi
  0.13 → 0.03, mg-schwarz 0.12 → 0.04 ; comp 1.9 → 1.4 ; setup inchangé.
- **Résidu tiré de la trace des blocs (2026-09-11)** : `element_matrices_and_
  residual` (FE, DG, DG périodique) — `jax.vjp` de chaque terme donne ses
  lignes (primal) ET le pullback ; `_linearize_scheme` rend ce résidu, donc
  UNE trace de l'assemblage par solve au lieu de deux (Franck avait vu `comp`
  ×1.5-1.8 sur les lignes `none`/`jacobi` en blocs). Mesuré un niveau DG Q2 :
  linéarisation blocs 1.4 → 0.75 s (jvp : 0.97). Résidu = `_assembly_scheme_
  pure` à 0.0 partout (tests FEM et DG).
- **Le solveur reprend l'opérateur du préconditionneur (2026-09-11)** :
  `Level.residual_lin` (même trace que les blocs), `MG.finest_linearisation()`,
  `LinearKrylov(operator_source="preconditioner")` ; garde-fou EAGER dans
  `Galerkin.solve` (`linearisation_point_ok`, `np.array_equal` du point) ;
  pas pour `NewtonKrylov` (point mobile, reconstruit dans le jit). Le bench
  l'active sur les lignes MG. Mesuré ligne 1 DG Q2 ~10k : `comp` des lignes MG
  1.4-1.7 → **0.3-0.4 s** (plus aucun assemblage dans la trace du solve).
- **Conteneurs : `coo_from_blocks` FAIT (2026-09-11)** pour `BlockStructuredScheme`
  (Nitsche + DG : triplets des patchs décalés, rectangles de faces
  `ll/lr/rl/rr` aux ddl des deux mailles via `_cell_dof_indices`, colle lue par
  `jvp` — pente du relèvement = `jvp(_interface_dofs)(1)`, facteur de ligne et
  poids identité = `jvp(_finalise)` sur `(1,0)` / `(0,1)`) et pour le C0
  (`patch_to_global`, `jvp(_lift_global)`, `jvp(_impose_global)`). Exact
  2e-15 – 2e-14 sur les 6 conteneurs ; les lisseurs des lignes 4-7 du bench
  lisent maintenant les triplets au lieu de sonder (test
  `..._hands_its_triplets_to_the_smoothers`).
- **Chebyshev (2026-09-11)** : `build_inverse` appelait `coloured_jacobi(scheme)`
  SANS `matvec` ni `dofsl` → re-sondait le jvp du schéma à zéro à chaque niveau
  (une trace de résidu de plus, et une diagonale au mauvais point en NL).
  Corrigé comme Jacobi/Hiptmair : setup lisseur 1.99 → 0.67 s (DG ~10k).
- **Temporel (2026-09-11)** : `EllipticFEscheme.stored_blocks` +
  `stored_residual` (enfants pytree, `None` par défaut) — un schéma peut
  PORTER son opérateur (et, si le problème est affine, son résidu en 0 :
  `F(U) = F(0) + J U`), `_linearize_scheme` n'assemble alors rien.
  `TimeDiscreteFEscheme` (`_before_solve`, une fois par simulation) :
  - NL ou `t`-dépendant → `_mass_blocks` (opérateur de tout étage explicite,
    quelle que soit la physique), résidu par quadrature ;
  - `linear_operator=True` (déclaration, ⚠ faux en NL, silencieux) ET
    factory autonome → `_linear_store` = `M`, `A`, `b` BRUTS (sans Dirichlet)
    + `M + a_ii dt A` composé par `a_ii` distinct (une axpy sur les blocs) ;
    chaque étage compose `J` (colonnes × pente du relèvement) et `F(0)`
    (produits `M·u_n`, `A·u_j`, `b`, relèvement, lignes Dirichlet mélangées
    par nom) → **zéro quadrature dans le pas**, `dt` pourrait même varier.
  Mesuré Euler implicite chaleur 2D Q2 14 641 ddl, dt=1e-3 : jvp 9.3 ms/pas,
  blocs réassemblés 11.2, **affine stocké 3.6** (le pas restant = 20 CG ×
  produit de blocs ; le résidu par quadrature était déjà petit ici — le gain
  de l'affine se verra en RK4 (4 quadratures/pas) ou en 3D).
  ⚠ Deux pièges pris : `_stored_blocks = {}` (conteneur VIDE → statique, puis
  dynamique une fois rempli → treedef qui change entre deux solves → retrace
  de toute la boucle, 522 ms, et 52 ms/pas dans le scan) → champs marqués
  `dynamic()` au niveau classe ; et un `elif` qui remplissait la masse au
  second `_before_solve` (même symptôme). Test `test_stored_stage_operators_
  reproduce_the_jvp_time_loop` (contenu du store + solutions à 3e-16).
- **`_dense_blocks_from_coo` réécrit** : recherche par clés triées +
  `searchsorted` par paquets de patchs, au lieu d'une expansion des
  appartenances qui faisait `nnz × 4 × 4` en FEM Q2 (patchs recouvrants) —
  setup Schwarz FEM 37k : 4.7/11.3 → ~1.6/2.6 s (lisseur seul).

---

## 1bis. `"blocks"` par défaut (Franck, soir du 2026-09-11)

`EllipticFEscheme`, `EllipticDGscheme`, les deux multi-espaces, le temporel
FEM, le bench : `linearization="blocks"` par défaut, `"jvp"` sur demande.
Suite `tests/test_jax/linear_approximation` complète : 772 passent, 3 skip.
Deux choses trouvées en basculant :
- un MG reconstruit DANS un jit (`newton_krylov_relinearised`) ne peut pas
  produire de triplets (connectivité tracée) → `BlockMatvec.coo()` rend `None`
  sous trace et les lisseurs sondent ; mais le sondage a besoin du COLORIAGE,
  memoïsé sur le maillage, que seul un setup eager remplissait → le chemin
  triplets réchauffe ce cache (`cached_colours`) ;
- `BlockDofTable` (aux du conteneur C0) : dataclass gelée avec des tableaux
  → `__eq__` élément par élément → « Exception raised while checking equality
  of metadata fields » dès que deux conteneurs C0 rencontrent le même jit
  dans un process. `__eq__`/`__hash__` de valeur ajoutés.

**À regarder ensuite (Franck)** : les répercussions sur le Newton-MG
relinéarisé et le FAS — les niveaux en blocs se réassemblent à chaque
`relinearise` (une fois par pas de Newton, `Level.relinearised`), le FAS
lisse sur `residual_fn` (quadrature) et ne profite des blocs que par son
grossier ; mesurer les deux, et voir si un FAS peut lisser sur `F(0) + J u`
autour du point courant.

## 2. Vigilances

- Blocs en `children` (`jnp`), routage en `aux_data` emballé (`_HashableArray`),
  égalité de valeur pour que deux schémas identiques partagent leur treedef.
- `chunk` ne change que le pic ; `chunk=0` = ancien `vmap` entier. Garder la
  sortie bit-identique quel que soit `chunk` (testé à 0 / 4096 / 512 / 128).
- Un test de gel se fait sur l'axe des rôles (`auto_partition` → aucun actif),
  pas sur l'emplacement.
- Ne pas comparer à l'assemblage dense `_jacobian_scheme` : personne ne l'utilise.
