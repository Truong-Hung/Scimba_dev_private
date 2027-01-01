# Double backend torch / JAX : plan

Discussion du 2026-10-03 au 2026-10-05 (Franck + Claude). Rien n'est codé.
Sondes torch : `notes/runs/torch_backend_2026-10-03/probe_compile.py`.

## Cadrage (décisions de Franck)

- **C'est le code `scimba_jax` actuel qui devient double backend.** L'ancien
  `scimba_torch` n'est pas repris ; il est retiré quand le nouveau couvre ses
  usages.
- Le code est écrit contre un **chapeau commun** `scimba.backend` (noté `B`),
  avec deux implémentations, `_jax.py` et `_torch.py`.
- **On accepte des passages écrits autrement** par endroits : pour la perf, ou
  parce que torch ne sait pas faire pareil. Pas d'exigence de code identique
  partout.
- Les perfs torch peuvent être moins bonnes que JAX.
- Ordre : migration GitHub, puis prototype vertical (PINN Laplacien 2D par ENG,
  FEM Laplacien + solve), puis portage module par module, puis parallélisme.

## Accord sur la méthode (Franck, 2026-10-05)

Chaque fonctionnalité JAX utilisée par scimba est réécrite comme une fonction
scimba (`B.*`), avec l'implémentation torch à côté :
- soit elle existe telle quelle (vmap, grad…) : simple passage ;
- soit elle n'existe pas ou ne marche pas pareil (scan, while sous vmap…) : on
  écrit en torch ce qui s'en rapproche le plus.

La logique du code principal ne change pas : seuls ses imports passent par `B`
(passe A, mécanique, vérifiée au bit près). Les versions torch séparées pour
la perf viennent dans un second temps, et seulement là où une mesure le
justifie.

Précisions :
- L'émulation peut demander un argument facultatif ignoré par JAX :
  `B.while_loop(..., max_iter=None)`. Sous `vmap`, torch fait une boucle de
  longueur fixe où les éléments convergés ne bougent plus. `B.scan` en torch
  est une boucle Python.
- Dépendances JAX cachées à couvrir aussi : `np.asarray` sur un tableau
  (`B.to_numpy`, `.detach()` en torch), appareil par défaut (réglage global),
  promotion des types et float64, `isinstance(x, Tracer)` (`B.is_tracing`).
  La passe A les fait sortir.
- Non émulable : l'introspection jaxpr (moteur d'assemblage rapide). Le repli
  vers le chemin général existe déjà ; en torch il est pris d'office
  (`B.has("jaxpr")`).

## Règles d'écriture

- Les opérations du chapeau portent le nom du **besoin scimba**, pas celui de la
  fonction du backend : `B.hessian` vaut `jacfwd(jacrev)` en JAX et
  `jacrev(jacrev)` en torch. L'écart est écrit une fois, dans le chapeau.
- Un écart propre à un algorithme est écrit dans le code avec
  `# BACKEND DIFFERENCE (torch): <raison>`, ou une surcharge
  `@B.override("torch")` sur la fonction.
- Contrôle automatique : la règle ruff `banned-api` interdit `import jax` et
  `import torch` hors de `backend/`. Les fichiers qui ont un écart sont en
  exception, et cette liste est l'inventaire des écarts.
- Tests paramétrés par backend, comparés à une tolérance ; JAX reste la
  référence.

## Inventaire : ce qui passe sous le chapeau

Compté dans `src/scimba_jax` le 2026-10-05.

| Famille | Contenu | Usages | Côté torch |
|---|---|---|---|
| Tableaux | `B.xp` (Array API : `array-api-compat`, `array-api-extra` pour `.at[]`), alias `Array` | ~5 400 `jnp` (2 300 annotations) ; `.at[]` 188 / 54 fichiers | mécanique ; `array-api-compat` n'est pas installé, nouvelle dépendance |
| einsum | `B.einsum` | 132 / 41 fichiers | même signature ; mis explicitement dans le chapeau (présence dans l'espace compat non vérifiée) |
| Algèbre linéaire dense | norm, solve, inv, det, svd, qr, eigh, cholesky, slogdet, lstsq, lu_factor/lu_solve, cho_factor/cho_solve, solve_triangular | 186 + 22 | lu, cho, triangular et lstsq demandent un adaptateur |
| Réductions indexées | segment_sum, take_along_axis, one_hot | ~30 | index_add / scatter_add |
| FFT, activations | `B.fft`, `B.nn` | ~30 | 1:1 |
| Transformations | vmap, grad, value_and_grad, jacrev, jacfwd, jacobian, hessian, jvp, vjp, linearize, linear_transpose | vmap 449, jacfwd 63, jvp 25, jacrev 19, grad 16, vjp 15, jacobian 14, hessian 9, linearize 5, linear_transpose 5 | `torch.func` a tout sauf linear_transpose (par vjp) ; vmap a `chunk_size` et `randomness` (vérifié 2.9) |
| Contrôle du gradient | stop_gradient, checkpoint | 44 + 3 | `.detach()`, `torch.utils.checkpoint` |
| Dérivées personnalisées | custom_jvp (sondes de jet), custom_vjp, custom_linear_solve, SymbolicZero, closure_convert | 8 + 8 + 2 + ~3 | adaptateur `autograd.Function` ; testé OK sous vmap + jacfwd + compile |
| Compilation | `B.jit` (voir plus bas), disable_jit, block_until_ready, device_get, `B.is_tracing` (remplace `isinstance(x, Tracer)`) | jit 114, device_get 21, block_until_ready 10, Tracer 10 | `torch.compile` |
| Contrôle de flot | scan, while_loop, fori_loop, cond, switch, map, dynamic_slice | scan 65, while 32, switch 19, map 16, fori 13, cond 11 | point dur (voir sondes) ; `B.map` = vmap(chunk_size) |
| Aléatoire | key, split, fold_in, normal, uniform, choice, permutation | ~250 | clés à émuler ; reproductible par backend, pas entre backends |
| Pytrees | enregistrement `ScimbaPytree` dans les deux registres ; tree_map, leaves, flatten, unflatten, structure ; test « tableau » | ~130 | `torch.utils._pytree` : grad et vmap rendent la même classe (vérifié) |
| Aplatissement des paramètres | `B.ravel`, `B.param_jacobian`, `B.flat_grad` (voir plus bas) | ravel_pytree 37 / 8 fichiers | remplace functional_call / parameters_to_vector |
| Parallélisme | `DeviceGrid` (voir plus bas) | 0 aujourd'hui | torchrun + collectives |
| Creux | factorize / solve, export CSR | — | FFI SuiteSparse en JAX ; torch.sparse, cuDSS ou scipy |
| Configuration | float64, appareils, debug_print, détection de NaN, sauvegarde, journal de compilation | config 4, debug.print 7 | detect_anomaly, torch.save |
| Introspection | make_jaxpr, eval_shape, ensure_compile_time_eval, `jax._src` | ~10 | pas d'équivalent ; capacité `B.has("jaxpr")` avec repli ; le moteur d'assemblage rapide reste JAX seul au début |

## Aplatissement des paramètres

- Ancien torch : `nn.Module` + `functional_call` (22) + `parameters_to_vector`
  (11) + `named_parameters` (34). Tout ça disparaît : le modèle est un
  `ScimbaPytree` passé en argument, comme en JAX.
- `auto_partition` / `combine` : logique Python pure, déjà indépendante du
  backend. La règle de la porte `trainable` et le critère
  `n_theta == somme des champs déclarés` valent tels quels.
- `B.ravel(tree) -> (theta, unravel)` : `ravel_pytree` en JAX ; en torch, à
  écrire (concaténer, découper, remettre en forme, ~20 lignes).
- `B.param_jacobian(f, active, X) -> (N, P)` : l'idiome ENG du dépôt sous une
  seule forme (jacrev par point, vmap, aplatissement des lignes) ; le mode
  (arrière ou avant selon P) est choisi dans le chapeau. ENG, dsgnar, ratatam et
  matrix-free NG l'appellent au lieu de refaire leur plomberie.
- `B.flat_grad`, états d'optimiseur en vecteurs plats : du `B.xp` ordinaire.

## Sondes torch 2.9 (2026-10-03)

Dérivées secondes, sous `torch.compile(fullgraph=True)` :
- Laplacien PINN sous vmap : seule `jacrev(jacrev)` compile (écart 2e-14).
  `hessian` et `jacfwd(jacrev)` échouent ; `jacfwd(jacfwd)` et `jvp(jvp)` font
  planter le compilateur (segfault, code -11, bug torch).
- Gradient de la perte PINN et Jacobienne ENG par point (dérivée 3e) :
  `jacrev(jacrev)` compile (1e-12, 9e-14).
- Sondes de jet (`autograd.Function` à règle jvp sous vmap + jacfwd) : OK.

Contrôle de flot :
- while_loop (Newton), et Newton-Krylov complet (while contenant
  vmap(jacrev) et un CG en while) : OK en un seul graphe.
- vmap(while_loop) (Newton par maille) : échoue, même en eager. Écrire une
  boucle par lot avec masque : OK.
- Boucle Python déroulée, même sous vmap : OK. cond sous vmap : OK.
- scan : seulement en plusieurs graphes ; vmap(scan) et le gradient à travers
  scan échouent même en eager. Boucle en temps = boucle Python de pas compilés.
- Différentiation implicite autour d'un while_loop : échoue compilée ; OK
  autour d'une boucle déroulée ou en plusieurs graphes.
- Piège : une `torch.tensor(...)` créée dans le corps d'une boucle compilée
  fait planter ; aucune constante dans le corps.

## `B.jit` (2026-10-05)

Usages de `jax.jit` : static_argnums 30, static_argnames 15, décorateur 34,
`partial(jax.jit, ...)` 36, donate 0, `.lower().compile()` 2.

Mesuré sur torch 2.9 :
1. Formes : par défaut torch rend les formes symboliques dès la 2e forme
   (4 formes = 2 graphes) ; avec `dynamic=False`, un graphe par forme, comme
   JAX.
2. Limite de recompilations atteinte (8 par défaut) : **repli silencieux en
   eager, même avec `fullgraph=True`** (limite 2, 5 valeurs : 2 graphes,
   résultats justes, aucune erreur). `fail_on_recompile_limit_hit=True` lève
   `FailOnRecompileLimitHit`.
3. Pas de `static_argnums` : torch garde sur les attributs, pas sur une égalité
   de valeur. Un entier est spécialisé, une valeur par graphe.

Conception :
```python
def jit(fn=None, *, static_argnums=(), static_argnames=(), allow_graph_breaks=False):
    """Compile ``fn``; same contract as jax.jit for the arguments scimba uses."""
```
- JAX : passage direct vers `jax.jit`.
- torch :
  - arguments statiques par un cache scimba, de clé `(fn, valeurs statiques)`
    (hash + égalité de valeur, comme JAX ; non hachable = erreur). Par clé,
    `torch.compile(partial(fn, **statiques), fullgraph=True, dynamic=False)` ;
  - `fullgraph=True` par défaut (`allow_graph_breaks=True` pour déboguer),
    `dynamic=False` ;
  - `fail_on_recompile_limit_hit=True` réglé par le backend, limite relevée ;
  - jit imbriqué : si `torch.compiler.is_compiling()`, appel direct (JAX
    inline aussi). **À sonder** : `B.jit` appelé sous `B.vmap` / `B.grad`
    (`compile(grad(f))` marche, l'ordre inverse n'est pas vérifié).
- Avec : `B.disable_jit`, `B.is_tracing`, `B.log_compiles` (JAX_LOG_COMPILES /
  `TORCH_LOGS=recompiles,graph_breaks`), `B.block_until_ready`.
- Écarts : compilation anticipée réservée à JAX (capacité) ; fermetures :
  symptômes différents (torch met en cache par objet code et garde sur les
  valeurs capturées), même règle « tout en argument ».
- Tests prévus sur les deux backends : deux statiques égaux en valeur =
  1 compilation ; nouvelle forme = recompilation ; limite atteinte = erreur ;
  jit sous vmap.

## Parallélisme : `DeviceGrid`

SPMD explicite, dénominateur commun des deux backends (on n'utilise pas la
répartition automatique de JAX). À l'intérieur de `parallel`, on ne voit que le
morceau local.

| Méthode | JAX | torch |
|---|---|---|
| `parallel(fn, in_axes, out_axes)` | shard_map sur un Mesh à axes nommés | fn sur le morceau local du processus |
| `sum(x, axis)` | lax.psum | all_reduce fonctionnel |
| `gather(x, axis)` | lax.all_gather | all_gather fonctionnel |
| `exchange(buffers, pattern)` | lax.ppermute (paires statiques) | batch_isend_irecv |
| `shard(array, axis)` | device_put + NamedSharding | tranche par processus |
| `rank(axis)` | axis_index | rang dans le groupe |

- Non caché : lancement (un processus en JAX, torchrun en torch ; lanceur
  `scimba.run`), données hors zones parallèles (shard / gather uniquement),
  aléatoire (clé combinée avec `rank`), arrondis des sommes (tolérance),
  motifs d'échange statiques.
- Tests sur CPU : JAX `--xla_force_host_platform_device_count=8`, torch `gloo`.
- Ordre : ensembles de PINNs (sans communication), PINN données-parallèle avec
  ENG (`sum` de la Gram), FEM/DG par groupes de patchs du conteneur, puis
  décomposition de domaine.
- Règle dès maintenant : aucun appel direct à `jax.sharding` ou
  `torch.distributed` hors de cette couche.

## Écarts connus, à écrire dans le code

- Newton par maille sous vmap : boucle par lot masquée en torch.
- Boucles en temps dérivées : boucle Python de pas compilés, ou adjoint.
- Dérivées imbriquées : `jacrev(jacrev)` en torch ; usages de `jacfwd` (sondes
  de jet, petits blocs) à mesurer.
- Moteur d'assemblage rapide (jaxpr) : JAX seul au début.
- Lancement multi-processus torch.
- Règles de recompilation : vérifier ce que les gardes de `torch.compile` font
  des objets d'`aux_data` (égalité de valeur côté JAX).

## Ordre du prototype

1. xp, `.at[]`, einsum, algèbre linéaire dense ; vmap, grad, jacrev, jvp,
   hessian ; jit ; pytrees, ravel, param_jacobian ; while_loop, fori_loop,
   cond ; clés aléatoires de base.
2. scan, switch, map, custom_vjp/jvp, custom_linear_solve, linearize,
   segment_sum, fft, checkpoint.
3. DeviceGrid, creux, introspection, sauvegarde.

Prochaine étape proposée : écrire l'interface de `scimba.backend` (signatures et
docstrings, sans implémentation) avec cette liste d'écarts. En attente de
l'accord de Franck.

## Perf attendue face à l'ancien `scimba_torch` (2026-10-05, non mesuré)

État de l'ancien torch : entièrement eager (aucun `torch.compile`).
Dérivées en x par `autograd.grad` sur tout le lot (`create_graph=True`,
`approximation_space/abstract_space.py:71`). Jacobienne en θ déjà par
`functional_call` + `vmap(jacrev)` (40 `jacrev`).

- Jacobienne en θ (ENG) : même route, plus la compilation. Pas de raison
  d'être plus lent.
- Petits réseaux PINN : l'eager paie un lancement de kernel et du Python par
  opération ; la compilation fusionne. C'est là que le gain potentiel est le
  plus grand.
- Boucles en temps : boucle Python de pas compilés, l'ancien fait déjà une
  boucle Python. Pas de recul.
- Dérivées en x : l'ancien `grad` n'accepte qu'une inconnue scalaire
  (`abstract_space.py:62`, « call get_component before »). Une sortie
  vectorielle (systèmes, Navier-Stokes, champs à plusieurs composantes) se
  dérive donc par une boucle Python sur les composantes, un `autograd.grad`
  (une passe arrière) par composante. Franck (2026-10-05) : c'est là que
  l'ancien torch perd face à la Jacobienne par `vmap`. La nouvelle version
  calcule toute la Jacobienne d'un coup (`vmap(jacrev)`), donc c'est un gain ;
  sur un Laplacien scalaire, les deux se valent à peu près.
- Risques à mesurer : (1) temps de compilation de `torch.compile`, qui peut
  dominer un run court ; (2) boucles masquées qui font des itérations en trop ;
  (3) Inductor sur CPU en float64.
- Mesure prévue au prototype : un même PINN Laplacien 2D, 4 colonnes (ancien
  torch, nouveau torch eager, nouveau torch compilé, JAX), temps par époque et
  temps de compilation, CPU et GPU.

## Plan détaillé (2026-10-05)

### Principe de migration (révisé 2026-10-05 avec Franck)

- **Passe A, sur tout le code d'un coup, JAX seul** : dans `scimba_jax`, les
  appels JAX deviennent des appels `B.*` ; la logique ne change pas. Possible
  d'un coup parce que le côté JAX de `B` est un passage direct : il couvre dès
  le départ TOUTES les fonctions JAX utilisées. Critère : suite verte,
  exemples identiques au bit près, temps inchangés (A/B, PYTHONPATH absolu).
  Réécriture en grande partie automatique (codemod).
- **Passe B, torch, chemin par chemin** : on active torch, on complète le côté
  torch de `B` si besoin, tests de parité, écarts écrits.

Ordre : 0 migration GitHub ; 1 `B` (JAX complet, torch niveau 1) ;
1bis passe A sur tout `scimba_jax` ; 2 torch sur le prototype PINN ;
3 torch sur le prototype FEM ; décision ; 4 torch couche par couche ;
5 retrait de l'ancien torch ; 6 parallélisme.

### Étape 0 : la migration GitHub d'abord

Le prototype peut commencer avant, dans une branche.

### Étape 1 : le chapeau `B` (quelques jours)

Dans `scimba_common/backend/` (`__init__`, `_jax.py`, `_torch.py`).
`scimba_jax` n'est pas touché. **Côté JAX : complet** (toutes les fonctions de
l'inventaire). **Côté torch : niveau 1**, avec sa suite de tests de parité op
par op :
1. sélection du backend, float64, appareil par défaut, type `Array`, `B.xp`,
   `.at[]`, `einsum`, algèbre linéaire dense, `B.to_numpy` ;
2. pytrees : enregistrement de `ScimbaPytree` dans les deux registres, tree
   utils, test « tableau ». Tests existants de `ScimbaPytree` et
   `auto_partition` paramétrés par backend ;
3. transformations : vmap, grad, value_and_grad, jacrev, jacfwd, jvp, vjp,
   hessian (par besoin), stop_gradient ;
4. `B.jit`, `B.is_tracing` ;
5. contrôle de flot : while_loop (avec `max_iter`), fori_loop, cond ;
6. aléatoire (section plus bas) ;
7. `B.ravel`, `B.param_jacobian`, `B.flat_grad`.
Un appel torch non encore implémenté lève `NotImplementedError` avec le nom de
la fonction (bruyant, jamais un repli silencieux).

### Étape 1bis : passe A sur tout `scimba_jax`

Codemod `jax.*`/`jnp.*` → `B.*`, puis les dépendances cachées à la main
(`np.asarray`, `Tracer`, appareil). Règle `banned-api` activée à la fin. Un
seul jalon de vérification : suite complète, exemples de référence au bit près,
temps.

### Étape 2 : torch sur le prototype vertical PINN

utils → domains (échantillonnage) → model_class (ParamFunction) → networks
(MLP) → integration (samplers) → physical_models (résidus abstraits,
Laplacien elliptique) → approximation_spaces (espace réseau) →
numerical_solvers/projectors → optimizers (Adam, ENG).
Mesure : Laplacien 2D scalaire **et** PINN vectoriel (Stokes), 4 colonnes
(ancien torch, torch eager, torch compilé, JAX), CPU et GPU, époque et
compilation.

### Étape 3 : torch sur le prototype vertical FEM

quad → mapping → meshes (cartésien) → basis (Lagrange) → variables → forme
faible Laplacien → galerkin/fem (chemin général ; le moteur rapide par jaxpr
reste JAX) → solvers (CG, Newton). Même mesure.

**Point de décision** : tout porter, ou torch seulement pour le neuronal.

### Étape 4 : torch sur le reste, couche par couche (de bas en haut)

| Couche | Modules (lignes) |
|---|---|
| L0 | utils (1,6k), linear_approximation/quad, plots |
| L1 | domains (11,2k), mapping (2,3k) |
| L2 | model_class (2,3k), networks (3,4k) |
| L3 | integration (1,5k), physical_models (abstraits, elliptic 5,4k, temporal 3,4k, ode, classical_weakform 2,6k) |
| L4 | approximation_spaces (4,7k), numerical_solvers (5,5k), optimizers (4,7k), ode_approx, time_discrete |
| L5 | meshes (4,7k), basis (3,8k), variables (2,7k), transfer (2,6k), solvers (7,1k), galerkin FEM puis DG (13,2k), finite_volume, collocation, phi_fem |
| L6 | neural_operator (layers 4,7k, data, discrete, physic_no), inverse, rom |

Cycles d'import à casser ou à porter ensemble : meshes ↔ basis,
approximation_spaces ↔ numerical_solvers, networks ← physical_models/elliptic_pde,
galerkin ↔ solvers.

### Étape 5 : retrait de l'ancien `scimba_torch`

Quand la couverture est atteinte ; exemples torch portés vers le nouveau code.

### Étape 6 : parallélisme sur `DeviceGrid`

### Transversal

CI en matrice (backend × tests), contrôle d'API, `banned-api`, tableau d'état
par module (passe A / passe B / écarts).

## Aléatoire (2026-10-05)

Usages : split 93, normal 35, uniform 27, fold_in 8, choice 5, permutation 2,
randint, rademacher ; ~25 fichiers (réseaux, samplers, couches NO, solveurs).

- **Clés = tableaux `uint32[2]` dans les deux backends**, feuilles dynamiques des
  `ScimbaPytree` comme aujourd'hui.
- **torch : threefry-2x32 réécrit en opérations int64 torch.** Sonde
  (`notes/runs/torch_backend_2026-10-03/probe_threefry.py`) : **bits identiques
  à `jax.prng.threefry_2x32`**, compile en `fullgraph=True`, passe sous `vmap`
  sur les clés.
- `B.random` : key, split, fold_in, uniform, normal, randint, choice,
  permutation, rademacher, en reprenant les constructions de JAX (uniform par
  les bits de mantisse, normal par erfinv). Uniform identique au bit près ;
  normal à l'arrondi près (à vérifier). À reproduire aussi : la disposition des
  bits de `split` et des tirages de forme quelconque
  (`jax_threefry_partitionable`).
- **Conséquence** : mêmes points de collocation et mêmes poids initiaux dans
  les deux backends. Les tests de parité peuvent comparer une trajectoire
  d'entraînement entière, pas seulement des opérateurs isolés.
- Aucun usage du générateur global de torch (`torch.manual_seed`,
  `torch.rand`) dans scimba : `banned-api`. `vmap(randomness="error")` en torch
  pour attraper un tirage caché.
- Coût : ~20 tours d'opérations entières ; compilé, négligeable ; en eager, à
  mesurer. Repli possible : Philox de torch semé par la clé, hors zones
  compilées, écart documenté.
- Parallélisme : clé par morceau = `fold_in(key, rank)`.
- Au passage : les `PRNGKey(0)` en dur (projectors, no_projectors,
  physic_no_projectors, densityflow « TODO ») prennent une clé en argument.

## Étape 1 : état au 2026-10-05 (branche `double_backend`)

Sept commits, `a39118b8` à `891145a4`, non poussés. 248 tests dans
`tests/test_common/backend/` (≈ 20 s, `-n 0`) ; chaque cas est écrit une fois
avec `B` et exécuté sur les deux backends (fixture `both` du `conftest.py`).

| Morceau | Contenu | Commit |
|---|---|---|
| 1 | proxy `B` (`set_backend`, `SCIMBA_BACKEND`, changeable à chaud), `B.xp`, `B.at` | a39118b8 |
| 2 | transformations | 099c0f7a |
| 3 | `B.jit` et outils de compilation | 217b83d1 |
| 4 | contrôle de flot | d60e4f85 |
| 5 | `B.random` (threefry torch) | 57090fe2 |
| 6 | pytrees, enregistrement, `ravel` | ce0d9900 |
| 7 | `B` reproduit l'arborescence de JAX (`B.lax`, `B.nn`, `B.scipy`...) | 891145a4 |

### Décisions prises en route (écarts au plan)

- **`B.xp` parle l'API `jnp`, pas l'Array API.** Le code est écrit en `jnp` :
  côté JAX `B.xp` est `jax.numpy` lui-même ; côté torch, liste fermée des 139
  noms utilisés, chacun avec la sémantique `jnp` (pièges : `torch.max` rend un
  couple, `torch.var` divise par n-1, `torch.split` prend des tailles,
  `searchsorted` int32, scalaires « faibles »). Pas d'`array-api-compat`.
- **`B` reproduit l'arborescence de JAX** : la passe A est une substitution de
  préfixe (`jnp.` → `B.xp.`, `jax.lax.` → `B.lax.`, `jax.` → `B.`). Un test
  vérifie que chaque nom `jax.*` de `scimba_jax` existe dans `B` côté JAX ;
  exceptions écrites à la main : `isinstance(x, Tracer)` → `B.is_tracing(x)`,
  `jax.config` (reste dans `scimba_jax/__init__.py`), `jax._src`, `ravel_pytree`
  → `B.ravel`.
- **Pas de `B.param_jacobian`** : les évaluateurs ont déjà l'idiome (jacrev par
  point, feuilles côte à côte, vmap) ; il devient double backend par la passe A.
- **Alias `B`** : `extend-ignore-names = ["B"]` dans la config ruff (N812).
- **`B.while_loop(..., max_iter=None)`** : ignoré par JAX, requis par torch
  sous `vmap` (boucle de longueur fixe, chaque élément figé quand sa condition
  tombe ; erreur explicite sinon).

### Faits mesurés en route

- **`None` : feuille en torch, sous-arbre vide en JAX.** Absorbé : les
  fonctions d'arbre torch l'ignorent, et dans `torch.func` il traverse comme un
  nœud sans feuille, rendu à `None` avant la fonction utilisateur.
- **XLA fusionne `u*(max-min)+min` en FMA** dans `uniform` (53 % des tirages
  différaient d'un ulp). Reproduit par transformations sans erreur : 0 écart
  sur 4e6 tirages, float32 et float64. `normal` : écart d'`erfinv` amplifié
  dans les queues, 5e-13 (f64) et 2e-5 (f32) au pire sur 1e5 tirages.
- `.view(dtype)` (bitcast) n'a pas de règle vmap en torch : le flottant est
  obtenu par `mantisse * 2**-52`, identique.
- `torch.compile` met son cache **par objet code** : `B.jit` donne à chaque
  (fonction, clé statique) son propre objet code, donc son propre cache et sa
  propre limite de recompilation.
- Le `while_loop` d'ordre supérieur de torch refuse une valeur portée qui est
  aussi capturée par la condition : on passe des copies.
- Le contrôle de bornes de `randint` ne se fait que sur des bornes concrètes
  (un `bool(tensor)` casse la compilation).

### Côté torch pas encore écrit (lève `NotImplementedError` nommé)

`custom_jvp`, `custom_vjp` (sondes de jet, projections, adjoints : à faire
avant les chemins qui les utilisent), `lax.custom_linear_solve`,
`lax.conv_general_dilated`, `lax.reduce_window`, `scipy.sparse.linalg.cg/gmres`,
`scipy.fft.idct`, `eval_shape`, `make_jaxpr`, `closure_convert`,
`vmap(axis_size=...)`, `checkpoint` (rendu tel quel, sans gain mémoire).

### Points à surveiller

- Coût Python de `_hide`/`_restore` (aplatissement à chaque appel de
  transformation en eager ; nul sous `B.jit`). À mesurer au prototype.
- Méthodes de tableau (`.astype`, `.copy`, `.dot`, `.max(axis)`…, ~1 800
  appels) : non réécrites par la passe A, traitées en passe B quand torch passe.

### Suite

Étape 1bis : passe A sur tout `scimba_jax` (codemod de préfixes, puis les
exceptions à la main), un jalon de vérification : suite complète, exemples de
référence au bit près, temps.

## Étape 1bis faite, et suite de l'étape 1 (2026-10-05)

- **Appel par `scimba.<nom>` au lieu de `B.<nom>`** (demande de Franck) : le
  proxy est `src/scimba/__init__.py`, les implémentations dans
  `src/scimba/_backends/` (`d77d8e5e`). Exception ruff `B` retirée.
- **Backend choisi avant l'import des modules** (règle Keras) : un
  `@scimba.jit` ou `scimba.vmap(f)` évalué à l'import se fige sur le backend de
  ce moment. Le changement à chaud reste valable pour le code qui applique ses
  transformations à l'appel (tests du chapeau). Tests de parité des modules
  complets : deux processus.
- **`custom_jvp` / `custom_vjp` en torch** (`a7dcfd5a`). Mesuré : sous
  `torch.compile` + `torch.func`, torch 2.9 **ignore la règle sans rien dire**
  (gradient compilé = autodiff simple). Une règle appelée pendant une
  compilation lève une erreur marquée ; `scimba.jit` l'attrape, avertit une
  fois et exécute cette fonction sans compilation. Écart documenté : résultat
  juste, perf perdue. Autres pièges : `torch.func` reconstruit les arguments
  pytree d'une `autograd.Function` (passer un objet opaque), entrée rendue
  telle quelle (copier, une vue fait contourner la règle), tensors sauvegardés
  illisibles dans `jvp`, niveau functorch pour les zéros symboliques.
- **Passe A** (`9f9c855e`) : script `notes/runs/double_backend_2026-10-05/
  pass_a_codemod.py` (fichiers suivis par git seulement), 238 fichiers. JAX
  gardé en direct pour `jax.config` et l'introspection jaxpr de
  `fast_assembly.py`. Lint au niveau d'avant (formaté avec le ruff 0.9 de
  pre-commit : le ruff 0.12 du système reformate autrement).
  - Suite complète `-n 0` : **3842 passed, 3 skipped**, 16 min.
  - A/B au bit près, worktrees + HOME scratchpad + PYTHONPATH absolu, 5
    exemples (PINN Laplacien paramétrique, FEM Laplacien 2D, DG Laplacien CL,
    pendule flot, Helmholtz noyau) : **valeurs identiques à tous les chiffres
    affichés**, temps dans le bruit (PINN 500 ép. 4,13 / 4,05 s).

### Suite : passe B

Activer torch chemin par chemin (`SCIMBA_BACKEND=torch`), en commençant par le
prototype PINN (étape 2). Les tests de `tests/test_jax` appellent encore
`jax`/`jnp` directement : à convertir avec le même script, au fil des chemins.

## Versions : torch >= 2.14.1, JAX >= 0.10 (Franck, 2026-10-05)

- `pyproject.toml` : `torch>=2.14.1`, `jax>=0.10`, et donc `requires-python
  >=3.11` (JAX 0.10 l'exige ; JAX 0.11 exige 3.12). `uv.lock` régénéré : JAX
  0.11.2 pour Python >= 3.12 (la CI est en 3.13), 0.10.2 pour 3.11.
- **À vérifier sur le serveur GPU de la CI** : la roue Linux par défaut de
  torch 2.14.1 est en CUDA 13 (`nvidia-*-cu13`), JAX en CUDA 12
  (`jax[cuda12]`). Deux piles CUDA, pilote compatible CUDA 13 requis. Repli si
  besoin : roue torch CUDA 12 depuis l'index PyTorch (`[tool.uv.sources]`).
- Suite complète avec JAX 0.11.2 + torch 2.14.1 : **3845 passed, 3 skipped**,
  `-n 0`. Durée 26 min contre 16 avec JAX 0.9.2 ; un run ultérieur avec les
  mêmes versions a pris 8 min : c'était la charge de la machine, pas JAX 0.11.
- Sonde torch 2.14.1 (`probe_compile_torch2.14.1.txt`) contre 2.9 :
  - **mieux** : `jacfwd(jacfwd)` et `jvp(jvp)` sous `vmap` compilent (plantage
    du compilateur en 2.9), y compris gradient de perte et Jacobienne ENG ;
    `scan` et `vmap(scan)` compilent en un graphe ;
  - **inchangé** : `hessian` et `jacfwd(jacrev)` compilés échouent,
    `vmap(while_loop)` et le gradient à travers `scan` échouent même en eager ;
  - **pas corrigé** (`probe_rule_compile.py`) : sous `torch.compile` +
    `torch.func`, la règle d'une `autograd.Function` est ignorée (gradient 10
    au lieu de 1 avec un écrêtage à 1). Le contournement de `scimba.jit` reste.
  - conséquence : `scimba.hessian` reste `jacrev(jacrev)` en torch
    (`jacfwd(jacrev)` échoue toujours), mais `jacfwd(jacfwd)` devient une
    option, à mesurer.

## Passe B : pièges rencontrés sur le chemin PINN (2026-10-05)

Premier chemin qui tourne en torch : PINN Laplacien paramétrique + ENG
(`notes/runs/double_backend_2026-10-05/pinn_eng_prototype.py`). Perte
initiale identique à JAX, perte après 50 époques à 4,5e-7 relatif.

Pièges, à traiter ensuite par recherche systématique sur tout `scimba_jax`
(chacun réécrit en une forme identique sous JAX) :

| Piège | En torch | Correction |
|---|---|---|
| `x.size` | méthode ; `x.size == 0` vaut `False` **sans erreur** | `scimba.xp.size(x)` |
| `x.max(axis=...)`, `x.min(axis=...)` | couple (valeurs, indices), empilé **en silence** en une forme fausse (constaté : sdf de la boîte) | `scimba.xp.max(x, axis=...)` |
| `x.astype(d)`, `x.copy()` | n'existent pas | `scimba.xp.astype`, `scimba.xp.array` |
| `x += y` sur un tableau | modification **sur place** : échec sous vmap, ou alias silencieux (`a = b; a += 1` change `b`) | `x = x + y` |
| deux tranches d'un même tableau capturées par une fonction contenant `while_loop`/`cond` | vues d'un même tenseur, refusées par les opérateurs de contrôle de torch | capturer le tableau entier, découper dedans |
| indexation par un tableau de dimension 0 sous compilation (`thetas[argmin]`) | dynamo en tire un entier Python (symbole non lié), erreur interne | `scimba.xp.take(x, i, axis=0)` (index_select) |
| mémoïsation par `ContextVar` + `id()` | non traçable par dynamo | coupée en torch (`_MEMOIZE`) |
| `x.T` en dimension > 2, `x.dot` en 2D, `x.transpose(axes)` | sémantique différente | à vérifier occurrence par occurrence |

Ordres de grandeur : 249 `.size` sans parenthèses (dont des attributs scimba
comme `self.size` des résidus, donc pas de réécriture aveugle), 100 `.astype`,
124 `.T`, 119 `.dot`, 139 affectations augmentées (la plupart sur des chaînes,
listes ou entiers).

## Compilation torch : désactivée par défaut (Franck, 2026-10-05)

Mesuré sur le prototype PINN + ENG :
- pas d'entraînement entier compilé par `torch.compile` (Inductor) : **plus de
  19 min sans finir** (JAX : une à deux secondes) ;
- boucle d'entraînement déroulée : plus de 15 min ; opérateur `scan` de torch
  (prototype en 2.14.1) : échec interne (symboles non liés) ;
- tout en eager : **8,4 s pour 50 époques, contre 2,5 s en JAX** (×3,4),
  mêmes pertes (4,5e-7 relatif).

Décision : en torch, `scimba.jit(f)` rend `f` tel quel. La compilation
s'active endroit par endroit, là où une mesure montre qu'elle marche et paie :
`scimba.jit(f, torch_compile=True)` (ignoré par JAX), ou
`SCIMBA_TORCH_COMPILE=on` partout pour expérimenter. Les replis (règles
personnalisées, vues capturées, `scan`) restent pour ces cas compilés.
`project_scan` appelle `project` en torch (un scan sur tout l'entraînement est
une construction JAX).

Lecture : `torch.compile` vise les graphes d'entraînement classiques ; le code
de scimba (transformations fonctionnelles imbriquées, boucles, contrôle de flot
dépendant des données) est le terrain de XLA. Le backend torch sert l'accès et
la compatibilité ; la performance reste du côté de JAX. Non mesuré : GPU (le
coût de lancement par opération en eager y pèse plus ; CUDA graphs à essayer).
Sonde à relancer à chaque version de torch.

### Comparaison 3 colonnes sur le cas PINN (2026-10-05, CPU, float64)

Même cas (Laplacien paramétrique carré, Dirichlet/Neumann, MLP 3-20x3-1, ENG,
50 époques, 2000 + 3000 points), deux runs chacun, un à la fois :

| Version | 50 époques |
|---|---|
| scimba, backend JAX | 2,5 s (compilation comprise) |
| ancien `scimba_torch` (`pinn_eng_old_torch.py`) | 6,9 s |
| scimba, backend torch, eager | 8,3 s |

- JAX : ×2,8 plus rapide que l'ancien torch, compilation incluse.
- Le nouveau torch est **20 % plus lent que l'ancien**. Causes possibles, non
  mesurées : coût Python du chapeau (aplatissements `_hide`/`_restore` à chaque
  transformation, conversions dans `_torch_numpy`, parcours d'arbre en Python),
  ou différences d'algorithme (recherche linéaire sur 10 pas évalués en vmap).
  À profiler avant de conclure.
- Pertes non comparables entre l'ancien torch et scimba : l'ancien dépôt pose
  4 équations de bord (une par côté) au lieu de 2 groupes, donc une autre
  pondération (perte initiale 2,9e2 contre 95).

Variante Dirichlet seul, même formulation des deux côtés (4 résidus, un par
côté, poids 30 ; `pinn_eng_dirichlet.py`, `pinn_eng_dirichlet_old_torch.py`) :

| Version | 50 époques | meilleure perte |
|---|---|---|
| scimba, backend JAX | 2,6 s | 1,2936e-05 |
| scimba, backend torch, eager | 8,5 s | 1,2936e-05 (mêmes chiffres que JAX à 5 décimales) |
| ancien `scimba_torch` | 6,7 s | 9,3e-05 |

Mêmes rapports de temps que le cas mixte (JAX ×2,6 sur l'ancien torch, nouveau
torch +27 % sur l'ancien). L'ancien torch finit 7× plus haut en 50 époques :
initialisation différente et ENG différent dans le détail ; vérifier aussi que
les deux « meilleure perte » ont la même définition avant de comparer.

### Enquête sur l'écart nouveau torch / ancien torch (2026-10-05)

Profil (`cProfile`, cas Dirichlet, 50 époques) :
- nouveau torch : Gram + gradient 6,0 s (Jacobiennes par point `vjp` + `vmap`
  sur la base), recherche linéaire 3,8 s (grille de 10 pas, perte évaluée 10
  fois), échantillonnage 0,4 s ; le chapeau (aplatissements, proxy) est petit
  devant le calcul (le profileur grossit les appels Python) ;
- ancien torch : Gram 3,5 s, recherche linéaire **Armijo** (son défaut) 1,25 s.

**La cause principale est le choix de la recherche linéaire**, pas le backend :
avec la même grille de 10 pas (`LINESEARCH=grid`), l'ancien torch passe de
6,7 s à **7,6 s** ; l'écart avec le nouveau (8,3-8,5 s) tombe à ~10 %.

Essais sans gain mesurable (annulés ou gardés pour la propreté) :
- `register_pytree_node_class` appelait `tree_flatten` deux fois par
  aplatissement : corrigé (un seul appel), gain dans le bruit ;
- Jacobiennes par `jacrev(..., has_aux=True)` au lieu de `vjp` + `vmap` :
  8,3-8,6 s, mêmes pertes au bit près ; annulé.

Reste ~10 % non attribués (assemblage de la Gram : 6,0 s contre 3,5 s sous
profileur). Piste ouverte : proposer Armijo dans scimba (moins d'évaluations de
perte par époque), utile aux deux backends.

Jacobiennes seules (`bench_jacobians.py`, même réseau, mêmes poids, 2000
points, médiane de 10, mêmes valeurs vérifiées à l'ordre des colonnes près) :

| Calcul | Temps |
|---|---|
| style ancien `scimba_torch` (jacrev par point sur un dict + évaluation pour la forme) | 50,4 ms |
| style scimba, `torch.func` pur (vjp par point + vmap sur la base) | 42,8 ms |
| style scimba, à travers le chapeau | 43,5 ms |

Le calcul des Jacobiennes n'explique pas l'écart : le style scimba est 15 %
plus rapide, et le chapeau ne coûte que ~2 %. L'écart du profil (4,75 s contre
2,75 s) vient du profileur, qui pénalise les appels Python plus nombreux côté
scimba, et de la comptabilité (scimba calcule valeur et Jacobienne ensemble,
l'ancien dépôt évalue les résidus ailleurs). Les ~0,7 s restants sur 50 époques
(14 ms par époque, 8,3 s contre 7,6 s à recherche linéaire égale) sont diffus :
orchestration Python (partition/combine, dicts de pertes, pytrees).

## Recherche systématique des pièges silencieux (2026-10-05)

Outil : `notes/runs/double_backend_2026-10-05/scan_traps.py` (arbre syntaxique,
receveurs `np.*` et `scimba.*` exclus, le reste revu à la main).

Corrigés (forme identique sous JAX) :
- `.size` d'un tableau comparé (méthode en torch : `False`/`True` sans
  erreur) : `collocation_solve.py:190`, `finite_volume/hyperbolic/flux.py:27`,
  `block_structured_scheme.py` (2), `transfer/patch.py` (5) ->
  `scimba.xp.size` ;
- `.std()` d'un tableau (n-1 en torch) : `anti_derivative.py` (2) ->
  `scimba.xp.std` ;
- affectations augmentées sur des tableaux (sur place en torch : erreur sous
  grad, alias possible) : masques `res &=`/`|=` de `meshless_domains/base.py`
  (3), `weight *=` de `transfer/tensor.py`, `result -=` de
  `separated_symplectic_layers.py` (2) -> réaffectation ;
- tranches à pas négatif sur des tableaux (erreur en torch) : `dsgnar.py` (3),
  `optimizers.py` (2) -> `scimba.xp.flip`.

Revus, sans risque : `.size` et `.max(axis)` sur des tableaux numpy
(`preconditioners.py`, `macro_mesh.py`, `flux_aligned_mesh.py`), attributs
`.size` des résidus et des `ParamFunction`, `.split()` des classes scimba
(`scheme_pytree.split`, `split_layer.split`), affectations augmentées sur des
entiers, chaînes, listes, dicts, ensembles, et le `+=` numpy de `losses.py`.

Non couverts par l'outil (types inconnus statiquement) : `.T` en dimension > 2,
`.dot` en 2D, `.transpose(axes)`, `.astype`, `.copy` (tous bruyants en torch :
traités en passe B quand un chemin les rencontre).

## Passe B : le prototype FEM tourne en torch (2026-10-05)

`notes/runs/double_backend_2026-10-05/fem_prototype.py` (Laplacien 2D,
64x64 Q1, 4225 ddl, Dirichlet relevé, CG sans matrice et résolution
assemblée) : **mêmes erreurs qu'en JAX** (L2 2,376e-04, H1 1,417e-02, Linf
4,013e-04 ; sans matrice et assemblée identiques à 1e-16).

| | JAX | torch eager |
|---|---|---|
| sans matrice (CG), second appel | 0,001 s | 0,156 s |
| assemblée, premier appel | 0,254 s (compilation comprise) | 0,162 s |

Corrections rencontrées en chemin :
- **`.size` d'un tableau dans un calcul** (bruyant en torch) : 125
  réécritures `scimba.xp.size(...)` sur une liste explicite de receveurs
  tableaux (dofsl, leaf, rows, indices...), objets scimba exclus (résidus,
  ParamFunction, dispositions `lay`).
- **oubli de la passe A** : `.at[` en début de ligne (chaîne reformatée par
  ruff) non vu par le script textuel ; 21 réécritures par arbre syntaxique.
- **tableaux numpy mêlés aux tenseurs** (constantes de maillage, idiomatique
  en JAX) : torch refuse dans les deux sens (ou rend du numpy en silence). Le
  backend torch enveloppe une fois les opérateurs de `torch.Tensor` pour
  convertir un opérande numpy, et monte `__array_priority__` (écart documenté
  dans `_torch.py`). Les transformations convertissent aussi leurs arguments
  numpy (JAX le fait implicitement).
- **formes en entiers numpy** refusées par torch : `_shape` dans
  `_torch_numpy`.
- **moteur d'assemblage rapide** (jaxpr) : `assembly="auto"` prend le chemin
  général quand `scimba.has("jaxpr")` est faux.
- **`ensure_compile_time_eval`** en torch : `torch._C._DisableFuncTorch()`.
  Sans lui, la table de connectivité créée à la première lecture (dans un
  vmap) gardait le niveau de cette transformation, d'où « escaped? » au
  `vjp` par maille suivant.

### Compiler une partie du FEM en torch : essais (2026-10-05)

- `SCIMBA_TORCH_COMPILE=on` partout : erreur interne de torch dès la
  géométrie (multiplication sous `jacfwd` dans un `vmap`, compilés ensemble).
- `SCIMBA_TORCH_COMPILE_ONLY=<noms>` (nouvel outil : compile seulement les
  `scimba.jit` ainsi nommés) sur `assembly_fn`, `linearize_fn`, `jacobian_fn`,
  `assemble` : aucun effet, ces fonctions ne sont pas sur le chemin de
  résolution, ou pas décorées. La seule `scimba.jit` autour de la résolution
  est `run` (la résolution entière, qui contient le `custom_vjp` de la
  différentiation implicite : exécutée sans compilation).
- `run_wrap.py` enveloppe des fonctions internes dans
  `scimba.jit(..., torch_compile=True)` sans toucher au code :
  `element_matrices_and_residual` et `_assembly_scheme_pure` échouent sur des
  expressions dépendant des données (`Max(1, Min(512, u0))`, `Ne(u0, 0)`) :
  le code lit la valeur d'un tenseur pour une taille ou un branchement, ce que
  JAX lit comme donnée statique.
- Conclusion provisoire : compiler le FEM en torch demande une passe dédiée
  (chaque lecture de valeur venant d'une donnée statique côté torch aussi).
  Le FEM torch tourne en eager, correct, ~150× plus lent que JAX compilé sur
  la résolution sans matrice.

### Compilation FEM en torch : où ça bloque (2026-10-05, enquête non conclue)

- Sondes (`probe_compile_constants.py` et variantes) : `torch.compile` **lit**
  pendant la trace les constantes capturées (table numpy, tenseur capturé ou
  créé dans la fonction, attribut d'objet passé en argument ou reconstruit
  depuis des données statiques façon `aux_data`) et pose une garde dessus,
  comme JAX avec ses constantes concrètes. La règle « numpy reste numpy »
  n'est donc pas en cause.
- Sur le vrai schéma : compiler une fonction qui lit
  `scheme.variables_list[0].mesh.n_cells_total` marche ; même après
  `_split_dofs`, `_lift_dirichlet`, `_pre_computed`. Mais compiler
  `_assembly_scheme_pure` entier échoue : `int(np.prod(self.n_cells))`
  (`mesh.py:496`, appelé depuis `_general_volume_rows_eq`) y devient un
  symbole non lié. En eager, `n_cells` est numpy à chaque lecture (vérifié).
  Le contexte qui rend ce numpy opaque n'est pas isolé ; `trace_numpy=False`
  n'aide pas.
- La passe d'inspection proposée (repérer en eager les feuilles tenseurs lues
  comme valeurs, les passer en constantes) ne vise pas ce cas : la valeur lue
  ici est déjà un numpy statique.

### Cause trouvée : dynamo trace numpy au lieu de l'exécuter (2026-10-05)

- `comptime` dans `Mesh.n_cells_total` : dynamo voit `self.n_cells` comme une
  `NumpyNdarrayVariable` (numpy adossé à un tenseur), source = la structure
  d'arbre capturée par `scimba.jit` (`spec._node[...]['unmarked_static']
  ['n_cells'].array`). `int(np.prod(n_cells))` y est un entier inconnu.
- `probe_dynamo_numpy.py` (entier qui doit être concret : `range(n)`) : **même
  une table numpy capturée** donne un entier inconnu (`trace_numpy=True`) ou
  une erreur (`False`) ; un tenseur capturé aussi. Les sondes précédentes
  passaient parce qu'un découpage tolère un entier inconnu ; une taille de
  `vmap`/`arange`, non.
- Différence de conception de fond : **JAX exécute numpy en Python pendant la
  trace (valeurs concrètes) ; dynamo trace numpy dans le graphe.** scimba
  calcule ses tailles en numpy sur les données statiques partout (maillages,
  bases, ddl) : le problème touche tous les chemins.
- `trace_numpy=False` ne suffit pas : l'indexation d'un tenseur par une table
  numpy et l'arithmétique tenseur/numpy échouent alors dans dynamo (une
  méthode `torch.Tensor` remplacée n'est pas consultée par dynamo).
  Réglage retiré.
- Remède mesuré (`probe_assume_constant.py`) :
  `torch.compiler.assume_constant_result` sur une **méthode sans argument
  tableau** (qui lit elle-même ses données statiques) : dynamo l'exécute en
  Python et garde la valeur. Sur une fonction qui reçoit le tableau numpy en
  argument : échec (dynamo a déjà converti l'argument).
- Piste : un décorateur du chapeau, `scimba.static_value` (identité en JAX,
  `assume_constant_result` en torch), sur les accesseurs qui calculent des
  tailles depuis les données statiques (`n_cells_total`...), et ramener les
  calculs de tailles faits en ligne vers de tels accesseurs.

### Compiler le résidu FEM en torch : la famille « numpy statique » traitée (2026-10-05)

Outil : `compile_residual.sh` / `compile_residual.py` (compile
`_assembly_scheme_pure` en mode strict ; montre où naît l'entier inconnu).

Remèdes, identiques sous JAX (1896 tests linear_approximation /
physical_models / utils / common passent ; prototype FEM inchangé) :
- `scimba.static_value` (méthode sans argument tableau, valeur tirée des
  données statiques) : en torch, `ScimbaPytree` l'évalue en aplatissant
  l'objet réel (hors compilation), la range dans l'`aux_data` en entiers
  Python, et l'objet reconstruit la relit ; dans la compilation, le cache est
  retransmis à chaque reconstruction. `assume_constant_result` ne marche pas
  ici : les objets reconstruits dans un `scimba.jit` ne sont pas réels pour
  dynamo. Posé sur `Mesh.n_cells_total` et sur un nouvel accesseur
  `Mesh.n_cells_static` (tuple d'entiers Python) qui remplace `self.n_cells`
  partout où il sert de forme ou d'entier dans `mesh.py`.
- `scimba.constant_function` (fonction d'arguments statiques, résultat
  constant) = `assume_constant_result` en torch : coefficients de Lagrange
  (`_lagrange_monomial_coeffs`, `_lagrange_nodes_weights`) ; à placer SOUS
  `lru_cache` (dynamo déroule l'enveloppe du cache).
- `scimba.context_var` : `ContextVar` en JAX, pile Python en torch (dynamo ne
  trace pas `ContextVar.set`) ; les 4 contextes de `abstract_weak_form.py`.
- `ensure_compile_time_eval` torch : sans effet pendant la compilation.

Blocage suivant, d'une autre nature : erreur interne de torch
(`InferenceMode::is_enabled() && self.is_inference() INTERNAL ASSERT
FAILED`) sur un `autograd.grad(create_graph=True)` sous plusieurs `vmap`
(gradient des fonctions de base dans la cellule), pendant la trace. Même
classe de bug que la compilation « tout activé » sur la géométrie.

Isolé (`probe_nested_numpy_constants.py`) : `vmap(vmap(grad))` compile en
`torch.func` comme à travers le chapeau ; il plante dès qu'une **constante
numpy est convertie en tenseur pendant la trace** (`tenseur * numpy` ou
`scimba.xp.asarray(numpy)`) : « Guard failed on the same frame it was
created. This is a bug ». Avec des constantes créées par torch
(`scimba.xp.full`, flottant Python) : OK. Le FEM mêle partout des tables
numpy statiques aux tenseurs : c'est très probablement la cause de l'erreur
interne du résidu. Deux faces d'un même problème : dynamo gère mal les
constantes numpy dans le code tracé, comme tailles (réglé) et comme valeurs.

### Le résidu FEM compile en torch (2026-10-05)

Deux dernières causes, isolées par sondes :
- **mode avant sur mode arrière non pris en charge par `torch.compile` 2.14**
  (`probe_fwd_rev.py` : `vmap(jacfwd(vmap(grad)))` échoue en `torch.func`
  pur ; « Nested forward mode AD is not supported » ; `jacrev(vmap(grad))`
  passe). L'assemblage par maille fait un `jacfwd` sur les coefficients de
  test autour de formes faibles à gradients. Remède : en torch, pendant une
  compilation, `scimba.jacfwd` calcule la même Jacobienne par `jacrev`.
- tables numpy converties en tenseurs pendant la trace : supprimées
  (`_HashableArray.tensor` créé à la construction en torch, lu pendant la
  compilation ; `StaticTable.device` idem ; coefficients de Lagrange en tuples
  de flottants Python dans une `constant_function` : une `constant_function`
  qui rend un tenseur fait échouer Inductor, « already in seen_sources »).

Mesure (`bench_fem_residual.py`, 64x64 Q1, 4225 ddl, CPU) :

| | eager | compilé | compilation |
|---|---|---|---|
| JAX | 13,2 ms | 0,38 ms | 0,2 s |
| torch | 26,5 ms | 6,3 ms (x4,2) | 4,3 s |

Écart compilé/eager torch 1,7e-18. Torch compilé reste ~17x plus lent que JAX
compilé et compile ~20x plus lentement.

Règle d'écriture qui en sort, pour le code commun : une taille tirée des
données statiques passe par un accesseur `scimba.static_value` ; une table
numpy précalculée, par une `scimba.constant_function` (résultat en types
Python). Sans effet sous JAX.

### Résolution FEM complète compilée en torch (2026-10-05, essai)

Profil torch eager : 70 % de la résolution dans `element_matrices_and_residual`
(blocs de la linéarisation), le reste dans le résidu ; le CG (blocs stockés)
est négligeable. Ces deux fonctions enveloppées par `scimba.jit(...,
torch_compile=True)` (sans toucher au code : `bench_fem_solve.py`), après un
dernier remède (`scimba.lax.map` sans état porté = boucle Python sous
compilation) :

| 64x64 Q1, même schéma réutilisé | premier appel | régime |
|---|---|---|
| JAX | 0,24-0,32 s | 0,9 ms |
| torch eager | 0,16-0,18 s | 159 ms |
| torch compilé | 23-28 s | 28,5-29 ms (x5,5 sur l'eager) |

- Mêmes erreurs dans les trois cas.
- **Un schéma neuf à chaque résolution recompile tout** : JAX ~250 ms, torch
  compilé ~24 s (la structure d'arbre change : fonctions locales comme la
  `lambda` de la base, comparées par identité). À regarder pour les deux
  backends.
- Pas encore permanent : il faudrait un `scimba.jit` actif en torch seulement
  (en JAX ces fonctions restent volontairement non jittées).

### Résolution FEM compilée en torch : le profileur (2026-10-06)

Conseils de perf reçus (fallback vmap, scatter, threads, `reduce-overhead`,
synchro), vérifiés un par un sur la résolution FEM 64×64 Q1 compilée
(`bench_fem_solve.py`, même schéma réutilisé) :
- aucun avertissement de fallback vmap ;
- aucune recompilation ni rupture de graphe (`TORCH_LOGS="recompiles,graph_breaks"`) ;
- threads : 6 sur 12 cœurs (les 6 performants), correct ;
- `reduce-overhead`, synchro CUDA, `inference_mode` : sans objet (CPU,
  gradients `torch.func` nécessaires) ;
- `decompose_mem_bound_mm=True` d'Inductor : 28,8 → 30,1 ms, rien.

`torch.profiler` avec `record_shapes=True` a désigné deux choses que la
compilation laissait hors des noyaux fusionnés :

1. **`aten::mm` à 58 %, formes `[N, 2] @ [2, 2]`** : `_lagrange_1d_dot`
   (monômes × coefficients), la forme par défaut sur CPU, choisie pour XLA.
   Inductor la laisse en `mm` externe. La forme `"axpy"` (déjà codée) fusionne.
   `default_lagrange_form()` rend désormais `"axpy"` en torch (BACKEND
   DIFFERENCE). Au passage, `axpy` et `product` lisaient la table numpy pendant
   la trace (même piège que `dot`) : passées par des tuples de flottants.

   | forme   | torch compilé | torch eager | JAX    |
   |---------|---------------|-------------|--------|
   | dot     | 28,7 ms       | 154,9 ms    | 0,7 ms |
   | axpy    | 10,6 ms       | 149,6 ms    | 0,8 ms |
   | product | 11,3 ms       |             |        |

2. **`linalg_lu_factor_ex` sur `[4096, 9, 2, 2]`** : `det` de la Jacobienne
   géométrique, que torch calcule par LU + prod + signe + fmod (23 % une fois
   le point 1 réglé). `scimba.xp.linalg.det`/`inv` torch écrivent maintenant
   2×2 et 3×3 par cofacteurs (BACKEND DIFFERENCE dans `_torch_numpy.py`,
   cas de parité ajoutés dans `test_xp.py`). Plus aucun appel aten hors des
   graphes compilés ; en temps, dans le bruit (8 à 12 ms d'un run à l'autre).

**Ce qui reste (environ 10× JAX) est dans le C++ généré par Inductor**, pas
dans un appel externe. Mesuré : 1 thread → 14,2 ms, 6 threads → 8,3 ms, JAX 1
thread 0,8 ms. Le graphe `element_matrices_and_residual` donne une seule
fonction C++ de ~10 600 lignes : 64 boucles `omp for`, 11 sections
`omp single` (série), 142 tampons intermédiaires matérialisés (20 Mo par
appel, tableaux `[cells, quad, basis]` = 147 456 réels). XLA garde ces
intermédiaires fusionnés. Gagner encore demanderait de changer le CALCUL
(gradients de base analytiques au lieu de l'autodiff, géométrie stockée lue),
ce qui profiterait aussi au torch eager ; pas de réglage Inductor identifié.

Le premier appel varie de 23 à 40 s selon l'état du cache Inductor.

### Résolution FEM compilée en torch : où passent les ~8 ms (2026-10-06, échantillonnage natif)

Instrument : C++ d'Inductor recompilé avec symboles (`TORCHINDUCTOR_DEBUG_SYMBOL=1`),
résolution en boucle, `sample <pid>` (macOS) ; cProfile pour le Python.

- **Inductor fusionne, mais par RECOPIE.** Le graphe des matrices élémentaires
  devient une seule fonction C++ (64 `omp for`, 11 `omp single`). Les refus de
  fusion : ~2 300 « no shared data » (normaux), ~1 000 « Nodes are too far
  away » (seuil codé en dur : 64 positions dans l'ordre du graphe), 224
  « increase peak memory ». Lever les deux heuristiques : 8,9 → 7,7 ms.
  Le vrai défaut est ailleurs : un producteur élément par élément est recopié
  dans la réduction qui le consomme. Le terme source `sin(πx) sin(πy)` est
  réévalué 8 fois par point de quadrature (boucles test × 2), en `std::sin`
  scalaire de la libm (~20 ns), car la boucle de réduction (9 points de
  quadrature, index `i // 2`, `i % 2` de la base tensorisée) n'est pas
  vectorisée. `sin` = ~30 % du calcul des noyaux. La liste « heavy ops » qu'Inductor
  matérialise sur CPU contient `exp`, `log`, `tanh`, pas `sin`/`cos`, et
  ne joue qu'à plusieurs utilisateurs. Baisser `realize_opcount_threshold`
  globalement : pire (7,7 à 8,7 ms contre 6,3).
- **Les threads dorment aux barrières.** ~50 % du temps des threads dans les
  régions OpenMP en `__psynch_cvwait`. `OMP_WAIT_POLICY=active` : 9,5 → 6,3 ms ;
  `KMP_BLOCKTIME=infinite` : 6,9 ms. À fixer avant le chargement de libomp
  (variable d'environnement du processus).
- **~2 ms de Python par résolution hors des noyaux** : notre aplatissement de
  pytree (`tree_flatten` ~50 fois par résolution, `_wrap_static_arrays`,
  `_freeze`/`_flatten` du backend), gardes dynamo. `_static_values`
  reparcourait le MRO à chaque aplatissement : noms mis en cache par classe,
  ~6,4 → ~6,0 ms.
- Noyaux seuls : ~3,9 ms par résolution (2,4 ms matrices élémentaires, 2 × 0,77 ms
  résidu). JAX fait la résolution entière en 0,7 ms.
- Piège de mesure : remplacer le second membre `sin` par un polynôme change
  le nombre d'itérations du CG (le `sin` est un mode propre exact) ; 18 ms
  n'y mesuraient rien.

### Les trois leviers essayés (2026-10-06)

1. **Attente OpenMP : FAIT (b5eb68d6).** Le libomp livré avec torch sur macOS
   a `blocktime = 0` : un thread s'endort dès qu'il attend. `kmp_set_blocktime(10)`
   appelé par le backend torch (API ctypes, donc indépendant de l'ordre des
   imports ; `KMP_BLOCKTIME` de l'utilisateur respecté ; rien sous un autre
   runtime, libgomp sous Linux) : **8,0-8,8 → 5,7 ms**. 1 ms : 6,5 ;
   10 ms : 6,0 ; 200 ms ou attente active permanente : 5,9. 10 ms garde le
   gain sans faire tourner les cœurs au repos.
   ⚠ Piège de mesure rencontré : une variable d'environnement posée dans
   `_torch.py` avant `import torch` ne servait à rien parce que le script de
   mesure importait `torch._inductor.config` avant scimba. D'où l'API.
2. **Barrière contre la recopie de `sin` : ÉCARTÉ.** Identité opaque
   (`torch.library.custom_op` + règles autograd et vmap) autour de `sin`/`cos`
   sous compilation. Isolément elle marche (valeurs, grad, vmap(jacrev) exacts ;
   `sin` devient une boucle vectorisée à part). Dans le FEM : 6,2-6,5 ms contre
   5,7 ; les 18 `std::sin` scalaires restent, la barrière est appelée 72 fois
   par graphe (chaque `sin` retracé sous vmap/jacrev, chacune un clone externe).
3. **Python par appel : mesuré, petit pour notre part.** Enveloppe `scimba.jit`
   torch : 0,19 ms par appel compilé (aplatissement 0,12, hash du TreeDef 0,06,
   égalité 0,01) ; ~0,6 ms par résolution. Le reste hors noyaux est à torch :
   gardes dynamo, enveloppes AOT, ~58 allocations de tampons par appel (les
   `madvise` de l'échantillonnage), opérations eager du Newton et de la
   recherche linéaire. Noyaux : ~3,3 ms par résolution.

Bilan de la séance sur la résolution FEM 64×64 Q1 compilée : 28,7 → 5,7 ms
(Lagrange `axpy` + attente OpenMP). JAX : 0,7 ms.

### À reporter sur `scimba_jax` (indépendant du backend, 2026-10-06)
- `0024b43d` `LocalBasis` (égalité de valeur pour `AnalyticBasis.local_basis`) :
  un schéma reconstruit ne recompile plus (JAX ~250 ms → 16 ms, torch ~25 s → 7 ms).
- `2155fb4f` cache `_MAPS` du plan d'assemblage rapide : reconstruction JAX 16 → 4 ms.
- Reste : migrer les 57 exemples `local_basis=lambda ...` vers `LocalBasis` ;
  mapping affine en `lambda` de `PhysicInformedUnet`.

### Compilation torch : la trace dynamo était de la plomberie de pytree (2026-10-06)

Ventilation du premier appel (FEM 64×64 Q1, `torch._dynamo.utils.compile_times`) :
à froid 40,8 s = trace dynamo 16,9 + AOT/Inductor 23,2 (génération C++ ~7,
clang -O3 ~8,4) ; cache disque d'Inductor chaud 24-28 s = trace dynamo ~17
+ Inductor 1,5-4. Le cache couvre Inductor, jamais la trace.

Ce que dynamo trace : ~52 000 fonctions inlinées (`TORCH_LOGS=+dynamo`, compte
des `INLINING`), l'essentiel de la plomberie de pytree (`_wrap_static_arrays`,
`_unwrap_static_arrays`, `__setattr__` des ScimbaPytree, le pytree de torch,
`_hide`/`_restore`). Compté en eager (même travail, appels instrumentés) : 768
aplatissements/reconstructions de ScimbaPytree pour UN appel de
`element_matrices_and_residual`, dont 528 sous `ParamFunction.__call__` : les
`grad`/`jacfwd` de `gradient("x")` sur `f(model, x, mu)` faisaient traverser
`torch.func` au `model`, non dérivé, aplati et reconstruit à chaque fois.

Remède (BACKEND DIFFERENCE, `_closing_over_others`) : `grad`, `value_and_grad`,
`jacrev`, `jacfwd`, `hessian` et `vmap` (`in_axes=None`) du backend torch
capturent par fermeture les arguments qu'ils ne transforment pas.
- aplatissements : 768 → 0 ; trace dynamo 17,1 → 7,7 s ;
- premier appel cache chaud 24-28 → 9,4-12,6 s ;
- régime compilé inchangé (5,6-7,0 ms), torch eager 145 → 115 ms (il aplatissait
  autant) ; erreurs FEM identiques ; PINN+ENG : pertes identiques à la dernière
  décimale, même temps.
- Le seul `vmap` n'avait rien changé (17,1 s) : le schéma ne traversait pas
  les `vmap` en `in_axes=None` sur ce chemin, c'était les dérivées.

### Compilation torch : le corps de `lax.map` tracé une fois par paquet (2026-10-06)

Instrument : enveloppe chronométrée de `InliningInstructionTranslator.inline_call`
(temps inclusif / exclusif par fonction inlinée), plus léger que `TORCH_LOGS=+dynamo`
(journal de plusieurs Go). Après le remède précédent : 20 700 inlinings, 7,2 s ;
`cell_blocks` / `_assembly_local_volume_cell_pure` inlinés 8-9 fois : le
`lax.map` sans état de `_chunked_map` était, sous compilation, une boucle Python
déroulée, donc le même corps tracé une fois par paquet de mailles (~5,3 s).

- `torch._higher_order_ops.map` : refusé (`UncapturedHigherOrderOpError`, il
  exige une capture complète, incompatible avec nos transformations).
- `vmap` sur l'axe des paquets (même résultat, sans état porté) : retenu.
  Trace 7,3 → 2,5 s, Inductor à froid 22 → 13 s (graphe 8× plus petit),
  régime compilé 5,7-7,0 → 4,2-4,4 ms. Coût : l'économie de mémoire du
  découpage est perdue dans une fonction compilée.

Script FEM complet (64×64 Q1), torch compilé : cache Inductor rempli
30,2 → 14,7 → **6,7-9,8 s** ; cache vide ~41 → 36,7 → **22,1 s**.

### L'écart 6,7 / 9,8 s « cache rempli » : l'en-tête précompilé (2026-10-06)

Hypothèse d'un échec du cache FX réfutée : compteurs `fxgraph_cache_hit: 2`,
`autograd_cache_hit: 2` à chaque run. Mais `compile_file` 3,2 s à chaque run,
cache plein. `subprocess` intercepté : un seul clang, sur
`/tmp/.../header.hpp` : `_precompile_header` (codecache.py) PRÉTRAITE tout
l'en-tête de torch pour hacher son contenu avant de chercher l'en-tête
précompilé dans son cache, à chaque processus (le cache n'est que
`functools.cache`).

`TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0` posé par le backend torch
(variable d'environnement : `torch._inductor.config` coûte 0,6 s à importer,
qu'un processus eager ne doit pas payer ; attribut modifié s'il est déjà
importé ; valeur de l'utilisateur respectée) :
- script FEM complet cache rempli 8,6-8,8 → **5,8 s** (stable sur 3 runs) ;
- cache vide 20,7 → 25,9 s (chaque noyau relit les en-têtes), payé une fois ;
- changer ce réglage change la clé des noyaux : un run de reconstruction (17 s).

### Mode de compilation torch : `off` / `on` / `all` (2026-10-06)

`scimba.set_torch_compile(mode)` ou `SCIMBA_TORCH_COMPILE` (JAX l'ignore) :
- `"off"` (défaut) : rien n'est compilé ;
- `"on"` : les endroits marqués rentables (`@scimba.torch_compile_site` pour une
  fonction que JAX ne jitte pas, ou `jit(..., torch_compile=True)`) ;
  aujourd'hui `EllipticFEscheme._assembly_scheme_pure`,
  `EllipticFEscheme.element_matrices_and_residual` et la version mono-espace ;
- `"all"` : tous les `jit` (expérimentation ; lu quand `jit` est appliqué,
  donc à fixer avant l'import). ⚠ Changement de sens : `on` voulait dire
  « tout » ; les tests qui compilent tout posent maintenant `all`.
Un endroit marqué lit le mode à chaque appel. `SCIMBA_TORCH_COMPILE_ONLY`
inchangé. Le lanceur `run_wrap.py` n'est plus nécessaire.

Prototype FEM 64×64 Q1, script complet : torch `off` 2,8 s ; torch `on`
6,3 s (cache rempli, résolution 5 ms) ; JAX 1,9 s. Une taille de maillage
plus grande : `on` paie dès quelques résolutions (256² : 46,5 ms contre
2 345 ms en eager, ×50 ; 1 Go de pic dans les trois versions).

### En-tête précompilé : on revient au défaut de torch (2026-10-06)

Le réglage `CPP_CACHE_PRECOMPILE_HEADERS=0` (8f6a1e2e) est retiré. Mesuré sur un
pas ENG (102 noyaux C++, un fichier chacun) : à froid, sans en-tête précompilé,
chaque fichier relit les en-têtes de torch : compilation C++ cumulée 270 s
contre 41 s, premier appel 53,5 s contre 37 s. Cache rempli : 19 s dans les
deux cas. Le FEM (2 noyaux) gagnait 3 s par run cache rempli mais perdait 5 s
à froid ; et « à froid » revient à chaque nouvelle taille (formes fixées : une
compilation par nombre de points de collocation ou taille de maillage).

### PINN + ENG compilé en torch : un pas compilé par itération (2026-10-06)

Point de départ (mode `all`, prototype PINN+ENG, 2000+3000 points, MLP 3×20) :
script 161 s (19 min autrefois), dont 151 s de compilation, et le pas ENG
pas compilé du tout : `_scan_train` contient un `scan`, repli eager.
Chronométrage par fonction (enveloppe de `scimba.jit`) : 104,7 s pour
l'échantillonneur (`monte_carlo_box`), pas pour ENG. Pas ENG compilé seul :
139 → 58 ms, identique au bit près ; 102 noyaux C++ (d'où le retour à
l'en-tête précompilé, 8dcf373b).

Chemin torch (compilation active seulement ; JAX et torch `off` inchangés) :
- `scan` d'une itération accepté sous compilation (backend torch) ;
- `_scan_train`/`_scan_train_persistent` marqués `torch_compile=True` ;
- `_project_chunks` : paquets d'une itération ; points tirés en eager avant
  chaque pas (`_draw_sample`) et passés par `fixed_sample` (l'échantillonneur
  compilé dans le pas : > 25 min) ; gabarit d'espace de l'optimiseur copié
  (mêmes valeurs, autres tableaux : sinon garde d'aliasing et une
  recompilation à la 2e itération) ;
- `_reject_shared_active_leaves` sautée pendant une compilation torch : un
  `id()` y devenait une garde, une recompilation PAR ITÉRATION.

Mesuré (pertes identiques `on`/`off`, tirage à chaque itération) :
50 itérations 26,3 s (`on`) contre 7,6 s (`off`) ; 200 : 36,4 contre 30,6 s.
Pas : 67 ms contre 153 ms ; coût fixe ~23 s (trace 10, Inductor 13) ;
rentable au-delà de ~270 itérations.

### Newton-Krylov-MG FEM non linéaire en torch (2026-10-06)

Cas : la stratégie `newton-mg` de `benchmarks/benchmarks_jax/nonlinear_solvers`
(-div((1+10u²)∇u) = 50 sin sin, CG-FEM Q2, 3 niveaux, Jacobi 0,6, ν=2+2,
relinéarisé à chaque pas, BiCGSTAB, tol 1e-9), réécrit en `scimba.*` :
`notes/runs/double_backend_2026-10-06/newton_mg_compare.py`.

Pour qu'il tourne en torch :
- eager : `torch.Tensor.astype` (backend), rien d'autre ; mêmes comptes et
  même résidu qu'en JAX (9 Newton, 32 Krylov, 3,96e-10 à 16²) ;
- `jit` torch : `static_argnames` passés par position reconnus via la
  signature, comme `jax.jit` (test ajouté) ;
- `Level.constrained` en `@scimba.static_value`, rendu en tuple d'ints (le
  numpy qui le construit était tracé dans le cycle compilé) ;
- `scan` déplié sous compilation jusqu'à `SCAN_UNROLL_MAX = 16` itérations
  (les passes d'un lisseur) ;
- `_newton_step` reste eager en torch (la relinéarisation reconstruit le
  multigrille : dynamo bute sur des fabriques de fonctions, `super()` de
  méthode de classe) ; le V-cycle est un appel compilé à part,
  `_apply_cycle(leaves, r, treedef)`, le multigrille aplati UNE fois par pas
  de Newton (l'aplatir à chaque itération de Krylov : ~5 ms par appel, et
  0,201 s contre 0,160 s sans compiler le cycle).

| une résolution | JAX | torch eager | torch compilé |
|---|---|---|---|
| 16² (1 089 ddl) | 0,020 s | 0,327 s (×16) | 0,116 s (×5,8) |
| 32² (4 225 ddl) | 0,040 s | 0,916 s (×23) | 0,292 s (×7,3) |
| 64² (16 641 ddl) | 0,197 s | 2,765 s (×14) | 0,706 s (×3,6) |

Construction torch compilé ~13 s (JAX 1,4 s). Reste mesuré : ~moitié du temps
torch compilé dans les aplatissements de `ScimbaPytree` (`_is_dynamic_value`
réaplatit chaque champ pour le classer : coût en profondeur), relinéarisation
eager 17 %.

### Backend torch sur GPU (2026-10-06, NON ESSAYÉ sur CUDA)

`SCIMBA_TORCH_DEVICE` = `cpu` (défaut) | `cuda` / `cuda:N` | `auto` ; appliqué
par `torch.set_default_device`, et `_torch_numpy.DEVICE` pour les tableaux
numpy (`torch.from_numpy` ignore le périphérique par défaut ; une variable de
module parce que dynamo ne trace pas `torch.get_default_device()`).
`default_backend()` suit ce choix (il répondait `gpu` dès qu'un GPU existait).
`np.asarray(tenseur GPU)` copie vers l'hôte, comme JAX (patch de
`Tensor.__array__`). MPS (Apple) exclu : pas de float64. Testé seulement le
chemin CPU et le refus de `cuda` sans GPU.

Lanceur : `notes/runs/double_backend_2026-10-06/compare_newton_mg.sh`
(`SCIMBA_TORCH_DEVICE=cuda SIZES="16 32 64 128" bash ...`) ; JAX prend le GPU
seul avec jax[cuda] ; torch.compile sur GPU demande triton.

### Passe A sur les tests (2026-10-06)

`pass_a_codemod.py` appliqué à `tests/test_jax` (219 fichiers sur 225 ;
`tests/test_common/backend` exclu, il compare volontairement les deux
backends). Défauts du script corrigés à la main : `import jax` non remis
quand il était en première ligne et `jax.config` restait (5 fichiers) ; un
`import scimba` local supprimé par la déduplication par indentation ;
`import jax.tree_util` → `import scimba.tree_util` (pas un module) ;
`from jax import random` (non géré). Ajoutés à la couche : `clear_caches`
(le conftest l'appelle tous les 75 tests : 76 erreurs sinon),
`log_compiles(enable)` à la signature de JAX.

Au passage, régression de la journée trouvée par la suite complète :
`Level.constrained` rendu en tuple cassait 9 tests (un tuple comme index
numpy indexe plusieurs AXES : `a[(3, 7)]`). Rétabli en tableau ; le tuple
statique est un accesseur à part, `constrained_static` (modèle
`n_cells` / `n_cells_static`), lu par le cycle.

Suite JAX complète : 3 298 réussis, 3 ignorés, 0 échec (1 min 38 avec xdist).

### Passe B, inventaire sous torch (2026-10-06)

Suite `tests/test_jax` lancée sous `SCIMBA_BACKEND=torch`, répertoire par
répertoire (lanceur dans le scratchpad, rapports junit) : 2 589 réussis au
départ (78 %), **2 950 (89 %)** après les correctifs du jour, tous dans le
backend sauf mention :
- fonctions `xp` manquantes (`array_equal`, `isclose`, `logspace`, `unique`,
  `isinf`, `log2`, `cosh`, `iscomplexobj`, `fft.ifft`) ; `Tensor.copy`,
  `Tensor.astype` ; `clear_caches`, `log_compiles(enable)`, `eval_shape`
  (exécute la fonction) ;
- `x[i]` avec un entier 0-d enveloppé par une transformation (un indice de
  maille capturé par un vjp dans un vmap : torch prenait `.item()`) : 113
  tests DG d'un coup ; `__getitem__` intercepté, chemin rapide sans coût
  mesurable (FEM eager 110 → 114 ms) ;
- tranches à pas négatif (`x[::-1]`) dans la même interception ;
- `linalg.solve(A (Q,n,n), b (n,))` sous vmap : `b` diffusé explicitement ;
- `custom_linear_solve` : dérivées à travers les itérations du solveur (les
  25 tests de la masse consistante passent, gradients compris) ;
- `while_loop` sans `max_iter` sous `vmap` : le `scimba.vmap` englobant
  repasse en boucle Python sur le lot (`_SequentialVmapError`) ;
- tests : `.size` d'un tableau → `scimba.xp.size(...)` (liste d'exclusion des
  objets scimba qui ont un attribut `size`, résidus de `physical_models`
  compris) ; un `.at[...]` sur plusieurs lignes que le script avait raté.

Moteur d'assemblage rapide en torch : exploitable sans jaxpr (couples tous
gardés, motifs par structure de forme), 72 tests sur 104, mais l'ordre 2 est
FAUX (Laplacien de u : écarts O(1)) et la règle `custom_jvp` de la sonde de jet
casse sous jacfwd + vmap. Reste désactivé en torch (`"auto"` → `"general"`).

Familles restantes les plus nombreuses (318 échecs) : moteur rapide (~95),
`IndexError select()` des domaines sans maillage (30), `conv_general_dilated`
(21) et `dct`/`dctn` (19) pour les opérateurs neuronaux, dtype torch donné à
numpy (17), AD avant imbriquée (16), `Thing passed to transform API must be
Tensor` (15), `argmax` sur booléens (11).

Suite de la passe B (même soirée) : `vmap` sur un lot vide (évaluation sur
un élément de zéros, sorties de longueur 0, comme JAX) ; dtypes jamais appelés
comme fonctions (`scimba.xp.float64(x)` → `asarray(x, dtype=...)`) ;
`conv_general_dilated`, `reduce_window` (max, somme), DCT orthonormée de type 2
par matrices, `bitcast_convert_type`, somme `uint32` modulo 2³² ; `xp.dtype`
relit `"torch.float32"` (MG stocke `str(dtype)`) ; `argmax`/`argmin` de
booléens ; `where` à condition entière ; `moveaxis` par `permute` (pas de
règle vmap) ; `intersect1d` ; flottants Python passés aux transformations ;
`linearize` → valeur + `jvp` quand la fonction fait elle-même du mode avant.
Verts sous torch : domains, mapping, neural_operator, ode_approx.
⚠ Trouvé et NON corrigé : condition aux limites non locale, deux résultats
FAUX sous torch (0,646 au lieu de < 5e-4 ; 123 043 au lieu de < 2e-5) :
priorité suivante, avant toute autre famille.

### ⚠ Défaut de torch : dérivée en mode avant de `linalg.solve` sous deux vmap (2026-10-06)

Cause des deux résultats FAUX de la condition aux limites non locale : les
pentes tangentielles des bases sur le bord (`vmap` sur les faces, `vmap` sur
les points, `jacfwd` de la base, qui inverse la maille par Newton avec un
`solve` 2x2). Isolé : `vmap(vmap(jacfwd(q -> solve(A(q, c), b(q, c)))))`, `c`
vectorisé au niveau extérieur, donne des dérivées fausses (erreurs ~1e2 sur un
2x2) pour `torch.linalg.solve` ET `lu_factor` + `lu_solve` ; `inv @ b` et
tout `jacrev` sont exacts. Contournement : `scimba.xp.linalg.solve` résout les
2x2 / 3x3 par cofacteurs (test de parité ajouté). ⚠ Reste exposé : un `solve`
de taille > 3 dérivé en mode avant sous deux vmap. Non signalé en amont.

Update 2026-10-26: the cofactor (adjugate over determinant) form was not
backward stable. On an ill-conditioned matrix `a d - b c` cancels, and its
relative error `eps * cond` scales the whole inverse. Measured on the SW1D
well-balanced benchmark (8 cells, P1 Taylor + additive exact prior, local
mass condition 1.7e9): initial projection error 2e-8 on torch against 9e-13
on JAX; 0.25 on a 3x3 of condition 1e10 (`test_xp.py`). `solve` and `inv`
of 2x2 / 3x3 are now a written-out Gaussian elimination with partial
pivoting (`_small_solve`, pivot by `torch.where`): still elementwise (fuses,
right forward mode under two vmaps), backward stable as jnp's LU. Torch
gives 8.2e-13 on that benchmark. `det` stays by cofactors. ⚠ A stored
explicit inverse (`VariablesDG.factorise_mass("inverse")`, the default of
`TimeDiscreteDGscheme`) is not backward stable on EITHER backend: on a
nearly constant prior it loses 3e-8 on JAX too; JAX's 9e-13 on the
benchmark is the rounding of that one matrix.

### ⚠ `torch.func.linearize` abandonné (2026-10-06)

Trois défauts relevés le même jour : il refuse le mode avant imbriqué, il
trace avec des tenseurs sans stockage (pas de numpy dans la fonction : un
schéma construit dedans casse), et surtout son pliage de constantes a rendu un
jvp NUL sur le résidu d'une méthode des solutions fondamentales (degrés de
liberté tous nuls, sans erreur ; avertissement `const_fold ... get_attr Node
with no underlying reference`). `scimba.linearize` torch = la valeur une fois
puis un `jvp` par produit. Coût à mesurer pendant la passe de performance.
Autres correctifs du lot : un `custom_vjp` dont la règle avant rappelle la
fonction (JAX exécute la primale ; torch bouclait), `scimba.scan_tqdm` (les
boucles en temps appelaient `jax_tqdm`, donc JAX, sous torch), `gmres`,
sauvegarde orbax en feuilles numpy, numpy d'un tenseur à l'intérieur d'un grad
(`tolist`), lectures hors bornes d'indices tracés ramenées (comme JAX).

### ⚠ Règles custom sous `grad` : collision de niveaux functorch (2026-10-06)

Sous `torch.func.grad`, TOUT tenseur créé dans la fonction est enveloppé au
niveau du grad, constantes comprises (`torch.ones(3)`, quadrature, table de
connectivité) ; JAX garde une constante concrète. Une règle `custom_vjp` /
`custom_jvp` tourne avec ce niveau masqué, et le `vmap` ou `jacrev` qu'elle
lance REPREND le même numéro de niveau : la constante capturée passe pour un
tenseur du nouveau niveau. Selon le cas : assert interne « wrapper ==
nullptr » (vmap) ou jacobienne NULLE sans erreur (jacrev). Touchait les
gradients Helmholtz CSL et les projections VariablesFE/DG avec
post-traitement. `unwrap_if_dead` ne voit rien : le niveau masqué est vivant.
Correctif (`_LoweredLevels`) : pendant la règle, des niveaux vmap inactifs
occupent les numéros masqués, donc toute constante masquée lève l'assert ; la
règle est alors relancée sous un `TorchFunctionMode` qui lit ces constantes par
leur valeur (mémorisé par règle). Le mode coûte ~2 µs par appel torch (2,4 →
4,3 s sur un gradient à travers un Krylov s'il était permanent) ; avec la
relance : 2,42 → 2,56 s. Piège dans le piège : `torch.func.vjp` appelle
`autograd.grad` sur des enveloppes de niveaux déjà quittés (niveau -2) ; ne
désenvelopper que les niveaux `0 < l <= niveau d'appel`.

### ⚠ `custom_linear_solve` dérivait les itérations (2026-10-06)

La version torch rendait `solve(matvec, b)` et dérivait à travers les
itérations du Krylov. Faux sans erreur dès que `b = 0` : la boucle s'arrête
avant la première itération, la dérivée est nulle ; or `linear_transpose`
linéarise en zéro, donc `restrict_dual` (P^T) rendait zéro. Remplacé par la
règle implicite de JAX : `x*` hors du graphe, puis `x* + A^-1 (b - A x*)` où la
correction vaut 0 et a pour dérivée le solveur (avant) ou le solveur transposé
(arrière). Une résolution par passe, ce que `matvec` capture est dérivé par le
résidu. `jacrev`/`jacfwd` retombent sur un calcul ligne par ligne quand torch
ne peut pas vmapper la règle (boucle dépendant des données).

État après ces correctifs : hors moteur d'assemblage rapide, plus aucun échec
torch connu (98 restants, tous `fast_assembly*`, `jet_probe` et les deux tests
de `multi_space_block_linearization` qui vérifient le passage par les jets).

### ✅ Moteur d'assemblage rapide sur torch, suite entière verte (2026-10-06, 027d33ad)

La cause de l'ordre 2 faux ET de la sonde de jet qui levait était la même :
torch donne à chaque entrée d'une `autograd.Function` une tangente MATÉRIALISÉE
(des zéros) à chaque niveau. `ctx.set_materialize_grads(False)` donne `None`
à une entrée que le niveau ne perturbe pas : le zéro symbolique de JAX, niveau
par niveau (l'ancienne heuristique « perturbé = niveau le plus interne » était
fausse dès que les entrées vivent à des niveaux différents). Ce correctif a
démasqué quatre écarts :
- `vmap(out_axes=None)` refusé par torch quand la sortie est batchée par un
  vmap EXTÉRIEUR (JAX l'accepte) : axe 0 puis premier élément ;
- `is_tracing` vrai pour toute constante créée sous grad (torch l'enveloppe) :
  le schéma n'était jamais préparé à l'appel, et l'était dans la passe arrière
  (structure de cotangente différente). Désormais : tracé si batché, si
  `requires_grad`, ou si enveloppé à un niveau jvp ;
- les cotangentes de `custom_vjp` reconstruites avec des entiers : le schéma
  ne reconnaissait pas la passe arrière (JAX met des `object()`) ;
- une dérivée par rapport à la géométrie demande au jet une dérivée seconde :
  JAX le découvre en linéarisant (dans le `try` de `_fast_or_general`, repli
  général), torch dans la passe arrière, hors d'atteinte. Torch choisit donc
  l'assemblage général dès que la géométrie a `requires_grad`.
Garde `auto -> general` retirée : blocs ×4,4 (Laplace) et ×3,5 (elliptique)
plus rapides que le général sur torch (Q2 24×24, eager). Une tentative
d'évaluer la règle à blanc à l'appel a été écartée : `requires_grad` mélange
tous les niveaux, la règle interne du jet levait à tort.

Bilan torch sur `tests/test_jax` : 0 échec (3 266 passés, 30 ignorés : JAX
seul par construction).

### Multigrille / FAS plus gros, et premiers leviers de perf (2026-10-07)

Série `notes/runs/double_backend_2026-10-07/mg_fas_compare.py` (problème et
stratégies de `benchmarks_jax/nonlinear_solvers`, Q2, lam = 10). Mêmes
itérations et résidus sur les deux backends. Temps à chaud, AVANT leviers :
Newton-MG FEM 32/64/128 : JAX 0,06/0,15/0,49 s, eager ×6/×5,5/×4,5 ;
FAS FEM : JAX 0,15/0,35/1,28 s, eager ×15/×8/×4,3 ; DG Newton-MG 16/32/64 :
JAX 0,08/0,26/1,21 s, eager ×16/×6,7/×4,8, compilé ×10/×5/×2,5. Le rapport
baisse avec la taille : coût fixe par opération (Python, dispatch).

Profil (cProfile, FAS 64 eager) : 70 % dans la machinerie functorch des
sondes de jet (`custom_jvp` = `autograd.Function` dont torch refabrique la
règle vmap à chaque appel, 1 860 par résolution) et la plomberie d'arbres de
torch ; le calcul (`einsum`) 0,23 s sur 5,6. Compilation (Newton-MG 64) :
8,4 s = 3,7 s de traçage dynamo + 4,4 s Inductor, dont 3,3 s de prétraitement
de l'en-tête précompilé refait À CHAQUE processus, cache plein ou non.

Leviers faits : (A) sondes en autodiff simple (référence affine prise au
point) une fois l'ordre du jet choisi, strictes à la préparation, sous
géométrie tracée et sous compilation (61e55576) : FAS eager 2,19 → 0,88 s
(32), 2,81 → 1,54 (64), 5,51 → 4,37 (128), FAS compilé 64 3,60 → 1,68 ;
(B) `at().add/set` à indices entiers par `index_put` direct (bb978b05) :
DG 32 −12 % ; (C) clé de l'en-tête précompilé mémorisée sur disque
(88140cc3) : premier appel compilé Newton-MG FEM 64 8,0 → 4,75 s, DG 32
7-12 → 3,4-5,6 s. Écartés : cache du proxy `scimba.__getattr__` (3 %, fige
des attributs mutables). Reste (D) : les 3,7 s de traçage dynamo.

### Mode avant torch, NO hybride, physic NO et une recompilation JAX (2026-10-07)

- Le mode avant de torch 2.14 (torch.func ET forward_ad) exécute une opération
  binaire dont un opérande n'a pas de tangente (`x * c`, `x + c`, `x / c`) par
  les références Python `torch._refs` : ~35 appels Python, 50-100 µs par
  opération ; le mode arrière reste en C++. `scimba.jvp` = transposée du vjp
  (deux vjp), `scimba.jacfwd` = cette transposée vmappée sur la base des
  entrées (le coût suit toujours la taille des entrées). Mesuré : chaînes de
  20/80 opérations ×7,5/×10, pente de base 703 → 184 µs ; suite torch plus
  rapide (linear 67 → 56 s, inverse 110 → 78 s) ; DG 64 eager −15 %.
  `custom_linear_solve` passe par `_LinearMap` (vjp = solveur transposé, jvp
  = solveur, dérivables à tout ordre) : le double vjp ne dérive jamais
  d'itérations (7011508f).
- NO hybride : ~12 s/époque en eager contre ~25 ms en JAX (environ 500
  assemblages DG de 30 ms par époque, solveur + adjoint sous dérivation) ;
  le mode avant n'en était qu'une partie (47 → 35 s pour 3 époques). Le levier
  restant est structurel (compiler l'assemblage dans la règle du solveur).
- PhysicNOProjector recompilait tout son pas à CHAQUE `project()` (fermeture
  neuve comme clé de jit), sur JAX comme sur torch : pas au niveau du module,
  projecteur en morceaux (idiome `_scan_train`) ; reprise sur le même
  projecteur 5,87 → 0,12 s (aebc913b). Un NOUVEAU projecteur recompile
  encore (fermetures de pertes neuves), ce qui est légitime entre deux étapes
  d'entraînement différentes.
- Physic NO (FNO à résidu fort), régime établi : données 38 ms (JAX) / 226 ms
  (torch eager), physique 152 / 661 ms. Profil torch : 40 % moteur autograd,
  33 % `switch` sur les 64 sources du registre de champs fonctionnels (sous
  vmap toutes les branches sont évaluées, en JAX aussi mais fusionnées).
  Levier possible (API, à décider) : coefficients de famille en données.

### Coût de compilation torch : ce qui le faisait (2026-10-07, après-midi)

Sur le FNO à résidu fort en mode `all` (étapes données / physique), premier
appel 105 / 136 s le matin → 14,0 / 20,4 s ; régime établi inchangé
(105 / 270 ms par époque, JAX 32 / 118). Quatre causes, mesurées :
- 64 sources en registre de fonctions : `ParametricField` (6b06ae1a), aussi
  ×10 sur la compilation JAX ;
- un `while_loop` (rejet Monte-Carlo, inutile sur une boîte) empêchait le
  cache FX d'Inductor : 157 s de codegen à CHAQUE run (4dbfb0e9) ;
- le traçage dynamo était surtout notre plomberie : ~79 000 fonctions
  inlinées par pas, dont 66 700 à nous (`ScimbaPytree.tree_flatten`,
  `_wrap_static_arrays`…), ~0,8 ms chacune. Cache d'aplatissement relu sous
  `torch.compile` seulement, unflatten par `object.__setattr__` (33200dad) ;
- deux gardes recompilaient au 2e appel : un mémo dans un dict de module
  (gardé sur son contenu) et l'espace/optimiseur passés deux fois (aliasing
  au 1er pas seulement) (a423f642).
Registre de champs : la déduplication par `==` effondrait silencieusement un
lot de `ScimbaPytree` appelables (Geo-FNO 0,57 au lieu de 0,088), clé `id()`
(9a71cfb2). PINN disque : eager 53 → 45 s, compilé 81 → 69 s ; le compilé
reste moins bon qu'eager sur un entraînement aussi court.

### PINN compilé : le site compile enfin entier (2026-10-07, soir)

`_scan_train` retombait en eager (« aliasing ») : le `cond` final de la
recherche de Wolfe rend des tenseurs capturés (`lambda: bracketed`).
`torch.cond` refuse en sortie de branche un tenseur d'entrée ou capturé, un
flottant Python (dynamo) et `None`, et Inductor refuse un entier constant.
`scimba.lax.cond` sous compilation copie les sorties et code `None` par un
tenseur `uint8` vide de forme `(0, 0, 0)`.
Puis deux causes de compilation lente, mesurées (`notes/runs/
double_backend_2026-10-07/pinn_steady.py`, 1er appel puis régime établi) :
- ⚠ défaut torch 2.14 : une entrée 0-d `float64` fait REDÉMARRER toute
  l'analyse dynamo (symbole de valeur créé, inutilisé, spécialisé au
  redémarrage), reproduit en 5 lignes ; `specialize_float` n'y fait rien.
  Les feuilles 0-d entrent en forme `(1,)` et sont remises en `()` dans le
  programme ;
- une feuille 0-d présente deux fois (deux champs nés du même objet) est
  gardée par identité dès qu'on la lit : 2e compilation. Copie à la 2e
  occurrence.
1er appel SS-BFGS 29,0 → 17,9 s, ENG 17,3 → 11,0 s. Régime établi
(ms/époque) : SS-BFGS eager 72 / compilé 22 / JAX 15 ; ENG 144 / 55 / 67.
Exemple disque : SS-BFGS 500 ép. eager 32,5 / compilé 27,8 s (38,9 avant),
ENG 50 ép. 7,4 / 13,4 s (20,3 avant). Reste : AUCUN cache n'est possible
sur ces sites, `while_loop` ET `cond` étant refusés par les caches AOT et FX
de torch 2.14 (toutes les recherches linéaires ont un `while_loop`).

### Assemblage FEM/DG : le site compile enfin (2026-10-07, soir, c86e8811)

Le site `element_matrices_and_residual` retombait TOUJOURS en eager sous
compilation : sous `torch.compile` tout tenseur est tracé, donc les sondes de
jet restaient strictes et leur règle custom forçait le repli. Désormais,
sous compilation, la géométrie est « tracée » ssi elle `requires_grad`. Puis
un compteur de traces (`_FLUX_TRACES`, liste de module incrémentée dans le
code tracé) recompilait à CHAQUE appel (warm 28 → 2963 ms avant correctif).
Solve chaud (`fem_full_run.py`, mêmes solutions à 12 chiffres) : 2D Q1 128²
eager 25 / compilé 7,4 / JAX 1,8 ms ; 2D Q2 64² 17 / 5,3 / 1,9 ; 3D Q1 24³
75 / 20 / 5,0. Multigrille (`mg_fas_compare.py`, warm, mêmes itérations) :
Newton-MG FEM 128² eager 1,86 / compilé 1,12 / JAX 0,49 s ; FAS FEM 128²
4,18 / 2,17 / 1,24 ; Newton-MG DG 64² 3,92 / 2,95 / 1,19. Prix : le froid
(build + 1er solve) passe de ~5 à 14-20 s, une compilation par niveau.

### NO hybride compilé : la chaîne des obstacles (2026-10-07, nuit)

Profil eager (3 époques) : ~400 résidus DG, 240 jacobiennes, 80 adjoints par
époque, ~20 ms de plomberie Python chacun pour 24 ddl ; JAX fait l'époque en
un programme. Pour compiler l'époque, rencontrés dans l'ordre (mode `all`,
strict) :
1. la règle custom de l'adjoint (`_solve_with_implicit_diff`, `custom_vjp`).
   Contournée par une correction de Newton sans règle (`u* - (c - sg(c))`,
   `c = J^-1 F`) : même valeur, même dérivée. Mise de côté (stash) : seule,
   elle coûte +9 % en eager sans rien débloquer ;
2. l'accesseur écrit sur la forme dans le corps du `vmap` : corrigé (copie,
   36f9c218) ;
3. `_cell_context` (`ContextVar` en pile de module) écrit dans le corps du
   `vmap` : interdit par dynamo (« mutating a variable from outside the scope
   of this HOP »), et global PAR CONCEPTION (une forme enveloppante appelle
   la forme intérieure directement) → décision de conception à prendre ;
4. au-delà (expérience en forçant `allow_side_effects_in_hop`) : `while_loop`
   de Newton qui capture des vues (copies), récursion dynamo (limite levée),
   puis une assertion interne d'AOTAutograd (`num_erased_inputs`), le lot
   retombant en `_sequential_map` (Newton sans borne sous `vmap`).
Conclusion : route compilée longue et incertaine, dépend des internes torch.

### Fusion de scimba_jax (2026-10-09)

48 commits de `scimba_jax` (fb07719e..1ab2ebc3) : Jacobienne implicite d dofs/dθ
et ∂F/∂θ local par maille (FEM, DG, collocation), Jacobienne FEM dense par blocs,
démarrage à chaud des espaces Galerkin, MG Maxwell (Nédélec, Hiptmair), correctif
du float `dynamic()` imbriqué, `derham.py` → `basis/`, nettoyages. Le code ajouté
était en `jax`/`jnp` : traduit en `scimba.*` (règles mécaniques + `.at[` →
`scimba.at(x)[`, `.size` → `scimba.xp.size(x)` à la main). 17 fichiers en conflit,
34 blocs ; vraies unions : `scimba_pytree.py` (checkpoint torch + correctif
`dynamic()`), `test_scimba_pytree.py`, imports.

Deux trous du backend torch trouvés par les nouveaux tests, corrigés :
- les produits (`dot`, `vdot`, `matmul`, `tensordot`, `outer`, `cross`) ne
  promouvaient pas deux dtypes de tenseurs (`jnp` le fait ; torch lève « both
  inputs should have same dtype ») : champ complexe contre normale réelle dans
  la forme faible de Maxwell. `_promoted_pair`.
- `scimba.map(..., batch_size=)` appelait `torch.func.vmap` sans `_hide` : une
  feuille `None` ou un tableau numpy dans `xs` (que `jax.lax.map` accepte) levait.

Une limite connue, pas corrigée : le `jacrev` générique d'une résolution Galerkin
(vmap de la règle arrière, une cotangente par DDL) s'arrête dans la sonde de jet
de l'assemblage rapide (`SecondDerivativeError`). Le gradient passe, et la
Jacobienne implicite (le chemin réel) n'en a pas besoin ; le test qui s'en sert
comme oracle est sauté sous torch.

Suites : JAX 3 972 passés (test_jax + test_common), torch 3 303 passés / 32 sautés
(test_jax), 0 échec.

### `ensure_compile_time_eval` under torch: clear the stack, do not disable functorch (2026-10-23)

`torch._C._DisableFuncTorch()` also disabled the `vmap`s opened inside the
block: a stage template of the time schemes (built under
`ensure_compile_time_eval`, this morning's change) computed its mesh geometry
with storage-less batched tensors ("Cannot access storage of
BatchedTensorImpl", 7 tests of `test_time_discrete_fe` and the plasma heat
test). Now `torch._functorch.pyfunctorch.temporarily_clear_interpreter_stack()`:
the transformations in progress are left, the new ones work, the semantics of
`jax.ensure_compile_time_eval`. `tests/test_jax/linear_approximation` under
torch: 121 failures before the day's afternoon work, 110 after, none new
(11 fixed). The remaining ones predate it (fast engine off under torch,
block-structured containers, ...).

### torch is slow on the section x Fourier paths (2026-10-23)

Same results, but `tests/physical_models/test_toroidal_fourier.py` (plasma)
takes 154 s under torch against 19 s under JAX, and the JET Fourier example
reduced to 3 steps runs for more than 10 minutes against 3 s: the eager
functorch execution of the factorised assembly and of the time loop. To
measure and work on in the performance pass (torch.compile of the stage
solve, or of the residual).

Worked on (2026-10-23, night), all eager, measured on the JET stage operator
(section x modes, frozen mode-block preconditioner):

- The time loop's known stages lived on a copy of the space and took the
  cell-by-cell path (both backends; `tensor_assembly._same_space`).
- Factorised rows spelt over a batch of cells (`chunk_rows`): every DFT an
  explicit `(cells x points, nb_b) @ (nb_b, n_qb)` GEMM, only the pointwise
  form mapped. Inside a map, functorch batched each matmul or einsum with an
  unbatched DFT table as `bmm` over the 815 cells (the table expanded per
  cell), and the CPU `bmm` of small matrices loops over the batch: 19 560
  `aten::select` per Jacobian product, most of them in `BmmBackward` (the
  JVP is two vjps). After: `mm` of `[13040, 17] @ [17, 17]`.
- `linearize` built the graph of `u -> J^T u` once and pushes each product
  through it by one backward (it re-ran `fun` in forward mode per product).
- Static fields: their shape cached per function (`eval_shape` RUNS the
  function on torch, at every `get_fields`), their value once per point in
  `_point_flux` (`static_field_memo`; 8 evaluations of the spline-gradient
  tensor per product became 2). -14 % on a product at 9 modes, -3 % at 33.
- Tried and dropped: `searchsorted` by counting comparisons (no vmap rule
  for `torch.searchsorted`, but it was never the fallback that mattered):
  slower, 144 against 114 ms.

Torch / JAX, warm: one JVP at 9 modes 160 -> 111 ms (JAX 12 ms); two
SDIRK2 steps 2.18 -> 0.74 s at 9 modes (JAX 0.06 s), 2.0 s at 33 modes (JAX
0.25 s): from 27-36x to 8-12x. What remains: about 460 operations on one-element
tensors per product (50-60 us each under functorch, the form's constants),
the batched `phi_a` contractions (genuinely per cell), and the two-vjp JVP.
Torch suite: the same 15 failures as before (14 listed above, and
`test_tensor_basis::test_derivative_is_the_product_rule`, which calls JAX on
a torch tensor).

### torch against JAX on Schwarz, FEM, DG and time-discrete (2026-10-24)

Script: `notes/runs/torch_gap_2026-10-24/torch_gap.py` (one process per
backend and mode, `SCIMBA_BACKEND`, `SCIMBA_TORCH_COMPILE`), 11 cases of a
few seconds each. `first`: the first call (compilation included), `warm`:
the minimum of the next five on the same objects; the `check` column (Krylov
counts, `max |u|`, energies) is the same on every backend and mode. CPU,
float64, a 12-core machine shared with other jobs (load 6 to 50 during the
runs): differences under about 20 % are noise; the A/B gains quoted below
were measured in one process, alternating the variants, one torch thread.

Warm (ms), and ratio to JAX's warm:

| case | JAX before | JAX after | torch eager before | after | ratio | torch `on` before | after | ratio |
|---|---|---|---|---|---|---|---|---|
| fem_cg | 4.5 | 4.5 | 28.3 | 30.0 | 6.7 | 23.5 | 25.0 | 5.6 |
| fem_newton_q2 | 5.0 | 5.0 | 42.1 | 42.4 | 8.5 | 37.4 | 41.6 | 8.3 |
| fem_mg_cg | 3.0 | 3.0 | 25.0 | 19.2 | 6.4 | 17.0 | 17.2 | 5.7 |
| schwarz_2lvl | 1.6 | 1.6 | 18.3 | 18.8 | 11.8 | 14.8 | 13.6 | 8.5 |
| schwarz_gdsw | 1.5 | 1.5 | 15.5 | 14.8 | 9.9 | 11.5 | 11.3 | 7.5 |
| schwarz_oras | 5.7 | 5.7 | 77.7 | 71.1 | 12.5 | fails | 39.8 | 7.0 |
| dg_sipg | 5.2 | 5.3 | 52.3 | 56.9 | 10.7 | 49.4 | 43.8 | 8.3 |
| dg_newton_q2 | 3.4 | 3.4 | 48.6 | 50.8 | 14.9 | 44.1 | 59.3 | 17.4 |
| td_fe_heat | 1.0 | 1.0 | 49.2 | 40.4 | 40.4 | fails | 17.3 | 17.3 |
| td_fe_sdirk_schwarz | 3.4 | 3.4 | 334.8 | 214.7 | 63.1 | fails | 169.6 | 49.9 |
| td_dg_heat | 53.9 | 52.4 | 8775.8 | 255.2 | 4.9 | 8168.7 | 261.1 | 5.0 |

First call (s, compilation included):

| case | JAX before | JAX after | torch eager before | after | torch `on` before | after |
|---|---|---|---|---|---|---|
| fem_cg | 0.32 | 0.32 | 0.32 | 0.25 | 4.09 | 3.21 |
| fem_newton_q2 | 0.40 | 0.40 | 0.14 | 0.13 | 4.14 | 4.20 |
| fem_mg_cg | 0.28 | 0.30 | 0.04 | 0.03 | 1.42 | 1.40 |
| schwarz_2lvl | 0.23 | 0.23 | 0.03 | 0.02 | 1.44 | 1.36 |
| schwarz_gdsw | 0.24 | 0.23 | 0.02 | 0.02 | 0.61 | 0.02 |
| schwarz_oras | 0.50 | 0.49 | 0.08 | 0.08 | fails | 10.23 |
| dg_sipg | 0.68 | 0.67 | 0.14 | 0.12 | 0.12 | 0.15 |
| dg_newton_q2 | 0.94 | 0.95 | 0.10 | 0.10 | 0.09 | 0.08 |
| td_fe_heat | 0.24 | 0.26 | 0.06 | 0.04 | fails | 6.35 |
| td_fe_sdirk_schwarz | 0.52 | 0.55 | 0.35 | 0.23 | fails | 7.46 |
| td_dg_heat | 2.34 | 2.82 | 9.78 | 0.30 | 8.36 | 0.31 |

`before`: commit 771873832, `after`: this pass; minimum over three rounds,
before and after alternated case by case (`results.log` next to the script).
The JAX columns run the same programs before and after (the JAX paths are
unchanged); their spread is the machine's. `fails` in mode `on`: a dynamo stop
(7. below); mode `all` on three cases: `fem_cg` compiles whole
(84 s first call, warm as eager), `dg_sipg` too (25 s, no gain),
`td_fe_heat` stops (dynamo `UserError`).

What the cases spend, eager torch (profiles, direct timers):

- the time-discrete DG stage solved by Newton-Krylov without a
  linearisation: every Krylov product re-ran the cell-by-cell JVP of the
  weak form, 27 ms a product (JAX compiled: 0.6 ms). Now
  `GalerkinStage.linearize` (torch only): 8.8 s -> 0.26 s;
- the FEM cell assembly (`_point_tangents`, a vmapped jvp of a jacrev under
  two vmaps): torch takes each jvp as two vjps; the linearisation of a stage
  is about 1 100 aten operations, 3.2 ms of the 4.5 ms in the operations
  themselves (unfused elementwise products on 10^4 to 10^5 elements). What
  is left is fusion, the job of the compiled mode;
- the Krylov loops: 0.15 to 0.25 ms per iteration (gather, batched 4 x 4
  products, scatter, a dozen vector operations) against 0.07 to 0.09 ms for
  XLA's fused loop: most of the 6x to 15x of the static solves.

Changes (eager unless said):

1. Stale precompiled header (`_remember_precompiled_headers`): the header
   file had been written again (10-23) next to a precompiled one of 10-09;
   clang refused every compilation of the machine ("has been modified since
   the precompiled header was built") and Inductor never rebuilds an
   existing target. Every compiled site failed: the 14 `tests/test_common`
   failures listed as "torch compile related", and
   `test_fast_assembly::test_cell_assembly_compiles_whole_and_once_on_torch`.
   A precompiled header older than its header is now removed and rebuilt:
   `tests/test_common` 632 -> 646 passed.
2. `GalerkinStage.linearize` (torch only, see galerkin/NOTES.md): the
   Krylov products of a DG stage through the schemes' blocks. JAX measured
   54 -> 4.2 ms with the same switch (same states to 12 digits): left out,
   it changes JAX's arithmetic; to decide.
3. `jacfwd` (`_jacfwd_by_vjps`): with no more outputs than inputs, the rows
   by the pullback (one backward each) instead of a double backward per
   column. Micro: `jacfwd` of R^2 -> R 0.37 -> 0.28 ms, `jacfwd(jacfwd)`
   1.07 -> 0.53, under `grad` 0.76 -> 0.51 (1 000 points).
   Values equal to 1e-15.
4. FEM `_point_tangents` on torch by `jacfwd(..., has_aux=True)`, the rows
   path of 3.: same blocks to the bit, stage linearisation -18 to -22 %.
5. `linear_transpose` outside any transform by the autograd engine directly
   (`_plain_transpose`): `torch.func.vjp` costs about 140 us of
   bookkeeping per call; `restrict_dual` (Schwarz coarse space, multigrid)
   165 -> about 100 us, bit-identical; Schwarz cases -2 to -10 %.
6. Known fields read off the fast assembly's tables are relaxed probes when
   the trial ones are (`table_point(points, x_q)`): the strict probe's
   custom rule sent the compiled FEM cell assembly of every time loop back to
   eager. `td_fe_heat` in mode `on`, 7. applied: 49.8 -> 16.2 ms.
7. Compiled mode, two dynamo stops in weak forms: a ParamFunction times a
   Python number went through `warnings.catch_warnings`
   (`_to_paramfunc`: numbers now converted directly), and a ParamFunction
   times a tensor is taken by dynamo for a tensor operation (Helmholtz
   `_I_TIMES` now a tuple). In mode `on` the FEM time loops and the ORAS case
   stopped on them (after 6.'s fallback, the next compiled site raised
   `_warnings._filters_mutated`); they now compile: `td_fe_heat` 17 ms,
   ORAS 40 ms.

Tried and dropped: `index_select` for the gathers (faster on `(n, 4, 1)`
rows, 4x slower on `(n, 1)`, shape-dependent); one torch thread (faster on
DG, slower on FEM, -16 % to +24 %); skipping the custom_vjp flatten of a
stage solve outside transforms (0.2 ms of a 7 ms step, cProfile had it 10x
larger: cProfile inflates pytree plumbing, time it directly).

Left, with the diagnosis:

- The static Krylov solves (x6 to x15): unfused elementwise work and
  per-operation cost; the compiled mode only covers the cell assembly today,
  not the Krylov loop.
- The compiled mode pays where the cell assembly dominates (FEM time loop,
  ORAS) and changes little for the static solves, whose time is the Krylov
  loop. DG has no compiled site at all (`element_matrices_and_residual` of
  the DG schemes is not a `torch_compile_site`; adding one needs the DG
  face couplings' numpy index tables kept out of the compiled outputs, not
  tried to the end).
- `GalerkinStage.linearize` on JAX too (54 -> 4.2 ms on `td_dg_heat`):
  a decision, not a torch question.
- Test suites (torch): `tests/test_common` all green (14 failures before,
  the stale header); `tests/test_jax/linear_approximation` 13 failures
  (15 before: `test_fast_assembly` compile and `test_time_discrete_fv`
  compiled step, the stale header); `physical_models/test_rhs_shift` the
  same 3. JAX: 2 648 passed on the same directories.

### JAX 0.11: `jnp.asarray` of a numpy array compiles (2026-10-24)
- `jnp.asarray` / `jnp.array` of a numpy array call `lax.stage`, whose eager
  impl dispatches a `jit(stage)` compiled once per shape and dtype (5 to 20
  ms each). 130 of the 1062 compilations of `test_schwarz.py`; 40 uploads of
  distinct shapes cost 750 ms on a loaded machine, against 2 ms by
  `jax.device_put`.
- The hat's `xp` is now a module copy of `jax.numpy` whose `asarray` and
  `array` upload a plain numpy array by `jax.device_put` when no trace is
  active or constants fold (`ensure_compile_time_eval`, checked: concrete
  there too); any dtype change, `order`, `device` or traced context goes to
  `jnp`. `test_schwarz.py`: 130 -> 14 `jit(stage)`.
- ⚠ `device_put` of a numpy array on CPU shares the buffer when it is aligned,
  `may_alias=False` or not (20 of 30 measured): writing to the numpy array
  afterwards changed the JAX one. The upload copies on the host first.
- Remaining eager compilations there are `broadcast_in_dim` (186), `add`,
  `convert_element_type`: set-up code run outside a jit. The Schwarz patch
  scatter (`neumann._scatter_pairs`, ten small programs per call) is one jit.

### A/B against the 10-07 code: no slowdown of the solves (2026-10-24)
The torch_gap table above (x6 to x15 for the static solves) raised the
question of a regression, the full runs of 10-07 having shown x2 to x4.
Same venv (JAX 0.11.2, torch 2.14.1, both installed 10-05), the 10-07 code
(2fa755012, a worktree) and today's alternated case by case on the same
loaded machine (`mg_fas_compare.py`, warm seconds):

| case | JAX old / new | torch eager old / new | torch on old / new | today eager / on vs JAX |
|---|---|---|---|---|
| Newton-MG FEM 64 | 0.22 / 0.26 | 1.55 / 1.56 | 1.28 / 1.24 | x6.0 / x4.8 |
| Newton-MG FEM 128 | 0.94 / 0.90 | 4.04 / 3.36 | 3.24 / 2.58 | x3.7 / x2.9 |
| FAS FEM 64 | 0.71 / 0.69 | 4.24 / 4.10 | 4.07 / 1.56 | x5.9 / x2.3 |
| Newton-MG DG 32 | 0.53 / 0.53 | 3.55 / 3.57 | 2.72 / 3.12 | x6.7 / x5.9 |

- Same iterations and residuals. The ratios are those of 10-07: they fall
  with the size (per-operation cost), x2 to x4 on the large cases and in
  compiled mode. torch_gap's cases are small (1.5 to 5 ms warm on JAX).
  The 10-07 absolute JAX times (0.15 s at 64) were on a quiet machine; the
  load (another session at 500 % CPU) inflates both sides alike.
- What did change: the build in mode `on`, 2.15 -> 7.22 s (FEM 64), 3.72 ->
  9.64 s (FEM 128), and the first FAS call 8.5 -> 16.5 s. Dynamo's log: on
  10-07 the compiled site reached while building the hierarchy started
  tracing and never finished (eager fallback); today it traces and compiles
  (3.5 s of dynamo, 1.6 s of Inductor per process). It pays in FAS (warm
  4.07 -> 1.56 s), not in Newton-MG FEM.

### Schwarz, Krylov and FEM time loops: size scan, one compiled Krylov site (2026-10-24)
Goal (user): the torch/JAX ratio of the Schwarz preconditioners, of the
Krylov loops they run in and of the FEM time loops in the range of the
FEM/multigrid solves (x3.7 to x6.7 eager, x2.3 to x5.9 compiled), no number
changed, JAX not slowed. Script: `notes/runs/torch_gap_2026-10-24/size_scan.py`
(torch_gap's cases at their size and 2 to 4 times larger), logs in
`size_scan.log`. Before: c19ef1104; after: this pass. One process per
backend and mode, before and after alternated mode by mode, minimum over
three rounds.

Measured with ONE thread on both backends (`OMP_NUM_THREADS=1`, XLA's
Eigen pool off). With torch's six OpenMP threads, on a machine that other
sessions load (load 10 to 150 today), the small operations of these cases
wait on descheduled threads: the same eager solve took 16 to 99 ms from one
run to the next (schwarz 32^2), 248 against 39 ms (CG 64^2). The one-thread
numbers are stable to about 10 %; JAX's are the quiet machine's (two-level
32^2: 1.5 ms, the 1.6 ms of the first table above).

Warm (ms), ratio torch / JAX:

| case | JAX | eager before | after | ratio | `on` before | after | ratio |
|---|---|---|---|---|---|---|---|
| two-level 32^2, 4^2 | 1.5 | 15.1 | 14.6 | 9.8 | 12.5 | 5.9 | 4.0 |
| two-level 64^2, 8^2 | 4.4 | 24.8 | 22.9 | 5.2 | 19.1 | 16.8 | 3.8 |
| two-level 128^2, 16^2 | 17.1 | 65.7 | 60.8 | 3.6 | 50.0 | 54.6 | 3.2 |
| GDSW 32^2 | 1.5 | 12.9 | 12.4 | 8.1 | 10.4 | 5.3 | 3.4 |
| GDSW 64^2 | 5.0 | 26.8 | 24.9 | 5.0 | 21.4 | 16.6 | 3.4 |
| GDSW 128^2 | 22.7 | 81.7 | 76.4 | 3.4 | 63.4 | 61.8 | 2.7 |
| ORAS k = 20, 4^2 | 5.2 | 76.8 | 58.2 | 11.2 | 43.6 | 17.1 | 3.3 |
| ORAS k = 40, 8^2 | 35.0 | 545 | 276 | 7.9 | 498 | 143 | 4.1 |
| ORAS k = 80, 8^2 | 302 | 4251 | 1606 | 5.3 | 3940 | 1116 | 3.7 |
| heat 32^2, 5 steps | 1.0 | 34.2 | 31.3 | 30.7 | 16.1 | 12.4 | 12.2 |
| heat 64^2 | 4.2 | 82.2 | 78.9 | 18.9 | 38.5 | 25.5 | 6.1 |
| heat 128^2 | 32.6 | 304 | 302 | 9.3 | 148 | 99.5 | 3.1 |
| SDIRK3 + Schwarz 16^2 | 3.3 | 179 | 166 | 49.9 | 133 | 51.9 | 15.6 |
| SDIRK3 + Schwarz 32^2 | 10.0 | 217 | 197 | 19.8 | 148 | 83.2 | 8.4 |
| SDIRK3 + Schwarz 64^2, 8^2 | 37.8 | 413 | 350 | 9.2 | 241 | 214 | 5.7 |
| CG 64^2 (FEM reference) | 4.3 | 30.6 | 29.8 | 6.9 | 25.3 | 9.6 | 2.2 |
| CG 128^2 | 37.8 | 135 | 129 | 3.4 | 119 | 55.9 | 1.5 |

First call (s, compilation included; mode `on` with inductor's disk cache
warm):

| case | JAX | eager before / after | `on` before / after |
|---|---|---|---|
| two-level 32^2 / 64^2 / 128^2 | 0.22 / 0.20 / 0.24 | 0.02 / 0.02 / 0.07 | 1.15 / 1.14 / 1.19 -> 2.90 / 2.73 / 2.60 |
| GDSW 32^2 / 64^2 / 128^2 | 0.18 / 0.19 / 0.23 | 0.01 / 0.03 / 0.08 | 0.01 / 0.02 / 0.07 -> 1.40 / 1.05 / 1.09 |
| ORAS k = 20 / 40 / 80 | 0.48 / 0.56 / 0.86 | 0.08 / 0.59 / 4.25 -> 0.06 / 0.28 / 1.62 | 8.70 / 9.26 / 13.0 -> 9.97 / 9.88 / 11.1 |
| heat 32^2 / 64^2 / 128^2 | 0.21 / 0.21 / 0.29 | 0.04 / 0.09 / 0.34 | 2.97 / 2.67 / 2.78 -> 3.68 / 3.25 / 3.27 |
| SDIRK3 + Schwarz 16^2 / 32^2 / 64^2 | 0.49 / 0.41 / 0.47 | 0.17 / 0.22 / 0.39 | 6.12 / 5.16 / 5.42 -> 10.4 / 9.76 / 10.1 |
| CG 64^2 / 128^2 | 0.12 / 0.18 | 0.04 / 0.14 | 1.48 / 1.25 -> 2.35 / 2.42 |

Checks: the same iterations and `max |u|` (10 to 12 digits) before and
after on every backend and mode, JAX results bit-identical, eager torch
results bit-identical but one case (2e-17). One exception, rounding: ORAS
at k = 40 / 80 in mode `on` did 47 / 51 iterations before and 46 / 52 after,
JAX's counts; eager torch does 46 / 51, before and after.

Default threads (two rounds, load 9 to 20, so noisy: JAX itself moves by
up to 40 % between before and after on the same program), after: two-level
32^2 / 64^2 / 128^2 eager x6.9 / x3.8 / x1.9, `on` x1.8 / x1.2 / x0.6; ORAS
x7.3 / x5.0 / x3.2 and x2.1 / x3.2 / x2.5; heat x17 / x10 / x4.9 and x6.6 /
x3.3 / x1.3; SDIRK3 x58 / x21 / x7.8 and x19 / x6.5 / x2.7; CG 64^2 / 128^2
x4.6 / x2.6 and x0.8 / x0.5. Compiled torch with threads beats one-thread
JAX's XLA loop at 128^2.

Changes:

1. The Krylov loop as one compile site (`solvers/newton.py`,
   `krylov_solve` / `_krylov_site`, solvers/NOTES.md): in mode `on`, CG or
   BiCGStab with a frozen Schwarz (`builds_from_operator`) or no
   preconditioner, on assembled FE blocks, is one compiled program (torch's
   `while_loop` operator); inline on JAX. Per iteration 20 to 30 us instead
   of 120 to 145 (plain CG, 32^2), 85 us instead of 570 (two-level
   Schwarz, 16^2); 0.35 to 0.64 ms per call (flatten of the operator, the
   treedef hash, dynamo's guards). `torch_compile_site` takes `jit`'s
   options (`static_argnames`) on both hats. First call +1 to 4 s per
   process (a graph with a `while_loop` is not taken from inductor's FX
   cache).
2. Row-major factors and blocks (`schwarz._device`, `EllipticFEscheme.
   _linearize_scheme` with a new `xp.ascontiguousarray` on both hats):
   torch keeps a numpy view's strides and the assembly's permutations, and
   every batched product copied the whole factor or block array. ORAS eager
   x15 -> x5 to x11.
3. `custom_vjp` on torch runs the function itself when nothing is
   differentiated (no functorch level, no leaf requiring grad, or grad mode
   off), as JAX does outside differentiation: the forward rule's outputs and
   residuals (the whole scheme again) are no longer flattened and saved, and
   with grad off not even the arguments. About 0.3 ms of a 3 ms stage.
   Test: `test_custom_vjp_runs_the_function_outside_differentiation`.
4. `cell_products` takes `math.prod` of the row shape: dynamo turned
   `int(np.prod(...))` into a data-dependent size inside the compiled loop
   (Helmholtz, two components).
5. `GalerkinStage.linearize` on JAX too (user's decision, galerkin/NOTES.md):
   DG heat SIPG Q1, 5 steps, JAX one thread 16^2 / 32^2 / 64^2 50.1 / 250 /
   1160 -> 3.7 / 18.3 / 132 ms, first call 2.4 / 1.9 / 3.1 -> 2.3 / 1.6 /
   2.0 s, peak memory at 64^2 809 -> 818 MB; the same Newton and Krylov
   counts at every step (43, 40, 38, 37, 36 at 16^2; 158 ... 127 at 64^2),
   the final state equal to 12 digits.

Tried and dropped: the cell assembly and the Krylov loop in one site
(warm -25 % on the FE time loops, but the assembly then sits in a
`while_loop` graph that inductor regenerates in every process: first call
+3 s on heat, +17 s on ORAS); inductor's `cpp_wrapper` (no change per
iteration); the time step as one compile site, as the FV loop does (dynamo
stops on `super()._make_assembly_fn()`, an `lru_cache`d classmethod, inside
`solve_pure`; and on the stage solve's `custom_vjp`); `torch.no_grad`
around a time loop with nothing to differentiate (-10 % on SDIRK, within
the noise on heat: needs a new hat API, not done).

Left, with the diagnosis:

- Small time loops: a stage on torch costs the Python of the stage (weak
  form, model, scheme copy, `solve_pure`), the scheme's flatten in the
  `custom_vjp` check, two compiled calls (cell assembly, Krylov loop) of
  0.35 to 0.6 ms fixed cost each; JAX runs the whole scan as one program.
  Hence x12 (heat 32^2) and x16 (SDIRK3 16^2) compiled, x3 to x6 from 64^2
  on. Eager, the cell assembly is per-operation (x31 at heat 32^2, x9 at
  128^2): fusion is the compiled mode's job.
- Eager Schwarz at 32^2 (x8 to x10): per operation; in range from 64^2
  (x5, CG's x6.9 at the same size). The coarse restriction goes through the
  autograd engine (`linear_transpose`, 83 us of a 445 us hybrid
  application at 16^2) and torch's `lu_solve` checks its pivots at every
  call (15 us): an explicit transpose of the tensor-product transfer would
  change torch's rounding and lives in `transfer/`.
- ORAS at k = 80: the batched product, Accelerate's `dgemm` with two
  right-hand sides at 26 GB/s against XLA's 93 GB/s, same bits.
- Compile: mode `on` first calls 1 to 4 s longer (the Krylov site,
  per stage variant in a time loop); SDIRK3 6 -> 10 s.

### Torch crashes and memory on four examples (2026-10-26)

Measured on CPU, macOS 14, torch 2.14.1, with `nice`, 2 threads.

- **Segfault in Accelerate's DGEMM, called by torch's `bmm` / `mm`**
  (`laplacian_2d_disk_patch_attention.py`, and the same pattern in
  `advection_diffusion_1d_basis_conditioned_by_field.py`). Native stack from
  the macOS crash report: `BmmBackward0` -> `bmm` -> `addmm_impl_cpu_` ->
  `cpublas::gemm` -> `DGEMM`, reading 1 byte past the end of a 22.5 MB
  buffer. Traced with a dispatch mode: `bmm((184320, 45, 1), (184320, 1, 16))`,
  the right operand `v.mT` of a contiguous `(b, 16, 1)` column, strides
  `(16, 1, 1)`. torch hands it to DGEMM transposed with `lda = 1` (`k = 1`,
  an outer product); DGEMM reads past its end and faults when the buffer
  ends on a page boundary followed by an unmapped page (large tensors only,
  hence "at the start of the physics stage", with 8 PDEs per batch, and
  never with 2). Reproducer (one process, a guard page after the operand):
  `v = <(2, 16, 1) float64 ending right before a PROT_NONE page>`,
  `torch.bmm(torch.randn(2, 45, 1), v.mT)` -> SIGBUS; the same values with
  `v.mT.clone()` (strides `(16, 16, 1)`) pass. Every batched matrix-vector
  product differentiated in reverse mode makes that call; 746 such `mm` and
  thousands of such `bmm` in a 20 s run of the conditioned-basis example.
  Workaround in the hat (`_guard_size_one_strides`): the CPU kernels of
  `aten::bmm` / `aten::mm` are replaced by a function that restrides a
  `(.., 1, c)` operand with last stride 1 to row stride `c` (a free view,
  same memory, same bits) and calls torch's `.out` kernels. Cost: about 2 us
  per CPU `mm` / `bmm` (4x4 `mm`: 0.6 -> 2.9 us, instrumented); the
  conditioned-basis run 20.0 -> 20.6 s. Not covered: Inductor's own kernels.
  To report upstream (torch or Apple).
- **torch's `bmm` batching rule copies an operand the vmap does not batch.**
  An einsum lowers to `bmm`; under `vmap`, an operand shared by the batch is
  expanded to the batch size and cloned. The patch decoder of the
  physics-informed attention operator read the patch keys and values
  (`(45, 16, 4, 8)`) once per collocation point: stage 2 of the example
  (8 PDEs, 256 points) above 9 GB on torch, 2.1 GB on JAX. The graph
  kernel message `"poi,pi->po"` stored the 1.1M-pair kernel once per test
  sample on the fine level of `gnn_unet_lopsided_laplacian.py`. Two fixes:
  - the hat's `einsum`, when the operands batched at the innermost level are
    BatchedTensors there and some other operand is not, peels that level
    (`_unwrap_batched`, an explicit index, `_add_batch_dim`): the shared
    operand reaches `bmm` once. Under a grad or jvp wrapper on top it is left
    to torch. Graph U-Net fine evaluation, 4096-cell level: +0.33 GB per
    sample -> +0.06 GB, +0.03 GB with the `segment_sum` change below (JAX
    flat); same errors as JAX to the printed digits;
  - `ContinuousPatchAttention` writes its brackets as one matrix-vector
    product per head, the patch side being the matrix (that also holds under
    the hessian of a residual, where the hat cannot peel): stage 2 above
    9 GB -> 2.4 GB, every printed error and loss equal to JAX's.
- `segment_sum` copied its data to zero the out-of-range ids; they now land
  in an extra segment that is cut off (one copy less per graph layer).
- `bi_material_electrostatic_2d.py` and the magnetostatic examples: ENG
  training is 1.0 GB on torch (400 epochs), 1.3 / 1.5 / 1.0 GB for the three
  magnetostatic scripts (3 epochs), as on JAX. The 12.8 GB came from the
  plot, on both backends: `eval_on_np_tensors` subtracted a right-hand side
  of one value per point, `(n,)`, from a residual `(n, 1)`: an `(n, n)`
  array on the 512^2 grid, and a wrong residual (column `k` of the
  broadcast). Fixed there (`_minus_rhs`): 1.3 GB on both backends.
- The fine evaluation of the graph U-Net stays heavy on both backends at
  the example's sizes: the 1.1M-pair ball and its `(pairs, 16, 16)` kernel
  are 2.3 GB per layer, and the fine finite-element reference (dense LU of
  13505^2, and `locate_pointwise` ranking every cell for every point,
  `(13312, 13312, 4)`) is above 8 GB on JAX as on torch before any network
  runs.

### Loop bodies compiled once on torch (2026-10-26)
Goal (user): the long loops of the torch backend (40 000 steps x 20 Newton
iterations in `examples/examples_jax/ode/nonseparable_hamiltonian_symplectic.py`,
JAX 0.07 ms a step, torch 28 ms eager and 25 ms in mode `on`) without
unrolling (minutes of compilation) and without torch's scan operator
(prototype, failed). `scan`, `fori_loop` and `while_loop` of
`_backends/_torch.py` (`_loop_plan`, `_compiled_iterations`, docstring of
`scan`).

Design:

- Modes `on` and `all` only, outside any compilation and any torch.func
  transform but vmap; mode `off` (default) is unchanged.
- The first two iterations run eagerly: the output structure, and the time
  of a warm iteration (the first one also pays the nested compile sites).
  Then rent or buy: the body compiles when the eager time already spent on
  it (every loop that ran it, `_loop_stats`, first iteration of each loop
  left out: it pays the nested compile sites, and counting it compiled the
  4-step FV loop of `test_time_discrete_fv`) plus that of the iterations
  left reaches `LOOP_COMPILE_SECONDS` (1 s) + `LOOP_COMPILE_STEPS` (800)
  eager iterations. A `while_loop` (length unknown) counts the time spent
  only.
- What compiles: `run(fun, *leaves)`, one template per body key and
  structure, its own code object (`_fresh`), `fullgraph=True`,
  `dynamic=False`. The carry and the scanned slice go in as flat tensors
  (0-d as shape (1,), as `jit` does); the body is an argument, so a fresh
  closure of the same body is a guard hit (dynamo guards the code and the
  closure's contents, tensors by metadata): one graph for four calls with
  new closures and new captured values (test). Outputs leave contiguous:
  a carry coming back with other strides recompiled at the next iteration.
  Python floats of the body are specialized (`specialize_float=True`
  around the loop), as JAX bakes them in.
- Body key (`_loop_key`): the code object, the codes of the functions in
  its closure (three levels) and the types of the other captured values.
  The code alone conflated `_trajectory`'s `lambda carry, _:
  advance(carry)` for every flow: RK4 inherited the symplectic step's time
  and compiled at 200 steps (1.2 s for 0.05 s of loop).
- vmap around the loop: torch cannot call a compiled function from an
  eager `torch.func` transform ("Unsupported functorch tracing attempt").
  The batch axes of every value are moved to the front (broadcast where a
  value is not batched, so the carry keeps one layout), the template vmaps
  the body itself (one `torch.func.vmap` per level, traced by dynamo), and
  is called with the interpreter stack popped; the outputs are re-wrapped
  at the end. A batched tensor in the closure (found by a short walk,
  `_captures_wrapped`) keeps the loop eager: inductor fails on it
  ("Please convert all Tensors to FakeTensors", the Newton `fori_loop` of
  `ParamFunction.inverse`, whose closure holds the batched state).
- grad: under `torch.func.grad` / `jvp` the loop stays eager (as `jit`
  inlines there). Plain autograd (a leaf requiring grad) goes through the
  compiled iterations (AOTAutograd, test). With nothing requiring grad the
  compiled iterations run under `torch.no_grad()`, and `custom_vjp` under
  torch.compile with grad off runs its function (no autograd.Function to
  trace) instead of raising.
- Nested loops and compile sites inside the body run inline (unrolled
  `fori_loop`, `jit` inlined, `while_loop` as torch's operator); a nested
  `scan` of more than 16 iterations stops the compilation (fallback).
- Fallback: any error of the first compiled call (graph break, dynamo
  `Unsupported`, inductor) warns once, marks the body key eager
  (`_loop_failed`, no second attempt) and the loop goes on eagerly from the
  same carry; `SCIMBA_TORCH_STRICT_JIT=1` raises instead.
- `scan_tqdm`: the undecorated body compiles, the bar is updated outside.

Threshold: measured compile costs (torch 2.14.1, two threads): RK4 step
(0.25 ms eager) 1.0 s, symplectic Euler step with its 20 Newton iterations
unrolled (23.5 ms) 19.8 s, Verlet (two Newton solves, 117 ms) 93 s, i.e.
450 to 900 eager iterations plus about a second. Half of the larger ones is
a dynamo restart: a 0-d float64 tensor captured by a `ParamFunction`
constant gets a float symbol, which is later specialized
(`_tensorify_python_scalars`, "Restarting analysis"): 8.3 + 11.6 s and
38 + 55 s. No dynamo option avoids it for a captured tensor (the arguments
avoid it by the (1,) shape).

Measurements (two threads on both backends, `OMP_NUM_THREADS=2`, XLA's
Eigen pool off; one process per variant; first call, then the minimum of
the next runs; scratch copy of the example, 4 initial conditions vmapped):

| case | JAX | torch eager before / after | torch `on` before | torch `on` after: first / warm |
|---|---|---|---|---|
| symplectic Euler, 200 steps | 0.34 ms/step | 23.2 / 23.3 ms/step | 23.2 | 4.7 s / 23.3 ms/step (does not pay) |
| symplectic Euler, 2000 steps | 0.045 | 23.5 / 23.5 | 23.5 (47.0 s) | 20.0 s / 0.61 ms/step (1.22 s) |
| Verlet, 200 steps | 0.46 | 119 | 119 | 22.9 s / 113 (does not pay) |
| Verlet, 2000 steps | 0.067 | 117 (234 s) | 117 | 99.9 s / 3.0 ms/step (6.0 s) |
| RK4, 200 steps | 0.18 | 0.25 / 0.25 | 0.25 | 0.05 s / 0.25 (does not pay) |
| RK4, 2000 steps | 0.018 | 0.25 / 0.27 | 0.25 | 0.51 s / 0.044 ms/step (compiled at the third run) |

The energies (drift, final H of each initial condition) are the same digits
before and after, eager and compiled (`H_end` of Euler at 2000 steps
`0.272064497733829, 0.66567444967062, 1.1194308703786053, 2.0436726727072445`
on every torch variant), JAX equal to 1e-13. The 40 000-step example:
Euler about 16 min eager against about 45 s compiled, Verlet 78 min against
about 4 min.

The time loops of `torch_gap.py` and `size_scan.py` (5 or 10 steps): no
body compiles (the loops do not pay), the warm and first times are the
same before and after within the noise (two rounds, `scanbody` logs:
heat 32^2 / 64^2 / 128^2 `on` 11.5 / 19.4 / 68.6 -> 11.7 / 19.8 / 71.0
ms, SDIRK3 + Schwarz 16^2 / 32^2 / 64^2 49.1 / 66.2 / 133 -> 50.5 / 68.0
/ 135 ms, td_dg_heat 212 -> 209 ms; eager the same), the same `|u|` and energies on every
variant. Heat 32^2 over 2000 steps does pay: the attempt fails in 0.25 s
and warns, the loop stays eager (4.0 s warm before and after; JAX 0.12 s).
The FEM step does not compile: dynamo stops on `super()._make_assembly_fn()`
(a `classmethod` over `lru_cache` in `fast_assembly.py`); past it (tried
in a scratch copy with a dict cache) on a data-dependent size in the cell
assembly's vmap (`_empty_batch` of `_over_points`): the stage scheme is
prepared inside the step, where the cell assembly site, compiled alone,
receives it prepared. Not done: it is FEM work (prepare the stage schemes
before the loop, factories without `lru_cache`), and the stage solve's
`custom_vjp` is now no longer a stop.

Tests: `tests/test_common/backend/test_compiled_loops.py` (compiled scan
against eager and JAX, reverse, fresh closures one graph, under vmap,
fori and while, a nested `fori_loop` in a vmapped scan body, a graph break
falls back once with one warning, autograd and `torch.func.grad` through
it, `scan_tqdm`, one wrapper around two bodies, mode off and short loops
do not compile).

Left:

- Compile time of large bodies (19.8 s and 93 s): half of it the dynamo
  restart above, the rest dynamo's trace of the `ParamFunction` machinery
  with the Newton iterations unrolled (torch's `while_loop` operator has no
  vmap rule, so the Newton loop cannot stay rolled under vmap).
- Compiled warm per step is still 14x (Euler) and 45x (Verlet) JAX's.
- FEM / DG time loops: see above.

### FEM and DG time steps compiled on torch (2026-10-26)
Goal (user): the step of the FEM / DG time loops (`AbstractTimeDiscreteLinearSolver.
solve`, the `lax.scan` of `_make_solve_fn`) compiled once by the loop-body
machinery above, explicit schemes first, then implicit ones, JAX unchanged.
Script: `cases.py` of the session's scratch (size_scan's `heat`, `sdirk`,
`dgheat`, plus `dgrk` = `ExplicitTimeDiscreteDGscheme` RK4 SIPG Q1 heat,
`ferk` = FEM RK4 lumped mass, `ferkm` = FEM RK4 consistent mass, a CG per
stage), two threads on both backends, one process per variant, `nice`.

Stops found and removed:

1. The scheme reached the body through a closure: dynamo traced the real
   object, `int(np.prod(n_cells))` (numpy traced) became a data-dependent
   size and the cell assembly's vmap stopped (`_empty_batch`). The scan body
   is now `functools.partial(_scan_body, scheme, verbose, keep_history)`
   (same function on JAX), and the hat lifts the registered pytrees among a
   partial body's arguments (`_Lifted`, `_compiled_iterations`): flattened
   once per loop, their leaves are tensor inputs of the compiled body
   (row-major strides, so a size-one axis does not recompile), rebuilt
   inside with their static values, as `scimba.jit` takes an argument.
2. `super()._make_assembly_fn()` under `lru_cache`: the factories use
   `scimba_jax.utils.memo.memo`, an unbounded memo dynamo reads (utils/NOTES).
3. DG faces: `int(self.faces_stride[1])` traced as numpy, a data-dependent
   integer: `Mesh.faces_stride_static` (`scimba.static_value`).
4. `ExplicitTimeDiscreteDGscheme`: the per-step residual cache was keyed by
   `id(dofsl_j)`: dynamo guarded on the identity of its input and every step
   compiled again; a list searched with `is` now.
5. DG stage templates built in the first step requested the mesh storage
   inside the loop (`_before_solve` builds them now): the structure changed
   during the first solve, JAX compiled the second solve again (0.46 s, 8^2;
   the JAX warm column below is the second call).
6. **Silent wrong results, torch 2.14.1 dynamo bug**: after a `cond` /
   `while_loop` operator, an attribute written on an object created earlier
   in the compiled function was read back with its old value (dynamo
   restores its side-effect record by installing a copy, while the frame
   keeps the original). The FEM step stores its stage solution
   (`variables.dofsl`) after the Krylov `while_loop`: every compiled step
   returned its input (`|u|` 0.0624 for 0.0543, 8^2, 20 steps).
   `_restore_hop_side_effects_in_place` (hat, at activation) copies the
   restored state into the original record. Minimal reproducer:
   `box = Box(x); out = torch.cond(...); box.b = out; return box.b` under
   `torch.compile(fullgraph=True)` returns the old `box.b`. To report
   upstream; it may also have touched the existing sites that write after a
   `while_loop` (none found).
7. Implicit DG (and any Newton whose loop assembles): torch's `while_loop`
   refuses a body with Python side effects (`_RELAXED[0] += 1` of
   `relaxed_probes`, the context variables of the weak forms). A body that
   does not compile as one graph is retried **in pieces**
   (`_loop_breaks`, `fullgraph=False`): the `while_loop`, `cond` and long
   `scan` met while compiling run by Python (`_python_while`, a
   `torch._dynamo.disable`), the compile sites inside them (the Krylov loop)
   keeping their own programs. Its rent-or-buy cost is
   `LOOP_PIECES_FACTOR` (4) times the whole-graph one, and it goes back to
   eager if its first timed calls are slower than an eager iteration.
   `SCIMBA_TORCH_STRICT_JIT=1` raises at the whole-graph stop.

What compiles now (strict, one graph): explicit DG, explicit FEM (lumped or
with a CG per stage), implicit FEM with `LinearKrylov` (the Krylov loop is a
`while_loop` inside the step's graph), SDIRK3 + frozen two-level Schwarz.
In pieces: implicit DG (Newton-Krylov), FEM with `NewtonKrylov`.

Measurements (s for the whole loop; eager and compiled per step in ms;
`first` = setup + first solve; torch `on` cold = empty Inductor cache,
warm-cache = second process; BASE = 038e5f022):

| case | JAX first / warm | eager / step | BASE `on` warm | `on` warm / step | first, cold cache | first, warm cache | body compile cold / warm cache | break-even steps cold / warm |
|---|---|---|---|---|---|---|---|---|
| dgrk 16^2, 2000 | 2.96 / 0.35 | 25.4 | 54.5 (eager) | 1.60 / 0.80 | 43.9 | 10.1 | 41.9 / 8.1 | 1700 / 330 |
| ferk 32^2, 2000 | 6.28 / 3.11 | 51.8 | 105.7 (eager) | 6.53 / 3.3 | 45.4 | 27.1 | 25.4 / 10.9 | 530 / 230 |
| ferkm 32^2, 1000 | 2.10 / 0.35 | 18.8 | 8.9 | 1.07 / 1.07 | 42.4 | 22.8 | 27.6 / 17.5 | 1560 / 990 |
| heat 32^2, 2000 | 1.73 / 0.12 | 4.85 | 4.5 | 0.81 / 0.40 | 25.9 | 12.4 | 12.5 / 7.8 | 2800 / 1750 |
| heat 64^2, 2000 | 2.25 / 0.39 | 8.9 | 6.3 | 2.72 / 1.36 | 28.7 | 14.6 | 13.1 / 7.9 | 1750 / 1050 |
| heat 128^2, 1000 | 2.99 / 1.03 | 23.8 | 8.5 | 5.52 / 5.5 | 31.8 | 17.6 | 12.8 / 7.7 | 700 / 420 |
| SDIRK3 + Schwarz 16^2, 2000 | 2.22 / 0.22 | 17.5 | 16.3 | 1.39 / 0.69 | 48.1 | 28.9 | 29.2 / 21.6 | 1730 / 1280 |
| SDIRK3 + Schwarz 32^2, 1000 | 2.61 / 0.59 | 22.6 | 9.6 | 2.12 / 2.1 | 49.0 | 29.6 | 29.4 / 21.5 | 1430 / 1050 |
| DG implicit 16^2, 1000 | 3.29 / 0.40 | 37.4 | 38.4 (eager) | 27.3 in pieces | 49.8 (eager) | 43.6 (eager) | about 30 in pieces | about 3000 |

(`body compile` = first solve minus a warm solve; the setup column of the
FEM cases also compiles the cell assembly site of the initial projection,
12.6 s cold, 4 s warm cache, as before.) Short loops (5 steps: heat 32^2,
SDIRK 16^2, DG 16^2) are unchanged (no body compiles): 12 / 51 / 220 ms warm
before and after.

Where the compile time goes (`torch._dynamo.utils.compile_times`, whole
process): dynamo's bytecode tracing 6 to 15 s in every process (no cache
across processes: 6.5 s heat, 14.6 s SDIRK3 with three stages and the
Schwarz traced in one body); Inductor codegen and the C++ compiler 17 to 35
s cold, 1 to 11 s with the disk cache (a graph holding a `while_loop` is
regenerated, not taken from the FX cache: 3.9 s for heat). For one solve the
compile dominates: the rent-or-buy rule (1 s + 800 eager steps) compiles
heat 32^2 at 2000 steps, which the measured warm-cache break-even (1750)
barely justifies, and the cold one (2800) does not: the single run takes
12.4 s warm cache / 25.9 s cold against 10.0 s eager (BASE `on` 13.5 s).
Cheap reductions not found: no dynamo cache across processes in 2.14;
`torch.compiler.save_cache_artifacts` covers what the disk cache already
does. Raising `LOOP_COMPILE_STEPS` to about 2000 would match these bodies
(but over-wait the ODE bodies it was measured on): left as a decision.

A DG implicit body that cannot compile whole pays one failed trace (6 to
11 s, `dgheat:16:1000` first call 43 to 49 s against 38 s eager) before
staying eager under the pieces rule; the failure is remembered for the
process only.

Results: final states equal to rounding between eager and compiled torch
for the explicit cases and the 20-step checks (2e-17 to 2e-16, JAX
included). Over 1000 to 2000 implicit steps with CG to 1e-10 per stage the
`|u|` of torch `on`, torch eager and JAX differ at 1e-9 (CG iteration counts
moving by one near the tolerance), as BASE `on` already did against eager:
the new compiled step gives BASE `on`'s digits (`0.037627913704` at 64^2,
`0.037621310848` at 128^2).

Tests: `tests/test_common/backend/test_compiled_loops.py` (a partial body
lifts its pytree, strict; writes after `cond` kept; a `while_loop` with side
effects compiles in pieces; a graph break compiles in pieces; a body failing
in both modes falls back once), `tests/test_jax/linear_approximation/
test_time_discrete_compiled_loop.py` (explicit DG, explicit FEM, implicit
FEM: one graph under strict, eager's state to 1e-12, no new program on a
second solve; implicit DG in pieces).

Left:
- `fori_loop` / `while_loop` bodies are wrapped in a lambda: a partial body
  given to them is not lifted (only `scan` bodies are).
- The pieces mode: the implicit DG step gains 27 % at 16^2 (Newton loop and
  DG assembly eager); one graph would need the weak forms' context
  variables and `relaxed_probes` without Python state in the Newton body.
- A new scheme instance (new spaces, new template `StaticRef`s) has another
  structure: a new program on both backends, as before.

### Loop compile cost measured per body (2026-10-26)
The rent-or-buy rule of the compiled loop bodies assumed 1 s + 800 eager
iterations of compile cost, tuned on ODE bodies (450 to 900 measured). FEM/DG
time steps cost 300 to 2 800 (`FEM and DG time steps compiled on torch`
above), so a single solve of 1 000 to 2 000 steps was slower compiled than
eager (heat 32^2, 2 000 steps: 12.4 s warm cache, 25.9 s cold, against 10.0 s
eager). User's choice: measure it per body.
- `_loop_compile_cost[key]`: the first call of a new compiled program minus
  one eager iteration, kept for the process; later loops of that body use it.
- Before any measure: `LOOP_COMPILE_STEPS` = 2 000 (the prudent end of the
  measured range), `LOOP_COMPILE_SECONDS` = 1 s, x `LOOP_PIECES_FACTOR` for a
  body compiled in pieces.
- A body already compiled (an entry in `_loop_entries`) always reuses its
  program: no cost left to pay (a new shape recompiles through dynamo's
  guards and the measure is refreshed only for a new program).
- Effect: heat 32^2 over 2 000 steps stays eager (~10 s) instead of paying
  12 to 26 s; the symplectic example (40 000 steps, ~23 ms eager) still
  compiles at once.

## grad a travers `Galerkin.solve_pure` en torch (2026-11-13)

Symptome : `scimba.grad` d'une fonction qui construit un schema et appelle
`solve_pure` (meme avec `NewtonSolver`, meme sous jit) echouait avec
"wrapper == nullptr INTERNAL ASSERT" (functorch).

Cause : sous `torch.func.grad`, tout tenseur cree est enveloppe au niveau du
grad, constantes comprises (tables du maillage du schema). La preparation du
plan d'assemblage rapide tourne sous `ensure_compile_time_eval`, qui vide la
pile des interpreteurs ; le vmap qu'elle pousse (tables par cellule) reprend le
numero de niveau 1, celui de l'enveloppe grad du maillage : functorch prend
l'enveloppe pour un tenseur de ce vmap. Meme mecanisme que `_LoweredLevels`
pour les regles custom.

Correction : `scimba.concrete_value(x)` (identite en JAX, lit le tenseur sous
ses enveloppes grad en torch), appele par `_concrete_copy` de
`fast_assembly.py` sur les feuilles non tracees de la copie concrete du schema.

Aussi : `scimba.xp` torch gagne tan, arctan, arcsin, arccos, sinh, arcsinh,
arccosh, arctanh, log1p, exp2, cbrt, radians, deg2rad, rad2deg, ceil, trunc,
rint, reciprocal, negative, positive, fabs, sinc, signbit et les binaires
logaddexp, hypot, copysign, fmod, add, subtract, multiply, divide,
true_divide, floor_divide, logical_xor. Test : `tests/test_jax/test_xp_namespace.py`
(tous les `xp.<nom>` de `src/` existent sur les deux backends).
