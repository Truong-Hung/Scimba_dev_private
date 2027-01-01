# CLAUDE.md

Consignes projet pour Claude Code sur **scimba** (versions torch et JAX).

> _Une description complète de scimba (architecture, modules, conventions) viendra un jour ici._

## Règle n° 1 : écrire avec scimba, ne pas réécrire scimba

S'applique à tous les dépôts scimba (scimba, scimba-plasma-dev,
scimba-climate-dev, scimba-waves-dev…) et à tout code : scripts, exemples,
tests, benchmarks.

- **Tout s'écrit avec l'infrastructure de scimba** : domaines et mappings,
  maillages, bases, formes faibles et résidus en `ParamFunction`, schémas
  (`EllipticFEscheme`…), solveurs, projecteurs, calcul d'erreurs. Pas de
  boucle de quadrature, d'assemblage de matrices, d'élimination de Dirichlet
  ou de solveur écrits à la main dans un script.
- **Une variante ne change que sa brique.** Comparer une géométrie alignée ou
  une autre base, c'est fournir un autre mapping ou réécrire la base locale ;
  le reste (forme faible, assemblage, conditions aux limites, résolution,
  erreurs) vient de scimba, identique pour toutes les variantes.
- **Si une brique manque**, le dire et proposer de l'ajouter à scimba (avec
  son test) plutôt que de la coder en ligne dans le script.

### Quatre questions avant d'écrire une ligne (ou un brief d'agent) — Franck 2026-11-19

1. **La quantité est-elle déjà un espace d'approximation** (bulk, champ,
   réseau, FE/DG, spline) ? Alors `evaluate` / `evaluate_pointwise` /
   `weights_of` / `projector` / `sample_projector`, rien d'autre.
2. **Un réseau doit-il être ajusté ?** Alors le `Projector` avec un résidu de
   données (`CollocDataResidual`), jamais une boucle optax / L-BFGS /
   `train_pytree` écrite pour l'occasion. Dans le code de la bibliothèque,
   l'aide `nonlinear_approximation.numerical_solvers.sample_fits.project_values`
   l'enveloppe ; dans les exemples, on écrit le `Projector` explicitement
   (Franck 2026-11-30).
3. **Une source de champ ?** Toujours une **fonction** de `x` (`ParamFunction`).
4. **L'intégrateur, le solveur, la couche existe-t-il déjà ?** (`ode_approx`,
   solveurs de `linear_approximation`, `networks`, `neural_operator`.) Le
   chercher avant d'écrire.

Si une réponse est floue : **demander avant d'inventer** une classe, un dépôt
ou une projection. Recopier ces quatre questions dans chaque brief d'agent.

## Langue du code : toujours l'anglais

- **Code, commentaires, docstrings, noms de variables : toujours en anglais**,
  quelle que soit la langue du prompt de l'utilisateur (ce fichier est en
  français, le code ne doit pas l'être).
- **Traduire ce qui traîne, sans partir à sa recherche.** En modifiant un
  fichier, si on tombe sur un commentaire, un docstring ou un nom non anglais
  déjà en place, le traduire à cette occasion. Ne pas aller fouiller d'autres
  fichiers pour en trouver à traduire.

## Style d'écriture : éliminer les tournures typiques des LLM

S'applique à tout texte rédigé : site web, documentation, docstrings,
commentaires dans le code.

- **Aucun tiret cadratin (em-dash, `—`), jamais.** Utiliser une virgule, deux
  points, des parenthèses, ou couper la phrase en deux.
- **Pas d'énumération terminée par une chute** du type « X, Y, Z - et T ».
  Écrire la liste simplement : « X, Y, Z et T ».
- **Pas d'opposition du type « X, pas Y »** (« a tool for scientists, not a
  black box »). Dire ce que la chose est, sans l'opposer à ce qu'elle n'est pas.
- **Formulation factuelle et sobre.** Pas de verbes dramatiques ni de ton
  publicitaire. Par exemple, au lieu de « push simulation toward greater
  accuracy and speed in high dimension », écrire « help high-dimensional
  simulations achieve greater efficiency and accuracy by combining the best of
  both worlds ».

## Infrastructure scimba

- **Utiliser l'infrastructure existante.** Avant de réécrire du code (intégration
  numérique, wrappers, helpers), vérifier d'abord si scimba l'offre déjà :
  `Rk4Flow`, `FlowsApproximationSpace`, `HamiltonianVectorFieldSpace`,
  `Projector`, `DataResidual`, `InteriorResidual`, etc. Les outils scimba sont
  testés et cohérents avec le cadre (paramétrage, pytrees, autodiff). Utiliser
  l'infra plutôt que la réinventer rend le code plus maintenable et évite les
  divergences.

## Interfaces : le plus proches possible d'un module à l'autre

- **Un utilisateur doit trouver la même interface partout.** Ce qui se ressemble
  doit s'écrire pareil, quel que soit le module. Ce n'est pas une règle dure :
  il faut **tendre vers** des interfaces aussi proches que possible, et une
  différence qui **se justifie** (par la nature de la méthode, pas par
  commodité d'implémentation) est acceptable — à condition d'être écrite
  quelque part. Avant d'inventer une API pour
  le FEM/DG, regarder **comment les PINNs le font** et calquer : dictionnaires
  de résidus / de formes faibles indexés par le **label du bord**
  (`physical_residuals[label]`), modèle physique qui porte le problème complet
  (intérieur **et** bord), normale disponible aux termes de bord via le
  `f_type` (`"x_mu"` → `"x_n_mu"`, cf. `model_type_with_normals`).

- **Toute la physique s'écrit en `ParamFunction`.** L'utilisateur compose des
  expressions (`u.gradient("x").dot(v.gradient("x"))`, `(A @ grad_u).dot(n)`),
  il n'écrit pas de boucles de quadrature ni d'indices. Les classes fournies
  (`LaplacianWeakForm`, `Dirichlet`, `Neumann`, `Robin`, `DirichletResidual`…)
  ne sont que des **cas déjà codés** rangés dans `physical_models` ; le cadre
  général reste « l'utilisateur écrit sa forme faible / son résidu ».

- **Gelé par défaut.** Les données d'un modèle (coefficients, `g`, `alpha`) ne
  sont optimisées par personne tant qu'aucun champ ne l'a déclaré. Le problème
  inverse est le cas particulier : c'est à l'utilisateur qui veut apprendre un
  coefficient d'écrire sa propre classe et d'y déclarer le champ `trainable`.
  Ne pas rendre l'infra dynamique « au cas où ».
  ⚠ « Gelé » ne veut PLUS dire « en `aux_data` » : ce sont deux axes distincts
  (voir la section suivante), et l'emplacement ne protège de rien.

## Ce qui s'apprend : `trainable` est une PORTE, pas une peinture

> **En une phrase (Franck, 2026-08-19)** : *tant qu'on est dans le pytree on
> descend et on cherche les `True` ; si un `trainable(x, False)` apparaît, on
> s'arrête dans cette branche.*
>
> Donc **rien à déclarer pour poser un réseau dans une classe** : mesuré, un
> `MLP` non marqué dans un `ScimbaPytree` donne 129 actifs pour 129 poids, la
> géométrie voisine (50 réels) et un `h = 0.5` n'étant jamais ramassés ; deux
> niveaux d'imbrication donnent 258 ; `trainable(bloc, False)` ramène à 129,
> puis à 0.

- **Une feuille est active si, et seulement si, le champ qui la porte l'a
  déclaré** — `Linear.weight = trainable(True)`, `SIRVectorField.beta =
  trainable(True)`. Rien d'autre n'active : ni le type du nœud (un
  `ScimbaModule` n'est pas entraînable parce qu'il est un `ScimbaModule` — il
  peut porter un backbone gelé), ni le fait d'être un `jnp.ndarray`, ni
  l'objet englobant. Le défaut est **gelé**, et c'est celui qui écrit le
  modèle qui sait ce qu'il optimise.

- **La traversée, elle, est libre.** `Rk2Flow.F`, `MLP.layers`,
  `AbstractApproxSpace.models` ne déclarent rien : on passe au travers, et
  chaque `ScimbaPytree` rencontré **re-décide** avec ses propres déclarations.
  Un conteneur nu (liste, tuple, dict) est transparent : il porte la
  déclaration du champ qui le tenait, donc `w = trainable(True)` sur une liste
  de tableaux active toute la liste.

- **`trainable(obj, False)` est une barrière**, et c'est la seule direction où
  l'héritage subsiste : tout le sous-arbre est gelé quoi qu'il déclare, et la
  descente s'arrête. C'est ce qui garde exprimables « j'entraîne le flot *i*,
  je gèle les autres » (`AbstractFlowsApproxSpace.idx_current_flow` le fait
  dans son setter) et « je gèle ce bloc ». Geler est la direction sûre, elle
  reste bon marché.

- **`trainable(obj, True)` ne sélectionne rien.** Asymétrie voulue : la
  direction dangereuse (activer sans l'avoir dit) est rendue impossible.

- **Pourquoi cette règle, mesuré.** La règle précédente peignait un sous-arbre
  entier depuis une marque sur le modèle : tout tableau se trouvant dans un
  réseau devenait un paramètre. C'est ainsi que `PeriodicGSymplecticNet.period`
  — la période spatiale, de la géométrie pure — s'est retrouvée dans la Gram
  d'ENG. Pire : c'est le **même objet** dans le réseau et dans chacune de ses
  couches, et `_split_on_trainable` déduplique les feuilles actives par
  identité — déduplication qui **ne survit pas à un aller-retour pytree**.
  D'où `n_theta` = 1145 hors du jit et 1170 dedans, et
  `add got incompatible shapes (1145, 1145), (1170, 1170)` dans l'assemblage
  de la Gram. Aucun des deux symptômes n'est atteignable une fois qu'un champ
  doit se nommer lui-même.

- **⚠ Il existe un TROISIÈME axe, et il justifie la seule exception connue.**
  Emplacement (`children`/`aux_data`), rôle (`trainable`/gelé) — et **axe de
  lot** : la donnée est-elle la même pour tout le lot, ou un jeu par modèle ?
  C'est `in_axes=None` contre `in_axes=0`. `DataResidual.batchable_args`
  l'exprime aujourd'hui par un choix d'EMPLACEMENT faute de mieux :
  `data_args` en **`numpy`** (donc `aux_data` : partagé, non dupliqué),
  `data_args_dyn` en `jnp` (donc `children` : un jeu par modèle). Ce que
  l'`aux_data` achète là n'est pas « pas de gradient » mais **« pas de
  duplication »** — l'en sortir réplique silencieusement les observations B
  fois. C'est pour ça que des flottants y restent légitimement, et c'est la
  seule chose que l'écriture `np`/`jnp` ne dit pas d'elle-même : le commentaire
  du champ doit le porter.

- **Critère d'acceptation** (plus fort que « le gradient est nul ») :
  `n_theta == somme des champs déclarés`, exactement. Un tableau gelé qui se
  glisse dans les actifs coûte `O(P^3)` dans la Gram **et** est une direction
  de noyau exact — Cholesky `nan`. `n_theta` est déjà instrumenté dans
  `optimizers.py` juste après `ravel_pytree` : le lire avant/après.
  Et, côté stockage : **plus aucun tableau de FLOTTANTS en `aux_data`** (les
  tables d'ENTIERS y restent, c'est de la topologie que du code Python lit).
  Un flottant en `aux_data` est une constante de compilation écrite dans le
  HLO : mesuré 31 212 → 87 180 équations jaxpr et 3,5 → 8,7 s de compilation
  sur un conteneur DG à 5 patchs. Relevé du 2026-08-19 : 13 800 → 1 134 réels
  sur la suite, le reste étant l'exception `batchable_args` ci-dessus et les
  points de collocation (piège documenté plus bas).

- **⚠ L'ÉCRITURE place, les marqueurs ne servent qu'aux cas utiles
  (2026-08-19).** Par défaut, un champ va en `children` s'il porte une feuille
  `jnp`, en `aux_data` sinon. Donc **la façon de dire « constante » est de
  l'ÉCRIRE** — un scalaire Python, une chaîne, un callable, ou un tableau
  **`numpy`** pour une table que du code Python lit ; et la façon de dire
  « une valeur par modèle » est d'écrire `jnp`. C'est ce qui a fait tomber
  191 déclarations : elles ne disaient rien que la valeur ne disait déjà.
  Il reste deux marqueurs, pour ce que l'écriture ne peut pas exprimer :
  - **`dynamic()`** (ex-`learnable()`) force les `children` pour une valeur qui
    n'en porterait pas — un `float` qu'un lot doit faire varier, un conteneur
    vide à la construction. Mesuré : porteur dans 40 cas sur 77.
  - **`static()`** force l'`aux_data` pour un champ qui porte du `jnp` et doit
    quand même être une constante. **Aucun utilisateur dans la bibliothèque
    aujourd'hui** — c'est une issue de secours, et toute utilisation doit dire
    POURQUOI l'écriture ne suffisait pas.

  ⚠ Les deux ne sont pas également dangereux : `dynamic()` pousse vers les
  valeurs d'exécution (direction **bruyante** — si c'est faux,
  `TracerArrayConversionError` le dit tout de suite) ; `static()` pousse vers
  les constantes de compilation (direction **silencieuse** — rien ne lève, on
  paie en HLO). D'où l'asymétrie d'usage, la même que
  `trainable(True)` qui ne sélectionne rien.

- **Le critère pratique n'est pas la taille, c'est le LOT.** Mesuré sur un
  scalaire : en `aux_data`, trois valeurs distinctes = **trois compilations**,
  et `create_batch` (qui empile les FEUILLES) garde la valeur du **premier**
  modèle en jetant les autres, sans rien lever. En `children` : une compilation
  et un vrai lot. Donc la question à se poser sur un champ est **« deux modèles
  d'un même lot peuvent-ils avoir des valeurs différentes ? »** — si oui `jnp`
  (ou `dynamic()` si ce n'est pas un tableau), sinon ne rien écrire. Un poids de
  loss fixé une fois : indifférent.
  ⚠ Corollaire vérifié sur 4 tests : ceux qui affirmaient « aucune feuille
  dynamique » passaient **pour la mauvaise raison** — c'était le marqueur qui
  MASQUAIT les feuilles. Un test de gel s'écrit sur l'axe des rôles
  (`auto_partition(...)` → aucun actif), jamais sur l'emplacement.

- **Entier = topologie = `aux_data` ; flottant = géométrie = `children`.**
  C'est une **convention d'écriture**, pas un renifleur : `_is_dynamic_value`
  ne classe PAS par dtype, et il ne le peut pas. Mesuré en essayant : une clé
  PRNG est un tableau d'entiers (`uint32` / `key<fry>`), les indices tirés par
  un `ModelSampler` aussi — la règle automatique les gèle dans l'`aux_data`,
  le sampler cesse de tirer, **19 rouges** (`test_model_sampler`, les résidus
  batchés, `test_no_projectors`, `funcparam`). Un entier peut être
  légitimement dynamique ; c'est donc au champ de le dire, comme pour
  `trainable` — même forme, même raison.

- **Un tableau qui va en `aux_data` doit être emballé (`_HashableArray`).**
  `ndarray` n'a ni `__hash__` ni `__eq__` booléen, quel que soit son dtype
  (`hash(np.array([1,2,3]))` → `TypeError`), et JAX hashe le treedef à chaque
  dispatch. Les alternatives « sans classe » ont été mesurées sur une table
  5 000 × 4 : tuple de tuples = 32 µs/dispatch, **684 µs** à l'unflatten et
  6× la mémoire ; `bytes` recalculés = 40 µs/dispatch ; le wrapper à hash mis
  en cache = **4 µs** et zéro à l'unflatten. Le tuple est précisément l'ancien
  design que `_mesh_index_arrays` documente avoir fui.

- **Mieux que stocker : ne rien stocker.** Ce qui est une fonction pure de
  quelques scalaires de l'`aux_data` se **recalcule** à l'unflatten plutôt que
  de voyager : `_mesh_index_arrays(dim, n_cells)` rebâtit déjà toutes les
  tables d'indices d'un maillage cartésien (« deliberately NOT cached »), et
  les tables de voisinage du stockage de faces l'ont rejoint. Ordre de
  préférence : (1) recalculable → rien ; (2) donnée d'entrée non recalculable
  (les `cells` d'un maillage non structuré, les indices de nœuds de bord d'un
  schéma FEM) → `aux_data` emballé ; (3) réellement dynamique → `children`.

## Pièges connus (constatés, pas supposés)

> _Section à compléter proprement un jour ; en attendant, chaque point ci-dessous
> a coûté une séance de debug au moins une fois._

- **Un maillage n'est pas un objet dérivable ; son *mapping* l'est.** Ce qui
  s'apprend en géométrie, c'est `mesh.mapping` — un objet que le maillage
  **porte** —, jamais les nœuds, la quadrature ou la géométrie. Donc geler un
  maillage en bloc ne coûte rien, et un paramètre actif qui se trouve être un
  nœud est un **accident**. Constaté (ancien helper `assemblers_static_partition`, remplacé par la règle de
  `auto_partition` de `partition_parameters.py`) : on gelait une
  *liste* de champs (`dofsl`, `connectivity`) au lieu d'une règle, le maillage
  restait atteignable par `variables.trial_basis.mesh`, et le problème inverse
  du disque avait **1578 réels actifs pour un réseau de 337**. L'optimiseur
  déformait le maillage pour passer par les observations : loss à 1e-07, `c`
  resté à sa valeur initiale, et la taille du réseau sans effet. Corollaire de
  méthode : **geler par règle (« tout est donnée sauf ce que l'utilisateur a
  déclaré appris »), jamais par liste** — une liste ne gèle que ce à quoi on a
  pensé.

- **Modèle partagé entre patchs : le pytree ne connaît pas le partage.** Donner
  le *même* objet modèle à N patchs (nécessaire pour qu'ils tiennent dans un
  seul groupe tracé) le fait aplatir N fois : N blocs identiques dans la Gram
  d'ENG, noyau exact, Cholesky en `nan` dès l'époque 0 — ou, côté FEM, un
  `add got incompatible shapes (337, 337), (2022, 2022)`. Le conteneur possède
  **un** modèle (`shared_pde`), le patch le garde lisible en `aux_data`.
  ⚠ Conséquence à connaître : **`schemes[i].pde` est alors une copie figée**.
  Après un entraînement, la lire renvoie le coefficient *initial* sans que rien
  ne lève — lire `container.pde`, qui répond comme un schéma simple.
  ⚠⚠ Et **le partage doit être STRUCTUREL, pas rattrapé après coup.**
  `auto_partition` a longtemps dédupliqué les feuilles actives par `id()` pour
  simuler « un paramètre, N usages ». Cette propriété **n'existe pas sous
  `jit`** : la frontière remplace l'objet partagé par N tracers distincts.
  Mesuré sur 4 patchs partageant un réseau de 129 réels — 129 hors du jit,
  516 dedans — d'où `add got incompatible shapes (1044,), (261,)` au fond de
  l'assemblage de la Gram, sans rien nommer. Le partage d'une feuille
  **active** est donc désormais **refusé** avec un message qui dit quoi faire ;
  le partage d'une feuille **gelée** reste libre et gratuit (une période
  spatiale donnée au réseau et à chacune de ses couches, par exemple).
  ⚠ Corollaire mesuré : `jnp.asarray(a) is a` vaut `True` sur un tableau déjà
  JAX. Des « copies indépendantes » faites par `tree_map(jnp.asarray, net)`
  partagent leurs feuilles — utiliser `jnp.array`.

- **Rendre une classe `ScimbaPytree` expose ses caches privés à la
  classification automatique.** `TimeDiscreteFEscheme` cache
  `EllipticFEscheme._bnd_aux_cache` (un dict qui imbrique des
  `_HashableArray` dans des tuples, déballés par le `tree_unflatten` *privé*
  d'`EllipticFEscheme`, `hi.array`). Une fois `TimeDiscreteFEscheme`
  lui-même rendu `ScimbaPytree` (nécessaire pour passer `self` en argument
  jit — voir `AbstractTimeDiscreteLinearSolver.solve`), son propre
  `tree_flatten`/`tree_unflatten` générique reclassait ce dict, déballait ces
  `_HashableArray` un niveau trop tôt, et `EllipticFEscheme.tree_unflatten`
  recevait un `numpy.ndarray` nu là où il attendait un `_HashableArray` :
  `'numpy.ndarray' object has no attribute 'array'`, sans lien apparent avec
  la vraie cause. Un cache qui appartient au protocole pytree *privé* d'une
  autre classe doit rester un bloc opaque pour la classification générique
  (l'emballer dans un objet qui n'est ni `dict`/`list`/`tuple` ni array
  suffit) — même piège, une couche plus bas, que celui que
  `_wrap_static_arrays` règle déjà pour un pytree *enregistré* imbriqué.
  Corollaire lié : un champ `jnp.ndarray` brut devient enfant dynamique par
  défaut (`_is_dynamic_value`) ; `TimeDiscreteCollocationScheme.
  collocation_points`/`bc_collocation_points` doivent rester `np.ndarray`
  (comme `EllipticCollocationScheme` le fait déjà), sinon le schéma
  elliptique reconstruit à chaque étape reçoit un tracer là où son propre
  `np.asarray(...)` exige une valeur concrète.

- **Un `ScimbaPytree` imbriqué sans feuille tableau retombe sur l'égalité
  par identité, un niveau plus haut — sauf s'il définit lui-même `__eq__`.**
  `_ConstantFactory` (le remplaçant de `lambda _t: value` pour
  `spatial_weak_form_factory`/`dirichlet_factory`) décompose correctement
  `value` quand elle porte des feuilles `jnp.ndarray` — mais un `dirichlet`
  est une fonction Python nue, sans feuille du tout. `_is_dynamic_value`
  répond alors `False` pour le wrapper ENTIER, qui atterrit tel quel (objet,
  pas contenu) dans l'`aux_data` du schéma englobant ; sans `__eq__`/
  `__hash__` explicites, deux wrappers différents comparent par identité
  même quand `value` est **le même objet** dans les deux cas — plus
  restrictif que le `lambda` remplacé, qui au moins ne pouvait pas faire
  pire que cette même comparaison par identité. Constaté en vérifiant sur
  `shallow_water.py` qu'un `flux`/`variables` partagés suffisaient à faire
  compiler une seule fois deux tirages `(z_max, sigma)` différents : le
  treedef différait encore, uniquement à cause de `dirichlet_factory`.
  Corrigé en délégant `__eq__`/`__hash__` à `value` — le même correctif que
  `ButcherTableau` un peu plus haut, appliqué au même symptôme.

- **Pytrees : ne pas écrire de `tree_flatten` à la main.** Déléguer à
  `ScimbaPytree`. Un flatten manuel qui classe les champs *par valeur*
  (« est-ce un tableau ? ») se trompe pendant la passe arrière, où JAX remplace
  les feuilles par des sentinelles `object()` : le champ statique devient
  dynamique et `custom_vjp` casse sur une erreur de structure. C'est la cause du
  bug du mapping appris et de celui des variables DG.

- **Jamais d'exposant sous `vmap`.** `x ** p` avec `p` issu d'un tableau vmapé
  produit des NaN (dérivée de `0 ** 0`). Utiliser des multiplications répétées.
  Bases de Taylor **et** de Lagrange sont concernées.

- **Base de Taylor : repère physique normalisé par `h`** (`(x - x_c) / h`), pas
  brut. Sans la normalisation, le conditionnement se dégrade vite avec l'ordre.

- **Chemins rapides 1D/2D des maillages.** `Mesh` installe
  `_1d_find_cell_index` / `_2d_find_cell_index` à la place de la version
  générale. Ils peuvent diverger d'elle : le 1D ne renvoyait que la maille du
  **premier** point d'un lot. Toute modification là-dedans se teste sur un lot,
  pas sur un point.

- **Dirichlet FEM : par relèvement**, pas par écrasement de lignes — sinon la
  matrice perd sa symétrie et le CG matrix-free est faux dès que `g != 0`.

- **Pénalité SIPG : `h` local.** `SIPGFlux(sigma, h=None)` prend le `h` de
  chaque face (`fields["h_face"]`) ; un `h` global est faux dès que le maillage
  n'est pas uniforme (facteur 39 constaté sous mapping).

- **Optimiseur : ENG par défaut.** Sur les problèmes DG appris (mapping, flux),
  ENG converge là où Adam échoue — et comparer deux cas avec deux optimiseurs
  différents fait perdre des jours.

## Compilation : mesurer avant de supposer (relevé 2026-08-24)

- **La mesurer par SOUSTRACTION (`premier solve − second solve`) ne dit rien
  d'actionnable.** `JAX_LOG_COMPILES=1` la donne **kernel par kernel**, et une
  `logging.Filter` sur `jax._src.interpreters.pxla` qui appelle
  `traceback.extract_stack()` à chaque `Compiling jit(...)` donne la **ligne
  source**. C'est l'instrument ; tout ce qui suit en découle et rien n'aurait
  été trouvé sans lui. (`jax_explain_cache_misses` dit *pourquoi* un cache rate ;
  `jax_dump_ir_modes=eqn_count_pprof` agrège les équations du jaxpr par ligne,
  mais demande `pprof`.)

- **⚠ Tout ce qui atterrit dans l'`aux_data` doit avoir un `__eq__`/`__hash__`
  de VALEUR.** JAX compare l'`aux_data` pour retrouver un exécutable : sans
  égalité de valeur, deux objets construits à l'identique sont différents et
  **aucun exécutable n'est jamais partagé** — ni entre deux niveaux d'une
  hiérarchie, ni entre deux constructions successives. Mesuré : deux conteneurs
  multi-patchs bâtis à l'identique avaient des treedefs différents, à cause de
  `BlockStructuredMesh` et de `SIPGFlux`, et chaque rebuild recompilait tout.
  Le dépôt connaissait déjà la règle et ne l'avait appliquée qu'à `ref_quad`
  (cf. `Mesh.tree_flatten`). Elle vaut pour `MacroMesh`, `BlockStructuredMesh`,
  `AbstractFlux` et tout futur objet statique.
  - la clé se **met en cache** (`_identity_key`) : JAX hache le treedef à chaque
    dispatch ;
  - elle porte **les octets** de la géométrie, pas une signature approchée :
    deux domaines de même topologie et de nœuds différents tracent le même
    graphe avec d'autres constantes, les confondre serait faux et silencieux ;
  - elle porte aussi ce qui **branche à la trace** — `storage` en fait partie,
    puisque l'assemblage teste `stores_faces` pour lire ou recalculer.

- **⚠ Et une fermeture fraîche comme clé de `jit` annule tout le reste.** Une
  `lambda` (ou un `def` local) reconstruit à chaque appel est une fonction
  différente pour JAX. `Level.matvec` est une **propriété** qui refabrique sa
  fermeture à chaque accès : l'opérateur grossier se réassemblait intégralement
  à chaque multigrille (0,95 s CG-FEM, 1,76 s DG par build). Le correctif est
  de passer les MORCEAUX en arguments — la fonction en `static_argnums`
  (mémoïsée par classe, donc d'identité stable), les données en pytree — et non
  de figer la fermeture : elle ferme sur `dofsl_lin`, qu'un FAS met à jour, et
  la garder rendrait un opérateur périmé.
  ⚠⚠ **Les deux moitiés sont nécessaires** : treedef égal ET identité de
  fonction stable. Corriger l'une seule ne gagne rien — mesuré dans les deux
  sens. Ensemble : rebuild identique 1,74 → 1,36 s (CG-FEM), 3,19 → 2,35 s (DG).

- **⚠ L'arithmétique JAX en EAGER se compile opération par opération**, et c'est
  le poste dominant en NOMBRE dans *toutes* les familles du dépôt — PINN ODE
  91/98, PINN 2D 371/391, PINN transport 157/177, VF disque 2065/2165 — et de
  23 % à 64 % du temps de compilation. Les coupables sont toujours du code de
  SETUP hors `jit` : évaluation d'un réseau (`linear.py:__call__`), init des
  poids (un `jax.random.uniform` par couche), `ravel_pytree` d'un optimiseur,
  et tout appelant qui rend du `numpy` (positions de nœuds, `DofMap`,
  localisateurs, tracés). Le remède est celui de la doc JAX : emballer la
  transformation ENTIÈRE dans un `jit` nommé au niveau module. Fait pour les
  mappings (`mapping.mapped_points`) : 51 → 21 compilations, 1,59 → 1,24 s.

- **Un schéma déclare ce qu'il LIT, et rien de plus.** `STORAGE_NEEDS` +
  `request_storage` : les tables d'expansion de `F^-1` ne servent qu'à
  `EllipticDGscheme`, et les faire remplir pour un schéma sans base coûtait
  1,61 s sur 4,00 à la construction d'un conteneur VF, pour des tableaux que
  personne ne consulte.

- **⚠ `lax.scan` hisse la géométrie hors du corps de boucle**, donc une mesure
  « un appel isolé » d'un résidu ne dit PAS ce que coûte un pas de temps :
  mesuré 22 µs/maille contre 0,14 µs/maille/pas, un facteur 150. Ce qui rend
  l'appel isolé représentatif, c'est le stockage — et c'est lui qui compte pour
  un Newton, une Jacobienne ou un pas implicite, qui n'ont pas de `scan` pour
  les sauver.

## Performance : écrire vite du premier coup (bilan des passes 1-6, 2026-11-05/07)

Poisson JET g1 r2 à froid est passé de ~137 s à ~20 s en six passes, à résultats
identiques. Presque chaque gain corrigeait un motif de code qu'on aurait pu éviter
dès l'écriture. Les règles qui suivent servent à ne plus avoir à refaire de passe.

1. **Le coût ne dépend pas du nombre de mailles, de patchs ou de niveaux, sauf par
   la taille des tableaux.** Ni compilations, ni boucles Python, ni appels qui
   croissent avec le raffinement. Une boucle Python par patch, par maille ou par
   pièce, que ce soit au set-up, au résidu ou au calcul d'erreur, est un bug de
   perf. On écrit une famille paramétrique et un seul `vmap` sur toutes les
   mailles, avec des paramètres par maille. On ne groupe que par structure, comme
   `GroupedSchemes`. Mesuré : compilations MG 382-573 → 104-153, erreurs 17-43 s → 1 s.
2. **Séparer la STRUCTURE des VALEURS dès l'écriture.** La structure (motifs COO,
   dissection, DofMap, clusters de continuité, localisateurs) se calcule sur l'hôte
   en `numpy` concret, hors trace. Les valeurs (mapping, assemblage, opérateurs)
   passent par un `jit` nommé au niveau module. Jamais d'arithmétique `jnp` eager
   au set-up (voir la section précédente). Si un objet sert les deux, comme
   `E.apply`, il a une voie concrète : le premier solve est passé de 130
   compilations à 1.
3. **Linéariser et assembler une seule fois, puis partager.** Le solveur, le
   préconditionneur et le niveau fin de la MG lisent les mêmes blocs. Avant toute
   nouvelle assemblée, chercher qui la possède déjà. Une MG qui ré-assemble ce que
   le solve vient d'assembler, c'est le double du coût.
4. **Pytrees : peu de feuilles, `aux_data` hachable et mis en cache.** On a mesuré
   583k aplatissements par solve et un `custom_vjp` à 10,5k feuilles : il faut
   plutôt des tableaux plats concaténés qu'une liste de petits tableaux par patch.
   Les caches sont protégés contre les mutations en place, et leur `get` est
   atomique.
5. **Les tailles viennent d'une règle, jamais d'une constante réglée à un
   raffinement.** Les tailles de blocs, les nombres de morceaux et de threads se
   déduisent d'un modèle de coût, par exemple le solve grossier par blocs de
   lignes. Chaque choix se vérifie à r1, r2 et r3 (voir la règle « générique
   seulement » de Franck).
6. **Mémoire : jamais de dense non borné.** Les blocs denses doivent avoir une
   borne indépendante du maillage. Les factorisations sont en bande ou creuses
   (Schwarz : 2,25 → 0,3 Go). On mesure avec `phys_footprint` et pas avec la RSS,
   et on teste au raffinement supérieur à celui visé.
7. **Écrire le set-up en tâches indépendantes et sûres en threads.** Une tâche ne
   lit que ses entrées, et on n'itère que sur des copies figées des dictionnaires
   partagés. Le recouvrement (threads, `host_workers`, extraction en arrière-plan)
   vit dans le chemin par défaut de scimba, pas dans un script. La course dans
   flatten venait d'une itération sur un dict partagé.
8. **Dans les boucles chaudes, sortir les recherches répétées.** Les accès comme
   `scimba.<nom>` ou les propriétés qui reconstruisent un objet se lisent une
   fois en global de module ou en attribut, jamais à chaque appel.
9. **L'optimalité algorithmique fait partie de la perf.** Un nombre d'itérations
   de MG ou de Krylov qui croît avec h est une régression, même si chaque cycle
   est rapide (15/28/38 → 13/18/22 sur JET). Tout test de solveur affirme ce
   nombre sur deux raffinements.
10. **Toute nouvelle fonction de set-up ou de résidu arrive avec ses mesures.**
    Il faut le nombre de programmes compilés, borné par un test de garde, et le
    temps à froid et à chaud à deux tailles. Si on ne mesure pas à l'écriture, on
    paie une passe plus tard. Avant de réécrire, on profile : la réécriture
    creuse du SVD du pôle, faite trois fois sans profil, a été annulée trois fois.

## Post-processing (`u = Op(sum_i dof_i phi_i)`)

- **L'opérateur reçoit l'expansion comme `ParamFunction`, jamais comme valeur
  échantillonnée** — sinon `Op(u) = u.gradient("x")` est inexprimable. Contrat
  unique : `VariablesDG._apply_op` / `VariablesFE._apply_op` côté variables,
  `local_variables` côté schémas.

- **Le solve Galerkin est déjà un Newton**, donc un opérateur non linéaire ne
  coûte aucune machinerie ; un schéma linéaire est le cas où une itération
  suffit. En revanche il n'y a **pas d'amortissement** : il faut un point de
  départ qui résout (loin de `u = 0` pour `u**p` ; identité + correction pour un
  opérateur appris, sinon un réseau non entraîné fait diverger le solve).

- **Dirichlet : asymétrie DG / FEM, justifiée mais à connaître.** DG l'impose
  faiblement par le flux, donc sur `Op(u_h)` — on donne `g`. FEM l'impose
  fortement sur les **dofs**, donc sur l'expansion — il faut donner
  `Op^{-1}(g)`. La différence tient à la nature des deux impositions, pas à
  l'API ; rien n'inverse l'opérateur automatiquement et rien ne le pourrait en
  général (`u**4` a deux branches, un opérateur différentiel tue les
  constantes). Donner `g` au FEM ne lève pas d'erreur : ça résout un autre
  problème, silencieusement.

- **Une solution qui touche zéro rend la racine dégénérée** pour `Op = u**p` :
  `p u^{p-1}` s'annule là où la solution s'annule. La projection le tolère
  (moindres carrés locaux + recherche linéaire), la résolution non.

- **Ce qui s'apprend et ce qui ne s'apprend pas.** En projection DG, un
  opérateur **linéaire** est invisible à la loss : il envoie `P_p` sur la même
  image quel que soit son paramètre. Un **scalaire nu** bouge très mal, même
  avec un paysage franc — le borner par une sigmoïde (cf. le flux SIPG appris).
  Un **réseau composé** avec l'expansion (`N << u`) marche, en projection comme
  en elliptique.

## Tests : viser un temps de calcul minimal, jamais une taille « réaliste »

> Relevé du 2026-09-03, en réécrivant les 20 tests JAX les plus lents (mesurés
> sur GPU, de 75 s à 245 s chacun) : la quasi-totalité retombait à quelques
> secondes sans qu'aucune assertion logique n'ait dû être affaiblie — la
> taille du problème était seule en cause, jamais la propriété testée.

- **Un test n'a pas besoin de convaincre, il a besoin de faillir si le code
  est cassé.** Contrairement à un exemple ou une notice, il n'illustre rien.
  La question à se poser sur chaque taille (maillage, réseau, epochs, points
  de collocation, échantillons Monte-Carlo, patchs, niveaux de hiérarchie)
  n'est pas « est-ce réaliste ? » mais « est-ce le plus petit qui fait encore
  échouer le test si la propriété testée est cassée ? ».

- **Une propriété locale/algébrique (dualité base/dofs, « machine precision »,
  équilibre d'une base enrichie) ne demande presque jamais un grand
  maillage.** Elle est vraie cellule par cellule ou patch par patch ; un cas
  minimal (1-2 cellules, 2 patchs) l'expose aussi bien qu'un maillage 16×16 —
  vérifié à chaque réécriture en sondant la valeur réellement obtenue avant de
  figer la taille. Le réflexe « il faut un maillage fin pour être sûr » vient
  de la convergence numérique (où c'est vrai) et se transpose à tort aux
  checks exacts (où c'est faux).

- **Une propriété de convergence (« improves under refinement », ordre de
  convergence) demande quelques niveaux grossiers, pas une haute résolution.**
  Deux ou trois niveaux (4, 8, 16 cellules) suffisent à voir la tendance ; ne
  pas confondre « montrer que ça converge » avec « obtenir une petite erreur ».
  ⚠ Piège inverse : ne pas descendre au niveau le plus grossier au point de
  dégénérer (une gaussienne qui tient dans une seule cellule donne un rapport
  fin/grossier artificiellement minuscule, qui ne mesure plus rien).

- **Un check d'équivalence entre deux chemins de code** (« le mode de stockage
  ne change pas la solution », « le maillage non structuré retombe sur le
  cartésien ») **teste un branchement, pas une précision.** Le plus petit
  maillage qui active réellement les deux chemins (faces intérieures dans
  chaque direction, connectivité non triviale) suffit.

- **Un test Monte-Carlo shrinke en échantillons ET en tolérance, ensemble.**
  Réduire `n_samples` élargit le bruit statistique en `1/sqrt(n)` : diviser
  `n` par 100 impose de multiplier la tolérance par ~10, sinon le test devient
  flaky au lieu d'être rapide.

- **La quadrature ne doit pas être fixée au pire cas pour tous les degrés
  testés.** La faire dépendre du degré réellement exercé (`order + marge
  minimale d'exactitude`) suffit. Trouvé dans `test_rt_reference_element.py` :
  14 points de quadrature quel que soit l'ordre testé, alors que l'exactitude
  ne demandait que `order + 3`.

- **Une fixture par défaut (`scope="function"`) est reconstruite à chaque test
  qui la consomme.** Si rien ne la mute — vérifier les tests qui la
  consomment, pas seulement son code —, `scope="module"` évite de la
  rebâtir N fois pour N tests qui ne font que la lire.

- **Le nombre de DISPATCHS JAX compte autant que la taille du calcul.** Une
  boucle Python de milliers d'itérations qui appelle du JAX à chaque tour
  (`sum(f(x) for x in big_list)`) est lente sur GPU pour une raison différente
  d'un gros maillage : l'overhead de lancement d'un kernel y domine largement
  en dessous d'une certaine taille. Constaté dans
  `test_neural_semi_lagrangian.py` (ancien neural SL, supprimé le 2026-11-18) :
  200 000 échantillons dépaquetés en boucle
  Python valaient 400 000 dispatchs ; corrigé en réduisant `n_samples`, pas en
  réécrivant la boucle.

- **Vérifier numériquement AVANT de figer la nouvelle taille, pas après.**
  Sonder la valeur réellement obtenue par l'assertion (ratio, résidu, erreur)
  à la taille candidate, avec une marge confortable par rapport au seuil. Un
  seuil qui passe de justesse est un test qui deviendra flaky au moindre
  changement upstream.

- **Un seuil affaibli parce que la résolution a baissé se documente sur place**
  (la valeur mesurée, la marge visée) — une phrase à côté de l'`assert`, pas
  une recherche ailleurs dans le dépôt, pour qu'un futur lecteur ne le resserre
  pas sans comprendre pourquoi il avait été choisi ainsi.

## Solveurs : tout se batche (règle, Franck 2026-10-29)

> C'est un des gros avantages de JAX : un lot de N problèmes est UN programme
> compilé. Un solveur qui ne se batche pas le perd.

- **Tout solveur doit pouvoir être vmappé** : linéaires et non linéaires
  (Newton, Krylov, direct), préconditionneurs (Jacobi, blocs, multigrille,
  Schwarz, Schur), solveurs en temps, ROM. Sur les **paramètres** d'un lot de
  problèmes (un coefficient, une condition aux limites, une géométrie de même
  topologie), et sur l'**EDP elle-même** quand ses données sont des champs
  fonctionnels (`AbstractFunctionalField`, `ParametricField`,
  `utils/functional_fields.py`).
- **Le préconditionneur se construit sur le schéma qu'on résout**, à
  l'intérieur de la résolution (un par membre du lot), pas sur un schéma de
  référence figé : un MG par paramètre (opérateurs grossiers de ce paramètre),
  un Schur avec la viscosité de ce paramètre. Construire vite un MG par
  paramètre et tout batcher est un atout de scimba, à préserver.
- **Ce que ça impose** :
  - la mise en place est du calcul sur des tableaux tracés : pas de boucle
    Python sur les membres, pas de `numpy` ni de synchronisation avec l'hôte,
    pas de branchement sur une valeur ;
  - la structure est statique et partagée par tout le lot (hiérarchie de
    maillages, connectivités, tailles), en `aux_data` à égalité de valeur ;
    les valeurs (coefficients, opérateurs grossiers, diagonales, poids) sont
    des enfants ;
  - le nombre d'itérations peut différer d'un membre à l'autre : sous `vmap`
    une boucle tourne jusqu'à ce que tous convergent, et le rapport est par
    membre.
- **Test minimal de tout solveur** : `vmap` sur au moins deux valeurs du
  paramètre égal à la boucle, et pas de recompilation pour de nouvelles
  valeurs.
- **Exception** : un solveur qui ne peut pas (par exemple un direct creux qui
  passe par l'hôte) le dit dans sa docstring et ses NOTES, et refuse
  bruyamment sous `vmap` plutôt que de donner un résultat faux.

## Toute nouvelle mathématique a sa doc_math bilingue (règle, Franck 2026-11-04)

- **Chaque nouveau contenu mathématique livre sa page `doc_math`, en anglais ET en
  français dans la même page** (bascule EN|FR, outils `docs/scripts/seg.py`,
  `docs/scripts/bilingualize_doc_math.py`). Exemples : adaptateurs de
  fine-tuning (LoRA & co), projecteurs par lot (`BatchedProjector`), ENG d'un
  opérateur neuronal. Vaut pour scimba et les dépôts dérivés (plasma, climate…).
- **Contenu** : la formulation (paramétrisation, loss, métrique), les choix et
  leur raison, ce qui a été mesuré, et des renvois `fichier:ligne` vers le code
  (rafraîchis par `docs/scripts/update_doc_math_refs.py`, index global
  reconstruit par `docs/scripts/build_doc_math_index.py`).
- **Au fil de l'eau** : la page s'écrit avec le livrable (une page ou une section
  par morceau livré), pas à la fin.

## Guide des agents utilisateurs et journal de fin de session (règle, Franck 2026-11-30)

- Un agent qui écrit un exemple, une application ou une étude avec scimba lit
  d'abord `.agents/user_guide/README.md` (règles, choix numériques par modèle
  dans `models/`, outils par méthode dans `methods/`).
- **À la fin de CHAQUE session qui a touché au numérique** (exemple, étude,
  benchmark, correctif, passe de perf, nouvelle brique), l'agent ajoute ce
  qu'il a appris : par modèle dans `.agents/user_guide/models/<modèle>/log.md`,
  par méthode (perfs, mémoire, compilations, CPU/GPU, options qui paient ou
  non) dans `.agents/user_guide/methods/logs/<méthode>.md`. Entrée datée, en
  anglais, avec chemin du script, commit, machine et chiffres ; les résultats
  négatifs aussi. Le rapport final se termine par une ligne « Logged: » (ou
  « Logged: nothing new »). Les pages curées (`choices.md`, pages de méthode)
  ne changent que sur décision de Franck ou résultat reproduit deux fois.
- Les **débats tranchés** (méthode A contre B, solveur par défaut, passe de perf qui a payé ou non) se notent aussi : options, preuves de chaque côté, décision. Exemples : Newton + PC bloc contre FAS (NS), `normal_flux` seul sans gain contre solveurs de Riemann scalaires (VF).
- Recopier cette règle dans chaque brief d'agent.

## Avant de commit

- **Un nouveau fichier se lint et se documente avant d'être commité.** Lancer
  `pre-commit run ruff` et `pre-commit run pydoclint` sur les fichiers
  concernés, et corriger ce qu'ils signalent, avant de créer le commit.

## Petits trucs

- **Portage de cas tests : garder les valeurs inchangées.** Quand on traduit un
  exemple/cas test (torch → JAX, ou d'une branche à l'autre), conserver
  **exactement** les constantes de l'original : amplitudes, largeurs (sigma),
  coefficients physiques (D_par/D_perp, k1/k2…), positions, schéma en temps,
  features de pré-traitement. Ne **pas** « normaliser » ou « simplifier » une
  valeur pour faire plus propre — ça casse la comparaison avec la référence.
  Si une valeur pose un vrai problème numérique (ex. un blob trop étroit
  invisible à l'échantillonnage), le **signaler** et proposer une solution qui
  **préserve la valeur** (ex. importance sampling), plutôt que de changer la
  constante en douce.
