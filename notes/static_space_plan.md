# Plan détaillé : le chemin « static space » (et la couverture « blocks » du chemin général)

Rédigé le 2026-10-01 à partir de trois inventaires du code (formes faibles de la bibliothèque,
équations écrites dans les exemples / tests / benchmarks, schémas et points d'entrée de
linéarisation). Rien n'est codé. À relire avec Franck avant toute ligne de code.

## Résumé (Franck, 2026-10-01)

| Chemin | CSR + LU creuse | Sans matrice globale |
|---|---|---|
| **static** | valeurs écrites dans le motif CSR précalculé | à la volée (D aux points, factorisation par somme) ou blocs élémentaires par produits |
| **blocks** | CSR tirée des blocs (motif fixe, symbolique réutilisée) | application des blocs élémentaires stockés |
| **jvp** | — | JVP à chaque produit (faible mémoire) |

## 0. Décisions de Franck

- Deux chemins. **Général** : formes faibles libres en ParamFunction, base fixe OU apprise, deux
  linéarisations gardées — `"blocks"` (efficace, défaut) et `"jvp"` (sans matrice, faible
  mémoire). **Static space** : optimisé à fond, base FIXE, équations données autrement que par la
  forme faible mais toujours en ParamFunction.
- Le static vise à repasser les équations du dépôt avec son API, MAIS (Franck, 2026-10-01) **une
  équation peut rester en `"blocks"` si la passer en static est trop pénible** : le mode blocks
  est déjà assez performant. Critère : on ne passe en static que ce qui le vaut (fréquent, lourd,
  sous lots ou sous scan) ; le reste garde le chemin général, sans honte.
- Réseaux admis **partout sauf dans les bases** : coefficients, flux, termes sources, opérateurs
  appliqués à la solution (`N << u`), problèmes inverses ; géométrie apprise admise (plus chère).
- Static et blocks offrent les mêmes routes de solveur : **sans matrice ou LU creuse**, plus les
  blocs. Le creux marche aussi dans le chemin général (motif fixé par le maillage et la
  disposition des ddl, même pour une base apprise).
- **Deux axes orthogonaux** (Franck, 2026-10-01) : *static / général* (comment les équations et la
  base sont données, comment les valeurs sont calculées) et *mode d'opérateur* (sans matrice,
  blocs, CSR + LU creuse). Le CSR n'est pas propre au static : il existe dans les deux chemins.
- Le chemin général reste l'**oracle** : toute équation passée par le static donne le même
  résidu, le même opérateur, le même gradient.

## 1. Ce que l'inventaire impose au format (constats)

| Constat (inventaires) | Conséquence pour le format |
|---|---|
| Toutes les formes de volume sont linéaires en v, une ligne par composante de test | résidu = Σ par équation de termes contre `v`, `∇v`, `rot v`, `div v` |
| Coefficients : x, paramètres appris, u (NLElliptic), jet de champs CONNUS (PCD, Schur MHD, étages RK), région de la maille (`per_region`, `RegionValue`), temps | le contexte ponctuel doit fournir x, μ, t, la région / données de maille, et les jets de champs connus |
| Bords : Neumann, Robin, Sommerfeld (bloc complexe 2×2), Nitsche (n, h, ∂ₙv) | termes de bord par label, avec n et h_face |
| DG : tous les flux (SIPG, NIPG, upwind, Rusanov, HLL/HLLC/Roe, Stokes, Helmholtz-UWVF, appris) sont ponctuels dans les traces des deux côtés, avec n, h_face, et des coefficients des deux côtés (A de part et d'autre) | flux de face = fonction ponctuelle de (traces u⁻, u⁺, ∇u⁻, ∇u⁺, n, h, données des deux mailles) → coefficients de v⁻, v⁺, ∇v⁻·n, ∇v⁺·n |
| Hessienne : Monge-Ampère (sur l'itéré figé), φ-FEM (`∫ΔuΔv`, aussi côté test) | jets d'ordre 2 en option, des deux côtés (u et v) |
| Non local : fonctionnelles globales (`pre_computation` : ψ_axe, ψ_X, α, moyennes), noyaux de bord (DtN, champ lointain GS, cercle) | deux familles de termes non ponctuels déclarés : bas rang, opérateur dense de bord |
| Viscosité artificielle : ν par maille depuis un indicateur modal de l'état figé | « données de maille » calculées par une fonction utilisateur sur l'état figé |
| Volumes finis | **HORS périmètre** (Franck, 2026-10-01) : famille séparée, s'optimise différemment |
| Collocation / MFS | hors périmètre (pas Galerkin) |
| Bases apprises (DeepBasis, random features, kernel, paramétriques, NO hybrides) | restent sur le chemin général — c'est la seule exclusion |

## 2. Décomposition de l'opérateur (référence : libCEED, MFEM partial assembly, deal.II)

    A = Pᵀ Gᵀ Bᵀ D B G P

- `P` : ddl globaux → ddl de patch / conteneur (block-structuré, conforme C0).
- `G` : restriction par élément (connectivité ; signes RT/Nédélec ; extraction de Bézier pour les
  B-splines ; identité par maille en DG). Indices FIXES.
- `B` : base de **référence** aux points de quadrature, par mode d'évaluation (valeur, gradient,
  rot, div, hessienne). **La même pour toutes les mailles** — sur les éléments tensoriels, ce sont
  des facteurs 1D (factorisation par somme). ⚠ Ne PAS stocker la base par maille (le prototype
  `ScatteredFEscheme` le fait : des Go en 3D).
- `D` : la fonction ponctuelle (« QFunction ») qui contient AUSSI la géométrie aux points
  (det J, J⁻¹, Piola contravariant / covariant) et la physique (coefficients, flux, tangente).

Faces (DG, Nitsche, bords) : même schéma avec une restriction de face (traces des deux côtés), une
base de face de référence, la normale et h_face dans `D`.

## 3. API utilisateur (le « modèle static »)

Inspirée de PetscDS (`f0`, `f1`, jacobiennes `g0..g3` — ici obtenues par différentiation).

1. **Champs** : la liste des espaces (H1 Lagrange tensoriel / simplexe, B-spline, DG, RT,
   Nédélec), base FIXE vérifiée à la construction (aucune feuille entraînable dans la base, comme
   `_mapping_is_trainable` le fait pour la géométrie).
2. **Volume, par équation** : `f0(ctx, jets) → coefficient de v`, `f1(ctx, jets) → coefficient de
   ∇v` (ou de `rot v`, `div v` selon l'espace), `f2 → coefficient de ∇²v` (rare : φ-FEM).
   `jets` = valeurs, gradients (et sur demande hessiennes) de TOUS les champs inconnus au point.
   `ctx` = x, μ, t, région / données de la maille, jets des champs connus (figés, étages RK,
   linéarisation), fonctionnelles globales déclarées. Les fonctions sont des ParamFunction /
   pytrees : un réseau entraînable y est admis.
3. **Bords, par label** : `f0_bd`, `f1_bd` avec n, h_face dans `ctx` ; Dirichlet = donnée `g`
   (fort en FEM par relèvement — colonnes × (1 − s) —, faible en DG via le flux).
4. **Faces intérieures (DG)** : `flux(ctx_face, traces⁻, traces⁺) → (c_v⁻, c_v⁺, c_∇v⁻·n,
   c_∇v⁺·n)`. Les flux de la bibliothèque deviennent des cas déjà codés.
5. **Non local** (déclaré, jamais deviné) : (a) fonctionnelles globales `p = g(u)` (k scalaires)
   lues par f0 / f1 ; (b) opérateurs de bord à noyau (DtN) fournis comme bloc dense de bord.
6. **Jacobienne : automatique.** `D_q = ∂(f0, f1)/∂jets` par `jax.jacfwd` ponctuel ; bas rang
   `U Vᵀ` pour les fonctionnelles globales (U = ∂R/∂p, V = ∂p/∂u).
7. **Adaptateurs** : chaque forme de la bibliothèque (Laplacien, Elliptic, NLElliptic, Helmholtz +
   PML / CSL, Stokes, Navier-Stokes, élasticité, Hcurl / Hdiv, MHD réduite, Gray-Scott, Euler,
   shallow water, Grad-Shafranov, RK) a sa version static, testée contre l'originale.

## 3 bis. Champs définis par post-traitement (`AbstractPostProcessingOp`, Franck 2026-10-01)

Le champ vu par la physique peut être `Op(Σ dof φ)` — mécanisme existant (`linear`,
`kills_constants` déclarés par l'opérateur). Exemple de Franck : écrire la MHD réduite COMME la
MHD complète, en (B, V), avec `B = ∇ψ × e_φ` (en torique `/R`), `V = ∇φ × e_φ + v∥ e_φ`, ψ, φ, v∥
scalaires ; div B = 0 exactement.
- Op **linéaire** (différentiel) : composé avec les tables (B aux points depuis ∇ψ, ∇B depuis la
  hessienne de ψ) ; facteurs e_φ, 1/R dans la géométrie aux points ; MG sur les champs de base.
- Op **non linéaire** (Franck : « l'espace dérivé peut être non linéaire ») : replié dans N par
  dérivation en chaîne ; jets des champs de base jusqu'à l'ordre que l'Op et la forme demandent.
- Op appris : admis (le réseau est dans l'opérateur, pas dans la base).
- ⚠ Conformité : avec ψ C0, ∇B saute aux faces → une forme qui lit ∇×B est fausse. **Décision :
  base C1** (B-splines C1 en structuré ; base C1 sur maillage non structuré à ajouter, voir le
  plan C1). Dirichlet porte sur les ddl de ψ (`Op⁻¹(g)`, rien ne l'inverse automatiquement).

## 4. Précalculs (une fois par maillage / espace, en arguments des jit — jamais en fermeture)

1. Quadratures de référence ; tables `B` par mode (facteurs 1D en tensoriel).
2. Géométrie aux points : det J, J⁻¹, Piola (réutiliser le stockage de volume / face existant).
   Géométrie apprise : recalculée quand θ change (option, plus chère) ; `B` inchangé.
3. Restrictions `G` (connectivité, signes, extraction), restrictions de face, normales, h_face.
4. **Motif CSR et carte (maille, i, j) → position CSR** : plus de COO + `sum_duplicates` à
   l'exécution (aujourd'hui `csr_pattern()` et `Level.csr()` sont recalculés à chaque appel).
5. Coloriage des mailles (assemblage sans dispersion par atomiques) — à mesurer contre la
   dispersion et la transposée par gather.
6. Transferts multigrille : p (matrices de référence, tensorielles) et h (géométriques) ;
   motifs des `Pᵀ A P`.
7. Factorisation symbolique de la LU creuse (au premier usage, mise en cache par motif).

## 5. Les trois modes d'opérateur (même résidu, même opérateur)

| Mode | Stocké | Application | Pour |
|---|---|---|---|
| sans matrice (partial assembly) | `D_q` aux points | `Gᵀ Bᵀ (D (B G u))`, factorisation par somme | ordre élevé, 3D, GPU, mémoire |
| blocs élémentaires | `Bᵀ D B` par maille | gather, einsum, scatter | Q1-Q2 2D, lisseurs à blocs |
| CSR à motif fixe | valeurs CSR | SpMV ; **LU creuse** (SuiteSparse par FFI, symbolique en cache) | petits problèmes, grossiers, direct |

Bas rang et non local ajoutés dans les trois modes (Woodbury pour la LU).

## 6. Préconditionneurs

- Diagonale (point / bloc ponctuel) par factorisation par somme, sans sondage colorié.
- Blocs de patch (Schwarz lignes / faces / mailles) depuis les blocs ou directement des tables.
- Chebyshev (n'a besoin que de l'opérateur et de la diagonale) ; MG p puis h ; grossier
  rediscrétisé (PA bon marché) ou Galerkin creux (motif `Pᵀ A P` précalculé) + LU creuse.
- Approximations de Schur (masse de pression pondérée, PCD, laplaciens pondérés, Schur MHD) :
  ce sont des modèles static eux-mêmes, qui réutilisent tables et `D_q`.
- float32 pour les préconditionneurs (comme `MG(precision=...)`).

## 7. Différentiation, lots, temps

- Solve : le `custom_vjp` existant ; passe arrière vers θ = VJP ponctuel des f aux points,
  contracté avec λ et u (déjà prouvé par le prototype FWI) ; adjoint = opérateur transposé (en PA,
  rôles de B échangés), « complex symmetric » quand il s'applique.
- Lots (sources, fréquences, milieux) : tables partagées, `D` par lot, seconds membres
  multi-sources en GEMM, caches par groupe (le `frequency_cache` du prototype).
- Temps : masse et opérateurs d'étage static ; tout le précalcul HORS du `lax.scan` (mesuré dans
  le dépôt : le scan hisse la géométrie, ×150) ; mesurer sous scan, jamais en appel isolé.

## 8. Couverture des équations du dépôt

Cible révisée : tout ce qui le vaut. Candidats probables à RESTER en blocks (à confirmer cas par
cas) : φ-FEM (φ dans l'ansatz, `∫ΔuΔv` des deux côtés), Monge-Ampère (un seul exemple, hessienne
de l'itéré figé), bords à noyau non local (déjà des blocs denses), viscosité artificielle. Les volumes finis sont
hors périmètre (famille séparée). Le jalon S8 devient optionnel.


| Famille | Statut dans le format | Extension nécessaire |
|---|---|---|
| Diffusion, Laplace, magnétostatique, chaleur, régions | f0 / f1 | région de maille dans ctx |
| Systèmes couplés, advection-diffusion, espace-temps | f0 / f1 multi-champ | — |
| Helmholtz (+ PML, CSL, Robin / Sommerfeld) | f0 / f1 en blocs 2×2 | — |
| Non-linéaire (NLElliptic, (1+10u²)∇u, post-traitement Op(u), N << u) | f ponctuels | — |
| Stokes, Navier-Stokes, PCD, élasticité, Hcurl / Hdiv | multi-champ, rot / div | champs connus dans ctx (PCD) |
| MHD réduite (étage + Schur) | multi-champ, quadratique dans le jet | jets de champs connus |
| Gray-Scott, réaction-diffusion | multi-champ | — |
| Euler, shallow water, lois de conservation (DG) | f1 = flux, flux de face Riemann | — |
| Étages RK, masses avec poids nuls (algébriques) | f0 / f1 + champs connus | — |
| Viscosité artificielle | données de maille sur l'état figé | fonction de données de maille |
| Monge-Ampère (Picard) | f0 avec hessienne de l'itéré figé | jets d'ordre 2 |
| φ-FEM (`∫ΔuΔv`, ansatz multiplié par φ) | f2 (hessienne côté test) + faces | jets d'ordre 2 des deux côtés ; φ dans la base ⚠ (φ appris = base apprise → général) |
| Grad-Shafranov (fixe, frontière libre, Newton exact) | f0 / f1 + fonctionnelles globales | bas rang ; régions ; noyau de bord (champ lointain) |
| Bords non locaux (noyaux) | opérateur dense de bord déclaré | — |
| Bases apprises, NO hybrides | **chemin général** | — (exclusion voulue) |

## 9. Validation

- Pour chaque adaptateur : résidu, opérateur (J v), gradient par rapport aux paramètres, contre
  le chemin général, à l'arrondi près (modèle : `tests/test_jax/inverse/test_acoustic.py`).
- Tailles minimales (règles de CLAUDE.md) ; seuils = valeurs mesurées documentées sur place.
- Piège connu à tester systématiquement : colonnes Dirichlet × (1 − s) (sinon opérateur non
  symétrique alors que la solution ne bouge pas).

## 10. Protocole de mesure (avant / après, chemin général blocks contre static)

Assemblage (résidu, blocs, CSR), application (matvec), setup des préconditionneurs, compilation,
mémoire ; CPU puis GPU. Cas : Poisson Q1-Q4 en 2D / 3D, Helmholtz FWI (couches), Navier-Stokes
(cavité), Euler DG explicite sous scan, Grad-Shafranov frontière libre. Machine libre (ne rien
laisser tourner pendant les mesures de Franck).

## 11. Jalons (chacun avec sa porte de mesure)

| Jalon | Contenu | Porte |
|---|---|---|
| S0 | maquette de l'API sur 3 équations (Helmholtz, Navier-Stokes, flux DG) à relire avec Franck | validation de l'API |
| S1 | noyau : H1 Lagrange tensoriel, volume f0 / f1, mode blocs, résidu ; adaptateurs Laplace, Helmholtz, NLElliptic | oracle exact ; assemblage ≥ ×5 vs général |
| S2 | CSR à motif fixe + LU creuse (FFI SuiteSparse, symbolique en cache) | LU creuse vs Krylov-MG sur grossiers et petits cas |
| S3 | mode sans matrice + factorisation par somme + diagonale ; Chebyshev, MG en p | application ordre ≥ 3 / 3D vs blocs |
| S4 | bords, Dirichlet, régions, champs connus, temps (étages, masse) sous scan | pas de temps vs général |
| S5 | multi-champ (Stokes, NS, MHD), approximations de Schur | Newton-Krylov NS / MHD |
| S6 | faces DG (tous les flux) | Euler DG explicite |
| S7 | RT / Nédélec (Piola, signes), B-splines (extraction) | oracles H(div) / H(curl) / IGA |
| S8 (optionnel) | non local (bas rang, noyaux de bord), hessiennes — seulement si le gain le justifie | GS frontière libre en Newton exact |
| S9 | adaptateurs des équations qui le valent ; FWI sur static | table de couverture à jour (static / blocks assumé) |
| S10 | **base C1 Kapl–Sangalli** (splines « analysis-suitable G1 » multipatch, points extraordinaires compris ; Kapl, Sangalli, Takacs, Collin) — généralise le conteneur conforme C0 à ddl partagés : un autre `P` (extraction) ; sert la MHD écrite en (B, V) par post-traitement. Vérifier dans les articles la condition AS-G1, les fonctions de sommet, la dimension, avant de coder | conformité C1 (sauts de ∇u nuls aux interfaces) ; MHD (B, V) contre la MHD réduite |

## 12. Chemin général : les cas aujourd'hui en `"jvp"` à couvrir en `"blocks"`

(`"jvp"` reste disponible ; ces cas doivent pouvoir s'en passer hors gros besoin mémoire.)

1. **Fonctionnelles globales différenciées** (`pre_computation` : Grad-Shafranov Newton exact,
   moyenne différenciée des tests). `J = B + U Vᵀ` : B = blocs à p figé (déjà calculés par le
   `jacrev` par maille) ; `U = ∂R/∂p` (k JVP du résidu, k petit) ; `Vᵀ = ∂p/∂u` (`jacrev` de
   `pre_computation` à travers le relèvement). Krylov : matvec `B v + U (Vᵀ v)` ; LU creuse :
   Woodbury ; préconditionneur depuis B (le bas rang ajoute ≤ k itérations). Retirer le refus de
   `_refuse_blocks_with_global_derivative` quand le bas rang est fourni. Test : J v contre le JVP.
2. **φ-FEM** : blocs de maille (ansatz φ w, hessiennes comprises — le `jacrev` par maille les
   prend) + **blocs de face** pour la pénalité fantôme sur les ddl des deux mailles (structure
   du DG : connectivité de paire, scatter-add) ; `_block_apply` et `coo_from_blocks` étendus.
   Test : J v contre le JVP, LU creuse.
3. **`TimeDiscreteDGscheme`** (aucun bloc aujourd'hui, ni masse stockée, ni adjoint) : opérateur
   d'étage = masse + a_ii dt × blocs DG spatiaux (qui existent), comme `TimeDiscreteFEscheme`
   (masse stockée, `_linear_store`, étages affines épinglés) ; adjoint par le chemin standard.
- ⚠ Corrigé par l'inventaire : le **DG multi-espace a déjà ses blocs** (`BlockMatvec`) — à
  vérifier avant de le retirer de la liste ; volumes finis et collocation restent sans blocs.

## 13. Compléments (relecture du 2026-10-01 : ce qui manquait)

**Géométries et maillages non encore placés dans les jalons**
- Conteneurs multipatch (block-structuré Nitsche, conforme C0 à ddl partagés) : `P` existe dans la
  décomposition mais aucun jalon ne le traite → **S4 bis** : conteneurs (regroupement par treedef
  conservé, termes d'interface Nitsche comme termes de face, C0 par extraction).
- Périodique (DG périodique, couplages de recollement), maillages non structurés d'ordre élevé
  (mapping courbe : B de référence + géométrie aux points, rien de spécial), variétés (sphère,
  `√det JᵀJ`), maillages tensoriels (phases 4D) : à vérifier un par un en S1-S4 ; la géométrie aux
  points couvre la variété et le courbe ; le 4D demande des tables en dimension 4.
- 3D : tables et factorisation par somme en dimension 3, calcul par morceaux pour la mémoire (S3).

**Solveurs non linéaires et problèmes de point selle**
- FAS (MG non linéaire) : demande le résidu sur chaque niveau → rediscrétisation static des
  niveaux (bon marché en PA) ; à ajouter en S3 / S5.
- Point selle (`EllipticSaddleScheme`, pression à moyenne nulle, multiplicateurs) : contraintes
  globales = bas rang ou ddl ajoutés ; à traiter avec S5.

**Choix d'implémentation encore ouverts (à trancher en S0)**
- Complexe : blocs réels 2×2 (convention actuelle, (Re, Im)) ou dtype complexe natif dans les
  noyaux static ? Le natif divise la mémoire des tables par deux et simplifie `D`, mais casse la
  convention des espaces existants.
- Point d'entrée utilisateur : une classe de schéma static (`StaticFEscheme(model, space)`) ou un
  mode d'un schéma existant ? **Décidé (Franck, 2026-10-01) : des schémas distincts** (chemin
  général intact) ; au besoin, une surcouche commune plus tard pour unifier l'usage.
- Assemblage sans atomiques : coloriage des mailles, transposée par gather, ou `segment_sum` —
  à MESURER en S1 (CPU puis GPU), pas à supposer.
- Données de maille (régions, h, viscosité artificielle) : tableau par maille passé à `ctx`.

**Dépendances et ordre**
- S2 dépend de la LU creuse par FFI (SuiteSparse / UMFPACK, chantier déjà noté séparément).
- §12 (cas blocks du chemin général) est INDÉPENDANT du static et peut être fait d'abord :
  ordre proposé G1 bas rang (Grad-Shafranov Newton exact), G3 `TimeDiscreteDGscheme`, G2 φ-FEM.

**Documentation et suivi**
- Chaque jalon : un exemple porté sur static à côté de sa version générale, son test oracle, une
  ligne de mesure dans un benchmark (benchopt) ; page de résultats à chaque jalon.

**Risques**
- Deux chemins à maintenir : l'oracle automatique (tests d'équivalence par adaptateur) est la
  seule protection contre la dérive.
- Le gain d'assemblage peut être masqué par les solveurs (Q2 2D : setup MG dominé par Galerkin
  grossier et blocs de lisseur, mesuré) : mesurer par poste, pas seulement le temps total.
- Temps de compilation : beaucoup de petits noyaux par (élément, fonction ponctuelle) — à surveiller
  avec `JAX_LOG_COMPILES` dès S1.
- Base C1 (S10) : la condition AS-G1 contraint la construction des maillages alignés au flux.

## 14. Séance du 2026-10-02 : N extrait des weak forms existantes, `EllipticFEscheme_fast`

Scripts de mesure : `notes/runs/static_space_2026-10-02/` (JAX pur sauf `scimba_probe.py`, qui
passe par les vraies weak forms). CPU, Mac de Franck.

### Décisions de Franck

- **Nom : `EllipticFEscheme_fast`.** Testé à fond, puis on décide s'il remplace `EllipticFEscheme`.
  Le chemin actuel reste intact pendant ce temps (oracle).
- **Pas de nouvelle classe d'EDP.** Le schéma rapide lit les weak forms existantes ; l'API
  utilisateur `f0` / `f1` de la §3 et les adaptateurs par forme (§3.7) sont abandonnés.
- **D constant ou linéaire : traiter les cas** pour être optimal (voir plus bas).
- **Le surcoût ×1,5 sur la partie ponctuelle est accepté.**
- **Le code reste général** : organisation par paires (équation, espace), comme le multi-space.
- **Bases apprises** : à tester contre le vrai chemin blocs en fin de S1 ; si le gain se
  confirme, un seul schéma pour bases fixes et apprises (revient sur la §0, « bases apprises sur
  le chemin général »).
- Complexe : convention (Re, Im) gardée (question ouverte de la §13 tranchée : la sonde la gère).

### Principe central (Franck, 2026-10-02) : chaque quantité est calculée au niveau le plus bas possible

Même règle pour B (base aux points), la géométrie aux points et D (= ∂N/∂jet), décidée
automatiquement à la construction d'après ce dont la quantité dépend :

| Niveau | Quand | Dépend de | Exemples |
|---|---|---|---|
| 0. construction | une fois | rien de dynamique : maillage, base fixe, constantes | B d'une base fixe (sur l'élément de référence, partagée entre mailles) ; géométrie d'un maillage fixe ; D d'un problème linéaire à coefficients constants |
| 1. chaque évaluation / solve, dérivable | à chaque appel | feuilles dynamiques : paramètres entraînables θ, valeurs d'un lot | B d'une base apprise ; géométrie d'un mapping appris ; D linéaire en u mais à coefficient appris ou différent par modèle du lot |
| 2. chaque Newton | à chaque relinéarisation | la solution u | D d'un problème non linéaire (NLElliptic, NS) |
| 3. chaque itération Krylov | jamais | | uniquement des produits avec ce qui est déjà calculé |

- B et D se traitent pareil : **base fixe → B une fois ; base apprise → B recalculée et dérivable ;
  D linéaire → une fois (ou une fois par évaluation si son coefficient est appris) ; D non
  linéaire → à chaque Newton.**
- **Deuxième axe, en espace** (Franck) : D constant en x et par région (le Laplacien, toute
  diffusion à coefficient constant) → pas de D par point. Les blocs viennent de la référence :
  maillage cartésien uniforme → **un seul bloc pour toutes les mailles** ; affine →
  `K_e = Σ G_e^{ab} K_ref^{ab}` (d² scalaires par maille) ; courbe → quadrature normale. Se combine
  avec le niveau : le Laplacien sur cartésien uniforme = un bloc de référence calculé à la
  construction, rien d'autre.
- Détection : test de dépendance sur le jaxpr (`dce_jaxpr`) avec comme entrées x, le jet ET les
  feuilles dynamiques de la forme / de la base / du mapping. Aucune déclaration demandée.
- ⚠ Niveau 1 : même un coefficient non entraînable mais dynamique (une viscosité qui varie dans un
  lot, `dynamic()`) se calcule à chaque appel, sinon `create_batch` garderait la valeur du premier
  modèle (cf. CLAUDE.md, « le critère pratique n'est pas la taille, c'est le LOT »).
- Niveau 0 : en arguments du jit, jamais en fermeture (constante HLO, cf. CLAUDE.md).

### Extraction de N par sonde de jet

Au point de quadrature `x_q`, le schéma donne à la weak form un faux `u` (et un faux `v`) qui
connaît sa valeur `c0` et son gradient `c1`. L'intégrande `I(x_q, jet_u, jet_v)` est linéaire en
`jet_v`, donc `N = ∂I/∂jet_v` (coefficients de `v` et de `∇v`), puis `D_q = ∂N/∂jet_u` par `jacfwd`.

- **Sonde naïve** (`c0 + c1 (y - x)`, autodiff en x) : exacte, mais ×3 plus lente que N écrit à la
  main sur NS, et elle **perd les blocs nuls de D** (XLA ne simplifie pas `y - x`).
- **Sonde retenue** : `jax.custom_jvp`, valeur `c0`, tangente `c1 · dy`, `symbolic_zeros=True` ;
  la pente lève une erreur si on la dérive encore (dérivée seconde : refus explicite, au lieu
  d'une hessienne nulle). Le terme `dc1 · (y - x_q)` est nul au point et omis. Fichier :
  `jetprobe.py`.
- Comme toutes les méthodes de ParamFunction (`gradient`, `jacobian`, `divergence`, `curl`,
  `advection`) passent par `jax.grad` / `jax.jacfwd`, la sonde marche sans les surcharger.

| Pas de N + D_q (NS, Taylor-Hood) | NS 2D, 180k points | NS 3D, 81k points |
|---|---|---|
| N écrit à la main | 6,9 ms | 11,2 ms |
| sonde naïve | 20,0 ms | 34,5 ms |
| sonde `custom_jvp` | 10,2 ms | 17,9 ms |
| forme écrite directement sur les jets | | 11,3 ms |

Le ×1,5 restant vient de l'empilement des dérivations à travers les fonctions, pas de la règle de
la sonde (variantes sans additions de zéros : identiques). Sur l'assemblage complet : +5 % (NS 3D)
à +11 % (NS 2D). Ne revient pas à chaque itération Krylov (N, D une fois par Newton). À
re-mesurer en DG explicite (S6), où le résidu est recalculé à chaque pas.

**Vraies weak forms de scimba** (`scimba_probe.py`, 100k points) : passent toutes **sans
modification**, résultat identique à la sonde naïve (écart 0) : Laplace, Elliptic A(x), NLElliptic,
Helmholtz k(x), Helmholtz + PML, Stokes, NS 2D, NS 3D. Entrées non nulles de D : Stokes 2D 8/81,
NS 2D 16/81, NS 3D 33/256.

**Inventaire** : sur 35 fichiers définissant une weak form, 2 utilisent des dérivées secondes
(`grad_shafranov_fem.py`, Monge-Ampère Picard) : restent sur le chemin actuel. Aucune weak form
n'appelle `jax.jacfwd` / `jax.grad` directement sur `u` (les 4 occurrences trouvées sont hors des
formes).

### Structure de D (blocs nuls) et cas D constant

- Détection par le jaxpr : `jacfwd` **par bloc d'essai** puis `partial_eval.dce_jaxpr` (API privée
  de JAX). Un seul `jacfwd` sur tout le jet puis découpage mélange les blocs et ne voit plus rien.
  Sur NS : 10 blocs nuls sur 16, identiques à la version à la main avec la sonde retenue.
- Le même test dit si D dépend du jet (sinon problème linéaire : D calculé une fois, un Newton) et
  de x / de la région (sinon D = constante × géométrie). Vérifié : `2 j` → (x: non, jet: non),
  `(1 + x0²) j` → (oui, non), `(1 + u²) j` → (non, oui).
- D constant : le jit ne déduplique PAS les mailles identiques, il faut le savoir. Niveaux :
  cartésien uniforme → un seul bloc de référence ; affine → `K_e = Σ G_e^{ab} K_ref^{ab}` (d²
  scalaires par maille, représentation tensorielle FFC) ; courbe → quadrature. Plus tard (S3) :
  sommes de Kronecker, diagonalisation rapide.

### Blocs élémentaires par champ (`blocks.py`)

| `Bᵀ D B`, Taylor-Hood | B dense | B par champ | + saut du bloc p-p | + saut de tous les sous-blocs nuls |
|---|---|---|---|---|
| NS 2D Q2/Q1, 20k mailles | 46,7 ms | 26,6 | 24,0 | 22,0 |
| NS 3D Q2/Q1, 3k mailles | 155,0 | 143,6 | 140,6 | 116,6 |

Le multi-space calcule déjà `blocks[eq][t]` par paire (équation, espace)
(`EllipticFEschemeMultiSpace.element_matrices`) : même format, on saute les paires nulles.

### Base apprise (`learned_basis.py`, maquette)

Base = petit réseau donnant k fonctions ; NLElliptic 2D ; B recalculée à chaque appel.

| Cas | blocs (`jacrev` sur les ddl) | rapide (B recalculée) | avec gradient en θ |
|---|---|---|---|
| k=9, largeur 32, 4000 mailles | 21,1 ms | 7,3 ms (×2,9) | 157 → 24 ms (×6,6) |
| k=9, largeur 64 | 43,8 | 11,5 (×3,8) | 312 → 43 (×7,2) |
| k=16, largeur 32, 2000 mailles | 28,3 | 9,8 (×2,9) | 228 → 31 (×7,4) |
| k=25, largeur 32, 1000 mailles | 33,9 | 15,9 (×2,1) | 270 → 42 (×6,4) |

Blocs identiques (3e-16). ⚠ Le chemin blocs est une MAQUETTE : comparer au vrai
`blocks_and_rows` en S1. Mémoire : B par point (pas de partage de référence) pour une base apprise,
calcul par paquets de mailles en 3D.

### S1 révisé (`EllipticFEscheme_fast`)

1. Sonde de jet (`custom_jvp`) dans un module à part, tests : valeur, gradient, refus des dérivées
   secondes.
2. Extraction : weak form + liste des espaces → N(x, jets), structure de D, dépendance en u et x.
3. Tables par espace (valeurs, gradients aux points) + géométrie (`stored_volume_geometry`).
4. `EllipticFEscheme_fast` : même constructeur et mêmes méthodes qu'`EllipticFEscheme` ; ne
   remplace que le résidu et les blocs (format multi-space), tout l'aval est réutilisé
   (solveurs, relèvement Dirichlet, multigrille). `known_field` lit les tables ; `per_region` /
   `RegionValue` lisent une valeur par maille.
5. Oracle contre `EllipticFEscheme` (résidu, opérateur, gradient) : Laplace, Elliptic,
   NLElliptic, Helmholtz, petit maillage.
6. Mesure de l'assemblage contre le chemin actuel, Q1 et Q2 en 2D (porte : ≥ ×5).
7. Fin de S1 : base apprise de scimba, contre le vrai chemin blocs.

### À ne pas oublier (Franck, 2026-10-02) : propager les gains au lisseur et à la multigrille

- Le schéma rapide rend les blocs au MÊME format qu'`EllipticFEscheme` : Jacobi, bloc-Jacobi,
  Schwarz et les niveaux grossiers Galerkin sur les blocs (`galerkin_blocks`) en profitent sans
  rien changer. À VÉRIFIER par la mesure, pas à supposer (setup MG Q2 2D : blocs fins = 20 % de la
  relinéarisation, le reste = extraction des blocs du lisseur, inversion, Galerkin grossier).
- Gains propres au chemin rapide, à ajouter : diagonale (point et bloc ponctuel) lue directement
  depuis les tables (`diag_i = Σ_q w B_iᵀ D_q B_i`), sans assembler les blocs ; niveaux grossiers
  rediscrétisés par le chemin rapide (tables par niveau, précalculées) ; D_q du niveau fin
  restreint aux niveaux grossiers plutôt que réévalué.
- Mesure dédiée dans l'étape benchmarks : setup MG et coût par cycle, blocks contre fast.

### Avancement S1 (2026-10-02, après-midi) — code NON COMMITÉ

- `galerkin/jet_probe.py` + `test_jet_probe.py` (8 tests) ; `fem/elliptic_fe_scheme_fast.py` +
  `test_elliptic_fe_scheme_fast.py` (10 tests : oracle résidu / blocs / opérateur sur 7 cas, refus
  des dérivées secondes à la construction, motifs de zéros attendus). `EllipticFEscheme` : volume
  sorti en `_volume_rows` / `_volume_blocks_and_rows` (comportement inchangé, 9 tests blocs FEM OK).
- Tables par dérivation des contrats de l'élément (`local_expansion_from_gathered`,
  `local_test_expansion_pure`) : générique pour tout élément. Stockées à la construction si rien
  n'est entraînable (`_leaf_status` sur bases et mapping), sinon recalculées.
- **Leçon (Franck : « sans stockage on perd, comprendre pourquoi »)** : la perte Helmholtz ne
  venait pas des tables mais de la contraction dense (6 ms sur ~9) : plus des 3/4 de ses
  multiplications portent sur des zéros (table d'essai diagonale par composante, D réduit 8/36).
  La dérivation automatique du chemin actuel les sautait d'elle-même.
- **Plan de blocs** (`_build_block_plan`) : tables identiques entre mailles (cartésien uniforme)
  + espace nodal (composantes indépendantes, même table scalaire) + zéros de D → un GEMM par paire
  (équation, composante d'essai) contre des produits de référence précalculés.
- Mesures Q2 32×32 (Q1 64×64), blocs + résidu, actuel → rapide : Laplace Q1 6,49 → 0,54 ms (×12),
  Laplace Q2 2,17 → 0,58 (×3,7), NLElliptic 2,74 → 0,78 (×3,5), Helmholtz 3,27 → 3,50 (×0,9).
  Résidu seul ×1,6 à ×3,2. Compilation (1er appel) ÷2 à ÷3.
- **Décision (Franck)** : zéros de D par SONDAGE pour avancer (D en tous les points, jets
  aléatoires, feuilles flottantes de la forme perturbées, 3 tirages) + test contre le dense ; un
  interpréteur de masques booléens sur le jaxpr (prudent par construction, cf.
  SparseConnectivityTracer.jl, ~1 jour) le remplacera quand le chemin rapide sera validé partout.
  Le jaxpr standard ne voit les dépendances que tableau par tableau : exact entre variables
  séparées, aveugle entre composantes d'un même champ.
- Prochain : jet de test SCALAIRE recopié sur les composantes (le v de test est le même φ sur
  toutes) → N et D ÷2 sur Helmholtz ; puis géométrie affine repliée dans D (plan hors cartésien
  uniforme), espaces multi-variables, bords.
- Suite (même jour) : jet de test SCALAIRE (plan actif) + N et D calculés POINT PAR POINT (jvp par
  direction à l'intérieur du vmap des points). Global « une jvp par direction sur tous les points »
  1,20 ms contre 0,68 ms point par point (N + D, Helmholtz Q2 32²) ; la transposition finale n'y
  est pour rien (1,14 ms sans), programmes de même taille (146 / 150 instr.) ; cause probable =
  ordre des axes (directions à l'intérieur), NON vérifiée par un profil. ⚠ J'avais d'abord annoncé
  « 0,23 contre 1,0 ms » : comparaison fausse (D seul, sans N, jacfwd côté test).
  jacfwd côté test : mieux pour Helmholtz, moins bien pour Laplace / NLElliptic → jacrev gardé.
- Mesures (blocs + résidu, actuel → rapide) : Laplace Q1 64² 6,81 → 0,53 ms (×12,9), Laplace Q2
  32² 2,15 → 0,50 (×4,3), NLElliptic Q2 2,66 → 0,83 (×3,2), Helmholtz Q2 3,18 → 1,42 (×2,2).
  Résidu seul ×1,3 à ×3,5. 27 tests ciblés OK, ruff + pydoclint propres.
- **Géométrie repliée dans D (même jour)** : plus besoin de tables identiques entre mailles. Base de
  référence vérifiée EXACTEMENT sur les tables (valeurs égales partout ; gradients de la maille c =
  `A_cq` · gradients de la maille 0, `A = J_c⁻ᵀ J_0ᵀ`, moindres carrés + reste nul) ; `diag(1, A)`
  et le rapport des poids (det J) repliés dans D point par point ; zéros sondés sur le D REPLIÉ (une
  maille tournée mélange les gradients). Une base qui n'est pas l'image d'un élément de référence
  (spline, base apprise) échoue au test et garde le chemin dense.
- Tests : +20 (maillage étiré par mapping et non structuré à nœuds déplacés, Q1 / Q2 × Laplace,
  NLElliptic, Helmholtz, Stokes et NS en ESPACE UNIQUE), plan actif + géométrie repliée vérifiés ;
  30 tests OK.
- Mesures Q2 32², blocs + résidu (actuel → rapide) : étiré Laplace ×2,9, NLElliptic ×2,3, Helmholtz
  ×1,7, Stokes ×3,4, NS ×7,7 ; non structuré Laplace ×3,3, NLElliptic ×3,0, Helmholtz ×1,7, Stokes
  ×3,5, NS ×8,4 (34,2 → 4,1 ms). Résidu seul ×1,8 à ×3,4. Compilation ÷2 à ÷4.
- Reste à faire côté mémoire : les tables PAR MAILLE sont encore stockées (servent aux jets et aux
  lignes du résidu) ; à remplacer par B̂ + géométrie aux points. Puis multi-espace (NS Taylor-Hood),
  bords.

### MG, lisseurs et coût de setup (2026-10-02, soir)

- Solve de bout en bout SANS préconditionneur : ×1,0-1,4 seulement, car les itérations Krylov
  appliquent les MÊMES blocs stockés dans les deux chemins (Laplace : assemblage 23 % du solve ;
  NLElliptic GMRES : 11 % ; NS espace unique GMRES nu : 0,05 %). Amdahl : le rapide ne paie de bout
  en bout que là où l'on assemble souvent, ou avec un préconditionneur qui réduit les itérations.
- Benchmark `geometries_2d` (FEM Q2, ~16k ddl, linéaire, caches vidés par ligne) : au départ le
  setup du rapide était ×2-3 PLUS LENT (préparation à la construction, une par niveau de MG).
  Corrections, mesurées une à une :
  1. sondage des zéros entièrement dans UN jit (était eager op par op : −0,44 s par schéma) ;
  2. motif de zéros NON replié mis en cache par forme (`_ZERO_PATTERNS`, clé = treedef du pde) ;
     motif replié = produit booléen avec le motif de la géométrie (sur-ensemble, sûr) ;
  3. préparation PARESSEUSE, déclenchée dans `tree_flatten` (seul passage obligé vers un jit ;
     les points d'entrée seuls ne suffisaient pas : le lanceur du benchmark jitte le schéma
     directement) ; garde anti-récursion `_PREPARING` ;
  4. `galerkin_level_scheme` rend une copie marquée « jamais préparée » : les niveaux MG Galerkin
     reçoivent leurs blocs d'en haut (2 niveaux sur 3 préparés pour rien, 0,2 s chacun) ;
  5. espace nodal (`VariablesFE`, contrats `iv,qiv->qv` / `i,qiv->qv`, même base essai / test) :
     table de TEST seule (la table d'essai s'en déduit par le contrat) ; vérifications numpy en
     matmul (0,09-0,19 → 0,02-0,06 s).
  Préparation du niveau fin à froid : 0,50 → 0,35 s (carré), 0,62 → 0,42 s (non structuré) ;
  0,2 s quand le motif de la forme est en cache.
- Ratios actuel / rapide, total setup + 1er solve : 0,86 à 1,07 (MG Jacobi / Chebyshev / Schwarz
  1,00-1,07 ; le 0,86 = 1re ligne du processus, qui paie le sondage). Itérations et coût par
  itération identiques. Cible Franck sur cas simples : ×1 à ×1,5 → tenue sauf 1re ligne.
- Tests : 105 ciblés OK (dont MG Galerkin sur le schéma rapide : mêmes blocs, grossier non préparé).
- Suite demandée : Helmholtz + laplacien décalé (CSL), puis 3D Q3.

### Cas plus durs (2026-10-02, soir)

- **Helmholtz CSL** (benchmark `helmholtz_shifted_laplacian` réduit : Q1, 96², k = 60 pour garder
  k·h ≈ 0,63 ; ⚠ à k = 100 sur 96² le BiCGSTAB plafonne à 300 it dans les deux chemins) :
  1re exécution ×0,93 / ×0,97 / ×0,73 (homogène 1 src, 4 src, hétérogène), 2e ×0,91 / ×0,89 /
  ×0,92. Itérations identiques (16, 16, 23). Cas DÉFAVORABLE : Q1 (assemblage déjà bon marché),
  préparation non amortie ; hétérogène = 2 formes sondées.
- **3D Q3** (6³ mailles, 6 859 ddl Laplace / 13 718 Helmholtz) : blocs + résidu ×38 (Laplace
  uniforme), ×45 (Helmholtz uniforme), ×9 / ×22 (étiré) ; résidu ×5 à ×60 ; solve CG Laplace 2e
  exécution ×16 (uniforme) / ×6,3 (étiré), à froid ×3,8 / ×3,4 ; mêmes itérations, |du| 5e-15 /
  9e-12. Ici le gain se voit de bout en bout, même en solve linéaire unique.
- **MHD current hole** (200 pas, Q2, 27 364 ddl, BlockSchur + MG, matrice d'itération gardée
  `jacobian_steps=10`) : physique identique (E_mag 0,002599045, E_kin 1,566702e-12). Total
  34,7 → 37,6 s (×0,92) : hiérarchies de préconditionneur 4,4 → 6,1 s, boucle en temps ~22 → 21 s.
  PAS le cas favorable attendu : l'opérateur d'étage n'est réassemblé que rarement (matrice
  gardée), le pas est dominé par les cycles MG du BlockSchur. 1 repli dense restant (avertissement)
  à identifier.
- Corrections nécessaires pour la MHD : préparation sous `jax.ensure_compile_time_eval()`
  (schéma relinéarisé DANS un pas de Newton tracé) ; copie de préparation avec TOUTES les feuilles
  tracées rendues concrètes ; préparation aussi dans les crochets de volume (une méthode statique
  appelée directement n'aplatit pas le schéma). Test strict ajouté (aucun repli dense). 33 tests OK.

### Profil MHD (2026-10-02, fin de journée) — trois manques trouvés, NON CORRIGÉS (pause)

Script : scratchpad `mhd_profile.py` (20 + 20 pas, JAX_LOG_COMPILES, timers par poste).
Setup : 93 compilations (actuel) contre 364 (rapide) ; préparation 6,9 s sur 8 schémas
(sondage des zéros 4,4 s, tables 2,4 s) ; pas en régime 35 ms (actuel) / 38 ms (rapide).

1. **Le résidu d'étage de CHAQUE PAS passe par le repli dense** (`newton.residual_at` →
   `_volume_rows`, schéma non préparé). Cause : `prepare()` refuse si `variables` contient une
   feuille tracée, or le schéma d'étage porte l'ÉTAT (ddl) tracé ; les tables ne lisent que base
   et maillage. Pire que rien : le repli recalcule les tables DANS la trace. Correctif écrit (non
   appliqué, interrompu) : tester seulement `(trial_basis, test_basis, mesh)` ; la copie de
   préparation rend déjà concrètes toutes les feuilles tracées.
2. **Tables recalculées par schéma** (8 calculs au setup sur 2 espaces, et 0,4 s à CHAQUE appel
   de `scheme.solve` en régime). Correctif écrit (non appliqué) : cache des tables par VALEUR de
   l'espace (treedef + octets de (base, maillage) + n_comp), LRU de 8.
3. **Sondage des zéros : 11 formes sondées**, le cache par treedef du pde rate dès qu'un `lambda`
   neuf est dans la forme (Laplaciens de niveau `f=lambda x: 0.0`). ~0,4-0,5 s de compilation
   par forme → remonte la priorité de l'INTERPRÉTEUR de masques booléens sur le jaxpr (sans
   compilation).
4. Restant connu : `known_field` (état précédent, valeurs d'étage) réévalué par la base point par
   point dans le chemin rapide, au lieu d'être lu dans les tables → le résidu d'étage ne profite
   qu'à moitié du stockage.

Reprise proposée : 1 + 2, puis `known_field` par les tables, puis re-profil MHD ; interpréteur
de masques ensuite.

### Profil MHD : corrections appliquées (2026-10-02, nuit) — NON COMMITÉ

Mesures `mhd_profile.py` (20 + 20 pas, Q2, 27 364 ddl), chemin actuel → rapide :
setup 1,95 + 4,03 s → 2,16 + 5,72 s ; 20 premiers pas (compil.) 12,64 → 6,94 s ; régime
35 → 26 ms/pas (×1,35) ; total 40 pas 19,3 → 15,3 s (×1,26), l'écart croît avec les pas.
Replis denses 3 → 0. Compilations du setup 364 → 302 (actuel : 93).

1. Préparation refusée seulement si BASE ou MAILLAGE sont tracés (plus l'état) ; la copie de
   préparation rend concrètes toutes les feuilles tracées.
2. Tables par VALEUR d'espace (`_space_tables`, LRU 8) : 8 → 3 calculs ; 0,4 → 0,04 s par appel
   de `solve` en régime.
3. Plan construit DANS la trace (`_prepare_in_trace`) pour un espace tracé dont la STRUCTURE a été
   vérifiée concrètement avant (`_VERIFIED_SPACES`) : tables tracées (hissées hors de la boucle),
   géométrie toujours repliée, motif du cache sinon complet. C'était le résidu d'étage de chaque
   pas (Newton, linéarisation, recherche linéaire) : 38 → 27 ms/pas.
4. `known_field` lu dans les tables (`TablePoint` dans abstract_weak_form) pour un champ sur le
   MÊME espace (contrat nodal + même treedef de base) ; test strict compte les lectures.
   ⚠ La forme de Schur lit l'état 4 composantes depuis un espace scalaire : treedef différent →
   chemin actuel (correct). Pas de hessienne pour un champ connu lu ainsi (erreur explicite).
5. Motif de zéros : clé par PROGRAMME de D (`_program_key` : jaxpr tracé avec le schéma en
   ENTRÉE, DCE, adresses retirées, constantes par valeur) → 4 Laplaciens à lambda neuf = 1
   sondage ; contre-test : matrices constantes différentes → plans différents. Mais la clé coûte
   ~0,37 s de traçage par schéma.
6. Règle de sondage AU COÛT : forme multi-composantes toujours sondée ; forme scalaire sondée
   seulement si la contraction complète ≥ `PROBE_FLOPS` = 2e8 (3D Q3 6³ : 1,8 Gflop → sondé,
   blocs 3,3 ms au lieu de 11,9 ; Laplaciens MHD 2D Q2 : 40 Mflop → plan complet, pas de
   sondage). ⚠ Le refus des dérivées secondes arrive alors au 1er assemblage au lieu de la
   préparation (toujours explicite).
7. 3D Q3 après tout ça : blocs ×36 / ×39 (Laplace / Helmholtz uniforme), ×7,8 / ×22 (étiré) ;
   CG ×16 / ×6,4 en régime, ×3,6 / ×3,3 à froid. ⚠ 1er assemblage à froid 1,5-2 s (préparation 3D).

Tests : 138 ciblés OK (dont 38 du chemin rapide). Reste : le setup MHD (+1,9 s) = clés de
programme + sondages des formes multi-composantes → l'interpréteur de masques booléens les
supprimerait ; Schur lisant un état multi-composantes par les tables.
- **Run MHD complet** (3 000 pas, `mhd_full.py`, temps par bloc de 100 pas) : RAPIDE terminé en
  155 s (setup 15,4 s, 1er bloc 9,3 s, puis 32-35 ms/pas en phase linéaire, 52-53 ms/pas une fois le
  kink développé) ; ACTUEL coupé à t = 1 600 (setup 11,8 s, 1er bloc 16,0 s, 42 ms/pas puis
  48-54 ms/pas). À t = 1 600 : 95,1 → 78,1 s (×1,22) ; ratio par pas stable ~×1,24-1,25 dans les deux
  phases ; extrapolé ~185 → 155 s (×1,2) sur le run complet. Physique identique (E_mag au chiffre
  près). Référence de Franck : ~3 min (et non 18), cohérent.

### Ordre, multi-sources, coût d'une itération (2026-10-03)

- **2D Q2 → Q4 à ~16 600 ddl** (`bench_nd.py`) : blocs + résidu Laplace uniforme ×4,7 / ×16,5 / ×23,7
  (étiré ×3,6 / ×9,2 / ×12,1) ; Helmholtz ×2,8 / ×4,0 / ×4,6 (étiré ×1,7 / ×2,9 / ×3,3 ; le
  ponctuel N, D domine, ~4-8 ms quel que soit l'ordre) ; résidu Laplace ×12 / ×21 / ×30 ; solve CG
  en régime ×1,35 / ×1,60 / ×1,63 (étiré ×1,17-1,41), à froid ×2,1-2,6. 1er assemblage à froid
  0,9-2,6 s (préparation).
- **Multi-sources** (`bench_multisource.py`, même opérateur) : MÊME API (`solve_pure_batch`) ;
  application des blocs ×3,3-3,7 par vecteur à 16 vecteurs ; solve CG ×1,6-2,2 par source à 16
  sources ; à 16 sources actuel ≈ rapide (assemblage amorti, tout est dans l'application).
- **Coût d'une itération** (`bench_apply*.py`) : ELL/CSR global PLUS LENT sur CPU sauf 2D Q2
  (doublons éliminés seulement ×1,08-1,39 ; lecture dispersée). ⚠ Mes mesures « appel isolé »
  étaient gonflées par l'aplatissement du schéma à chaque appel (182 µs contre 93 µs DANS une
  boucle compilée) : le ×1,96 annoncé pour le routage était un ARTEFACT. Mesuré dans un fori_loop :
  routage par gather (= matrice de routage de TensorGalerkin, forme ELL) ×1,10 / ×1,14 / ×1,20 /
  ×1,01 (carré, disque mappé, non structuré, Gmsh MHD) → NON retenu. Le produit est limité par la
  bande passante (relire les blocs) ; float32 ×1,1-1,2 → non retenu.
- Leviers restants sur l'itération (à mesurer DANS une boucle) : bloc partagé (opérateur constant
  en espace), sans matrice avec D aux points + factorisation par somme (ordre élevé, 3D), lots de
  seconds membres (déjà là). Puis moins d'itérations (préconditionneur).
- Règle de mesure retenue : toujours mesurer le coût d'une itération DANS une boucle compilée,
  jamais en appel jitté isolé (coût d'aplatissement du schéma).
- **Sans matrice vs blocs stockés, DANS une boucle compilée** (`bench_matfree.py`, Laplace sans
  Dirichlet, vérifié contre les blocs) : sans matrice tables denses ×0,32-0,37 (2D Q2/Q4, 3D Q2),
  ×0,75 (3D Q3) ; factorisé par somme (naïf, tensordot sur axes 4-5) ×0,17-0,66 → PLUS LENT
  partout sur CPU (recalcul > lecture économisée). Bloc partagé (maillage uniforme, opérateur
  constant) ×1,15 (2D Q2), ×1,57 (2D Q4), ×1,82 (3D Q2), ×3,18 (3D Q3). Conclusion CPU : blocs
  stockés = meilleure application ; leviers sur l'itération = bloc partagé (axe « D constant en
  espace ») et lots de seconds membres ; sans matrice seulement si mémoire limitée ou GPU (non
  mesuré). Bloc partagé = détection structurelle (jaxpr : D indépendant du jet, de x, de la maille)
  + géométrie identique ; ⚠ MG / lisseurs lisent les blocs PAR MAILLE (à développer ou à adapter).

### Suite (Franck, 2026-10-03)

- Poussé : 2d56c827 (rebasé au-dessus de 3c5d8fb2).
- **Objectif principal : la MHD 3D.** C'est le régime où le chemin rapide paie (3D, ordre ≥ 2 :
  assemblage ×9-45, solve CG ×6-16 en Q3). Chemin vers elle : multi-espace (plusieurs champs,
  blocs par paire), espaces H(curl) / H(div) (Nédélec pour B, Piola dans la géométrie repliée),
  champs définis par post-traitement (B = ∇ψ × e_φ, §3 bis), puis DG.
- **DG : optimiser aussi la PROJECTION** (Franck) — projections L2 sur l'espace discret (DG et FEM :
  `CellProjector`, `galerkin_projector`, reprojections), qui calculent ∫ f φ_j et la masse par
  maille : mêmes tables aux points, même lecture une fois par point, à mesurer quand on fera le DG.

### Multi-espace (2026-10-03)

- `EllipticFEschemeMultipleSpaces_fast` (+ `EllipticSaddleScheme_fast` par héritage multiple :
  la classe point selle ne change que le solveur). Par espace de test s : une sonde d'essai PAR
  ESPACE, jet de test scalaire sur s (zéro ailleurs, comme le chemin général) → N_s et D_{s,t}.
  Paires (s, t) nulles lues EXACTEMENT sur le jaxpr (chaque espace d'essai = entrée séparée) :
  pression-pression de Stokes / NS jamais calculée. Dans une paire non nulle, toutes les entrées
  (pas de sondage en v1). Tables de chaque espace aux points du maillage de s, géométrie commune
  (vérifiée sur chaque espace), produits P_{s,t} pour ordres mixtes. Hors cadre (non nodal,
  post-traitement, base apprise) → chemin général du parent. Mode « jvp » = jvp du résidu rapide.
- Parent : volume sorti en `_volume_rows_eq` / `_volume_blocks_and_rows_eq` (23 tests multi-espace
  OK). Tests : 8 (Stokes TH, NS TH, couplé Q2+Q1 × uniforme / étiré : résidu, blocs, jvp ; paire
  p-p sautée).
- Mesures (`bench_multispace.py`) : blocs + résidu ×4,7-5,3 (uniforme), ×2,6-3,1 (étiré) ; résidu
  ×2,9-7,5 ; jvp ×2,5-6,7 ; compilation ÷2-3,6 ; préparation 0,4 s (1,9 s le 1er schéma).
- **Cavité NS 32² Re 400** (`ns_cavity_bench.py`, PCD + Schwarz, préconditionneur reconstruit à
  chaque Newton) : 2e exécution 8,5 → 5,9 s (×1,44), 1re 12,9 → 11,8 s ; Newton 4, FGMRES 111,
  résidu 7e-9, écart Ghia 0,1696 : IDENTIQUES.

### Nédélec / RT (2026-10-03)

- Le repli dense (tables par maille) était déjà JUSTE pour RT et Nédélec (tests : ordres 0 et 1,
  uniforme / étiré), mais lent à l'ordre 0 (×0,5-0,9 sur les blocs).
- **Plan vectoriel** (`_build_vector_plan`) : un coefficient par face / arête × une fonction de
  base VECTORIELLE, signe d'orientation, Piola. Relation vérifiée EXACTE : table non signée de la
  maille c = `M_c(q) @ T_ref`, `M_c` carte du jet ENTIER (valeurs + gradients, n_j = d(1+d)) qui
  porte Piola et géométrie (moindres carrés, reste nul exigé). Signes sur lignes et colonnes.
  Uniforme (pas de `M_c`) : un GEMM contre `w T_ref ⊗ T_ref` (XLA le réduit à UN produit quand D
  est le même partout). Avec géométrie : contraction point par point avec la table physique
  `M_c T_ref` reconstruite à la volée — ⚠ le GEMM coûte n_j² k² par point contre n_j² k + n_j k²
  (×6 pour n_j = 6), et `einsum(optimize=True)` choisissait un mauvais ordre (12,7 ms contre 4,7) →
  ordre FIXÉ à la main (D X par point, puis une contraction (points × jet) par maille).
- ⚠ Hypothèse réfutée en chemin : « le repli de géométrie à 3 opérandes est mal contracté » —
  le remplacer par des matmul n'a rien changé ; la vraie cause était la forme GEMM + l'ordre
  d'einsum de la contraction des blocs.
- Mesures 32² (`bench_vector_elements.py`), blocs + résidu : ordre 1 uniforme ×5,6-7,2, étiré
  ×2,6-2,7 ; ordre 0 étiré ×1,3-3,1, uniforme ×0,6-0,7 (k = 4 : le chemin actuel est déjà quasi
  gratuit) ; résidu ×1,1-11,9 ; compilation ÷3-5. Pas de sondage des zéros pour le plan vectoriel
  (le repli de `M_c` plein les détruirait).

### Unification : un seul moteur (2026-10-02), NON COMMITÉ

- `fast_assembly.py` remplace les deux moteurs : `elliptic_fe_scheme_fast.py` 1 519 → 108
  lignes, `elliptic_fe_scheme_multi_space_fast.py` 649 → 148 (adaptateurs : `_fast_spaces`,
  `_fast_test_spaces`, crochets de volume). Un plan par espace test (`TestPlan`), une disposition
  par espace (`Layout` : `"nodal"` = blocs 1+d partagés par les composantes, `"field"` = bloc
  vectoriel signé), une règle `T_c = M_c T_0` pour tous, modes `ref` / `cell` / `live`.
  Mono-espace = multi-espace à un espace.
- Pièges rencontrés, tous mesurés :
  1. Plans en `NamedTuple` reconstruits en tuples nus par la classification pytree →
     dataclasses gelées.
  2. `M_c` par moindres carrés : bruit 1e-11 hors de diag(1, J⁻ᵀ) (lignes valeur ~1, gradient
     ~1/h) → le pliage croyait D plein (9 entrées au lieu de 2). Mise à zéro relative PAR
     CONTRIBUTION, exactitude recontrôlée. L'étirement séparable garde 2 entrées (l'ancien 4).
  3. **Appliquer les cartes `M_c` par einsum/matmul = un petit produit par lots par point sur
     CPU** : jets 3D Q3 étirés 4,35 ms contre 0,46 en produit + somme fusionnés (`_apply_maps`).
     Exception mesurée : carte 6×6 d'un champ vectoriel appliquée à UN vecteur (einsum
     meilleur, résidu RT1 1,1 contre 1,5 ms) ; appliquée aux k colonnes, la fusion regagne.
     C'est le plus gros gain de l'unification (voir tableau).
  4. Stratégie GEMM/point : un modèle de flops « pliage compté » se trompait dans les deux sens
     (RT0, Taylor-Hood) ; rien n'est limité par les flops à ces tailles. Règle des anciens
     moteurs rétablie : champ vectoriel replié → point par point ; nodal → flops ×3.
  5. N calculé à part du jvp = une trace de la forme de plus (MHD +1,2 s / 100 pas) → N =
     sortie primale du jvp.
  6. DCE des paires nulles lancé en mono-espace et à chaque niveau MG → court-circuité + cache.
  7. Sondage : « multi-composantes toujours sondé » appliqué au multi-espace = cavité NS
     11,8 → 14,9 s au 1er solve → règle AU COÛT SEUL, flops comptés avec n_eq·n_rep (oubliés
     avant). MHD (6e8) et 3D Q3 (2e9) restent sondés ; Helmholtz Q2 32² non (+0,2 ms par
     assemblage, −0,65 s de setup).
  8. Un seul GEMM pour tous les (e, o) quand ils gardent les mêmes entrées (Stokes 1,8 →
     1,4 ms) ; regrouper un motif mixte coûte un gather + scatter (Helmholtz Q4 4,7 → 7,7).
  9. ⚠ Faux suspect : « poids sur N d'abord » dans `_rows` n'apportait rien et faisait passer la
     compilation du résidu RT0 de 0,05 à 0,72 s → annulé.
- A/B même machine, ancien (HEAD b96eb6c1) → unifié, ms par assemblage blocs+résidu sauf mention :

  | cas | ancien | unifié |
  |---|---|---|
  | 2D Q4 Laplace uniforme / étiré | 1,2 / 1,9 | 1,0 / 1,2 |
  | 2D Q4 Helmholtz uniforme / étiré | 4,8 / 6,7 | 3,9 / 4,6 |
  | 3D Q3 6³ Laplace uniforme / étiré | 3,8 / 15,2 | 3,4 / 3,6 |
  | 3D Q3 6³ Helmholtz uniforme / étiré | 11,6 / 23,1 | 13,2 / 12,3 |
  | 3D Q3 résidu Helmholtz étiré | 5,0 | 1,2 |
  | Stokes TH 32² uniforme / étiré | 1,4 / 2,5 | 1,4 / 1,7 |
  | NS TH 32² uniforme / étiré | 2,0 / 3,2 | 1,9 / 2,2 |
  | RT1 / Nédélec1 étiré | 7,9 / 8,1 | 7,2 / 6,2 |
  | RT0 / Nédélec0 uniforme | 3,8 / 4,1 | 4,0 / 4,6 |
  | cavité NS Re 400, 1er / 2e solve (s) | 11,8 / 5,9 | 11,3 / 5,5 |
  | MHD current hole, 100 pas (s) | 24,2 | 24,0 |

  Itérations et physique identiques (cavité 4 Newton / 111 FGMRES, MHD E_mag au chiffre près).
  CG 3D Q3 étiré en régime 0,029 → 0,017 s.
- Tests : 113 ciblés OK. A/B par `PYTHONPATH=<worktree>/src` (prime sur l'install éditable).

### Un seul solve, schéma neuf : le setup (2026-10-02)

- `fresh_solve.py` : processus neuf, construction + préparation + compilation + solve. Avant :
  le rapide PERDAIT ~0,3 s fixes (2D Q1/Q2 Laplace 0,66-0,74 s général contre 0,95-1,09 s).
- Cause : `jax.ensure_compile_time_eval()` autour de toute la préparation → exécution op par op,
  73 compilations contre 15 (58 venant de la préparation). Ce contexte n'est utile que DANS une
  trace (Newton tracé) : appliqué seulement là (`core.trace_state_clean()`).
- Après : 16 compilations ; rapide 0,39-0,50 s contre 0,64-0,74 s général (×1,5-1,7) ; 3D Q2 8³
  0,90 → 0,77 s. Cavité NS 1er solve 11,3 → 9,8 s ; MHD 100 pas 24,0 → 21,5 s, contre 28,5 s en
  général (×1,33 de bout en bout, E_mag identique).
- ⚠ Helmholtz avec le solveur par défaut (CG) ne converge pas (169 000 itérations) : mesure
  sans objet, identique dans les deux chemins.

### Transparence : le moteur DANS EllipticFEscheme (2026-10-02)

- Plus de classes `_fast`. `EllipticFEscheme` et `EllipticFEschemeMultipleSpaces` (donc
  `EllipticSaddleScheme`, `TimeDiscreteFEscheme`) prennent `assembly="auto"` par défaut ;
  `assembly="general"` force le chemin général (oracle des tests). `DEFAULT_ASSEMBLY` de classe :
  `"general"` pour φ-FEM et les deux schémas de référence (ils remplacent tout l'assemblage).
- Règle `auto` (aucun seuil de taille : mesuré, le rapide gagne aussi sur un solve unique simple) :
  moteur partout où il s'applique ; repli général silencieux pour un espace post-traité, un
  élément sans contrat nodal/vectoriel, un élément vectoriel en multi-espace, une forme qui lit
  une dérivée seconde (rencontrée à la préparation ou au 1er assemblage, mémorisée par structure
  de forme), un espace tracé jamais vérifié (avertissement).
- Trois défauts que seule l'intégration montrait, corrigés :
  1. multi-espace à UN espace : la forme reçoit la fonction, pas une liste (`Spaces.single`) ;
  2. `u.freeze("dofsl")` (Picard de Grad-Shafranov) absent des sondes → arrêt de gradient sur
     valeur et pente du jet ;
  3. conteneur multi-patchs : le plan (en `aux_data`) suivait la géométrie de chaque patch (patch
     central affine sans carte) → groupes différents entre niveaux fin et grossier, projection
     Galerkin en erreur. `use_stable_plan()` (cartes gardées, support plein) appelé par le
     conteneur sur des COPIES. Disque 5 patchs Q2 : 1 groupe ; blocs+résidu 36,6 → 5,8 ms à
     21 000 ddl, schéma neuf + solve 4,06 → 3,66 s.
  Et un défaut latent de l'ancien `_fast` : `galerkin_level_scheme` ne rappelait pas celui
  d'`EllipticFEscheme` (échelles de bord d'un élément vectoriel non remises à zéro).
- Suite complète : 3 084 OK, 3 ignorés.

### Jets d'ordre 2 et inconnues post-traitées (2026-10-02)

- Sonde d'ordre 2 (`jet_probe2`) : valeur, gradient, hessienne ; une dérivée troisième lève
  `ThirdDerivativeError` (sous-classe de `JetOrderError`, comme `SecondDerivativeError`).
  Hessienne stockée en triangle supérieur : bloc de jet 6 en 2D (3 à l'ordre 1), 10 en 3D.
- Tables d'ordre 2 : même règle `T_c = M_c T_0`. ⚠ En Q1, plus d'entrées de jet que de fonctions
  de base : `M_c` n'est plus unique ni triangulaire par blocs, mais seuls les produits `M_c T_0`
  servent (jets, lignes, pliage) et ils sont exacts. Seule exception : la lecture des champs
  connus par les tables (bloc gradient de `M_c` seul) → chemin général de `known_field` à
  l'ordre 2 et pour un espace post-traité.
- Post-traitement : la sonde d'essai devient `Op(sonde)`, construite comme dans le chemin
  général (expansion en `ParamScalarFunction`, accesseur vers l'opérateur par le pytree vivant,
  variante `freeze("dofsl")`). Espaces nodaux mono et multi-espace ; les éléments vectoriels
  refusent le post-traitement partout.
- Choix de l'ordre : un seul ordre par schéma (essai et test), le plus bas qui lit la forme.
  On construit le plan à l'ordre 1 ; les traces que la préparation fait de toute façon (paires
  nulles, sondage) révèlent une dérivée seconde → ordre 2 ; dérivée troisième → chemin général.
  Une trace abstraite dédiée seulement si la préparation n'a rien tracé, avec les champs connus
  lus comme nuls (`known_fields_as_zeros`). Coût mesuré sur la MHD 100 pas : 1re version
  +1,7 s (une trace par forme, champs connus évalués par la base générale sur maillage courbe),
  puis +0,5 s (21,5 → 22,0 s). Solve unique 2D : +0,04-0,06 s.
- Piège rencontré : la trace de détection tournait hors des pré-calculs (Grad-Shafranov lit
  `pre_computed('psi_axis')`) → crochet `_preparation_context` (contexte des pré-calculs aux DDL
  courants). Et la préparation DANS une trace (RK4 chaleur) exigeait un ordre déjà connu →
  détection sur la copie concrète.
- Mesures `bench_order2.py`, Q2 32², général → rapide (blocs+résidu / résidu) :
  Laplacien de u (ordre 2) ×3,0 / ×2,1 uniforme, ×1,6 / ×1,3 étiré ;
  Op = u² (ordre 1) ×4,9 / ×3,4 uniforme, ×3,7 / ×2,1 étiré ;
  Op = ∂u/∂x (ordre 2) ×2,6 / ×2,3 uniforme, ×1,5 / ×2,3 étiré.
- Tests : 19 cas (3 cas × uniforme/étiré/non structuré × Q1/Q2, plus dérivée troisième en
  repli). Suite complète 3 101 OK.
- Pistes non faites : ordre séparé essai/test (le test ne lit presque jamais de hessienne ;
  coût actuel : lignes N et blocs test à 6 entrées au lieu de 3), ordre par espace en
  multi-espace, lecture des champs connus par les tables à l'ordre 2.

### DG : où va le temps, et la projection post-traitée (2026-10-02)

- `dg_profile.py`, Laplacien SIPG 2D 32², blocs+résidu : Q1 5,0 ms (volume 1,8, faces int. 1,1),
  Q2 6,4 (1,6 / 2,1), Q3 18,7 (9,7 / 6,0). Le reste (~3 ms) = faces de bord et ajouts.
- `dg_projection_profile.py` : projection classique 0,4-1,7 ms ; post-traitée (Op = u²)
  95-181 ms, ×100.
- ⚠ Hypothèse RÉFUTÉE : « le Newton local réévalue Op à travers la base ». Codée par tables +
  sonde (résidu Bᵀ W (Op(Tθ) − f), Jacobienne Bᵀ W D T) : 128 ms, PLUS LENT. La vraie cause : le
  `scan` de 20 itérations fixes, une maille convergée étant encore calculée. Une `while_loop`
  qui s'arrête quand toutes les mailles ont convergé : résultats IDENTIQUES au bit près, Q1
  144 → 20 ms, Q2 94 → 14, Q3 174 → 26 (×7). Les tables, ajoutées par-dessus : rien (Q2 17,6
  contre 13,9). Abandonnées. L'adjoint (`custom_vjp`) est inchangé, le gradient passe.
- Même motif dans le projecteur post-traité FEM (Newton GLOBAL, Jacobienne DENSE n_ddl²,
  20 itérations fixes) mais SANS `custom_vjp` : une `while_loop` y casserait `jax.grad`
  (personne ne s'en sert aujourd'hui). Non fait ; à faire avec un adjoint implicite, et la
  Jacobienne dense est le vrai problème de ce projecteur.

### DG : le volume par le moteur (2026-10-02)

- `VariablesDG` a le même contrat que le nodal FEM (`iv,qiv->qv` / `i,qiv->qv`), le bloc de la
  maille tenant lieu de connectivité : `_dg_contract` + `VariablesDG.local_test_expansion_pure`.
  `EllipticDGscheme(FastAssembly, Galerkin)`, `assembly=`, crochets `_volume_rows` et
  `_volume_blocks_and_rows` ; les faces restent sur le chemin général.
- Identique au chemin général à 1e-16 (Lagrange et Taylor, Q1-Q3, tables `ref` : la base de
  Taylor normalisée par h est une image linéaire de la maille 0 sur maillage uniforme).
- `bench_dg.py`, Laplacien SIPG 2D 32², général → rapide : blocs+résidu Lagrange ×1,5 / ×1,4 /
  ×1,8 (Q1/Q2/Q3), Taylor ×1,3 / ×1,7 / ×2,1 ; résidu ×1,1-2,6 ; compilation un peu plus courte.
  Les faces dominent maintenant.
- Pièges rencontrés (opérateur neuronal sur base DG apprise, `test_conditioned_galerkin`) :
  1. passe arrière : feuilles sentinelles `object()`, `tree_flatten` préparait → garde
     `_has_placeholders` ;
  2. plan construit DANS la trace pour une base apprise : la structure pytree du schéma change
     (plan en `aux_data`) et le `custom_vjp` du solve refuse la cotangente → pas de plan en
     trace pour une base apprise (chemin général), et pas d'avertissement dans ce cas.
- Suite complète 3 101 OK.

### DG : taille des paquets de blocs (2026-10-02)

- 512 mailles/faces par paquet, jamais réglé en DG, coûtait la moitié de l'assemblage une fois le
  volume rapide. Règle du CG reprise : `BLOCK_COLUMNS = 600 000` (une face compte ses deux
  mailles), `BLOCK_CHUNK` sans plafond. `dg_chunk.py`, blocs+résidu (512 / règle / tout) :
  Q2 32² 4,8 / 2,6 / 2,7 ms ; Q2 128² 77 / 47 / 45 ms (107 / 283 / 283 Mo) ; Q2 256²
  276 / 189 / 235 ms (352 / 700 / 1 135 Mo) ; Q3 64² 41 / 30 / 29 ms.

### DG : les faces intérieures par jets (2026-10-02)

- Diagnostic d'abord (`dg_faces` dans la session) : la base aux points de face ne pèse que 15-30 %
  des lignes de faces. Le coût était la différentiation du flux par rapport aux 2k coefficients
  test (18 en Q2, 32 en Q3), puis 2k reculs pour les blocs, alors que le flux ne lit que
  2 (1 + d) entrées de jet (6 en 2D).
- Chemin rapide (base scalaire partagée essai/test, sans post-traitement, les conditions de la
  branche « base partagée » existante) : tables de traces des deux côtés calculées une fois à
  la préparation (`_face_tables`, même `basis_values` + `jacfwd` que le chemin général),
  géométrie de face extraite par une méthode commune (`_interior_face_geometry`) ; par point,
  N = gradient du flux par rapport au jet test de chaque côté, D = jacfwd de N par rapport aux
  deux jets d'essai ; lignes et 4 blocs par contraction. Faces de bord : chemin général (0,1-0,4
  ms).
- Oracle `test_fast_assembly_dg.py` : Laplacien, advection-diffusion SIPG + upwind à coefficients
  variables, diffusion A(x, u) ; Lagrange / Taylor ; uniforme / étiré ; Q1-Q2 ; résidu, blocs
  diagonaux et couplages à 1e-12 (mesuré ~1e-16).
- `bench_dg.py` 32², général → rapide (volume + faces) : blocs+résidu Q1 ×3,0-3,5, Q2 ×2,2-2,5,
  Q3 ×3,1-3,5 (Q3 Lagrange 15,3 → 4,9 ms) ; résidu ×2,2 / ×4,4-4,6 / ×7,5-9,2.

### Base DG apprise construite dans une trace : plan à la volée, MESURÉ, NON GARDÉ (2026-10-02)

- Idée : le plan `live` ne dépend que de la structure → calculé depuis un cache de module, jamais
  écrit sur le schéma (la structure pytree ne change pas, le `custom_vjp` passe). Codé, tests OK,
  chemin effectivement emprunté, mêmes résultats (1e-13).
- `bench_learned_dg.py` (construction de `test_conditioned_galerkin`, 1D, base enrichie par un
  réseau, gradient à travers le solve), général → live : 64 mailles perte 0,5 / 0,5 ms, gradient
  0,7 / 0,9 ; 256 mailles perte 5,3 / 4,9, gradient 6,6 / 7,0 ; compilation identique. Aucun
  gain : le mode live recalcule les tables (le réseau en chaque point) à chaque évaluation,
  comme le chemin général. Retiré ; à réévaluer sur un cas 2D d'ordre élevé si un apparaît.

### DG multi-espace (2026-10-02)

- `EllipticDGschemeMultipleSpaces(FastAssembly, Galerkin)`, `assembly=` : volume par le moteur
  (même convention que le multi-espace CG, une fonction par espace), faces sur le chemin
  général. Règle de paquets en colonnes reprise (une maille compte les DDL de tous les espaces).
- Résidu : ses faces (intérieures et de bord) étaient calculées TERME PAR TERME (face × fonction
  test), le flux évalué nb_basis fois par face ; passées par face (`_face_rows`/`_boundary_rows`,
  un jacfwd sur le champ test, ce que les blocs faisaient déjà).
- Oracle existant `test_dg_system_blocks_residual_and_triplets` (blocs contre la Jacobienne
  dense générale terme par terme, 1e-13) ; moteur actif vérifié.
- `bench_dg_multispace.py` 32², général → rapide (le général bénéficie déjà des paquets et du
  résidu par face) : blocs+résidu ×1,2-1,5 ; résidu Q1+Q2 3,6 → 1,6 ms, Q2+Q2 4,9 → 1,6 ms
  (avant le résidu par face : 8,0 et 6,3 ms). Les faces dominent ; faces multi-espace par jets
  faites le 2026-10-03 (section « DG multi-espace : faces intérieures par jets »).
- Suite complète 3 125 OK.

### Projecteurs post-traités : adjoints et projecteur FEM (2026-10-02)

- ⚠ BUG (antérieur) : l'adjoint du projecteur post-traité DG avait le MAUVAIS SIGNE (renvoyait
  F_pᵀ(−λ) au lieu de F_pᵀλ) : +9,893 contre −9,894 par différences finies sur Op = a u².
  Corrigé (f90941e0) ; il renvoyait aussi λ comme gradient du point de départ (→ 0) et ZÉRO comme
  gradient de la cible (→ vjp sur la cible). Tests contre différences finies.
  ⚠ À vérifier côté Franck : les exemples DG qui apprennent À TRAVERS cette projection
  (`dg_approximation_spaces.py` → enriched/learnable) recevaient un gradient opposé.
- Projecteur post-traité FEM : `while_loop` (arrêt à convergence) + adjoint implicite
  (`custom_vjp`, cible comprise) ; résultats identiques à l'ancien (1e-16 / 2e-14) ; Q1 8²
  Op = u² 10,9 → 5,0 ms. Résolution linéaire GARDÉE DENSE : essai GMRES préconditionné Jacobi
  par blocs élémentaires → écart 1e4 au lieu de 0,036 pour Op = ∂u/∂x (diagonale quasi nulle,
  système singulier : ∂x tue toute fonction de y). Remarque de Franck : une condition au bord
  (u imposé sur x = 0) retire ce noyau ; alors un solveur creux/itératif devient possible.
  Non fait (API à décider : comment l'utilisateur déclare cette condition).
- Le projecteur FEM CLASSIQUE (sans post-traitement) assemble aussi une masse globale DENSE
  (n_nœuds²) et la résout par `jnp.linalg.solve` : à remplacer par un CG sur les blocs (masse SPD,
  aucun des problèmes ci-dessus). Fait le 2026-10-03 (section suivante).

### Projecteur FEM classique : masse consistante sans matrice globale (2026-10-03)

- La route `mass="dense"` (masse globale assemblée en n_nœuds², `jnp.linalg.solve`) est
  remplacée par la route `"cg"` existante, devenue le défaut : produit maille par maille
  (`mass_matvec`, gather par `connectivity`, bloc local, scatter-add), CG préconditionné par la
  diagonale assemblée (Jacobi), arrêt à ‖r‖ ≤ 1e-13 ‖b‖. `mass="dense"` reste accepté
  (DeprecationWarning) et veut dire `"cg"`.
- Différentiabilité : l'ancienne route `"cg"` ne l'était pas (`while_loop`), c'est pour ça que
  le dense était resté le défaut. Le solve passe maintenant par `lax.custom_linear_solve` :
  tangente et adjoint = un solve de plus avec M (Mᵀ), la dépendance de M aux paramètres (base
  apprise, géométrie) passe par le produit sans matrice que JAX dérive.
- Petrov-Galerkin (base test ≠ base essai, `_test_basis is not None`) : masse non symétrique →
  GMRES (`fgmres_lax`), même préconditionneur, `transpose_solve` explicite. L'ancienne route
  `"cg"` appliquait CG à ce cas sans rien dire.
- Comparaison contre l'ANCIEN dense (instantané pris avant suppression, 18 cas) : 1D/2D, Q1/Q2,
  uniforme/étiré, 1 et 2 variables, non structuré Q1/Q2 → écart relatif max 2,8e-13 (2D Q2) ;
  1e-16 en 1D. Gradient (jax.grad sur tout le pytree, base patchwise apprise, la masse dépend
  du réseau), Galerkin et Petrov-Galerkin : 4e-16 / 3e-16 contre le gradient dense.
- `bench_fe_projector.py`, 2D, CPU, temps à chaud (et mémoire temporaire XLA du programme
  compilé) :

  | cas | ddl | it. CG | écart | dense | CG |
  |---|---|---|---|---|---|
  | Q1 32² | 1 089 | 31 | 6,8e-13 | 5,9 ms (19 Mo) | 0,49 ms (1,0 Mo) |
  | Q1 128² | 16 641 | 27 | 1,7e-12 | 20,3 s (4,4 Go) | 6,2 ms (15,7 Mo) |
  | Q2 32² | 4 225 | 15 | 1,1e-12 | 246 ms (286 Mo) | 0,98 ms (3,4 Mo) |
  | Q2 128² | 66 049 | 10 | n/a | non lancé : 69,8 Go demandés | 10,2 ms (54 Mo) |

  Le nombre d'itérations ne croît pas avec le maillage (31 → 27 en Q1, 15 → 10 en Q2).
- Tests : `test_fe_consistent_mass.py` (oracle dense reconstruit dans le test sur les 18 cas,
  reproduction d'un polynôme Q_k à 3e-15, gradient à travers une masse apprise contre le
  gradient dense à 1e-10 et contre les différences finies, Galerkin et Petrov-Galerkin, alias
  `"dense"`). `mass.py` et `test_mass_rules.py` traduits en anglais au passage.

### DG multi-espace : faces intérieures par jets (2026-10-03)

- Même principe que le mono-espace (`_face_tables` / `_fast_face_rows_and_blocks` /
  `_fast_faces_or_general`), dans `elliptic_dg_scheme_multi_space.py` : tables de traces par
  ÉQUATION (géométrie du maillage de l'espace de l'équation) et par espace d'essai, des deux
  côtés, construites à la préparation (`_prepare_extra`). Par point : N = gradient de la
  composante `offset_s` du flux par rapport au jet test (1 + d) de l'espace de l'équation, D =
  jacfwd de N par rapport aux jets d'essai des DEUX côtés et de TOUS les espaces
  (2 × n_espaces × (1 + d)).
- Ce que reçoit le flux est inchangé : état concaténé (valeurs, jacobiennes), test dans le
  créneau de l'espace et zéros ailleurs, normales n / −n, champs aux points décalés de ε. ⚠ Le
  chemin général multi-espace ne fournit PAS `h_face` aux champs (le mono-espace si) : un
  `SIPGFlux(h=None)` y lève `KeyError: 'h_face'` (vérifié, chemins général et rapide) ;
  conservé tel quel, pas corrigé ici.
- Éligibilité (calquée sur le mono-espace) : chaque espace a une base scalaire partagée
  essai/test, une composante, sans post-traitement ; plan volumique en modes `ref`/`cell` ; au
  moins une face intérieure. Sinon chemin général. Géométrie extraite en fonction commune
  `interior_face_geometry(mesh, local_f)` (la méthode mono-espace y délègue).
- Contraction des blocs : l'`einsum` du mono-espace (« fqab,fqbj » puis « fq,fqai,fqaj »)
  coûte 0,24-0,40 ms PAR BLOC sur les formes 32² (2112 faces), et le multi-espace en a
  4 × n_espaces par équation (16 pour deux espaces) : première version 5,0 ms de blocs de faces
  en Q1+Q1, PLUS lente que le général. Réécrite en produits diffusés, les quatre paires de
  côtés d'un espace d'essai d'un coup : 0,08-0,21 ms par bloc isolé, blocs de faces Q1+Q1
  5,0 → 1,1 ms. ⚠ Piste non faite : le mono-espace a la même contraction en `einsum`.
- Oracle : `test_fast_assembly_dg_multi_space.py`, `assembly="general"` contre défaut, ordres
  (1,1), (1,2), (2,2), SIPG et un flux qui couple les deux espaces non linéairement (blocs
  croisés non nuls) : résidu, blocs de mailles, couplages à 1e-12 (mesuré 1,4e-15 au pire) ;
  blocs contre la Jacobienne dense générale 6e-16 ; tables actives vérifiées. Le test existant
  `test_dg_system_blocks_residual_and_triplets` vérifie maintenant aussi que les tables
  existent. Mutation (blocs LR/RL échangés) : 7 échecs sur 7.
- `bench_dg_multispace.py 32`, colonne « auto » (volume rapide), avant → après faces par jets
  (deux passages chacun) :

  | cas | blocs+résidu | résidu |
  |---|---|---|
  | Q1+Q1 | 3,6 → 1,35 ms | 0,85 → 0,5 ms |
  | Q1+Q2 | 4,35 → 3,35 ms | 1,6 → 1,05 ms |
  | Q2+Q2 | 6,5 → 5,0 ms | 1,65 → 0,95 ms |

  Contre le tout-général : blocs+résidu ×3,4 / ×1,9 / ×1,4, résidu ×1,8 / ×3,6 / ×5,4. En Q2+Q2
  les blocs de faces coûtent 4,3 ms dont 0,8 ms pour N et D : le reste est la contraction
  (4 × ~0,7 ms pour 2 équations × 2 espaces), qui écrit 2112 × 4 × 81 réels par paire.
- Suite complète 3 161 OK.
