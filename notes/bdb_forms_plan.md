# Formes BᵀDB : accélérer l'assemblage des EDP simples (chantier noté 2026-09-30)

## Architecture décidée (Franck, 2026-10-01)

```
chemin « static space »   (base fixe, équations au format BᵀDB / flux ponctuel)
    en plus du général : tables de base aux points, valeurs assemblées par produits,
    transferts MG précalculés, application sans blocs stockés (ordre élevé, 3D) ;
    performance maximale, API restreinte ; doit pouvoir REPASSER TOUTES LES
    ÉQUATIONS DU DÉPÔT avec son API

chemin général            (formes faibles libres en ParamFunction, base fixe ou apprise)
    ├─ "blocks" : efficace, par défaut ; doit couvrir aussi les 3 cas aujourd'hui
    │             en jvp : quantités globales différenciées (blocs + bas rang U Vᵀ),
    │             φ-FEM (blocs de face pour la pénalité fantôme), DG multi-espace.
    │             CREUX ICI AUSSI (Franck 2026-10-01) : le motif ne dépend que du
    │             maillage et de la disposition des ddl, fixe même pour une base
    │             apprise → CSR depuis les blocs, LU creuse, factorisation symbolique
    │             réutilisée ; bas rang par Woodbury ; motif élargi par les faces φ-FEM.
    └─ "jvp"    : sans matrice, faible mémoire — GARDÉ, recours quand les blocs ne
                  tiennent pas (creux seulement par sondage colorié, plus cher)
```
Le chemin général est l'oracle du chemin static space (même résidu, opérateur, gradient).


## Décision de Franck (2026-09-30)
- Un chemin **BᵀDB** pour accélérer les calculs **dans le cas de base** : base NON apprise,
  EDP assez simples (termes coefficient × opérateur(u) × opérateur(v)).
- **Le chemin général (formes faibles en ParamFunction, assemblage générique) est conservé,
  clairement** : c'est la référence, l'oracle des tests d'équivalence, et le seul chemin pour tout
  ce qui sort de la forme (base apprise, termes non locaux, sources ponctuelles, couplages
  multi-maillages, formes écrites librement par l'utilisateur).
- Rien n'est codé en ce sens au-delà du prototype acoustique ci-dessous.

## La forme
Chaque terme : `∫ D(x) · B_u(u)(x) · B_v(v)(x)` (volume), et sur les faces pour le DG ;
sources : `∫ f(x) · B_v(v)(x)`. `B` ∈ {valeur, gradient, gradient symétrisé, rot, div, traces} ;
`D` scalaire / vecteur / tenseur, éventuellement complexe, évalué aux points de quadrature.
Noms dans la littérature : forme BᵀDB (Hughes), « partial assembly » + integrators (MFEM),
matrix-free à données aux points (deal.II).

**Périmètre (Franck) : TOUTE forme qui rentre dans ce cadre** — pas une liste d'EDP. Le critère
est structurel : chaque terme = coefficient aux points × opérateur fixe de base (u) × opérateur
fixe de base (v). Exemples vérifiés à l'analyse (2026-09-30), non limitatifs : Helmholtz scalaire hétérogène + PML + laplacien décalé, diffusion
`∇·(a∇u)`, Helmholtz convectif (⚠ opérateur non symétrique : pas d'adjoint « complex_symmetric »),
élasticité (Navier), Maxwell / magnétique (rot rot, avec Piola + signes Nédélec), non-linéaire en u
aux points (D(u_q), relinéarisé à chaque Newton), DG (flux et pénalités = coefficients × traces).
Hors forme : non local, Dirac, multi-maillage, base apprise.

## Ce que ça accélère
- **Problèmes inverses / lots (mesuré)** : prototype `ScatteredFEscheme` (inverse/acoustic.py,
  non commité) — itération FWI étape 0 2,6 → 1,2 s, gradient exact à 2e-15.
- **Direct** : l'assemblage générique coûte ~30× l'arithmétique (mesuré : 1,0 ms/assemblage de
  second membre sur 32² Q2 contre ~0,05 ms de calcul) → Newton, pas de temps à coefficient
  variable, reconstructions MG, compilation (noyaux plus petits). Solve lui-même inchangé (même
  opérateur). Ordre élevé / 3D / GPU : application sans blocs stockés (Bᵀ D B à la volée,
  factorisation par somme O(p^{d+1}) au lieu de O(p^{2d})) — littérature, non mesuré ici.

## Conception retenue (Franck, 2026-09-30) : un modèle physique BᵀDB qui IMPOSE la forme
L'utilisateur déclare ses termes par trois fonctions, comme un résidu aujourd'hui :

    terme volumique :  ∫ B_v(v)ᵀ · D(x) · B_u(u)
    source          :  ∫ B_v(v)ᵀ · f(x)
    terme de bord   :  idem, indexé par le label du bord (Robin, Sommerfeld...)

- `D(x)` : coefficient (fonction de x ou pytree, p. ex. un milieu appris) — SEUL endroit où x
  apparaît ; matrice réelle (dim B_v × dim B_u), le complexe en blocs 2×2 (convention (Re, Im)).
- `B_u`, `B_v` : fonctions LINÉAIRES du jet local `(u, ∇u)`, sans x (`lambda u, du: du`,
  `lambda u, du: du[1, 0] - du[0, 1]`, `lambda u, du: u`...) → appliquées UNE FOIS aux tables de base
  aux points de quadrature : pas de liste figée d'opérateurs.
- Deux chemins, séparés clairement :
  1. **général, toujours là** : le modèle fournit aussi `bilinear_form`/`linear_form` en
     ParamFunction bâtis des mêmes trois fonctions → tourne sur tous les schémas existants, oracle ;
  2. **rapide, seulement pour ce type** : un schéma FEM (puis DG) reconnaît le modèle BᵀDB et
     assemble par produits (tables, D une fois aux points, einsum). Aucune détection implicite.
- Vérifié à la construction : linéarité de B_u/B_v, forme de D compatible, rien de non local.
- `HelmholtzWeakForm` pourra devenir un cas BᵀDB déjà codé (PML = D complexe).
- **Non-linéaire (2026-10-01)** : la forme générale est `∫ B_v(v)ᵀ · N(x, B_u(u))`, N un FLUX
  PONCTUEL donné par l'utilisateur (`a(u)∇u`, `|∇u|^{p-2}∇u`, `u^3`) ; le linéaire est `N = D(x) j`.
  À chaque Newton, au point u_k : jet aux points par les tables ; résidu `Σ_q w_q B_v(φ_i)ᵀ N_q` ;
  **`D_q = ∂N/∂j (x_q, j_q)` par jax.jacfwd ponctuel** (petite matrice ; donne seul les termes de
  linéarisation, p. ex. `a'(u)∇u·δu`) ; opérateur en blocs `Σ_q w B_vᵀ D_q B_u` ou sans blocs
  (D_q stocké aux points, Bᵀ D B à la volée) ; passe arrière vers θ = VJP ponctuel de N.
  Limites : N local seulement ; ses non-régularités comme sur le chemin général.
- Ouverts : faces DG (B sur sauts/moyennes avec la normale : une forme de trace à définir) ;
  tables H(div)/H(curl) (Piola + signes fournis par la base).

## Préconditionneurs et MHD (discussion 2026-10-01)
- MHD (Franck, avis de Claude chat) : les termes volumiques usuels en CG (convection, Lorentz,
  induction, résistivité, pression/divergence, Hall, pas de temps) sont des flux ponctuels du jet.
  Exigences : jet MULTI-CHAMP sur plusieurs espaces (Taylor-Hood, Nédélec pour B ; D_q ~ 25×25 en
  3D) ; tables de HESSIENNES pour les stabilisations résiduelles (SUPG/GLS, τ(h, u)). Hors cadre :
  vide par intégrale de bord (Dirichlet-to-Neumann, cf. GS frontière libre), contraintes globales,
  flux DG, limiteurs, Dirac, mortier.
- Préconditionneurs : bénéficient (1) de la reconstruction à chaque Newton (blocs fins et niveaux
  rediscrétisés par produits), (2) des approximations de Schur, elles-mêmes BᵀDB (masse de
  pression pondérée, PCD, laplaciens pondérés) avec les mêmes tables et D_q, (3) de la MG sans
  matrice en ordre élevé (partial assembly + Chebyshev). Lisseurs : diagonale et blocs de patch
  EXTRAITS directement (diag_i = Σ_q w B(φ_i)ᵀ D_q B(φ_i), sans sondage coloré) ; l'INVERSION des
  blocs et leur application (nombre de couleurs) inchangées. Itérations inchangées.
- **À mesurer avant de chiffrer** : FEM Q2 32², relinéarisation 0,15 s dont blocs fins 0,03 s
  (20 %) ; répartition des 80 % restants (extraction des blocs du lisseur / leur inversion /
  Galerkin grossier) inconnue ; DG P3 48² (30 s par relinéarisation) non décomposé.

## Esquisse (à présenter avant de coder)
1. Les formes faibles simples DÉCLARENT leurs termes (coefficient, B_u, B_v) ; une forme non
   déclarée reste sur le chemin général — aucune régression possible.
2. Tables de base aux points par type d'élément (Lagrange, B-splines, RT/Nédélec avec Piola et
   signes), calculées une fois ; par morceaux en 3D (mémoire mailles × points × fonctions × dim).
3. Schémas FEM puis DG (faces) qui assemblent blocs, résidu et passe arrière par produits.
4. Chaque forme déclarée testée contre le chemin général (même résidu, même opérateur, même
   gradient), comme `tests/test_jax/inverse/test_acoustic.py`.
⚠ Piège déjà rencontré : colonnes Dirichlet × (1 - s) (relèvement) — sinon opérateur non
symétrique alors que la solution ne bouge pas.
