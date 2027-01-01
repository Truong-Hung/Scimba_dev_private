---
orphan: true
myst:
  disable_syntax:
    - strikethrough
---

# Plan de bataille — Passage FEM/DG structuré → **block-structured**

> Document de travail (scimba, branche `scimba_jax`). Créé le 2026-07-25.
> Objectif : porter le FEM/DG structuré actuel vers un cadre **block-structured**,
> où un domaine est partitionné (via GMSH) en **macro-mailles** (blocs), chacune
> portant son propre mapping (référence → physique) et un schéma FEM/DG local
> (éventuellement multi-space). À terme, les macro-mailles = **sous-domaines**
> pour la décomposition de domaine (DD) parallèle.

---

## 0. Motivation (le « pourquoi »)

scimba doit à terme traiter une **gamme large de problèmes, efficacement**.
Le levier central du block-structured est que **chaque bloc peut porter un
espace d'approximation très différent** — non seulement un ordre différent, mais
potentiellement une **base**, une **méthode (FEM vs DG)**, une **résolution de
maillage**, voire une **équation / configuration multi-space** différentes par
bloc. Objectif : **concentrer l'effort de calcul là où c'est dur** (couches
limites, singularités, forts gradients) et **utiliser des espaces plus simples
ailleurs** — l'adaptativité par sous-domaine comme optimisation de coût.

Deux conséquences de conception :

1. L'**implémentation (A) hétérogène** n'est **pas une option** mais un
   **objectif premier** : elle doit accepter des blocs d'espaces réellement
   différents (méthode/ordre/base/maillage), pas seulement d'ordres variables.
2. Le **couplage d'interface doit rester agnostique à l'espace** : chaque côté
   n'expose que sa **trace + flux normal** aux points de quadrature de face, si
   bien que recoller (p.ex.) FEM-ordre-2 d'un côté et DG-ordre-4 de l'autre est
   naturel. C'est ce qui rend l'hétérogénéité par bloc réalisable sans code
   spécifique par combinaison.

---

## 1. Décisions verrouillées

| #   | Décision                                                                                     | Choix                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D1  | FEM et DG                                                                                    | **En parallèle**, sur une **abstraction de faces commune**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| D2  | Couplage inter-blocs (DG)                                                                    | **Flux numérique** aux interfaces, trace du voisin par **localisation cross-mesh** (inverse mapping + `find_cell_index`). **Non-conforme géré nativement**, pas de mortar.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| D3  | Couplage inter-blocs (FEM)                                                                   | **DG/Nitsche entre blocs** (chaque bloc C0 en interne, discontinu d'un bloc à l'autre, recollé par flux de pénalisation intérieure). **Pas de DOF partagés.** Conforme abandonné (trop limitant). Mortar = extension future éventuelle.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| D4  | Mappings de macro-mailles                                                                    | **Portés en JAX** dans `InvertibleFunction`/`Mapping` (Bilinear/Transfinite/Composed). Forward JAX-différentiable ; inverse = **init analytique (transfini/bilinéaire) + polissage Newton court à K itérations fixes (2–3)** → ~1e-16, peu coûteux et JIT-friendly.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| D5  | Géométrie initiale                                                                           | **Pipeline GMSH complet d'emblée** (base : `aide_mapping.py` / géométrie trilobulaire).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| D6  | Structure code                                                                               | **Deux implémentations** partageant les couches basses, **séparées pour la perf** :<br>• **(A) hétérogène / liste** : peu de blocs, boucle Python, ordres/maillages variables par bloc, DOF par bloc concaténés.<br>• **(B) homogène / batché** : beaucoup de blocs identiques, mappings batchés, **un** array DOF `(n_blocks, …)`, `vmap` sur les blocs.<br>⚠ **REFORMULÉ par R6/R7 (§8.4, §8.4ter)** : les deux implémentations sont **conservées**, mais la frontière change de nature — ce n'est plus un arbitrage de perf, c'est une **contrainte dure de code tracé** (§8.4ter). (B) devient « aplatir `(bloc, cellule)` + 1 `vmap` » (ordres mixtes traités par S1/S2, _pas_ par une boucle) ; (A) ne subsiste que quand le **code tracé diffère** réellement par bloc — réseau d'architecture différente, ou forme faible différente. |
| D7  | Bord physique / CL                                                                           | **Gestion générale et unifiée des CL** (DG _et_ FEM), **pilotée par données** via l'abstraction de faces : voisin = « état fantôme » construit depuis la CL (DG) **ou** terme de bord faible (FEM). **Registre extensible** de types de CL — pas de branche spéciale par CL.<br>⚠ **PRÉCISÉ 2026-07-27** : puisque le Dirichlet **fort** est conservé (D8), le registre porte **deux natures** de CL, et doit donc exposer **deux hooks** et non un seul :<br>• **CL _assemblées_** (Neumann, Robin, Dirichlet-Nitsche) → **contribuent** au résidu/Jacobien par des intégrales de face ;<br>• **CL _contraintes_** (Dirichlet fort) → **post-traitent** le système assemblé (écrasement de lignes / élimination de DOF).<br>Le Dirichlet fort est ainsi un **type du registre** de plein droit, pas un chemin legacy à côté.                 |
| D8  | FEM — forme faible                                                                           | Une classe **`AbstractPhysicalWeakModel`** (analogue au _physical model_ des PINNs) regroupe **plusieurs formes faibles** dans des **dictionnaires** : `weak_forms` (interne) + `boundary_weak_forms` (CL), en miroir exact de `physical_residuals` / `data_residuals` côté PINN. La CL cesse donc d'être un argument passé à `solve` : elle appartient au **modèle**.<br>⚠ **PRÉCISÉ 2026-07-27 (Franck)** : le **Dirichlet fort reste conservé**, ce n'est **pas** un legacy à remplacer — c'est le bon défaut en CG-FEM nodal sur bord conforme (exact aux nœuds, aucun paramètre de pénalisation, aucun terme de face à assembler). Nitsche est requis **ailleurs** : DOF non nodaux (RT/Nédélec, cf. R8), interfaces non-conformes (D3), bord non aligné (phi-FEM/CutFEM). Les deux coexistent.                                          |
| D9  | Compatibilité                                                                                | Le **cas 1 macro-maille (actuel)** doit continuer de marcher = implémentation **(B) avec `n_blocks=1`** (ou le schéma existant tel quel).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| D10 | Stockage (continuum)                                                                         | Le stockage suit un **continuum** selon (nb macro-blocs, mailles/bloc) :<br>• **0 macro-bloc** (actuel) : **rien stocké** — maillage structuré généré à la volée (`n_cells` + mapping).<br>• **macro-blocs × plusieurs mailles** : on stocke **un peu** (mappings + connectivité macro ; sous-maillages à la volée).<br>• **plein de macro-blocs × 1 maille** : on stocke **tout** (= maillage non-structuré : toutes les mailles/nœuds).<br>S'appuie sur le flag `storage` existant du `Mesh` (on-the-fly vs cache) et le prolonge.                                                                                                                                                                                                                                                                                                          |
| D11 | Block-structuré vs non-structuré = **deux implémentations séparées**, pas un curseur continu | Bien que D10 décrive un _continuum de stockage_, les deux **extrémités** sont traitées comme des **cas de code distincts**, pas juste un paramètre qu'on fait varier :<br>• **Block-structuré** (peu de macro-blocs, chacun avec un sous-maillage/espace propre, éventuellement tensoriel Q_p quad) — ce que couvrent T1–T4.<br>• **Non-structuré** (1 maille = 1 macro-maille, tout stocké, GMSH libre de produire tri/quad mélangés) — un objet à part (pas `MacroMesh` avec `n_cells/bloc=1` forcé). C'est **là**, pas dans `MacroMesh`, qu'irait un futur support **triangle/mixte tri-quad** (cf. discussion triangles : le mapping triangle est facile, mais `MacroMesh`/`_extract_tensor_quads` sont câblés quad-tensoriel — le cas non-structuré est le bon endroit pour ça, pas une extension de `MacroMesh`).                       |
| D12 | **Restructuration FEM/DG : 3 modes + hiérarchie `Galerkin`** (décidé par Franck 2026-07-26)  | Voir **§8** pour l'architecture détaillée, la justification par le code existant, et les 4 raffinements proposés. En bref : **3 modes** (structured / unstructured / block-structured) × **2 méthodes** (FEM / DG), au-dessus d'une classe **`Galerkin`** commune portant l'assemblage abstrait, le Jacobien/JVP (**résidu par maille + `vmap`**) et le `solve` (identique pour tous). Thèse directrice : **l'assemblage local dans une maille — face interne (flux) / face externe (weak form) — ne dépend quasiment pas du mode**, seule l'énumération/géométrie en dépend.                                                                                                                                                                                                                                                                 |

---

## 2. Principe d'architecture

Un **bloc ≈ `Mesh` + `Ellipticscheme` existants** (le `Mesh` porte déjà un
`Mapping`, le Jacobien/Nanson, `find_cell_index`, les faces internes/externes).
La nouveauté = une couche d'**orchestration des blocs + couplage d'interface**.
Tout le reste est **réutilisé** (principe CLAUDE.md).

Couches (du bas vers le haut) :

```
 L0  Couche mapping JAX           Bilinear / Transfinite / Composed  (fwd + inverse)
 L1  Extraction GMSH → macro      macro-mailles, mappings, connectivité macro
 L2  Abstraction de faces         interior / block-interface / physical-boundary
                                   via un "neighbor_trace_provider" (donnée, pas code)
 L3  Termes locaux (réutilisés)    volume / flux, des schemes FEM/DG existants
 L4  Couplage d'interface          flux DG / Nitsche entre traces de 2 blocs (partagé FEM+DG)
 L5  Conteneurs blocs              (A) liste hétérogène   /   (B) batché vmap
 L6  Solve global + CL             résidu + Jacobien/JVP couplés, réutilise `solve`
```

Ligne directrice : **la même boucle de faces** sert (i) au flux DG intérieur,
(ii) au bord physique, (iii) à l'interface inter-blocs (FEM _ou_ DG). Seuls
diffèrent le **terme volumique** et la **continuité intra-bloc** (C0 pour FEM,
discontinu pour DG).

---

## 3. Découpage en tâches indépendantes

Échelle de difficulté : ★ (trivial) … ★★★★★ (très dur).
Tier modèle suggéré : **H** = Haiku (mécanique), **S** = Sonnet (medium),
**O** = Opus (dur / numérique délicat / perf).

### Fil A — Géométrie & mapping (chemin critique amont)

| T      | Tâche                                                                                                                                                                                                                                                                 | Diff. | Modèle | Dépend de | Testable isolément                                                            |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | --------- | ----------------------------------------------------------------------------- |
| **T1** | Porter **Bilinear/Transfinite/Composed** en JAX (forward `jnp`, différentiable), wrappés `InvertibleFunction`/`Mapping`.                                                                                                                                              |  ★★★  |   S    | —         | round-trip fwd∘inv, det J>0, vs référence numpy                               |
| **T2** | **Inverse = init analytique + polissage Newton court** : init analytique (bilinéaire/transfini) puis **K itérations Newton fixes (2–3)** → ~1e-16. Cheap & JIT-friendly (Jacobien du forward, solve `d×d` ; **K fixe → pas de `while_loop`** ni test de convergence). |  ★★★  |   S    | T1        | inverse ~1e-16 batchée, coût ~K solves `d×d`, cas dégénérés (parallélogramme) |
| **T3** | **GMSH → macro-mesh** : extraction (quad 9 nœuds), classification bilinear/transfinite/composed, sortie **données structurées** (coins, coeffs Γ, mapping par bloc) — nettoyage de `aide_mapping.py` en fonction réutilisable (sans plot).                            |  ★★★  |   S    | T1, T2    | sur trilobular : nb blocs, det J>0 partout                                    |

### Fil B — Connectivité macro

| T      | Tâche                                                                                                                                                                                                                    | Diff. | Modèle | Dépend de | Testable                                                              |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---: | :----: | --------- | --------------------------------------------------------------------- |
| **T4** | **Connectivité macro** : adjacence blocs, arêtes/faces partagées + **orientation**, faces de bord physique. Produit la **liste des faces d'interface** `(bloc_i, face_i, bloc_j, face_j)` et la liste des faces de bord. | ★★★★  |   O    | T3        | chaque arête interne partagée par exactement 2 blocs ; comptage Euler |

> **Portée actuelle : 2D uniquement.** T1–T4 (mappings `quad_mappings.py`, `MacroMesh` dans
> `macro_mesh.py`) sont écrits pour des **quadrilatères** (`dim` figé à 2, 4 arêtes/coins,
> extraction GMSH `dim=2`). Le passage en 3D (hexaèdres tenseur-Lagrange, connectivité à
> 6 faces, GMSH `dim=3`) est une **extension future**, pas un ajustement de paramètre —
> voir **T19** (Fil F).

### Fil C — Abstraction de faces (peut démarrer en parallèle, sur le DG existant)

| T      | Tâche                                                                                                                                                              | Diff. | Modèle | Dépend de       | Testable                                              |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---: | :----: | --------------- | ----------------------------------------------------- |
| **T5** | **Unifier la boucle de faces** DG derrière un `neighbor_trace_provider` (interior / interface / boundary). Refactor **sans régression** du DG actuel.              | ★★★★  |   O    | — (DG existant) | reproduit exactement le DG actuel (interior+boundary) |
| **T6** | **Trace cross-mesh entre blocs** : point de face physique → inverse mapping bloc B → `find_cell_index` (multi-space) → base de B. Fournit le provider "interface". |  ★★★  |   S    | T2, T5          | évaluer un champ connu à travers une interface        |

### Fil D — Refactor forme faible FEM (indépendant, d'abord sur maillage unique)

| T      | Tâche                                                                                                                                                                                                                                                                                  | Diff. | Modèle | Dépend de        | Testable                                                               |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | ---------------- | ---------------------------------------------------------------------- |
| **T7** | **FEM : classe `PhysicalWeakModel`** (analogue _physical model_ PINNs) regroupant **plusieurs formes faibles** (interne + CL) ; supprimer le Dirichlet fort structuré ; assembler les termes de bord (Nitsche/Neumann/Robin). API `AbstractWeakForm` étendue + conteneur multi-formes. | ★★★★  |   O    | — (FEM existant) | Poisson Nitsche-Dirichlet vs Dirichlet fort, maillage structuré unique |

### Fil E — Couplage & conteneurs (convergence des fils)

| T       | Tâche                                                                                                                                                                                                          | Diff. | Modèle | Dépend de  | Testable                                                                            |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | ---------- | ----------------------------------------------------------------------------------- |
| **T8**  | **Noyau de couplage d'interface** (flux DG / Nitsche-SIPG entre 2 traces : pénalisation `∝ ordre²/h` + consistance + symétrie). **Partagé FEM+DG**.                                                            | ★★★★  |   O    | T5, T6     | Poisson 2 blocs vs référence 1 bloc ; ordre de convergence                          |
| **T9a** | **Implémentation (A) hétérogène** : `BlockStructured{FEM,DG}` liste de blocs, boucle Python, DOF par bloc concaténés, assemblage local réutilisé + couplage.                                                   | ★★★★  |   O    | T4, T7, T8 | 2–4 blocs Poisson, FEM & DG                                                         |
| **T9b** | **Implémentation (B) batchée** : blocs homogènes, mappings batchés, DOF `(n_blocks,…)`, `vmap` assemblage + faces d'interface vmappées. Régime « beaucoup de blocs / peu de mailles ».                         | ★★★★★ |   O    | T4, T7, T8 | `n_blocks=1` == schéma actuel (non-régression) ; N blocs                            |
| **T10** | **Solve global couplé** : résidu + Jacobien/JVP (diagonale-bloc locale + hors-diagonale d'interface), branché sur `solve` existant.                                                                            | ★★★★  |   O    | T9a/T9b    | système couplé résolu, vs référence                                                 |
| **T11** | **Gestion générale des CL** : **registre de types de CL** pilotés par **données** (Dirichlet-Nitsche/ghost, Neumann, Robin, …), FEM & DG, via l'abstraction unifiée. Extensible **sans toucher l'assemblage**. |  ★★★  |   S    | T5, T7     | manufactured solutions par type de CL ; ajout d'un type de CL sans modif assemblage |

### Fil F — Validation & futur

| T       | Tâche                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Diff. | Modèle | Dépend de | Testable                                                                                                                                                                  |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **T12** | **Validation bout-en-bout** sur géométrie GMSH (trilobular / multi-blocs), étude de convergence, FEM & DG, interfaces non-conformes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |  ★★★  |   S    | tout      | erreurs L2/H1, ordres                                                                                                                                                     |
| **T13** | **(Futur) interface DD** : solve local par bloc + échange de traces (Schwarz/Nitsche-DD), hooks parallèles.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | ★★★★★ |   O    | T9, T10   | itération DD convergente sur 2–4 blocs                                                                                                                                    |
| **T14** | **(Futur) précond par sous-domaine** : block-Jacobi / Schwarz additif où **chaque macro-bloc est inversé exactement** (solve local direct), pas juste la diagonale ponctuelle. Expose par bloc : matvec local + solve local exact réutilisable.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | ★★★★  |   O    | T10       | itérations Krylov réduites vs Jacobi ponctuel                                                                                                                             |
| **T19** | **(Futur) extension 3D** : généraliser `quad_mappings.py`/`macro_mesh.py` du quadrilatère à l'**hexaèdre tenseur-Lagrange** (`(p+1)³` nœuds, mapping `(3,)→(3,)`, inverse Newton `3×3`), connectivité macro à **6 faces** (au lieu de 4 arêtes), extraction GMSH `dim=3`. Le T2 (init analytique + Newton court) et le principe T4 (adjacence par face partagée) se généralisent directement ; la partie non triviale est la connectivité de face 3D (orientation d'une face carrée entre 2 hexaèdres, 4 rotations possibles au lieu d'un simple flag `reversed`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | ★★★★  |   O    | T1–T4     | round-trip fwd∘inv 3D, det J>0, cas hexaèdre courbe (analogue trilobular)                                                                                                 |
| **T20** | **(Optionnel, futur) support triangle** — dans le cas **non-structuré** (D11), pas dans `MacroMesh` : mapping affine (côtés droits, inverse en forme close, pas de Newton) + P2 courbe (shape functions barycentriques, réutilise `_newton_inverse` tel quel) ; extraction GMSH `Triangle` (ordre de nœuds hiérarchique, pas de grille tensorielle) ; permet le maillage **mixte tri+quad** que GMSH produit nativement sans `RecombineAll`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |  ★★★  |   S    | D11       | round-trip fwd∘inv triangle, det J>0, maillage mixte tri/quad sur trilobular                                                                                              |
| **T21** | **(Optionnel, futur) découpage + mapping** — deux constats séparés à documenter/traiter ensemble : **(a) découpage** (topologie des blocs) reste **manuel** — vérifié empiriquement : `gmsh.model.mesh.setTransfiniteAutomatic` ne reconnaît que les faces déjà à 4 coins/1 boucle (rectangle simple), échoue silencieusement (retombe en triangles) dès >4 coins, coin rentrant, ou trou — la décomposition automatique en blocs est un problème dur non résolu en général (GMSH ou ailleurs), pas une fonctionnalité à attendre ; **(b) mapping** superparamétrique NURBS-complet : remplacer le `Γ(u)=Au²+Bu+C` polynomial de `TransfiniteQuadMapping`/`ComposedQuadMapping` par un **patch de Coons rationnel** (poids NURBS), nouvelle classe `_QuadMapping` isolée dans `quad_mappings.py` — `_newton_inverse` est déjà agnostique polynomial/rationnel (`jax.jacfwd` sur n'importe quel `forward` différentiable), donc **aucun changement** requis côté T5+ (faces), T7 (FEM), ou base solution (MLP/FEM/DG) : le mapping géométrique et la base d'approximation sont des couches indépendantes (contrairement à l'IGA complète, où base solution = base géométrique — chantier bien plus lourd, hors scope). |  ★★★  |   S    | T1, T2    | (a) documentation/constat, pas de code ; (b) round-trip fwd∘inv sur patch rationnel, comparaison erreur vs `TransfiniteQuadMapping` polynomial sur un arc large (ex. 90°) |

---

## 4. Ordonnancement suggéré

Trois **fils quasi-indépendants** peuvent démarrer en parallèle :

- **Fil géométrie** : T1 → T2 → T3 → T4 (chemin critique amont).
- **Fil faces** : T5 (sur DG existant) → T6.
- **Fil FEM** : T7 (sur maillage unique, indépendant).

Puis convergence : **T8** (couplage) → **T9a** (valider les maths sur peu de blocs)
→ **T10** + **T11** → **T12**. Enfin **T9b** (perf, beaucoup de blocs) une fois
T9a validée. **T13** = chantier futur DD.

Jalon 1 (fin fils A/C/D + T8 + T9a) : **Poisson 2–4 blocs, DG & FEM, non-conforme, sur GMSH**.

**Fil G (restructuration FEM/DG, §8)** : **T22 (fusion de branches) est un
prérequis bloquant pour tout le reste** — le code FEM/DG (`scimba_jax_dg`) et les
mappings/macro-mesh T1–T4 (`scimba_jax`) sont aujourd'hui disjoints. Puis
Puis, **par difficulté croissante avec une porte de validation à chaque phase**
(ordre arrêté par Franck) : **classes générales** (T23 → T24) → **structuré**
(T25, non-régression stricte) → **non-structuré** (T26) → **block-structuré**
(T27) → **benchmarks cas durs** (T28). Pas de prérequis de fusion de branches :
T22 est annulée, `scimba_jax` contient déjà tout (§8.5). Fil G **remplace** l'approche « ajouter
des classes à côté » : T9a/T9b (D6) ne disparaissent pas mais se **redéfinissent**
(R7, §8.4ter) — même couche basse, deux **politiques de signature** au lieu de
deux implémentations séparées ; la frontière est la contrainte de code tracé,
pas la perf.

---

## 5. Points de vigilance

- **Perf DG** est déjà un chantier connu (cf. audit perf) ; le block-structured
  multiplie le coût → soigner `vmap`/`scan`, précond, et l'impl batchée (B).
- **Pénalisation Nitsche/SIPG** : stabilité vs ordre optimal ; scaling en `p²/h`.
- **Inverse mapping** (T2) : init analytique + **Newton court à K itérations fixes**
  (2–3) pour ~1e-16 à faible coût ; K fixe = JIT-friendly (pas de `while_loop`).
  Vérifier la robustesse de l'init (det J ≠ 0) sur cas dégénérés.
- **Non-régression** : le cas 1 macro-maille (actuel) et le DG actuel (T5) doivent
  rester byte/numériquement identiques.
- **Compat multi-space** : la localisation cross-mesh (T6) réutilise
  `EllipticFEschemeMultipleSpaces` / `...DGschemeMultipleSpaces`.
- **Branche de travail = `scimba_jax`, elle contient tout** (vérifié 2026-07-27).
  `scimba_jax_dg` est **plus ancienne** (20/07 vs 23/07) : ne pas la fusionner,
  ne pas s'y référer. Ses seuls fichiers en plus (`*_cell.py`) sont la
  duplication que T25 doit supprimer.
- **Duplication existante à ne pas reproduire** : 4 classes de schéma
  ré-implémentent le même quadruplet (assembly/jacobian/jvp/solve), le `solve`
  FEM importe depuis `dg/solve.py`, et « quel vmap » est un booléen
  (`use_scan_cells`, présent dans les 2 schémas DG). C'est le passif que
  T23/T25 doivent effacer, pas déplacer.

---

## 6. Perf & parallélisme — contraintes d'architecture à préserver (futur)

Ces points ne sont **pas à implémenter maintenant**, mais **l'architecture ne
doit pas les fermer**. Ils orientent des choix structurants dès aujourd'hui.

- **Matrix-free par macro-bloc, parallélisable.** L'opérateur global (résidu /
  produit Jacobien-vecteur) doit se décomposer en **contributions internes
  calculées indépendamment par chaque macro-bloc** (chacune ne touchant que ses
  propres DOF) **+** les termes de couplage d'interface (échanges de traces entre
  blocs voisins). Chaque bloc calcule sa contribution **en parallèle** → structure
  directement mappable sur un exécuteur parallèle / DD.
  _Conséquence de design_ : garder le matvec **block-local** (pas d'assemblage
  global monolithique), l'interface = **échange de traces** localisé (déjà le cas
  avec le flux/Nitsche). C'est compatible avec l'impl batchée (B, `vmap` sur les
  blocs) comme avec l'impl liste (A).

- **Préconditionneurs par sous-domaine (block-Jacobi / Schwarz).** Prévoir des
  préconditionneurs où **chaque macro-bloc est inversé exactement** (solve du
  système local du bloc), et **pas seulement la diagonale ponctuelle** — c.-à-d.
  un **block-Jacobi / Schwarz additif par sous-domaine**, préconditionneur naturel
  de DD pour le système couplé. L'API doit exposer **par bloc** : (i) l'application
  du **matvec local**, (ii) un **solve local exact** (factorisation directe)
  réutilisable comme précond. Variantes futures : Schwarz additif/multiplicatif,
  avec/sans recouvrement, complément de Schur d'interface. → tâche **T14**.

---

## 7. Cap ultime — tensorisation de deux espaces block-structured (phase-space 4D)

Objectif long terme : tensoriser **deux espaces block-structured facteurs**
(p.ex. `x` en 2D de macro-maillage `M_1`, et `v` en 2D de macro-maillage `M_2`
éventuellement **mappé sur la sphère** `S²`) pour bâtir un **solveur 4D
phase-space** `(x,v)` (cadre cinétique / Vlasov / transport — cf. neural
Duhamel, `v = ω ∈ S²`).

**Principe directeur — deux niveaux de tensorisation orthogonaux :**

1. **Géométrie : toujours tensorisée.** Macro-maillage 4D = `M_1 ⊗ M_2` ;
   maille interne = `maille_x × maille_v` ; mapping 4D = `mapping_x × mapping_v` ;
   quadrature 4D = `quad_x ⊗ quad_v` ; localisation 4D = `(find_x, find_v)`.
   Si `v` est sur une **variété** (sphère) : mapping `2D → S²` + **métrique de
   surface** (`√det g`, normales sur variété = généralisation de Nanson).
2. **Base dans la maille : pluggable.** Soit **tensorisée**
   `φ(x,v) = φ_x(x) ⊗ φ_v(v)`, soit **non-séparable** (un **réseau/fonction
   direct de `(x,v)`**). L'assemblage est **agnostique** au choix tant que la
   base expose l'interface commune (éval + gradient en `(x,v)`).

**Ce qui s'emboîte avec le plan :** chaque facteur est déjà un espace
block-structured ; la tensorisation est un **foncteur produit**. Les faces 4D =
`(face_x × maille_v) ∪ (maille_x × face_v)` → le couplage Nitsche/flux se
tensorise à l'identique. La base « réseau de `(x,v)` » réutilise les bases
réseau existantes. Le layout DOF (tensorisé `(dof_x,dof_v)` vs params réseau)
s'inscrit dans le continuum de stockage **D10**.

**Subtilité physique :** le couplage phase-space (streaming `v·∇_x`, force
`·∇_v`) implique des faces en `x` **et** en `v` (Vlasov) ; si `v` est un simple
paramètre (transport), les faces en `v` peuvent être triviales.

**Formes faibles en `(x,v)` joints :** les weak forms (interne + CL du
`PhysicalWeakModel`, D8) s'écrivent directement dans les variables jointes
`(x,v)` — **déjà supporté nativement** par le système `f_type` des
`ParamFunction` (plusieurs variables nommées, ex. `x_v_mu`) : aucune mécanique
d'algèbre nouvelle.

**LE point dur = la perf.** Le 4D, c'est l'explosion mémoire/compute (malédiction
de la dimension) — attendu, et à traiter par la **stratégie centrale** : des
**bases apprises riches** (réseaux expressifs par maille) qui **remplacent le
raffinement de maillage** → **peu de mailles** même en 4D. L'**expressivité par
maille absorbe la dimension** (cohérent avec le neural Duhamel : petit réseau +
gradient naturel, très expressifs ; base non-séparable de `(x,v)`).
**Mais** le code doit **rester efficace** : chaque maille porte alors un réseau
non-trivial, donc **matrix-free block-local** (§6), **batching** soigné (impl B)
et **gradient naturel** restent vitaux. C'est le vrai risque de T18 (★★★★★),
pas la mécanique d'assemblage.

| T       | Tâche                                                                                                                                                 | Diff. | Modèle | Dépend de    |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | ------------ |
| **T15** | **Couche tensor-produit géométrie** : `TensorMesh(mesh_x, mesh_v)`, `TensorMapping`, `quad_x ⊗ quad_v`, `find_cell_index` tensorisé.                  | ★★★★  |   O    | T3, T4       |
| **T16** | **Base pluggable par maille** : base tensorisée `φ_x ⊗ φ_v` **vs** base jointe (réseau de `(x,v)`), derrière une interface commune (éval + gradient). | ★★★★  |   O    | T15          |
| **T17** | **`v` sur variété (sphère)** : mapping `2D → S²` + intégration/normales avec métrique de surface (Nanson généralisé).                                 | ★★★★  |   O    | T1, T2       |
| **T18** | **Solveur 4D phase-space** : assemblage sur le tensor-produit (faces `x` et `v`), réutilisant le couplage block-structured.                           | ★★★★★ |   O    | T15, T16, T8 |

---

## 8. Restructuration FEM/DG — 3 modes + hiérarchie `Galerkin` (D12)

Architecture décidée par Franck (2026-07-26) pour restructurer le code FEM/DG
existant. Cette section est la **cible** ; §8.5 liste les tâches (Fil G).

> **Objectif premier, énoncé par Franck** : _« éviter au max de dupliquer les
> fonctions locales et les solve, qui sont les mêmes. »_ Tout le reste de §8
> (les 3 modes, la hiérarchie, R1–R5) n'est qu'un moyen d'y arriver — en cas
> d'arbitrage, c'est ce critère qui tranche. L'inventaire chiffré de la
> duplication actuelle et sa cible « écrite 1× » sont en **§8.6**.

### 8.1 Les 3 modes

| Mode                    | Géométrie                                                | DOF / stockage                                                                                       |
| ----------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| **Structured** (actuel) | maillage cartésien à la volée (`n_cells` + mapping)      | rien stocké                                                                                          |
| **Unstructured**        | maillage complet GMSH (1 maille = 1 macro-maille)        | tout stocké                                                                                          |
| **Block-structured**    | macro-mesh GMSH (T3/T4) + raffinement structuré par bloc | par bloc : **mesh propre, base propre, `Variables` propre** — un problème différent par macro-maille |

### 8.2 Hiérarchie de classes (proposition Franck)

```
Galerkin (général)
├── assembly ABSTRAIT
├── Jacobien + JVP  (résidu par maille → jacrev/jvp local → vmap → scatter)
└── solve           (identique pour tous)
    │
    ├── FEM (Galerkin) ── commun : assemblage local volume + face externe
    │   ├── FEM structured      ─┐  chacune reçoit une classe Variables
    │   ├── FEM unstructured     ├─ différente (mesh + stockage DOF diffèrent)
    │   └── FEM block-structured ┘  et organise l'assembly (quel VMAP)
    │
    └── DG (Galerkin) ── commun : assemblage local volume + face externe + flux face
        ├── DG structured       ─┐
        ├── DG unstructured      ├─ idem
        └── DG block-structured  ┘
```

Chacune des 6 classes peut être **multi-space** : structured comme actuellement,
block-structured par patch comme actuellement, unstructured = mapping différent
mais même mesh (FEM) / même mesh mais base différente (DG).

### 8.3 Validation par le code existant, et raffinements proposés

**La thèse directrice est confirmée par le code actuel** (audit 2026-07-26 —
⚠ le code FEM/DG vit sur la branche **`scimba_jax_dg`**, pas `scimba_jax`, sous
`src/scimba_jax/linear_approximation/{fem,dg,meshes,variables}/`) :

- Le Jacobien n'est **jamais** un `jax.jacobian` global : c'est déjà
  `jax.vmap(jax.jacrev(local_term))` + scatter-add, dans les 4 classes
  (`EllipticFEscheme`, `EllipticFEschemeMultipleSpaces`, `EllipticDGscheme`,
  `EllipticDGschemeMultipleSpaces`). La restructuration **extrait de l'existant**,
  elle n'invente pas un schéma nouveau → risque faible.
- Il n'y a **aucune** classe de base commune : les 4 héritent directement de
  `ScimbaPytree` (pytree pur) et ré-implémentent chacune
  `_assembly_scheme_pure`, `_jacobian_scheme`, `_jacobian_vector_product`,
  `solve`. Le seul code partagé est `newton_solve`/`newton_solve_matrix_free`
  dans `linear_approximation/dg/solve.py` — **importé par le FEM aussi**, ce qui
  est le symptôme même du problème (à déplacer dans un module partagé).
- L'axe **« quel VMAP »** existe déjà mais est géré de deux façons
  incohérentes : `EllipticFEschemeCellAssembly` est une **classe sœur** qui
  duplique tout l'assemblage juste pour changer la granularité du vmap, tandis
  que côté DG `use_scan_cells` est un **booléen** qui switche `vmap`/`lax.map`.
  → à unifier en **une** notion explicite de stratégie de vmap.

**Raffinement R1 — le scatter est un axe FEM/DG, pas un axe mode** (confirme la
hiérarchie §8.2) : le FEM a toujours une table `connectivity` (`dofsl` nodal
`(n_nodes, nb_var)`, gather `dofsl[connectivity[cell]]`, scatter
`.at[connectivity[...]].add`), le DG jamais (`dofsl` per-cell
`(n_cells, nb_basis, nb_var)`, couplage **uniquement** par les flux). Cela ne
change pas d'un mode à l'autre.

**Raffinement R2 (proposé, à trancher) — mode = composition plutôt qu'héritage.**
Ce qui varie réellement selon le mode est **uniquement** l'énumération des
mailles + l'accès à leur géométrie (structuré : `arange` + mapping à la volée ;
unstructured : arrays stockés ; block : imbriqué `(bloc, maille)` avec tout
différent par bloc). Les termes locaux et le scatter n'en dépendent pas (R1).
Un **fournisseur injecté** (« énumération + géométrie + stratégie vmap »)
donnerait **2 classes + 3 providers** au lieu de 6 classes (12 si multi-space
devient un axe de classes), et éviterait une 7ᵉ classe le jour où l'on croise
un mode avec une autre stratégie de vmap. _Décision laissée ouverte :
l'arborescence §8.2 reste la baseline ; R2 est la variante recommandée._

**Raffinement R3 — block-structured ≈ multi-space, réutiliser la machinerie
existante.** Le multi-space actuel résout **déjà** le problème d'itération du
block-structured hétérogène : `variables_list: list[Variables]` (mesh + base +
`dofsl` propres à chacun), concaténation en un vecteur plat pour Newton
(`_concat_dofs`/`_split_dofs`, indices `jnp.split` statiques), **boucle Python**
sur les équations (pas de vmap entre espaces — tailles de base hétérogènes),
vmap sur les mailles _à l'intérieur_. Chaque `jacrev` local étant pris par
rapport au vecteur plat **complet**, les colonnes de couplage inter-espaces
sortent gratuitement en reverse-mode — exactement ce qu'il faut pour le
couplage d'interface de blocs. Le cross-mesh est là aussi :
`shared_mesh = all(v.mesh is variables_list[0].mesh)` par identité d'objet, avec
repli sur `find_cell_index` si les meshes diffèrent (= T6 à moitié fait).
→ **Conséquence** : ne pas faire de multi-space un axe de classes séparé ; en
faire le **cas général** avec `n=1` comme cas dégénéré (collapse 12 → 6, ou 2
avec R2). Et ne pas restreindre le multi-space à « même mesh » dans les
nouvelles signatures : le support multi-mesh est déjà payé et c'est précisément
ce dont le block-structured non-conforme a besoin.

**Raffinement R4 — le flux doit vivre dans la couche de faces partagée, pas
seulement dans `DG`.** Précision de Franck : à l'interface entre deux blocs, la
formule de flux est **la même** qu'entre faces internes en DG — seule diffère la
**provenance de la trace du voisin** (gather direct même-mesh vs cross-mesh
`find_cell_index`), ce qui est exactement le rôle du `neighbor_trace_provider`
de T5 (le voisin est une **donnée**, pas une branche de code). Il n'y a donc
**pas** trois formules de face, mais **une** formule avec trois sources de
trace : interne / interface cross-mesh / bord physique (état fantôme de CL, D7).
**Mais** cela contredit le découpage §8.2 qui place « flux face » uniquement
dans `DG` : en FEM structuré/unstructured il n'y a aucun terme de face interne
(continuité C0 via DOF partagés), alors qu'en FEM **block-structuré** il en faut
un — Nitsche à l'interface de blocs (D3), c'est-à-dire cette même formule de
flux. → l'assemblage de flux doit être **accessible depuis `FEM` comme depuis
`DG`** (couche de faces commune sous `Galerkin`), cohérent avec D1/D3.

### 8.4 Raffinement R5 — « FEM block-structuré = DG macro ∘ FEM intra-bloc »

Observation de Franck (2026-07-26), **plus forte que R4** et qui restructure
§8.2 : le FEM block-structuré **est** un DG au niveau macro avec un FEM à
l'intérieur. C'est la lecture littérale de D3 (« chaque bloc C0 en interne,
discontinu d'un bloc à l'autre »), mais vue comme une **imbrication à deux
niveaux** plutôt que comme une variante de classe.

```
FONCTIONS LOCALES  (les « plugs », écrites 1× — c'est tout l'enjeu du Fil G)
    f_vol (cell, dofs_loc)          → terme de volume      [vient de `pde`]
    f_bc  (trace, n, CL)            → terme de bord        [registre D7]
    f_flux(trace_L, trace_R, n)     → flux numérique       [UNE formule]

Galerkin.solve ── Newton ── demande  R(u)  et  J·v  (ou J)
   │
   └─→ assemble(u) :  4 listes PLATES, un vmap par liste  (R6)
          les blocs sont APLATIS — leur identité n'est qu'un index par cellule

 ① CELLULES  (toutes, tous blocs confondus)  ──── vmap ───────────────────┐
      donnée par cellule i : mapping[i], dof_slice[i]   ← identité du bloc │
      dofs_loc = GATHER(u, i)                   ← plug FEM/DG (R1)         │
      r_loc    = f_vol(i, dofs_loc)                        ◄── LOCALE      │
      R        = SCATTER(r_loc, i)              ← plug FEM/DG (R1)         │
                                                                          │
 ② FACES INTERNES aux blocs  (si DG dedans)   ──── vmap ─────────────────┤
      r_loc = f_flux(trace_L, trace_R, n)                  ◄── LOCALE      │
      si FEM dedans : liste VIDE (C0 via DOF partagés)                     │
                                                                          │
 ③ FACES DE BORD physique                     ──── vmap ─────────────────┤
      r_loc = f_bc(trace, n, CL)                           ◄── LOCALE      │
                                                                          │
 ④ INTERFACES DE BLOCS  (si n_blocks > 1)     ──── vmap ─────────────────┘
      trace_L = TRACE(b1, f1)        ← même-mesh, direct
      trace_R = TRACE(b2, f2)        ← cross-mesh (T6) si non-conforme
      r_loc   = f_flux(trace_L, trace_R, n)      ◄── LA MÊME QU'EN ②

 Signatures hétérogènes (ordre / quadrature / type de base / pde différents) :
 chaque liste est scindée en groupes de même signature → 1 vmap par groupe.
 Cas homogène = 1 seul vmap par liste. Jamais de boucle sur les blocs.
```

Point clé du diagramme : **`f_flux` est appelée depuis deux endroits** (faces
internes en DG _et_ interfaces de blocs) — d'où R4 : elle ne peut pas vivre
uniquement dans la classe `DG`.

**Ce qui rend l'imbrication possible** : chaque côté n'expose que sa **trace +
flux normal aux points de quadrature de face** (principe §0, appliqué
récursivement). Le niveau macro est donc **aveugle** à ce qu'il y a dans le
bloc — un bloc FEM-ordre-2 et un bloc DG-ordre-4 se recollent sans code
spécifique à la combinaison.

**Conséquence : la matrice 2 × 3 de §8.2 s'effondre en 4 boutons orthogonaux**,
dont aucun ne multiplie les classes :

| Bouton             | Valeurs                                                          | Porté par                                                         |
| ------------------ | ---------------------------------------------------------------- | ----------------------------------------------------------------- |
| Méthode intra-bloc | FEM \| DG                                                        | _plug_ (layout `dofsl` + scatter + termes de face interne ou non) |
| Fourniture du mesh | cartésien à la volée \| stocké \| raffinement structuré par bloc | _provider_ (R2)                                                   |
| `n_blocks`         | 1 \| N                                                           | donnée                                                            |
| Couplage macro     | aucun (`n_blocks=1`) \| flux-Nitsche (`n_blocks=N`)              | la boucle macro ci-dessus                                         |

Les 3 modes de §8.1 en découlent au lieu d'être des classes :
**structured** = 1 bloc + mesh à la volée ; **unstructured** = 1 bloc + mesh
stocké ; **block-structured** = N blocs + couplage macro.

**⚠ Piège sur D11** : ne pas lire « unstructured = 1 maille = 1 macro-maille »
comme _N blocs d'une maille chacun_. Appliqué au **FEM**, cela produirait du
Nitsche entre **chaque paire de mailles** — ce n'est plus du FEM classique.
Unstructured (pour le Fil G) = **un** bloc contenant un mesh stocké, C0 partout.
La lecture « 1 maille = 1 macro-maille » de D11 concerne le _stockage_, pas la
sémantique de couplage.

**Raffinement R6 — aplatir `(bloc, cellule)` et faire UN `vmap` sur les
cellules ; grouper par _signature_ seulement si nécessaire.** Proposition de
Franck, retenue : pas de `vmap` imbriqué bloc→cellule, pas de boucle Python par
défaut. On **aplatit** les deux niveaux en une seule liste de cellules et on
`vmap` dessus une fois. C'est ce que fait déjà le code structuré actuel
(`g_vol = arange(n_cells_total * n_basis)`, cellules indexées à plat).

Avantages : occupation GPU maximale (un seul axe mappé, large), aucun surcoût
d'imbrication, et **l'identité du bloc devient une simple donnée** — un index
par cellule désignant son mapping et sa tranche de DOF.

_Ce qui casse, ou ne casse pas, le `vmap` unique_ — c'est le point décisif
(`nb_variables` est identique dans tous les blocs, donc il ne joue aucun rôle) :

| Ce qui varie d'une cellule à l'autre     | Casse le `vmap` ? | Pourquoi                               |
| ---------------------------------------- | :---------------: | -------------------------------------- |
| Le **mapping** (géométrie du bloc)       |      **NON**      | coefficients de même shape → donnée    |
| Les **valeurs** de DOF                   |      **NON**      | donnée                                 |
| Le **nombre de variables**               |         —         | identique partout par hypothèse        |
| L'**ordre** ⇒ `nb_basis` (9 vs 16)       |      **OUI**      | shape `(nb_basis,)` différente         |
| L'**ordre** ⇒ nb de points de quadrature |      **OUI**      | shape `(n_quad,)` différente           |
| Le **type** de base (polynôme vs réseau) |      **OUI**      | code tracé différent, pas qu'une shape |
| L'**EDP** / weak form du bloc            |      **OUI**      | code tracé différent                   |

**La géométrie différente par bloc — le cœur du block-structured — ne pose donc
aucun problème** : un bloc à mapping courbe et un bloc droit tiennent dans le
même `vmap`. En pratique `nb_basis` et `n_quad` découlent tous deux de l'ordre,
donc **la seule chose qui compte est : les blocs ont-ils le même ordre ?**

_Cas courant — tous les blocs au même ordre_ : rien à faire, **un seul `vmap`**
sur la liste plate de toutes les cellules de tous les blocs. C'est la cible.

_Cas ordres mixtes_ : **deux stratégies** (S1 groupement, S2 padding), à
implémenter derrière **la même interface** et à **benchmarker** — laquelle gagne
n'est pas décidable a priori (cf. §8.4bis).

**S1 — « grouper »** : on trie les cellules aplaties par ordre et
on fait **un `vmap` par ordre distinct**, puis on somme les contributions.
Exemple, 5 blocs dont 3 à l'ordre 2 et 2 à l'ordre 3 :

```
 5 blocs :   B1(o=2)   B2(o=2)   B3(o=2)      B4(o=3)   B5(o=3)
                 │         │         │            │         │
  on aplatit     └─────────┴─────────┘            └─────────┘
  les cellules        120 cellules                 60 cellules
                      base 9,  quad 9              base 16, quad 16
                            │                            │
                       ┌────▼────┐                  ┌────▼────┐
                       │ vmap #1 │                  │ vmap #2 │
                       └────┬────┘                  └────┬────┘
                            └──────────►  R  ◄───────────┘
                                    (on additionne)
```

Le nombre de `vmap` = le nombre d'**ordres distincts utilisés**, _pas_ le nombre
de blocs : 50 blocs tous à l'ordre 2 → **un seul `vmap`**. On ne groupe donc
jamais « par bloc ».

**S2 — « padder » (proposition Franck, probablement le défaut)** : on ramène
toutes les cellules à `M_max = max(m_i)` (base **et** quadrature), en complétant
les blocs bas-ordre par des fonctions de base ≡ 0 et des poids de quadrature 0.
→ **un seul `vmap`** même à ordres mixtes, au prix d'un peu de calcul inutile.

Quatre précisions indispensables :

1. **⚠ Piège — matrice singulière.** Une base ≡ 0 donne une ligne de résidu
   identiquement nulle ⇒ ligne _et_ colonne nulles dans le Jacobien ⇒ **Newton
   casse**. Il faut un masque forçant le DOF fictif à zéro :
   `r = where(active, r_calculé, dof)`, ce qui met un 1 sur la diagonale (coût
   nul). Pour la **quadrature** aucun problème : un poids 0 ne crée pas de DOF.
2. **Le padding doit être transitoire, pas dans le stockage** — sinon on perd
   exactement le gain de mémoire/taille de matrice qui motive une petite base par
   bloc. DOF gardés **compacts** (le `_concat_dofs` existant le fait déjà) ;
   à l'intérieur de la fonction locale, gather via des **indices paddés** de shape
   `(M_max,)` dont les entrées fictives pointent un slot bidon et sont annulées
   par le masque ; scatter vers les indices compacts (les entrées fictives
   ajoutent 0, `.at[].add` de 0 est inoffensif).
3. **Le surcoût n'est léger que si les ordres sont proches.** Le Jacobien local
   est dense `M×M` avec intégration sur `Q` points, donc le gaspillage va comme
   ≈`(M_max/m)²` : ~5× sur le Jacobien local des blocs d'ordre 2 dans un mélange
   2/3 en 2D (base 9 vs 16) — borné et localisé, mais pas nul ; prohibitif pour un
   mélange 2/8. À l'inverse **un seul gros `vmap` peut battre deux `vmap` plus
   petits** par simple occupation GPU. D'où le benchmark obligatoire.
4. **Limite de validité** : S2 marche parfaitement si les valeurs de base aux
   points de quadrature sont des **tables précalculées** `(M, Q)` paddées de zéros
   — le code tracé devient identique quel que soit le type de base (nodale
   Lagrange _ou_ modale). Mais pour une **base apprise** (réseau par maille, §7),
   rien n'est précalculable et deux réseaux de largeurs différentes ont des shapes
   de paramètres différentes ⇒ code tracé différent : le padding ne suffit pas,
   il faut soit des réseaux de même largeur partout, soit retomber sur **S1**.

_Détail d'implémentation_ : padder **à la fin** plutôt qu'au début — le masque
s'écrit alors simplement `arange(M_max) < m_bloc`, sans décalage d'indices.

_Option orthogonale aux deux_ : `scan`/`lax.map` au lieu de `vmap` si le nombre
de cellules fait exploser le temps de compilation (même arbitrage que
`use_scan_cells` aujourd'hui).

### 8.4bis Quelles boucles Python subsistent ?

Position arrêtée avec Franck :

| Boucle                                          | Statut                                                | Raison                                                                                                                                                                                                                       |
| ----------------------------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Sur les **blocs**                               | **supprimée**                                         | aplatissement `(bloc, cellule)` (R6)                                                                                                                                                                                         |
| Sur les **groupes d'ordre**                     | **supprimée si S2 gagne** ; sinon 2–3 itérations (S1) | padding vers `M_max`                                                                                                                                                                                                         |
| Sur les **variables / équations** (multi-space) | **conservée**                                         | des équations différentes ont des **formes faibles différentes** ⇒ code tracé différent : on ne peut pas `vmap` sur « des fonctions différentes », quel que soit le padding. Et `n_équations` ≈ 2–5, donc l'unroll est sain. |

C'est le seul endroit où une boucle Python est **inconditionnellement** légitime.
Une seconde situation, conditionnelle celle-là, est décrite en §8.4ter.

### 8.4ter Raffinement R7 — deux implémentations conservées, frontière = code tracé

Position de Franck (2026-07-26), qui **reformule D6** au lieu de l'abandonner :
on garde **deux implémentations** pour le block-structured, mais la frontière
n'est plus un arbitrage de perf (comme dans D6 d'origine) — c'est une
**contrainte dure** : peut-on tracer _un seul_ programme pour tous les blocs ?

|                         | **Régime vectorisable** (ex-B)                                       | **Régime à boucle** (ex-A)                                                                     |
| ----------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **Base**                | même _type_ partout : polynômes, ou réseaux de **même architecture** | **réseau différent par bloc** (largeurs/profondeurs ≠ ⇒ shapes de paramètres ≠ ⇒ code tracé ≠) |
| **Ordre**               | peut différer → S1 ou S2 (§8.4)                                      | —                                                                                              |
| **EDP / forme faible**  | identique                                                            | **différente par bloc** ⇒ code tracé ≠                                                         |
| **Géométrie / mapping** | libre (ne casse rien, R6)                                            | libre                                                                                          |
| **Itération**           | aplatir `(bloc, cellule)` + **1 `vmap`**                             | **déplié sur les blocs**                                                                       |

Deux observations qui rendent le « garder les deux » **peu coûteux** :

1. **La boucle sur les blocs, c'est S1 avec une signature enrichie.** Si la
   signature de groupement passe de `(ordre)` à
   `(ordre, architecture de base, pde)`, alors le tri-par-signature **est** la
   boucle sur les blocs. 10 blocs d'architecture A + 5 de B ⇒ **2 itérations**,
   pas 15. Les deux implémentations partagent donc la même machinerie et ne
   divergent qu'au cas extrême où _chaque_ bloc a une signature unique.
2. **Ce cas extrême est bénin.** Quand chaque bloc porte un réseau riche et
   distinct, on est dans le régime de **§7** : les bases apprises expressives
   _remplacent_ le raffinement de maillage ⇒ il y a **peu de blocs**. Dérouler
   5 blocs est alors le bon choix (spécialisation complète, zéro padding).
   L'unroll ne pénalise que là où il n'est jamais requis.

→ Conséquence : T9a/T9b (D6) ne « fusionnent » pas mais se **redéfinissent** —
même couche basse, deux politiques de signature. Et **tout doit être mesuré sur
des cas durs** (T27), pas décidé sur le papier.

### 8.4quater Raffinement R8 — anticiper Raviart-Thomas / Nédélec et le multigrille géométrique

Demande de Franck (2026-07-27) : ne pas fermer la porte à ces deux chantiers.
Aucun n'est à implémenter maintenant, mais **tous deux contraignent la couche
écrite en T23/T24/T25**, donc les contraintes sont à respecter dès aujourd'hui.

**(a) Éléments H(div) / H(curl) — Raviart-Thomas, Nédélec.** Ce sont des
éléments **vectoriels** dont les DOF ne sont **pas nodaux** : RT porte le flux
normal sur les **faces**, Nédélec la composante tangentielle sur les **arêtes**.
Trois conséquences :

1. **`connectivity` doit rester « maille → DOF global », pas « maille → nœud ».**
   Aujourd'hui la table pointe des nœuds ; pour RT/Nédélec elle pointera des
   faces/arêtes. Le code partagé ne doit donc **jamais** supposer une sémantique
   nodale — c'est déjà l'esprit de R1 (gather/scatter = plug FEM/DG), il faut
   juste s'y tenir strictement dans `Galerkin`.
2. **La connectivité doit pouvoir être _signée_.** Une fonction de base RT/Nédélec
   change de signe selon l'orientation relative de la face/arête partagée entre
   deux mailles. Le plug gather/scatter doit donc accepter un facteur ±1 par
   (maille, DOF local), pas seulement un indice.
3. **Le pullback n'est pas scalaire.** RT utilise la transformation de **Piola
   contravariante** (`(1/det J) J φ̂`), Nédélec la **covariante** (`J^{-T} φ̂`).
   L'évaluation de base doit donc porter _sa_ transformation au lieu d'un
   pullback scalaire câblé dans l'assemblage — cohérent avec la « base pluggable »
   de T16.

**(b) Multigrille géométrique.** Bonne nouvelle : le block-structured en est un
terrain naturel — chaque bloc porte un sous-maillage **structuré**, donc une
hiérarchie de niveaux s'obtient en divisant `n_cells` par 2, à géométrie
(mapping) inchangée. Trois besoins :

1. **Hiérarchie** : pouvoir construire le même schéma à plusieurs résolutions
   depuis la même géométrie. Déjà possible : le `mapping` est indépendant de
   `n_cells`. À préserver — ne pas coupler mapping et résolution.
2. **Opérateurs de transfert** (prolongation/restriction) : pour des espaces
   emboîtés, la prolongation est une interpolation = _évaluer la base grossière
   aux points de la grille fine_. C'est **exactement** la machinerie cross-mesh
   de **T6** (`find_cell_index` + évaluation), donc rien de neuf à bâtir.
3. **Lisseurs** : block-Jacobi / Gauss-Seidel par bloc = **T14** (précond par
   sous-domaine). Le multigrille est donc largement T6 + T14 + une hiérarchie.

**Conséquence immédiate pour T23** : garder le gather/scatter **entièrement**
dans le plug de la sous-classe (aucune hypothèse nodale, signe possible), et ne
rien supposer sur la nature des DOF dans le `solve`/Jacobien/JVP communs —
ceux-ci ne manipulent qu'un **vecteur plat de DOF opaque**.

### 8.5 Fil G — Tâches de restructuration

**Ordre d'implémentation arrêté par Franck (2026-07-26) : classes générales →
structuré → non-structuré → block-structuré**, c'est-à-dire par difficulté
croissante, chaque phase étant une **porte de validation** avant la suivante.
Le structuré passe en premier parce que c'est du code **existant** : tout écart
numérique y est, par construction, un bug introduit par le refactor.

| T           | Tâche                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Diff. | Modèle | Dépend de   | Testable                                                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---: | :----: | ----------- | ------------------------------------------------------------------------------------------- |
|             | _Phase 0 — prérequis_                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |       |        |             |                                                                                             |
| ~~**T22**~~ | ~~Fusionner `scimba_jax_dg` → `scimba_jax`~~ — **ANNULÉE (vérifié 2026-07-27)**. `scimba_jax` contient **déjà tout** le FEM/DG (les 4 classes de schéma + `flux.py`, `solve.py`, `preconditioner.py`, `reference/`) et est **plus récente** que `scimba_jax_dg` (23/07 vs 20/07). L'audit initial se trompait (son worktree était sur un vieux commit ≈`main`). Les seuls fichiers en plus sur `scimba_jax_dg` sont les variantes `*_cell.py` — c'est-à-dire exactement la duplication « classe sœur » que T25 doit **supprimer** : ne pas fusionner évite d'hériter de ce passif. |   —   |   —    | —           | —                                                                                           |
| **T22b**    | **Ménage préalable** (remplace T22, optionnel et indépendant) : supprimer `meshes/mesh_1d.py` (`Mesh1D` = **code mort**, zéro usage confirmé sur `scimba_jax` hors de son propre fichier).                                                                                                                                                                                                                                                                                                                                                                                         |   ★   |   H    | —           | suite de tests inchangée                                                                    |
|             | _Phase 1 — les classes générales_                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |       |        |             |                                                                                             |
| **T23**     | **Classe `Galerkin`** : extraire des 4 classes le résidu-par-maille, le Jacobien/JVP (`vmap(jacrev(local))` + scatter) et le `solve` commun ; déplacer `newton_solve`/`newton_solve_matrix_free` de `dg/solve.py` vers un module partagé. **Aucun changement numérique.**                                                                                                                                                                                                                                                                                                          | ★★★★  |   O    | T22         | les 4 schémas existants reproduits **numériquement à l'identique**                          |
| **T24**     | **`FEM(Galerkin)` + `DG(Galerkin)`** : termes locaux communs (volume, face externe) et scatter par méthode (connectivity vs per-cell, R1) ; **couche de faces partagée** portant `f_flux` avec ses 3 sources de trace (R4/R5), branchée sur T5/T6.                                                                                                                                                                                                                                                                                                                                 | ★★★★  |   O    | T23, T5     | non-régression FEM & DG ; `f_flux` appelable depuis FEM                                     |
|             | _Phase 2 — le structuré dans le nouveau cadre_ (**porte critique**)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |       |        |             |                                                                                             |
| **T25**     | **Structuré** re-branché sur `Galerkin`/`FEM`/`DG` : `Variables` structuré, cellules en **liste plate** (R6) remplaçant `EllipticFEschemeCellAssembly` + `use_scan_cells`. Inclut le **multi-space comme cas général `n≥1`** (R3, `n=1` dégénéré) — c'est ici qu'il vit déjà, donc c'est ici qu'on le généralise, pas plus tard (sinon la plomberie DOF est refaite deux fois).                                                                                                                                                                                                    | ★★★★  |   O    | T24         | **non-régression stricte** (byte/numérique) mono-space _et_ multi-space vs le schéma actuel |
|             | _Phase 3 — le non-structuré_                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |       |        |             |                                                                                             |
| **T26**     | **Non-structuré** : `Variables` à mesh stocké, **1 bloc** contenant un maillage GMSH complet, C0 partout en FEM (⚠ ne PAS le traiter comme N blocs d'une maille, cf. piège §8.4).                                                                                                                                                                                                                                                                                                                                                                                                  |  ★★★  |   S    | T25         | Poisson FEM & DG sur maillage GMSH non-structuré ; convergence L2/H1 aux ordres attendus    |
|             | _Phase 4 — le block-structuré_ (le plus dur)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |       |        |             |                                                                                             |
| **T27**     | **Block-structuré** : `N` blocs sur `MacroMesh` (T3/T4), couplage macro par `f_flux` (interfaces, R4/R5), aplatissement `(bloc, cellule)` (R6) ; réutilise le concat/split de T25. Les **deux régimes** de R7 (vectorisable / à boucle) avec leurs politiques de signature.                                                                                                                                                                                                                                                                                                        | ★★★★★ |   O    | T26, T4, T8 | Poisson 2–4 blocs FEM & DG, conforme puis non-conforme ; vs référence 1 bloc                |
| **T28**     | **Benchmarks sur cas durs — « tout tester »** (§8.4, §8.4ter). Implémenter S1 (groupement par signature) **et** S2 (padding vers `M_max` : masque anti-singularité, padding **transitoire** hors stockage, en fin de tableau) derrière la même interface, puis mesurer **temps ET compilation** sur les cas durs ci-dessous. Aucun défaut n'est décidé sur le papier.                                                                                                                                                                                                              |  ★★★  |   S    | T27         | S1 et S2 numériquement identiques ; courbes qui tranchent le défaut par régime              |

**Cas durs de T28** (chacun stresse un mécanisme différent) :

| Cas dur                                                 | Ce qu'il stresse                                 | Attendu / question                                                        |
| ------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------- |
| Ordres mixtes **2/3**, beaucoup de blocs                | S1 vs S2, écart d'ordre faible                   | S2 devrait gagner (surcoût ~5× mais un seul `vmap`)                       |
| Ordres mixtes **2/6**, beaucoup de blocs                | S1 vs S2, écart d'ordre large                    | S2 devrait perdre (surcoût `(M_max/m)²` prohibitif) → confirme la bascule |
| **Réseau différent par bloc**, peu de blocs (régime §7) | régime à boucle (R7) ; S2 inapplicable           | l'unroll doit être _le bon choix_ ici, pas un pis-aller                   |
| Blocs **homogènes très nombreux**                       | temps de compilation, `vmap` vs `scan`/`lax.map` | rejoue l'arbitrage `use_scan_cells` au niveau de la liste plate           |
| Interfaces de blocs **non-conformes**                   | trace cross-mesh (T6) dans `f_flux`              | coût de `find_cell_index` dans la boucle de faces ④                       |

### 8.6 Inventaire de la duplication à effacer (critère de succès du Fil G)

État audité le 2026-07-26, **re-vérifié sur `scimba_jax` le 2026-07-27** (branche
de travail, qui contient tout). Les 4 classes concernées sont `EllipticFEscheme`,
`EllipticFEschemeMultipleSpaces`, `EllipticDGscheme`, `EllipticDGschemeMultipleSpaces`.
La classe sœur `EllipticFEschemeCellAssembly` n'existe **que** sur la branche
périmée `scimba_jax_dg` : elle ne fait pas partie du passif à traiter.

| Fonction / logique                                   | Aujourd'hui                                        | Cible : écrite **1×** dans                                                                                | Tâche |
| ---------------------------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----- |
| `solve` (boilerplate `lru_cache` + dispatch Newton)  | **4×** copié-collé                                 | `Galerkin`                                                                                                | T23   |
| `newton_solve`, `newton_solve_matrix_free`           | 1× mais **dans `dg/solve.py`**, importé par le FEM | module partagé (hors `dg/`)                                                                               | T23   |
| Jacobien = `vmap(jacrev(terme local))` + scatter-add | **4×**                                             | `Galerkin` (paramétré par le terme local + le scatter)                                                    | T23   |
| JVP matrix-free                                      | **4×**                                             | `Galerkin`                                                                                                | T23   |
| Orchestration du résidu (`_assembly_scheme_pure`)    | **4×**                                             | `Galerkin` (paramétrée par les _plugs_)                                                                   | T23   |
| Terme local de **volume**                            | 2× (FEM, DG) + 1× (`CellAssembly`)                 | 1× — le weak form vient déjà de `pde` ; seul le **gather** des DOF locaux diffère (R1) et devient un plug | T24   |
| Terme local de **face de bord** (CL)                 | 2×                                                 | 1× couche de faces + registre de CL (D7)                                                                  | T24   |
| **Formule de flux** numérique                        | 1× (DG) mais **inaccessible au FEM**               | 1× couche de faces, appelable par FEM _et_ DG (R4/R5)                                                     | T24   |
| Stratégie de **vmap**                                | booléen `use_scan_cells` (dans les 2 schémas DG)   | 1× stratégie explicite sur la liste plate (R6)                                                            | T25   |
| `_concat_dofs` / `_split_dofs` (multi-space)         | **2×** (FEM MS, DG MS)                             | `Galerkin`, cas général `n≥1` (R3)                                                                        | T25   |

**Nuance honnête sur le terme de volume** : il ne devient « écrit 1× » qu'à
condition d'abstraire le _gather_ des DOF locaux — `dofsl[connectivity[cell]]`
(FEM) vs `dofsl[cell]` (DG). L'intégrale elle-même vient déjà de l'objet `pde`
partagé (`AbstractWeakForm`), donc le calcul mathématique n'est pas
dupliqué ; ce qui l'est, c'est l'enveloppe gather/scatter autour. C'est
exactement le plug de R1/R5.

**Critère de succès mesurable du Fil G** : les colonnes « Aujourd'hui » de ce
tableau tombent toutes à 1×, **sans changement numérique** sur les cas existants
(non-régression stricte, cf. §5).
