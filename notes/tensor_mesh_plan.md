# Maillages tensorisés — plan

État : **proposition**, rien d'écrit. Fait suite à la demande de Franck du
2026-08-11. Précise le §7 de
[`block_structured_fem_dg_plan.md`](block_structured_fem_dg_plan.md), qui posait
déjà le principe (« géométrie toujours tensorisée, base pluggable »).

---

## 1. Ce qu'on veut

Un maillage et une quadrature obtenus par **produit de deux maillages facteurs**,
de sorte que le FEM et le DG existants marchent dessus sans être modifiés. Trois
cas, posés par Franck :

| | facteur A | facteur B | variables | résultat |
|---|---|---|---|---|
| **1** | tokamak 2D (non structuré ; bloc-structuré plus tard) | segment 1D `[0, 2π]` | les deux spatiales | `"x"`, dim 3 — un tokamak cylindrique, puis un vrai avec la courbure |
| **2** | carré 2D, spatial | surface de la sphère, bloc-structurée | `"x"` et `"omega"` | `"x_omega"`, dim 4 |
| **3** | domaine 2D, spatial | segment 1D, temps | `"x"` et `"t"` | `"x_t"`, dim 3 — schémas espace-temps |

**Ce qui est tensorisé : les mailles et les quadratures.** Les bases peuvent ne
pas l'être, les équations non plus. Donc tout se joue dans la **construction du
maillage et de ses connectivités**.

---

## 2. Ce que la structure impose (constaté, pas supposé)

### La projection ne demande presque rien

`VariablesDG._classical_projector_pure` n'utilise que
`mesh._local_weights_points(idx)`, `mesh.n_cells_total` et la base. **Aucune
face.** Le FEM y ajoute la `connectivity`. Comme les tests demandés sont des
**projections de gaussiennes**, tout le premier livrable tient sans écrire la
machinerie des faces — qui est la partie lourde (voir §5).

### Le produit n'est pas structuré

Un maillage non structuré × un maillage 1D n'a pas de `n_cells` par direction.
La clé doit donc être **plate** : `n_cells_total = n_A * n_B`, et
`cell ↔ (c_A, c_B) = divmod(cell, n_B)`. Elle est agnostique à la nature des
facteurs, ce qui est exactement ce que le cas 1 exige.

### Les variables sont des arguments séparés, pas un vecteur concaténé

`model_type` est une grammaire de symboles (`"x_mu"`, `"t_x_n_mu"`) et
`get_var_dict` mappe chaque symbole vers un **indice d'argument** : une fonction
en `"x_omega"` reçoit `(scheme, x, omega)`, deux tableaux.

**TRANCHÉ par Franck (11/08)** : « comme les PINNs ». Les fonctions physiques
s'écrivent en `(t, x)`, `(x, omega)` — c'est la couche **utilisateur** qui porte
les noms — et **en dessous on fait ce qu'on veut**. Donc le maillage reste
concaténé et le nommage est une couche mince au-dessus. Ce qui suit garde la
discussion parce qu'elle explique pourquoi :
`_local_weights_points` rend aujourd'hui des points `(n_quad, dim)`. Deux
options :

* **A — concaténé.** Le maillage rend `(n_quad, d_A + d_B)` et le découpage en
  variables nommées est une couche mince au-dessus (la base et la forme faible
  reçoivent la tranche qui les concerne). Tout le code existant marche
  inchangé ; le cas 1, où les deux facteurs sont `"x"`, ne demande **rien**.
* **B — tuple.** Le maillage rend `(x, omega)`. Plus juste sémantiquement, mais
  ça casse le contrat `Mesh` partout où il est utilisé.

**Retenu : A**, plus un helper `split(points)` porté par le maillage tensorisé,
qui sait quelle tranche appartient à quel nom. Le cas 1 tombe alors gratuitement
et les cas 2–3 ne coûtent que la couche de nommage.

### La géométrie n'est pas toujours séparable, et la composition est déjà là

Le mapping du produit est le produit des mappings **si les deux sont
indépendants** — cylindre du cas 1, espace-temps du cas 3. ⚠ Mais « un vrai
tokamak avec la courbure » ne l'est pas : l'angle toroïdal couple avec `R`.

**TRANCHÉ par Franck** : ce n'est pas forcément un produit de mappings ; on
applique **un mapping de plus dans l'espace produit**, et la composition
naturelle s'en charge — à organiser dans la classe qui construit le produit.

Et cette composition **existe déjà** : `Mapping` est une chaîne
(`local_mapping` applique en séquence, `local_inverse_mapping` en ordre inverse),
donc `Mapping(mappings=[produit_des_facteurs, mapping_global])` donne la
composition ET son inverse sans rien écrire.

⚠ Ce qui ne se compose pas gratuitement, ce sont les **poids** :
`|J| = |J_A|·|J_B|` ne vaut que sans mapping global. Dès qu'il y en a un, il faut
son jacobien en plus. C'est ce que T6 traite, et c'est le vrai contenu de cette
étape.

---

## 3. Étapes

Chacune se termine par un contrôle qui échoue si l'étape est fausse.

**T1 — le produit, mailles et quadrature, une seule variable.**
`TensorMesh(a, b)` : `dim = a.dim + b.dim`, `n_cells_total`, et
`_local_weights_points(cell)` = `w_A ⊗ w_B` avec les points concaténés.

*Contrôle net* : un carré 2D × un segment 1D **est** un maillage structuré 3D.
Comparer `_local_weights_points` cellule par cellule au `Mesh` 3D équivalent —
égalité à l'arrondi, pas à une tolérance. C'est le même genre de test net que
celui qui a validé le multipatch, et c'est lui qui attrapera une erreur d'ordre
de produit ou de poids.

*Second contrôle, indépendant du maillage* : `∫ exp(-|z|²)` sur le produit doit
valoir le produit des intégrales 1D — une forme close qui ne doit rien au code.

**T2 — projection DG d'une gaussienne.** Aucun code neuf : `variables.project`
marche dès que T1 est bon. Vérifier le taux `k+1` en raffinant **chaque facteur
séparément** — c'est ce qui distingue une vraie tensorisation d'un maillage qui
ne raffinerait que dans une direction.

**T3 — connectivité et projection FEM.** Nœuds du produit : `(i, j) ↔ i + j·n_A`.
La forme faible est la base elle-même (matrice de masse). Même gaussienne, même
taux.

**T4 — les trois géométries.** Dans l'ordre de difficulté croissante :
tokamak 2D non structuré × `[0, 2π]` (cylindre, une seule variable `"x"`), puis
carré × sphère (`"x_omega"`), puis espace × temps (`"x_t"`).

**T5 — espace 2D × vitesse 2D sur la sphère** (cas 2 de Franck, `"x_omega"`).

Fonction test : `exp(-|x-x₀|²/2σ) · exp(-d(ω,ω₀)²/2σ_ω)`, un produit de deux
gaussiennes, une par facteur — ce qui donne un contrôle de plus : l'intégrale du
produit doit valoir le produit des deux intégrales.

⚠ **La distance angulaire doit être intrinsèque.** Écrite `(ω-ω₀)²` sur les
COORDONNÉES (θ, φ), ce n'est pas une fonction sur la sphère : discontinue à la
couture `φ = 0 ≡ 2π` et déformée aux pôles. La projection ne convergerait pas au
taux `k+1` et ça ressemblerait à un bug du produit. Prendre la forme cordale
`exp(-(1 - ω·ω₀)/σ_ω)` — lisse partout, sans couture ni pôle — ou la géodésique
`arccos(ω·ω₀)` en plaçant ω₀ loin de l'antipode (dérivée infinie là-bas).

**Le maillage de la sphère : 6 patchs (sphère cubique)**, posé par Franck. Chaque
face du cube projetée, carte lisse et inversible, aucune singularité. Ça tombe
dans le treillis : structuré × bloc-structuré → bloc-structuré, donc la structure
en patchs est déjà gérée.

⚠ **Mais ça n'enlève que la singularité, pas la CODIMENSION.** Chaque patch va de
`[0,1]²` vers `S² ⊂ R³`, donc `J` est 3×2 et `jnp.linalg.det` ne s'applique pas :
il faut `√det(JᵀJ)`. Et `Mesh` confond aujourd'hui les deux dimensions —
`_local_weights_points` rend des points de forme `(n_quad, dim)`. Or `ω` doit
arriver **en 3D** pour que `f = g(ω·ω₀)` soit écrivable intrinsèquement. Donc le
produit carré × sphère a une dimension d'INTÉGRATION 2+2 = 4 et des COORDONNÉES
2+3 = 5.

**→ Une classe « maillage sur variété »** (proposition de Franck), en variante
bloc-structurée et non structurée. Les mailles, les faces et la connectivité sont
identiques à l'existant ; seules les quantités géométriques changent :

* deux dimensions, intrinsèque et ambiante ;
* `√det(JᵀJ)` dans les poids volumiques ;
* des **co-normales** pour les faces — dans le plan tangent, pas dans R³. C'est
  le Nanson généralisé du §7, nécessaire seulement le jour où un flux DG vivra
  sur la sphère, pas pour une projection.

**L'inverse de la carte : facile sur la sphère cubique, dur ailleurs.**
Sur une variété, un point de R³ n'est en général pas SUR la surface, donc
« inverser » veut dire projeter puis inverser. ⚠ Corrigé après coup : j'avais
présenté ça comme un obstacle, c'en est un seulement dans le cas général.

Sur la **sphère cubique tout est en forme close**, et c'est plus facile que sur
un patch courbe ordinaire :

1. quel patch — celui dont la coordonnée est la plus grande en valeur absolue,
   avec son signe. Un `argmax` sur trois nombres, aucune recherche ;
2. coordonnées locales — de simples rapports (face `+z` : `a = ω_x/ω_z`,
   `b = ω_y/ω_z`). Exact, **aucun Newton**, là où `_QuadMapping.inverse` du
   disque O-grid fait huit pas de Newton projetés ;
3. quelle maille — un `floor`, comme tout patch structuré.

Seul ajout : normaliser `ω/|ω|` si le point interrogé n'est pas exactement sur
la sphère.

⚠ Le cas réellement dur est la variété **non structurée** — une surface
triangulée quelconque — où il faudrait un balayage avec une projection par maille
candidate. Hors du besoin actuel.

*Contrôles, tous à forme close* : la mesure totale = aire du carré × 4π (attrape
un `sin θ` oublié ou mis au carré) ; l'intégrale de f = produit des deux
intégrales ; le taux `k+1` en raffinant chaque facteur.

**T6 — variables nommées.** Le maillage porte les noms de ses facteurs et
expose `split`. Les sources, bases et formes faibles prennent la signature
`"x_omega"` / `"x_t"`.

*Contrôle* : le même problème écrit en `"x"` sur 4 dimensions et en `"x_omega"`
doit donner **le même vecteur de ddl**. Sinon le nommage change ce qu'on résout.

**T7 — mapping global optionnel**, pour le tokamak courbe. *Contrôle* : à
mapping identité, on retombe sur T4 au bit près.

---

## 3bis. Fait au 2026-08-11

**T1 validé.** `src/scimba_jax/linear_approximation/meshes/tensor_mesh.py` —
fabrique `tensor_mesh(a, b, mapping=None)` avec le treillis des types, le mapping
produit et le mapping global composé par `Mapping` (qui donne l'inverse
gratuitement). Seul `structuré × structuré` est écrit.

*Test net* : carré 2D × segment 1D contre un `Mesh` 3D indépendant →
`max|dw| = 0`, `max|dx| = 0`, **bit à bit**. Intégrale d'une gaussienne convergée
à 6.6e-13 vers sa forme close.

**T2 validé.** Projection DG Q2 d'une gaussienne : taux 2.77 puis 3.14 → `k+1`.
Et le contrôle qui compte : raffiner **un seul** facteur fait baisser l'erreur
dans les deux cas (A seul 8.7e-2 → 1.8e-3, B seul 6.1e-2 → 1.8e-3). Un produit
qui ignorerait un facteur donnerait une colonne plate, ce qu'un raffinement
global ne peut pas voir.

⚠ `is_identity_mapping` n'est laissé à True que si les DEUX facteurs sont
cartésiens et qu'il n'y a pas de mapping global — sinon le chemin cartésien perd
le `|J|` des poids de face et rend les axes logiques comme normales, ce qui
laisse la géométrie saine en apparence et fausse toutes les intégrales.

**T3 validé — zéro code neuf.** La projection FEM sur le produit passe sans rien
ajouter : 125 ddl au lieu des 216 du DG au même ordre, donc les nœuds sont bien
partagés entre mailles.

**T4 et T7 validés ensemble.** `examples/examples_jax/mesh/mesh_tensor_tokamak.py` :
section poloïdale non structurée (O-grid, degré 2) × segment `[0, 2π]`, deux
fois. Sans mapping → cylindre ; avec un mapping global sur l'espace **produit**
`(x, y, φ) → ((R+x)cos φ, (R+x)sin φ, y)` → vrai tore. Volumes 19.7238 vs
`π·2π` et 59.1623 vs `2π²R`, écarts 7.8e-4 et 9.3e-4 — c'est l'erreur de
géométrie de degré 2 du disque, pas le produit : le contrôle net donne
`|volume − aire×2π| = 3.6e-15`.

**Les faces, faites.** (Elles étaient hors du premier livrable ; elles y sont
entrées le 11/08 à la demande de Franck : « on finit proprement le tokamak ».)

`UnstructuredMesh._build_faces` est maintenant **générique en dimension**. Les
`2·dim` faces d'une maille sont les tranches aux indices extrêmes de chaque axe
de sa grille de nœuds, dans l'ordre `(-x, +x, -y, +y, -z, +z)` — celui des
normales de référence *et* de `surfacic_points`, qui était déjà générique. Clé
d'appariement : les `2^(dim-1)` **coins**, triés.

⚠ **L'orientation ne tient plus dans un booléen.** En 2D deux mailles ne peuvent
qu'être d'accord ou non sur le sens d'une arête ; en 3D elles voient le
quadrilatère partagé à travers l'une des **huit** symétries du carré. D'où
`faces_right_perm` (permutation des `dim-1` axes tangentiels) et
`faces_right_flip` (un retournement par axe), *lus* sur les listes de nœuds —
les deux mailles listent les mêmes nœuds, donc la symétrie est celle qui rend
les deux listes égales, et il y en a exactement une sur un maillage conforme.
Candidates essayées en bloc, vectorisées sur les faces. `faces_right_reversed`
reste le cas 2D (le DOF map FEM est écrit dessus) et **refuse** en 3D plutôt que
de répondre juste une fois sur deux.

*Test net* : le **théorème de la divergence**, `div (x,y,z) = 3`, contre le
volume **du maillage lui-même** — donc ce sont les faces qu'on teste, pas le
disque de degré 2. Tenu à 0.0 et 5.7e-14 (tore droit et courbe), et
`∮ n dS = 7.3e-14`. Une face comptée deux fois, une oubliée, une normale
rentrante ou un `|J|` manquant le cassent d'une quantité finie.

**Périodicité toroïdale.** `tensor_mesh(..., periodic_directions=(2,))` recolle
les deux couches de nœuds : le tore plein passe de 136 à 96 faces de bord (sa
seule surface extérieure), volume inchangé, divergence toujours à 1.1e-13.

⚠ **Le piège, mesuré.** L'appariement se lit dans l'espace **paramètre** (seul
lui sait quels nœuds se correspondent), mais le recollement n'est **légitime**
que si la géométrie est d'accord. Recoller le cylindre — même produit, même
appariement — a donné un volume de **41.69 au lieu de 19.72**, sans rien lever :
ses deux extrémités sont à `2π` l'une de l'autre, et la dernière couche de
mailles se replie. D'où la vérification sur les coordonnées **mappées**, et un
refus explicite. Ce qui rend une géométrie périodique est le mapping, pas la
déclaration.

**Les bases tensorisées.** Franck : la base peut rester non séparable. La
sum-factorization et la diagonalisation rapide en dépendent, mais elles ne sont
pas dans ce chantier.

---

## 5. Risques

* ⚠ **L'ordre du produit.** `divmod(cell, n_B)` fixe une convention ; la base,
  la connectivité et le mapping doivent toutes la suivre. Une inversion donne un
  maillage cohérent avec lui-même et faux contre la référence — d'où le contrôle
  net de T1, qui est le seul à pouvoir l'attraper.
* ⚠ **Les poids.** `_local_weights_points` porte déjà le `|J|` du mapping.
  Sur un produit, `|J| = |J_A| · |J_B|` seulement si le mapping est séparable —
  c'est précisément ce que T6 casse. À traiter explicitement plutôt qu'à
  supposer.
* **Le facteur non structuré** n'a pas de `n_cells` par direction, donc tout ce
  qui suppose une grille (chemins rapides cartésiens, `unravel_index`) doit être
  contourné, pas hérité.
