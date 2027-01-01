# Base apprise CONDITIONNÉE par la donnée d'entrée — plan de développement

État : plan écrit le 2026-09-04. **Étape 1 : T1–T5 faits, T5 mesuré par Franck.
Étape 2 : classe, encodeur et exemple ÉCRITS, 15 tests verts, exemple non
lancé.** Le découpage encoder/propagator a changé (§1). La famille de l'étape 2
a été choisie par mesure (§3). Fait suite à la
lecture de
[`galerkin_operator.py`](../src/scimba_jax/neural_operator/physic_no/solver_based/galerkin_operator.py)
et à la question de Franck : *« on voudrait que les bases apprises dépendent des
données d'entrée, ici le champ d'advection »*.

Trois objets, dont le premier existe déjà et dont le deuxième est l'**oracle**
du troisième :

| | nom dans ce plan | ce que la base voit | paramètres appris |
|---|---|---|---|
| existant | **base partagée** — [`advection_diffusion_1d_learned_basis.py`](../examples/examples_jax/no_hybride/advection_diffusion_1d_learned_basis.py) | rien de l'EDP : `phi_k(x) = m(x) T_k(x)`, **une** base pour toute la famille | le réseau de base |
| **étape 1** | **conditionnée par `mu`** | `z = (mu_0, mu_1)` **directement** — pas de réseau, l'information exacte, gratuite | le réseau de base, **et rien d'autre** |
| **étape 2** | **conditionnée par `b`** | `z = MLP(20 premiers modes de Fourier de b sur une grille)` — l'encodeur ne voit **que** le champ | le réseau de base **+** le MLP latent |

Hors périmètre : le multigrille (`with_multigrid`) — prévu, pas maintenant.

---

## 0. Les deux chaînes

```
étape 1 :  pde.mu ------------------------------------------> z = mu
                                                               |
étape 2 :  b(·) --grille--> valeurs --rFFT, 20 modes--> c --MLP--> z
                                                               |
                                         phi_theta(x, z) <-----+
                                               |
                                   schéma DG --> solve --> dofs
                                                            |
                                         decoder(dofs, z, x) --> u(x)
```

⚠ **L'étape 2 n'a pas le droit de lire `mu`.** C'est ce qui fait d'elle un
opérateur : elle doit **retrouver** dans le champ échantillonné l'information
que l'étape 1 reçoit toute faite. Son critère de réussite est donc « elle
approche l'étape 1 », et c'est un critère chiffré, pas une impression.

---

## 1. La décision de conception : `z` est PORTÉ, pas passé

C'est le seul point où le projet pouvait devenir difficile, et il ne l'est pas.
Il vaut pour les deux étapes.

L'assemblage appelle la base par
[`basis(i, inputs)`](../src/scimba_jax/linear_approximation/basis/general_bases.py#L438)
et, dedans, le réseau par `self.patchwise_parametric_function(y)` — **un seul
argument**. Faire de `z` un second argument obligerait à toucher `__call__`,
`derivative`, `at_unit_cell_point`, `_at_unit_cell_point`, `basis_values`, et
tous les assembleurs qui les appellent.

**`z` est donc une feuille du réseau, pas un argument.** Le réseau conditionné
reste une fonction de `x` :

```python
class ConditionedBasisNN(ScimbaPytree):
    net: MLP                      # trainable, déclaré dans Linear
    z: jnp.ndarray                # jnp -> children ; NON déclaré trainable -> gelé

    def __call__(self, x):
        return self.net(jnp.concatenate([x, self.z]))     # forme A
        # ou:  return self.phi(x) * self.psi(self.z)      # forme B, factorisée
```

**Conséquence : zéro ligne à changer dans `linear_approximation/`.**

Et `z` est **produit dehors, porté dedans** : ce qui fabrique `z` appartient à
l'*opérateur*, pas au réseau de base — le réseau de base est partagé par tout le
lot (c'est ce qu'on apprend), `z` varie par EDP. La fonction qui les recolle
existe déjà :
[`substitute_network`](../src/scimba_jax/neural_operator/physic_no/solver_based/galerkin_operator.py#L800),
écrite pour le multigrille, qui remplace le réseau d'un espace **sans
reconstruire le maillage** et en préservant `trial_basis is test_basis`.

⚠ **Tout se passe dans l'`encoder`**, jamais dans le `propagator` : le schéma DG
doit être construit sur la base **déjà** conditionnée. Le `propagator` reste
celui de `GalerkinSolverOperator`, `alpha` reste un schéma.

### Ce qui marche déjà et qu'on n'a pas à construire

[`physic_no_projectors.py:516`](../src/scimba_jax/nonlinear_approximation/numerical_solvers/physic_no_projectors.py#L516)
fait `jax.vmap(func, (None, None, 0, None, 0))` avec **l'espace en `None` et les
modèles en `0`**, et `func` appelle `get_intermediate_values(model)` →
`propagator(encoder(model))`. Donc encoder et propagator tournent **déjà** sous
un `vmap` sur les modèles : `z` est naturellement un tracer par membre du lot,
sans toucher au projecteur.

Et le gradient : `solve_with_implicit_diff` est un `custom_vjp` **sur le pytree
du schéma**, qui contient `variables → basis → net → z`. À l'étape 2, `dL/dz`
remonte jusqu'au MLP latent par le théorème des fonctions implicites, en un
solve adjoint — pas à travers Newton. À l'étape 1 il n'y a rien à y remonter :
`z = mu` est une donnée gelée.

---

## 2. Étape 1 : on reprend la famille existante telle quelle

`b(x; mu) = mu_0 + mu_1 x`, `mu ∈ [0.8, 1.2]^2`, `eps = 0.05`, et **les
solutions de référence déjà produites**. Reprise à coût quasi nul, et surtout :
comparaison à la base partagée **à famille identique**, seule façon d'attribuer
un écart au conditionnement plutôt qu'au problème.

⚠ **C'est ici que le projet peut s'arrêter tôt, et c'est une bonne nouvelle.**
La famille de la base partagée est délibérément *resserrée* — c'est ce qui
donnait un sens à « une base pour toute la famille ». Si `z = mu` n'y gagne
rien, ce n'est pas un bug : c'est que la famille est trop resserrée pour que
l'optimum dépende de l'EDP. On l'écarte alors (`eps` plus petit, une vraie
couche limite, et un `b` qui la **déplace**) **avant** d'écrire une ligne de
l'étape 2. Une base non conditionnée ne peut pas placer sa couche limite à deux
endroits ; une base conditionnée le peut.

---

## 3. Étape 2 : trois routes pour `b`, et l'ordre où les prendre

L'encodeur ne lit que des **valeurs de `b` sur une grille**. Il est donc
indifférent à la façon dont `b` est décrit — ce qui ouvre le cas non
paramétrique. Trois routes, par généralité croissante :

| | A′ — paramétrisation **riche** | C — `b` **non paramétrique**, tabulé | B — registre de fonctions |
|---|---|---|---|
| ce que porte le modèle | `mu ∈ R^K`, feuille `jnp` | les **valeurs** de `b` sur une grille, feuille `jnp` `(n_grid,)` | l'**indice** d'une fonction dans un registre de classe |
| `b` peut être | une forme fixe à K coefficients | **n'importe quoi** (GP, spline, bruit filtré) | des formes hétérogènes écrites à la main |
| coût tracé | une branche, exécutable partagé | une branche, exécutable partagé | `lax.switch` → sous `vmap` un `select_n` : **toutes** les branches du registre sont évaluées |
| mesuré | — | — | 2 `select_n` par entrée, définitivement : 137 pour 16 entrées, 377 pour 136 ; 566 ms à 8 entrées, 627 à 20, 765 à 68, 800 à 132 |
| oracle étape 1 | **oui** (`mu` existe) | **non** (il n'y a plus de `mu`) | non |
| à écrire | rien | `TabulatedField` | rien |

⚠ **B est déconseillée en boucle d'entraînement.** Le registre est un attribut
de **classe** qui ne décroît jamais et est **global au processus** : 32 EDP
d'entraînement + 32 de test font 64 branches, et **chaque évaluation
d'entraînement paie aussi les branches de test**, à chaque point de quadrature,
à chaque époque. C'était acceptable dans
[`uq_batched_transport_1d.py`](../examples/examples_jax/fem/solve/classical_approach/uq_batched_transport_1d.py),
qui fait un seul solve.

### A′ d'abord, C ensuite — et l'ordre est imposé par la méthode

**A′ garde l'oracle.** `mu` existe encore, donc l'étape 1 tourne sur la même
famille et l'étape 2 se mesure contre elle. Il suffit que la FFT soit une vraie
compression, donc que `b` ne soit pas affine en `x` :

```
b(x; mu) = 1 + A exp(-(x - c)^2 / (2 w^2)),     mu = (A, c, w)
```

ou une somme de deux bosses. Une bosse localisée a un spectre étendu, et `c`
déplace la couche limite — l'écartement que §2 demande.

**C est la vraie démonstration d'opérateur**, mais elle n'a plus d'oracle : sans
`mu`, il n'y a plus d'étape 1 à approcher, seulement la base partagée et la
meilleure approximation. La faire après A′, quand la mécanique est déjà validée.

⚠ **C est aussi la sortie que le dépôt recommande déjà sans l'avoir écrite.**
Le docstring de `uq_batched_transport_1d.py` la nomme (« tabuler… plus de
registre, plus de `switch`, "fonctions différentes" devient "données
différentes" — non implémenté ici ») et donne l'argument qui la rend valide :
**une forme faible ne lit jamais `b` qu'aux points de quadrature, et ceux-là
sont FIXÉS par le maillage**. Une base apprise ne change pas ça — c'est la base
qui bouge, pas la quadrature.

Deux façons d'écrire `TabulatedField`, et je recommande la première :

* **interpolant** : le champ porte ses valeurs sur une grille et reste un vrai
  callable de `x` (interpolation linéaire). Marche partout sans rien toucher —
  quadrature, faces, tracés — et reste dérivable. Bonus : **la feuille EST
  l'échantillonnage sur grille**, donc l'encodeur Fourier la lit directement,
  sans évaluer quoi que ce soit ;
* **indexé aux points de quadrature** : plus rapide, mais il faut transmettre
  l'indice du point de quadrature jusqu'au coefficient, donc toucher
  l'assemblage. À ne faire que si l'interpolation se mesure comme un coût réel.

⚠ Si la famille change entre les étapes, **refaire tourner l'étape 1 dessus** :
sans quoi on ne compare plus rien.

---

## 4. Où va le code

**Une nouvelle classe d'opérateur Galerkin**, sœur de `GalerkinSolverOperator`
et non un mode de celle-ci. **Une seule classe pour les deux étapes** — elles ne
diffèrent que par la façon de fabriquer `z` :

```python
class <nom à trancher>(GalerkinSolverOperator):
    code_fn: Callable      # pde -> code   (aux_data, donc MÉMOÏSÉ)
    latent_net: Any        # code -> z,  ou None : le code EST z

    def encoder(self, pde):
        code = self.code_fn(pde)
        z = code if self.latent_net is None else self.latent_net(code)
        net = self.basis_net.with_latent(z)
        return self.scheme_factory(self.weak_model_fn(pde),
                                   substitute_network(self.variables, net))
```

* **étape 1** : `code_fn = lambda pde: pde.mu`, `latent_net = None` ;
* **étape 2** : `code_fn = FourierFieldEncoder(...)`, `latent_net = MLP(...)`.

⚠ **Le nom est à trancher ensemble.** Candidats : `ConditionedGalerkinOperator`,
`LatentGalerkinOperator`, `DataDrivenBasisOperator`. À fixer avant T2 — il part
dans les imports des tests et des exemples.

| fichier | quoi | étape |
|---|---|---|
| `src/…/physic_no/solver_based/<nom>.py` | la classe ci-dessus + sa variante DG | 1 |
| `src/…/physic_no/solver_based/field_encoders.py` | `FourierFieldEncoder` : grille fixe, `rfftn`, troncature à `n_modes`, sortie réel/imag concaténée et normalisée | 2 |
| `src/scimba_jax/utils/functional_fields.py` | `TabulatedField` : valeurs sur grille en feuille, interpolation à l'appel. **À côté d'`AbstractFunctionalField`, pas dedans** — ce n'est pas un registre | 2-C |
| `examples/…/no_hybride/…_basis_conditioned_by_mu.py` | l'exemple, calqué sur la base partagée | 1 |
| `examples/…/no_hybride/…_basis_conditioned_by_field.py` | idem, avec l'encodeur | 2 |
| `tests/test_jax/neural_operator/test_conditioned_galerkin.py` | T1–T10 | les deux |

Le **réseau conditionné** lui-même reste à l'utilisateur (comme `BasisNN` dans
la base partagée). La bibliothèque ne demande qu'un protocole :
`net.with_latent(z)` rend une copie du réseau portant `z`. C'est la ligne de
partage habituelle du dépôt — les classes fournies sont des cas déjà codés, pas
le cadre.

---

## 5. Les étapes

### Étape 1 — conditionnée par `mu`

**T1–T4 faits le 2026-09-04**, 9 tests verts dans
[`test_conditioned_galerkin.py`](../tests/test_jax/neural_operator/test_conditioned_galerkin.py) ;
la classe est
[`conditioned_galerkin_operator.py`](../src/scimba_jax/neural_operator/physic_no/solver_based/conditioned_galerkin_operator.py)
(nom encore provisoire). **T5 est écrit et NON LANCÉ** :
[`advection_diffusion_1d_basis_conditioned_by_mu.py`](../examples/examples_jax/no_hybride/advection_diffusion_1d_basis_conditioned_by_mu.py).
Mesuré au passage : le conditionnement coûte **+32 poids** (première couche
16 × 2), pas zéro — l'écriture « à `n_theta` égaux » de T5 est donc à lire
comme « à 32 poids près sur ~350 », et le tableau les rapporte.


| | quoi | critère d'acceptation |
|---|---|---|
| **T1** | `ConditionedBasisNN` + `with_latent` | (a) `auto_partition` : les actifs = poids du MLP **exactement**, `z` absent ; (b) deux `z` différents donnent le **même treedef** ; (c) un `EllipticDGscheme` se construit et résout dessus |
| **T2** | La classe, les trois temps | **Oracle** : avec un réseau qui ignore `z`, l'opérateur rend **bit à bit** ce que rend `DGSolverOperator` sur le même cas. C'est le test qui protège de tout le reste |
| **T3** | `beta = concat(dofs.ravel(), z)`, décodeur qui resplit | `evaluate_batch` sur B EDP à `mu` différents : **écart-type des solutions non dégénéré** (le contrôle de `uq_batched_transport_1d.py` : s'il est nul, l'empilement a gardé le premier modèle sans rien lever). `beta_shape()` cohérent avec `dims["beta"]` |
| **T4** | Le gradient | (a) `n_theta` (lu dans `optimizers.py` après `ravel_pytree`) = poids du réseau de base, **exactement** — l'étape 1 n'ajoute **aucun** paramètre ; (b) `n_theta` **identique dedans et dehors du `jit`** (symptôme d'une feuille active partagée) |
| **T5** | L'exemple, et **la décision** | À ddl **et** `n_theta` égaux, sur `mu` d'entraînement et sur `mu` jamais vus : DG classique / base partagée / **conditionnée par `mu`** / meilleure approximation (`best_approximation`, déjà écrite). **Si l'écart base partagée → conditionnée est dans le bruit : écarter la famille (§2) et refaire T5. Ne pas passer à l'étape 2.** |

### Étape 2 — conditionnée par `b`

| | quoi | critère d'acceptation |
|---|---|---|
| **T6** | `FourierFieldEncoder` | Sur des `b` connus analytiquement, les modes retrouvent le spectre à 1e-12 ; `jit`-able ; sortie de forme fixe ; **aucune** feuille flottante en `aux_data` |
| **T7** ✅ | La classe avec `latent_net`, route A′ | (a) `n_theta` = réseau de base + MLP latent, **exactement** ; (b) `dL/d(latent_net)` non nul ; (c) l'encodeur ne lit **jamais** `pde.mu` — vérifié en lui passant un modèle dont `mu` vaut `nan` : le résultat doit rester fini |
| **T8** | L'exemple, contre son oracle | Les nombres de T5, plus la ligne « conditionnée par `b` ». **Le critère est l'écart à T5**, pas à la base partagée : l'étape 2 réussit si elle approche l'étape 1 |
| **T9** | `TabulatedField`, route C | (a) l'assemblage avec un `b` tabulé reproduit celui du `b` analytique correspondant, à l'erreur d'interpolation près (à chiffrer sur 2 finesses de grille) ; (b) un lot de `b` **non paramétriques** tirés au hasard donne un écart-type non dégénéré ; (c) un seul exécutable pour tout le lot |
| **T10** | Comparer les deux formes de base | `phi_theta(x, z)` (concat) contre `phi_theta(x) psi_theta(z)` (factorisée), à ddl égaux. La factorisée est *a priori* moins chère : sous le `vmap` sur les points de quadrature, `psi(z)` n'a aucun axe batché, donc elle est calculée **une fois par EDP** et non une fois par point. À vérifier plutôt qu'à supposer |

---

## 6. Pièges connus, par coût décroissant si on les rate

1. **Feuille active partagée = refus d'`auto_partition`.** À l'étape 2,
   `latent_net` doit être un objet **distinct** du réseau de base. Si le réseau
   de base est atteignable deux fois dans le pytree, le compte de paramètres
   diffère dedans et dehors du `jit` et l'assemblage de la Gram casse sur un
   `add got incompatible shapes` qui ne nomme rien.
2. **`ndof()`** ne compte aujourd'hui que `self.variables` —
   [galerkin_operator.py:525](../src/scimba_jax/neural_operator/physic_no/solver_based/galerkin_operator.py#L525).
   Correct tel quel à l'étape 1 ; à l'étape 2 il faut y ajouter `latent_net`,
   sinon T7 ment.
3. **`z` gelé, jamais `trainable`.** À l'étape 1 c'est `pde.mu`, une donnée de
   l'EDP ; à l'étape 2 c'est une *sortie* de réseau. Dans les deux cas : `jnp`
   non déclaré → children + gelé, le bon couple. Un `z` actif serait une
   direction de noyau exact dans la Gram.
4. **Le placeholder de `z`** dans `self.variables`, avant que l'encodeur ne
   tourne, doit avoir la **forme finale** — sinon le treedef change au premier
   appel et tout recompile.
5. **`code_fn` mémoïsé.** Il vit dans l'`aux_data` ; une fermeture refabriquée
   donne un treedef neuf à chaque construction. La base partagée le fait déjà
   pour `weak_model_fn` (`@functools.lru_cache` sur `weak_model_fn_for`).
6. **Route C : les valeurs de `b` sont une feuille `jnp`, donc `children`.**
   C'est ce qui les fait varier par membre du lot. En `numpy` elles partiraient
   dans l'`aux_data` et `create_batch` garderait celles du **premier** modèle en
   jetant les autres, **sans rien lever** — le piège que le contrôle
   d'écart-type de T9(b) attrape.
7. **`only_data=True`** comme pour la base partagée, et `SS-BFGS` —
   `PhysicNOProjector` n'expose pas ENG (`get_intermediate_values()` y est
   appelée sans modèle).
8. **Références à régénérer** dès que la famille change (§2, §3).

---

## 7. Estimation

Étape 1 : la classe (~90 lignes), le réseau conditionné dans l'exemple (~30),
l'exemple calqué sur la base partagée. Étape 2 : l'encodeur Fourier (~60), le
second exemple, et `TabulatedField` (~50) pour la route C. **Rien à changer dans
`linear_approximation/`.**

Le risque n'est pas dans le code : il est en **T5**. Une famille trop resserrée
rendrait le conditionnement invisible — mais le découpage en deux étapes fait
que ça se découvre en étape 1, à l'endroit où c'est le moins cher, et sans
qu'aucune ligne de l'encodeur n'ait été écrite.
