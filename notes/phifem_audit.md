# phiFEM et level sets paramétriques — audit

Écrit le 2026-09-06, à la demande de Franck : à terme les level sets dépendront
de paramètres, voire seront apprises, donc il faut pouvoir **vectoriser** et
**dériver**. Question posée : est-ce que le mécanisme actuel le permet, que
coûtent les recompilations quand le paramètre change, et à quoi ressemble un lot
de level sets.

**Réponse courte : non, pas en l'état — et le blocage est structurel, pas
cosmétique. Mais il se lève, et un prototype le montre (§4).**

---

## 1. Ce qui bloque, mesuré

```
3. sous JIT    ECHEC  NonConcreteBooleanIndexError: Array boolean indices
                      must be concrete; got bool[256]
4. sous VMAP   ECHEC  idem
5. sous GRAD   ECHEC  TracerArrayConversionError: __array__() was called on
                      traced array with shape float64[72]
```

⚠ **La cause n'est pas le `numpy` mal placé, même s'il y en a.** C'est que
`LevelSetClassifier` expose ses résultats comme des **listes d'indices** ::

    @property
    def interior_cells(self): return np.where(self.cell_tags == INTERIOR)[0]

et que leur **longueur dépend du paramètre** ::

    r=0,20 -> 52 mailles actives      r=0,30 ->  88
    r=0,25 -> 68                      r=0,35 -> 120

Une forme qui dépend d'une valeur tracée est interdite sous `jit` et `vmap`, quel
que soit le soin apporté au reste. Réécrire les `np.` en `jnp.` ne suffirait
donc pas : c'est la SORTIE du classifieur qu'il faut changer.

`PoissonDirichletDirectPhiFEscheme` en hérite directement : il construit
`self.active_cells` par `np.sort(np.concatenate([interior_cells, cut_cells]))`,
et son masque de DOF actifs par une boucle python sur ces indices.

---

## 2. Les performances

```
maillage   mailles   1re construction   2e (cache chaud)
   8x8          64        0,944 s            0,006 s
  16x16        256        1,019 s            0,006 s
  32x32       1024        1,011 s            0,006 s
  64x64       4096        0,974 s            0,006 s
```

⚠ **Le coût ne dépend pas de la taille du maillage** : c'est de la COMPILATION,
pas de l'arithmétique. Un classifieur sur 4096 mailles ne coûte pas plus qu'un
sur 64.

---

## 3. Les recompilations quand le paramètre change

C'est la question qui décide de la viabilité d'un lot :

```
A. une lambda FRAICHE par rayon (ce qu'on ecrit spontanement)   0,25 s / rayon
B. le meme objet, cache chaud                                   0,006 s
C. un objet appelable portant r en feuille jnp (ScimbaPytree)   0,020 s
```

⚠ **Une `lambda` fraîche recompile.** Sur un lot de 256 level sets : 64 s de
compilation pure contre 5 s avec un objet stable — et le remède est celui que le
dépôt applique déjà partout (`LinearTransport(mu)`, `GaussianSource(mu)`) :
**porter le paramètre en feuille `jnp` dans un objet appelable**, pas le capturer
par fermeture.

Cela dit, C reste 3x le cache chaud, parce que le classifieur n'est pas jité en
bloc — ce que la refonte du §4 donne gratuitement.

---

## 4. Le prototype : classification par MASQUES

Le blocage se lève en rendant la sortie de forme **fixe** : un tag par maille
(`+1` intérieur, `0` coupée, `-1` extérieure), au lieu d'une liste d'indices.
Les sommets des mailles sont de la géométrie pure et se calculent une fois ::

    def tags_from_phi(phi):
        p = jax.vmap(jax.vmap(phi))(VERTS)        # (n_cells, 4)
        inside, outside = jnp.all(p < 0, 1), jnp.all(p > 0, 1)
        return jnp.where(inside, 1, jnp.where(outside, -1, 0))

Mesuré :

```
1. accord avec le classifieur existant (r=0,3) : tags IDENTIQUES
2. jit + vmap sur 64 rayons : compile 0,03 s, puis 0,06 ms pour les 64
   mailles actives de 88 a 716 -- varie, mais la FORME est fixe
```

Soit **0,06 ms pour 64 level sets** contre 0,25 s x 64 = 16 s aujourd'hui.

---

## 5. ⚠ La dérivabilité demande plus que la vectorisation

```
3. d(aire active)/dr = 1930,2   contre l'exact 2 pi r N^2 = 1930
   version DURE (jnp.where) : gradient = 0,0
```

Une classification par seuil est une fonction **en escalier** de `phi` : sa
dérivée est nulle presque partout et non définie aux transitions. Vectoriser ne
suffit donc PAS à rendre une level set apprenable — le gradient existerait et
vaudrait zéro, ce qui est le pire des cas puisque rien ne lève.

Deux voies, à trancher :

* **pondération lissée** — remplacer l'indicatrice par un Heaviside régularisé
  `sigmoid(-phi/eps)`. Mesuré ci-dessus : le gradient est correct à 0,01 %.
  Simple, dérivable partout, mais `eps` devient un paramètre et la géométrie est
  floue à l'échelle `eps` ;
* **dérivée de forme** — garder la classification dure et dériver la formulation,
  ce qui fait apparaître des intégrales de bord sur `{phi = 0}`. Exact, sans
  paramètre, mais c'est une autre formulation à écrire ;
* **ersatz / domaine fictif** (Allaire, Jouve, Toader — optimisation de forme
  par level set) — ne rien sélectionner du tout : résoudre sur TOUT le maillage
  fixe, l'extérieur recevant une rigidité faible mais non nulle,
  `A(x) = A` si `phi < 0`, `eps A` sinon, avec `eps ~ 1e-3`. Le domaine
  extérieur n'est pas vide, il est MOU.

  C'est la même réponse aux deux blocages, et pour la même raison — on ne
  sélectionne plus rien : la forme devient fixe (donc `vmap` passe), le système
  est de taille fixe (une compilation pour tout le lot), et la dérivabilité
  revient dès que le coefficient est interpolé de façon lisse.

  ⚠ **Mais l'ersatz TEL QUEL jetterait la raison d'être de phiFEM.** `eps` est
  une erreur de modélisation, le conditionnement se dégrade quand il tend vers
  zéro, et surtout la précision à l'interface retombe en `O(h)` — or c'est
  exactement l'ordre que phiFEM récupère en imposant la condition par `phi`.

  ⚠⚠ **Les deux idées sont indépendantes, et c'est la piste à creuser** :
  garder la FORMULATION phiFEM (multiplication par `phi`, qui donne l'ordre au
  bord) et n'emprunter à l'ersatz que le renoncement à SÉLECTIONNER — un poids
  lisse par maille au lieu d'un masque dur. On garderait la précision de phiFEM
  avec la vectorisabilité et la dérivabilité de l'ersatz. Rien de tel n'existe
  dans le dépôt aujourd'hui (vérifié).

---

## 6. À faire, dans l'ordre

1. **Rendre `LevelSetClassifier` de forme fixe** : `cell_tags` et `face_tags` en
   `jnp`, les propriétés `interior_cells`/... conservées pour le code existant
   (elles restent utilisables hors trace) mais plus utilisées par le schéma.
2. **Passer le schéma aux masques** : `active_cells` devient un masque
   `(n_cells,)` et le masque de DOF un produit matriciel, pas une boucle python.
   ⚠ Le coût est de traiter TOUTES les mailles, y compris extérieures ; à
   mesurer contre le gain de vectorisation, qui est de plusieurs ordres.
3. **Écrire la level set comme un `ScimbaPytree` paramétré** (§3), et l'exemple
   de lot qui va avec.
4. **Trancher la dérivabilité** (§5) — seulement quand 1 à 3 sont faits, car
   c'est un choix de formulation, pas d'implémentation.

⚠ Un test à écrire en même temps que 1 : « deux paramètres de level set donnent
deux classifications différentes SOUS `VMAP` ». C'est le test qui manquait dans
le chantier Geo-FNO et qui a coûté une journée.
