# Multi-patch — plan à discuter

État : **proposition**, rien d'écrit. Fait suite à la discussion du 2026-08-07.
À lire avec [`block_structured_fem_dg_plan.md`](block_structured_fem_dg_plan.md),
dont ceci précise les décisions D6 (structure du code) et D2/D3 (couplage).

---

## 0. Où en est ce plan (mis à jour le 2026-08-09)

Le plan a été écrit avant l'implémentation ; ce qui suit dit ce qui a été **fait
et mesuré**, pour qu'on ne relise pas des questions déjà tranchées par un
chiffre. Tout est dans `examples/.../validate_multipatch_disk_2d.py`,
`galerkin/block_structured_scheme.py` et `meshes/block_structured_mesh.py`.

| étape | état |
|---|---|
| 0 — abstraction « trace du voisin » | faite : `InterfaceTrace`, une seule question, deux réponses derrière |
| 1 — disque 5 patchs, FEM **et** DG | **fait et validé.** Test net DG = maillage unique à 2.8e-12 / 4.2e-12 / 4.1e-12 ; taux CG-FEM Q1/Q2/Q3 = 1.99/2.90/3.93, DG Q1/Q2 = 1.98/2.93 |
| 2 — ordres mixtes, clé de groupement | **fait et validé.** Clé = `(treedef, formes)` du schéma. Ordres mixtes → taux `min(k)+1` = 2.03 (FEM) / 2.02 (DG). Taylor centre + Lagrange pétales → **L2 identique au chiffre près** à la ligne Lagrange uniforme |
| 3 — batching, cas 1 à beaucoup de blocs | **fait et mesuré.** Le coût a cessé de suivre les faces ; build et compilation **plats** dans le raffinement |
| 4 — faces non coïncidentes | **faite** : localisation par inverse clampé + `floor`, batchée par groupe de maillages dans `interface_traces()` — pas face par face côté hôte. Taux Q1/Q2 = 2.01/2.87 (DG), 2.03/2.85 (FEM) |
| 4bis — familles différentes | premier barreau **franchi à zéro ligne** (Taylor/Lagrange), comme le plan l'exigeait |
| 5 — patchs hétérogènes | non fait |

**Réponses aux questions ouvertes du §6, telles que le code les a tranchées :**

* **Q3 (`h` de Nitsche)** → `min` des deux tailles de maille
  (`interface_flux_rows`), parce que c'est ce que fait le chemin face-intérieure
  d'un maillage unique — et c'est **ce qui rend le test net possible**. Ce n'était
  donc pas un choix libre entre `min` et moyenne harmonique.
* **Q4 (S1 ou S2)** → S1. S2 n'a pas été écrit et rien ne l'a réclamé.
* **Q5 (ordre des travaux)** → correction d'abord, perf ensuite ; c'était le bon
  ordre par accident et pas par mérite, le batching étant devenu urgent dès que
  la correction a été prouvée (92 s pour 20 ddl).
* **O4 (coût de la localisation)** → l'hypothèse tient. La localisation coûte
  ~5 s de **build** en plus, une fois, et **rien** à l'exécution : cas 3 et cas 1
  ont la même colonne `slv`.
* **O5** → voir Q3. **O6 (paramétrisations incompatibles)** → exercé pour de
  vrai : ce disque a 2 interfaces retournées sur 8, et le test net les couvre.

⚠ **Ce qui reste, et ce n'est pas de la perf** : le conteneur est un objet Python
nu avec un CG écrit à la main, alors que `EllipticDGscheme` et `EllipticFEscheme`
héritent de `Galerkin` (un `ScimbaPytree`) et que `newton_solve_matrix_free`
existe pour eux. Conséquence concrète : pas de préconditionneur, pas de Newton
non linéaire pour un multipatch. Voir la docstring de
`BlockStructuredScheme.solve_linear` pour l'obstacle exact.

---

## 1. Ce qu'on veut couvrir

Trois régimes, posés par Franck :

1. **Tous les patchs identiques** sauf leur mapping — IGA multipatch classique,
   ou décomposition de domaine FEM/DG.
2. **Bases différentes mais proches** — ordres mixtes, raffinements voisins.
3. **Patchs très différents** — FEM fin ici, DG grossier enrichi par un réseau
   là, ROM/NO ailleurs.

Avec une contrainte transverse : un patch peut être **structuré** (FEM, DG,
IGA à venir) ou **non structuré**.

Et une hypothèse qui simplifie beaucoup, posée par Franck : **l'entraînement est
traité en amont**, ou bien le solveur entier devient un PINN/NO par le mécanisme
qui existe déjà. Donc ici, chaque patch se ramène à un **problème algébrique**,
linéaire ou non. Pas d'inconnues de deux natures à réconcilier dans le solve.

---

## 1bis. Principe posé par Franck : plusieurs options, assumées

> « tu as le droit d'avoir plein d'options pour garder les perfs selon les cas »

Donc on ne cherche pas l'unification à tout prix. Plusieurs chemins tracés
coexistent quand ils gagnent quelque chose : structuré et non structuré,
appariement direct et localisation, S1 et S2.

**Avec deux disciplines**, parce que la journée du 2026-08-07 en a donné deux
illustrations coûteuses :

* **Une option se mesure.** Sinon on garde un chemin qui ne gagne nulle part :
  la docstring de `use_scan_cells` annonçait « ~Nx compile speedup », mesuré
  1.6x pour **13x** de runtime en plus.
* **Une option s'exerce par un test qui échoue quand on la retire.** Sinon
  c'est du code mort qui rend des réponses plausibles et fausses : les signes
  RT sur maille tournée passaient le contrôle carré tout en étant faux, et
  `faces_right_reversed` est resté non déclenché par la moindre donnée réelle
  jusqu'à ce qu'on fabrique un maillage exprès.

C'est ce qui sépare « plusieurs options » de « plusieurs pièges ».

---

## 1ter. La structure : 2 × 3 (Franck)

Deux axes **orthogonaux** — le recollement ne dépend pas du groupement.

**Recollement**, 2 cas :

| | | |
|---|---|---|
| **conforme** | les points de quadrature de face coïncident | appariement par indice, **pas de localisation** |
| **non conforme** | même courbe, distributions différentes | localisation |

Le cas « courbes différentes » n'existe pas : les sous-patchs se recollent
géométriquement, ils ne sont simplement pas discrétisés pareil. ⚠ Le cas 1
(tous les patchs identiques sauf le mapping) est **déjà** non conforme dès
qu'il y a r-adaptivité — le mapping appris redistribue les points le long de
l'interface. Le non-conforme n'est donc pas une généralisation à repousser.

**Groupement**, 3 cas : §2.

### Ce que coûte la localisation, selon le voisin

`_QuadMapping.inverse` existe pour tous les mappings de bloc, mais son
implémentation **est** un Newton (amorce bilinéaire analytique, bornée, pas
fixes projetés — la même robustification qu'`UnstructuredMesh` a reçue le
2026-08-06). D'où :

* **voisin structuré** : `find_cell_index` = inverse du bloc (analytique +
  quelques pas de Newton) puis `floor(xi * n)`. Les deux inverses composés,
  sans balayage. Gérable — c'est déjà ce que fait le structuré aujourd'hui.
* **voisin non structuré** : `find_cell_index` devient un balayage force brute,
  un Newton **par maille candidate**, sur des mailles potentiellement
  distordues. **C'est là et seulement là qu'O4 mord.**

---

## 2. La thèse

**Ce ne sont pas trois implémentations, mais un mécanisme et une clé.**

> Grouper les patchs par **signature de code tracé** ; un `vmap` par groupe ;
> boucle Python sur les groupes.

Les trois régimes en sont les trois régimes de comptage :

| cas (mots de Franck) | groupes | |
|---|---|---|
| **même taille de base par patch** | **1** | un seul `vmap`, mappings empilés |
| **pas les mêmes tailles** | **2–3** | un groupe par taille ; la boucle porte sur les **tailles**, pas sur les patchs — deux ou trois itérations quel que soit le nombre de blocs |
| **tout très différent** | **n** | un groupe par patch — inévitable, le code tracé diffère vraiment |

⚠ La taille de base est le **symptôme**, pas le critère. Une base de Taylor et
une base de Lagrange au même ordre ont le même `nb_basis` et du code tracé
différent : mêmes formes, deux groupes quand même. C'est pourquoi la clé se
prend sur le `treedef` du schéma (§3), qui contient l'identité des callables et
attrape ce cas tout seul.

Les implémentations (A) et (B) de D6 ne sont donc pas deux chemins à écrire
séparément : ce sont **les deux bouts du même mécanisme**.

### Pourquoi pas une boucle partout

Mesuré aujourd'hui : `use_scan_cells=True`, qui est exactement « boucler au lieu
de batcher », coûte **13× à l'exécution** (34 s contre 2,7 s, Q1 120²) pour
économiser 0,44 s de compilation. Une boucle ne se justifie donc **jamais** par
la forme des données — uniquement quand le code tracé l'impose.

### Pourquoi pas du padding partout

Deux raisons. D'abord le gaspillage : padder du Q2 vers du Q3 fait évaluer 16
fonctions au lieu de 9, soit 1,8× en 2D. Ensuite, et c'est plus gênant : **avec
une base de Lagrange nodale, padder à zéro ne donne pas Q2**. Q2 est un
sous-espace polynomial de Q3, mais pas un sous-espace *de coordonnées* dans la
base nodale — geler sept DDL donne autre chose que Q2. Il faudrait porter la
matrice de plongement (16×9), ce qui est exact mais n'est plus « padder ».

→ Le padding (S2 du plan) suppose une **base hiérarchique** (Legendre), où
`Q_k ⊂ Q_{k+1}` *est* un sous-espace de coordonnées. L'ingrédient existe
(`_shifted_legendre`), mais c'est une décision qui déborde du multi-patch :
elle change la base partout.

**Proposition** : S1 (grouper) par défaut, S2 gardé en option et ré-examiné si
le nombre d'ordres distincts grandit, ou sur GPU où une trace coûte ~12 s
contre ~1 s sur CPU.

---

## 3. La clé

### Prendre celle de JAX, pas une clé maison

Ce qui décide si deux choses partagent une trace, c'est le **`treedef`** du
pytree : sa structure plus son `aux_data` statique. Prendre ça comme clé
garantit qu'on ne peut pas être en désaccord avec JAX sur ce qui est groupable
— une clé écrite à la main qui dit « pareil » là où JAX retrace (ou l'inverse)
est le mode d'échec à éviter.

### Sur le SCHÉMA, pas sur le maillage

Deux patchs de même maillage et de formes faibles différentes ont le même
`treedef` de maillage et des traces différentes. Les callables (`local_basis`,
forme faible, flux) vivent dans l'`aux_data` du **schéma** et de la **base** —
c'est donc là qu'il faut prendre la clé.

### En excluant le nombre de mailles

Sinon deux patchs de même base et de tailles différentes seraient séparés alors
qu'ils partagent la même trace. On groupe sur `(treedef, formes par maille)` et
on **concatène l'axe mailles** : c'est le « aplatir `(bloc, maille)` » de R6/R7.

---

## 4. Ce qui existe déjà

Plus que je ne le pensais avant d'aller regarder.

**Le conteneur (A) est écrit.** `EllipticFEschemeMultipleSpaces` et son pendant
DG font déjà : `_split_dofs`/`_concat_dofs` (vecteur plat → blocs par espace),
boucle `for eq_idx in range(n_equations)` avec une trace par bloc, **un maillage
par espace**, jacobien local + scatter, JVP matrix-free. Le cas 3 est donc
structurellement déjà là : lire « espace » comme « patch ».

**Différence à nommer** : en multi-espaces, les N espaces vivent sur le **même
domaine** et se couplent ponctuellement dans la forme faible (d'où l'évaluation
croisée par `find_cell_index`). En multi-patch, chaque patch vit sur **son**
sous-domaine et le couplage passe par les **interfaces**. Conteneur et solve
identiques ; le terme de couplage change de nature.

**Le structuré est déjà à la bonne forme pour le batching.** `Mesh.tree_flatten`
donne `children = (self.mapping,)` et un `aux_data` réduit à `dim`, `n_cells`,
`ref_quad` — c'est-à-dire ce qui détermine les formes. Donc le cas 1 groupe tel
quel : même `n_cells`, même base, mappings empilés, un `vmap`.

**Le plafond mémoire est levé.** Le jacobien assemblé du multi-espaces est plein
`(n_dof, n_dof)` — comme celui du mono-espace, d'ailleurs. `matrix_free=True` est
devenu le défaut ce midi (mesuré plus rapide à **toutes** les tailles, jusqu'à
36× à 16 641 DDL), donc le multi-patch naîtra du bon côté.

**Les faces DG portent déjà le couple gauche/droite** (`face_unit_cell_points`),
écrit ce matin pour le DG non structuré. C'est la brique du couplage d'interface.

---

## 5. Obstacles identifiés

Ceux-ci sont vérifiés dans le code, pas supposés.

### O1 — `nodes` dans l'`aux_data` empêche de grouper les patchs non structurés

`UnstructuredMesh.tree_flatten` met `cells` **et** `nodes` en `aux_data`
(`_HashableArray`). Donc deux patchs non structurés qui ne diffèrent que par la
**position de leurs nœuds** ont des `treedef` différents et ne grouperont
jamais — alors que c'est le cas 1.

Distinction à faire : la **connectivité** doit rester statique, elle détermine
les formes et les gathers. Les **coordonnées** sont de la donnée pure et sont
déjà enfants sous le nom `cell_nodes` ; le `nodes` de l'`aux_data` en est une
redite, gardée pour reconstruire `cell_nodes` au dépliage et pour les positions
de bord.

→ **À faire** : sortir `nodes` de l'`aux_data`. Ne concerne **que** le non
structuré ; en bloc-structuré il n'y a pas de nœuds à stocker (D10).

### O2 — Batching et stockage s'excluent

`storage=True` ajoute les quadratures de face dans l'`aux_data`, **par valeur**.
Deux blocs avec stockage ne grouperont donc jamais. C'est cohérent avec D10, qui
réserve le stockage au régime « beaucoup de blocs × une maille » — mais il faut
l'écrire : **on batche ou on stocke**, pas les deux.

### O3 — Le genre de mapping scinde les groupes

Deux blocs portant l'un un `BilinearQuadMapping` et l'autre un transfini n'ont
pas la même structure de pytree, donc deux groupes. C'est **correct** — deux
codes tracés différents — mais ça veut dire qu'un domaine dont certains blocs
sont droits et d'autres courbes se scindera sans qu'on l'ait demandé. Remède si
gênant : tout décrire avec le mapping le plus général. **Statué (§1bis) : pas
un défaut à corriger, le comportement voulu.**

### O4 — Localisation à l'interface : **hypothèse posée, risque résiduel**

**Hypothèse (Franck, 2026-08-07)** : on sait dans quel patch tomber — la
topologie macro le donne, il n'y a **pas de recherche entre patchs** — et
l'inverse du bloc donne la coordonnée de référence : partie analytique, plus
éventuellement quelques pas de Newton pour finir. On suppose ce coût faible.

⚠ **Correction d'une formulation à moi** : j'avais écrit « pas de
`find_cell_index` ». C'est l'inverse — `find_cell_index` **est** le mécanisme,
et en structuré il est bon marché **par construction**. `Mesh.find_cell_index`
(mesh.py:944) fait exactement ce que Franck décrit : `local_inverse_mapping(x)`
puis `floor(x * n_cells)`. Les deux inverses composés, celui du bloc puis celui
du raffinement qui est trivial parce que le sous-maillage est tensoriel. Aucune
recherche.

Ce qui est cher, c'est la version `UnstructuredMesh` : un balayage force brute
sur **toutes** les mailles, avec un Newton par candidate.

L'inverse de bloc lui-même (`_QuadMapping.inverse`) est une amorce bilinéaire
analytique, bornée au carré de référence, puis des pas de Newton projetés — la
robustification qu'`UnstructuredMesh` a reçue le 2026-08-06.

**Ce qui reste** :

* *Robustesse.* Le Newton porte sur la carte du **macro-bloc**, lisse, pas sur
  une maille Q3 distordue comme celle de l'encoche du divertor de JET. Bien
  mieux conditionné. Mais la r-adaptivité peut déformer fort un bloc : si
  l'hypothèse « pas trop cher / converge » se révèle fausse là, c'est le design
  du couplage qu'il faudrait revoir, pas un réglage.
* *Différentiabilité.* Avec un mapping appris, l'inverse doit être dérivable par
  rapport à ses paramètres. Même problème que résolu le 2026-08-06 : un pas
  exact depuis un point connu, ou la différentiation implicite.
* *Composition* (Franck). Géométrie du domaine et r-adaptivité **se composent** :
  `Mapping.local_inverse_mapping` (mapping.py:118) applique les inverses en
  ordre inverse, `x = f_1^-1(... f_n^-1(y) ...)`. L'inverse composé sort donc
  gratuitement, rien à écrire côté multipatch. ⚠ Mais composer deux inverses
  compose aussi leurs **conditionnements** : chaque morceau peut être sain seul
  et la composition non — r-adaptivité forte sur un bloc déjà courbe. Si chacun
  porte un Newton, on en paie deux, le second partant d'une amorce dégradée par
  le premier. À mesurer le moment venu, pas à prévoir maintenant.
* *Patch non structuré du côté receveur.* Là, plus d'arithmétique d'indices :
  `find_cell_index` redevient un balayage, un Newton par maille candidate, sur
  des mailles potentiellement distordues. **C'est le seul endroit où O4 subsiste
  au sens plein**, et la piste évidente le jour où ça mordra est une grille
  d'accélération (le commentaire de `UnstructuredMesh.find_cell_index` la
  mentionne déjà comme la réponse si un profil la réclame).

### O5 — Le `h` de Nitsche à une interface entre deux finesses

La pénalité veut un `h`, et les deux côtés en ont un différent. Le CLAUDE.md
note qu'un `h` mal choisi donne un facteur 39. Il faut **dire lequel** (minimum,
ou moyenne harmonique), pas le laisser au hasard.

### O6 — Compatibilité des paramétrisations d'interface

Leçon de ce matin sur RT : deux mailles voisines peuvent présenter la **même
parité d'arête**, ce qui faisait s'ajouter les traces normales au lieu de se
compenser — RT ne convergeait plus du tout sur le disque, et le contrôle sur
grille carrée ne pouvait pas le voir, étant lui-même une grille tensorielle.
Entre deux patchs **indépendants**, rien ne garantit non plus la compatibilité.
Il faudra un cas de test où les deux patchs se rencontrent avec des
paramétrisations délibérément incompatibles.

---

## 6. Questions ouvertes — c'est là que j'ai besoin de toi

**~~Q1. Un patch structuré décrit comme non structuré ?~~ TRANCHÉE : non.**
J'avais proposé cette conversion pour qu'un multipatch mixte tienne en un seul
groupe. Franck : « mais là on stocke le structuré ? ». C'est le point — décrire
un bloc structuré comme non structuré **matérialise tous ses nœuds**,
`(np+1)^2` par bloc, ce que le bloc-structuré existe pour éviter (D10).

La conséquence est plus propre que ce que je cherchais : la clé sépare
naturellement structuré et non structuré, **et c'est correct**, ce sont vraiment
deux codes tracés. Un multipatch mixte donne deux groupes, donc une trace de
plus — une seconde sur CPU. Il n'y avait pas de problème à résoudre.

**~~Q2. Non-conforme tout de suite ou conforme d'abord ?~~ REFORMULÉE : une
option, pas un ordre de travaux** (Franck).

Le couplage a **une** question à poser — « quelle est la trace du voisin en ce
point de quadrature ? » — et deux façons d'y répondre :

* **faces coïncidentes** : appariement direct, le point `q` de ma face est le
  point `q` (ou `n-1-q`, cf. O6) de la sienne. Aucune localisation ;
* **faces non coïncidentes** : localisation — `find_cell_index` + inverse, donc
  le Newton (O4).

→ Dessiner l'abstraction **maintenant**, même en n'écrivant que la première, pour
que la seconde s'y encastre. Effet secondaire utile : la version coïncidente
reste le **chemin rapide**, gardé même une fois l'autre écrite — comme les codes
qui détectent une interface conforme pour éviter la localisation.

**Q3. `h` de Nitsche : minimum ou moyenne harmonique ?**

**Q4. S1 ou S2 pour les ordres mixtes ?** Et si S2, accepte-t-on la base
hiérarchique, qui change la base partout ?

**Q5. Ordre des travaux.** §7 met la correction avant la performance. Ça se
discute : si l'objectif immédiat est un cas 1 à beaucoup de blocs, le batching
passe devant.

---

## 7. Ordre proposé

**Étape 0 — L'abstraction « trace du voisin ».**
Une seule question posée par le couplage, deux implémentations derrière (Q2).
Écrire l'interface avant la première implémentation, sinon la seconde la
cassera.

**Étape 1 — Couplage d'interface sur le disque à 5 patchs** (proposition
Franck).

Le cas de test existe déjà : `macro_mesh_ogrid_disk(n=1)` donne 5 macro-mailles.
Trois raisons de le préférer à deux carrés côte à côte :

* il est **courbe**, donc il exerce l'inverse du mapping et la géométrie
  composée, ce que deux carrés ne feraient pas ;
* ses blocs se rencontrent avec des paramétrisations non alignées — mesuré : ce
  maillage a **4 arêtes inversées sur 44** à `n=2`. C'est O6 sur des données
  réelles, pas sur un maillage fabriqué exprès ;
* le multipatch sert d'abord à traiter les **géométries complexes** (Franck),
  donc autant valider tout de suite sur une géométrie qui en est une.

**Deux variantes, toutes deux exigées** : FEM à l'intérieur de chaque patch
recollé par Nitsche, et DG à l'intérieur recollé par le même flux.

### Ce que chaque variante peut prouver — et c'est asymétrique

⚠ **FEM + Nitsche ne peut pas être un test net.** Un domaine coupé en patchs et
recollé faiblement ne donne PAS la même solution discrète qu'un maillage unique
conforme : les espaces diffèrent, l'un est continu à travers les interfaces et
l'autre non. Test de **convergence** seulement.

**DG, en revanche, a une version nette et gratuite.** L'espace DG est déjà
discontinu partout : découper le maillage en patchs ne change rien à l'espace,
et si le flux entre patchs est le même SIPG qu'aux faces internes, les deux
problèmes discrets sont **identiques**. Donc DG un-maillage contre DG 5-patchs
= égalité à 1e-14, ce qui valide exactement l'appariement des faces,
l'orientation, la localisation et les normales.

→ Le test DG **trouve les bugs**, le test FEM **vérifie qu'on résout le bon
problème**. Écrire les deux.

### Références déjà mesurées

`validate_unstructured_disk_2d.py` (2026-08-07) donne sur ce disque :
CG-FEM Q1/Q2/Q3 à **1.79 / 2.74 / 3.91**, DG-SIPG Q1/Q2 à **1.78 / 2.75**.
Le multipatch doit retrouver ces taux.

### Contrôle négatif

Retirer le terme de couplage doit faire **échouer** les deux tests. Sans cette
vérification ils ne prouvent rien (§8).

**Étape 2 — Ordres mixtes, qui APPORTENT la clé de groupement.**

Fusion de ce que j'avais séparé en « clé » puis « ordres mixtes ». Les ordres
mixtes *sont* ce qui force la clé — S1, c'est précisément « un `vmap` par
ordre ». Écrire la clé dans l'abstrait puis lui chercher un usage serait
l'ordre inverse du bon ; en faisant le cas 2 on l'écrit et on l'exerce du même
coup. Le batching du cas 1 devient alors gratuit : même mécanisme, un seul
groupe.

O1 (sortir `nodes` de l'`aux_data`) est un prérequis pour que les patchs non
structurés groupent. Vérifier que tout **dégénère** sur un patch unique : le
cas actuel doit continuer à marcher tel quel.

### Tester sans référence hp

Le contrôle net du DG (étape 1) ne s'étend pas : comparer 5 patchs d'ordres
mixtes à un maillage unique demanderait un DG *hp* sur maillage unique, qui
n'existe pas. Deux tests le remplacent, complémentaires.

**Contrôle dégénéré, net.** Même ordre partout, mais calcul routé par le chemin
des ordres mixtes — 5 groupes d'un patch chacun au lieu d'un groupe de 5. Le
résultat doit être **identique au chiffre près** à celui de l'étape 1. Valide
tri des mailles, concaténation, scatter, sans référence hp.

**Convergence, ordres réellement différents.** Q2 dans certains patchs, Q3 dans
d'autres : l'erreur L2 globale est dominée par le patch le moins précis, donc le
taux observé doit être `min(k_i) + 1`. Attrape ce que le contrôle dégénéré ne
voit pas — qu'on a mis le bon ordre dans le bon patch.

**Contrôle négatif.** Forcer un seul groupe alors que les ordres diffèrent doit
**planter**, pas rendre un résultat plausible.

**Étape 3 — Cas 1 à beaucoup de blocs : vérifier que le batching paie.**
Le mécanisme est écrit à l'étape 2 ; il reste à mesurer qu'un groupe de N
patchs bat N groupes d'un patch, et de combien. Sans cette mesure, la clé est
une complexité non justifiée (§1bis).

**Étape 4 — Seconde implémentation de l'étape 0 : faces non coïncidentes**,
avec O4 traité de front. La première reste le chemin rapide.

**Étape 4bis — Bases différentes, puis de plus en plus différentes** (Franck).

L'échelle : même base partout → même famille, ordres différents (étape 2) →
**familles différentes** (Lagrange contre Taylor, puis B-spline, puis enrichie
par réseau) → tout différent (étape 5).

⚠ **Chaque barreau doit coûter ZÉRO ligne.** La clé étant prise sur le
`treedef` du schéma, elle contient déjà l'identité des callables : deux bases de
familles différentes tombent dans deux groupes sans qu'on ait rien à écrire.

**C'est le critère de réfutation du design.** Si un barreau demande du code
neuf, la clé était mauvaise — et il vaut mieux s'en apercevoir ici, sur un
barreau bon marché, qu'à l'étape 5.

**Étape 5 — Patchs hétérogènes** (cas 3) : par construction, un groupe par
patch, donc rien de neuf si les étapes précédentes ont tenu. C'est le test que
l'abstraction était la bonne — si elle demande du code neuf ici, c'est qu'elle
ne l'était pas.

---

## 8. Un point de méthode

Deux fois aujourd'hui, un test d'équivalence est passé alors que le code était
faux : la numérotation Q_k (source symétrique le long de l'arête partagée) et
les signes RT (le contrôle carré étant lui-même une grille tensorielle). Dans
les deux cas, la géométrie du test rendait vraie par accident la règle testée.

Pour le multi-patch, la conséquence est directe : **un test à deux patchs
identiques et alignés ne prouvera presque rien**. Il faudra, à chaque étape, un
cas délibérément désagréable — patchs de tailles différentes, interfaces
paramétrées en sens inverse, mailles tournées — et **vérifier que le test échoue
quand on retire le mécanisme qu'il est censé couvrir**.
