# Geo-FNO sur le disque — état et pistes

État : **2026-09-06, ça marche et c'est commité.** La cause du plafond a été
trouvée et corrigée (§3) ; l'erreur passe de 0,51 à **0,052** via la pipeline
NO, et les trois variantes de déformation sont comparables (§2 bis).

Suite de [`conditioned_basis_plan.md`](conditioned_basis_plan.md), même famille
d'idées : d'après *Fourier Neural Operator with Learned Deformations for PDEs on
General Geometries* (Li, Huang, Liu, Anandkumar, 2022), arXiv 2207.05209.

---

## 1. Ce qui est écrit

| | |
|---|---|
| `physic_no/grid_based/physic_informed_fno.py` | `PhysicInformedFNO` (décodeur = série continue), `GeoFNO` (+ déformation), `ResidualDeformation`, `CONTINUOUS_ANALYSES` |
| `layers/grid_based/fno_block.py` | `SPECTRAL_BASES` : la base (fourier/cosine/sine) est un paramètre des blocs |
| `examples/…/physic_no/laplacian_2d_disk_geofno.py` | FEM batché sur le disque pour les données + 3 variantes de déformation |
| `tests/…/test_physic_informed_fno.py` | 19 tests (le `PhysicInformedFNO` seul ; `GeoFNO` n'a pas encore les siens) |

**L'architecture suit le papier** : `encoder` = équation (12), somme directe sur
les points physiques avec la déformation DANS les fonctions de base ;
`propagator` = 3 blocs FNO + une couche spectrale ; `decoder` = série continue
en `T(x)`. **L'inverse de la déformation n'est jamais appelé** — c'est ce qui
permet une simple carte résiduelle `x + f(x)` plutôt qu'un réseau inversible.

Les trois variantes de mapping demandées marchent, avec le bon comptage :
analytique (n'ajoute rien), apprise (+1164 poids), pré-entraînée puis gelée
(portée mais 0 actif, par `trainable(·, False)`).

---

## 2. Ce qui est acquis, mesuré

- **La CL de Dirichlet est EXACTE sur un bord courbe** : `3,1e-17` sur le
  cercle. La base sinus s'annule sur le bord du carré latent et la carte
  analytique y envoie exactement le cercle (distance 0,0). Aucun terme de bord,
  aucun poids à régler. ⚠ Cela tient à la carte **analytique** : une carte
  apprise n'a aucune raison d'envoyer le bord sur le bord (mesuré `8,7e-03`),
  et il faut une projection **sans biais**, sinon `Q(0) != 0` détruit tout
  silencieusement.
- **Le résidu fort passe** : la dérivée seconde traverse la déformation.
- **Le FEM batché comme référence** : 320 EDP × 1024 points en 1,8 s.
- **La chaîne analyse → synthèse est exacte** aux nœuds de la base
  (`3,8e-15` à 32 modes).

---

## 2 bis. Le résultat, après correction

```
deformation     n_theta     train      test    |u| cercle   secondes
analytic          66030   8,45e-02   8,24e-02   3,81e-17      142
learned           68304   9,27e-02   9,12e-02   9,65e-03      207
pre-trained       66030   8,56e-02   8,32e-02   8,35e-04      144
```

- **0,51 -> 0,082**, facteur 6,2 ; et la loss s'améliorait encore à la dernière
  époque (1139/1200), donc ce n'est pas un plancher ;
- **la déformation APPRISE marche** : 11 % de moins que la carte analytique,
  sans connaître la géométrie. C'est la validation d'architecture visée ;
- **le pré-entraîné est à 1 % de l'analytique**, ce qui est la situation
  pratique : une carte fittée une fois, puis gelée ;
- **la CL** suit la qualité de la carte : exacte (3,8e-17) avec l'analytique,
  presque (8,4e-04) avec la pré-entraînée, dégradée (9,7e-03) avec l'apprise.
  Attendu : rien ne contraint une carte apprise à envoyer le cercle sur le bord.

⚠ **Le prix est le temps** : 142-207 s contre 6-9 s avant. C'est le registre de
320 entrées — 640 `select_n` évalués à chaque lecture de la source, puisque
sous `vmap` le `lax.switch` dégénère.

### La pipeline NO, meilleure sur les deux tableaux

`DiscreteGeoFNO` expose l'opérateur physique à l'interface discrète, ce qui
permet de l'entraîner par un `NOProjector` ordinaire ::

    pipeline NO classique : train 5,41e-02  test 5,22e-02  en  99 s
    pipeline PhysicNO     : train 8,45e-02  test 8,24e-02  en 142 s

**1,6x plus précis et 1,4x plus rapide**, mêmes poids, même architecture. Une
run de données n'a besoin ni de modèles physiques, ni de résidus, ni de
samplers, ni du registre — juste d'un tableau en entrée et d'un en sortie, et
les tableaux se batchent tout seuls.

⚠ **Super-résolution zero-shot, mesurée** : entraîné sur 32x32, évalué par
`evaluate_at` sur un 64x64 jamais vu ::

    grille d'entrainement 32x32 (1024 pts) : 5,217e-02
    grille JAMAIS VUE     64x64 (4096 pts) : 5,217e-02

Identique au chiffre imprimé. Le support est un ARGUMENT du décodeur, pas une
propriété des poids.

---

## 3. LA CAUSE, trouvée le 2026-09-06

**Sous `vmap`, toutes les EDP du lot reçoivent la MÊME source.** Mesuré :

```
encoder en BOUCLE python : ecart-type entre EDP = 1,69e+00
encoder sous VMAP        : ecart-type entre EDP = 0,00e+00
la source lue sous vmap  : ecart-type            = 0,00e+00
```

Le réseau ne pouvait donc rien faire d'autre que prédire la moyenne de la
famille — ce qu'il faisait exactement (0,51 contre 0,52 pour le prédicteur
constant).

### Le chemin complet, et pourquoi les AUTRES exemples marchent

⚠ Ce n'est PAS un défaut qui frappe tous les NO du dépôt — objection de Franck,
vérifiée et fondée. Tout tient à une branche de
`InteriorResidual._construct_rhs` ::

    if isinstance(f_rhs, AbstractFunctionalField):
        return f_rhs                                     # la voie qui marche
    functional_field_class = make_functional_field_class("auto")   # CLASSE NEUVE
    return functional_field_class(f_rhs)                 # a CHAQUE residu

`make_functional_field_class` fabrique une **classe neuve à chaque appel**, et
le registre est un attribut DE CLASSE. Mesuré ::

    deux appels -> classes differentes
      f1 : registre de 1, indice 0
      f2 : registre de 1, indice 0     <- deux sources distinctes, meme indice
    classe PARTAGEE : indices 0 et 1, registre de 2   <- le batch marche

Chaque modèle reçoit donc sa propre classe, son propre registre d'une entrée, et
l'indice 0. Au `create_batch`, le treedef vient du PREMIER modèle : on empile
quatre `func_id = 0` et on garde le registre du premier, qui ne contient que SA
source. D'où `func_id = [0 0 0 0]`, registre de taille 1, et la même source pour
tout le lot.

**Les exemples qui marchent prennent tous la voie explicite** :
`laplacian_2d_strong_residual_fno.py` et `laplacian_2d_deep_ritz_unet.py`
déclarent `source_class = make_functional_field_class(...)` **une fois au niveau
module** ; `uq_batched_transport_1d.py` déclare une sous-classe `TransportField`.
Classe partagée, registre commun, indices distincts.

**L'erreur ici** : avoir passé un `ScimbaPytree` paramétré (`GaussianSource(mu)`)
directement, ce que la signature `f_rhs: F_RHS_TYPE` invite à faire.

⚠ **Le défaut de bibliothèque, lui, est réel** : la voie facile produit un batch
SILENCIEUSEMENT faux. Rien ne lève, l'entraînement converge — vers la moyenne.
Deux issues, et la seconde a ma préférence :
- créer la classe `"auto"` une seule fois au niveau module (une ligne), au prix
  d'un registre global qui ne décroît jamais — 2 `select_n` par entrée dans tout
  graphe tracé, ce que le dépôt documente déjà ;
- **refuser** un `f_rhs` qui n'est pas un `AbstractFunctionalField` avec un
  message disant quoi construire. Le coût du registre global est payé par tout
  le monde, alors que le besoin est rare.

### Le test qui l'a isolé, et qui aurait dû venir en premier

```
n_EDP  epoques   erreur relative
    1     3000      6,53e-04     <- le decodeur represente tres bien
    1    10000      6,53e-04
    4     3000      1,75e+00
```

Une architecture qui apprend parfaitement UNE solution et échoue à plusieurs ne
manque pas de capacité : ses entrées ne varient pas.

### Le correctif

Ne pas passer par `f_rhs`. Donner à l'opérateur un `field_of_pde`
(`pde -> (x -> f(x))`) qui **reconstruit la source depuis `pde.mu`**, lequel est
correctement batché (écart-type mesuré `[0,28 ; 0,25 ; 0,23]`). C'est le motif
déjà employé — et qui marche — dans
`advection_diffusion_1d_basis_conditioned_by_field.py`.

⚠ Il concerne aussi `PhysicInformedFNO` et `PhysicInformedUnet`, qui lisent la
source par le même `interior_rhs_callables`. Le FNO du Laplacien 2D marchait
parce que sa source `source_class(source)` était construite **explicitement**
comme champ fonctionnel, une par EDP.

### Trois corrections faites en route, réelles mais NON causales

Elles restent bonnes à garder :

1. **poids de quadrature** : `|det J|/n` au lieu de `n |det J| a_j`, 1024× trop
   petit. Sans effet mesurable : le lifting est un MLP, il absorbe une échelle ;
2. **nœuds d'échantillonnage** : centres de cellules au lieu des nœuds
   intérieurs `(j+1)/(n+1)` de la DST. Sur les mauvais nœuds la reconstruction
   PLAFONNE à 6e-2 quel que soit le nombre de modes ; sur les bons elle est
   exacte (3,8e-15 à 32 modes) ;
3. **16 modes et non 8** : la source se reconstruit à 3,1e-02 avec 8, 1,1e-02
   avec 16.

⚠ **Leçon de méthode** : trois diagnostics faux d'affilée, tous de vrais bugs,
aucun causal. Le test isolant (une seule EDP, puis boucle contre `vmap`) aurait
dû venir en PREMIER — il a tranché en deux minutes ce que quatre runs complets
n'avaient pas départagé.

## 3 bis. Comment la source doit voyager — conception

Trois voies, et le point important est qu'elles ne servent pas au même endroit.

| voie | ce qu'elle donne | coût |
|---|---|---|
| **paramétrique** (`pde.mu`, reconstruit) | un callable | gratuit |
| **tabulée** (valeurs en feuille `jnp`) | des valeurs en des points FIXES | gratuit |
| **registre** (`AbstractFunctionalField`) | un callable | 2 `select_n` par entrée ; ×20 mesuré ici |

⚠ **Le découpage suit l'usage, pas la préférence** (Franck) :

* **l'encodeur** lit la source en des points **fixes** — les nœuds de la base.
  La tabulation y suffit, et elle est gratuite ;
* **le résidu physique** l'évalue en des points de collocation **retirés à
  chaque époque**. Là il faut un vrai callable : paramétrique, ou registre quand
  il n'y a pas de paramètres. Le registre garde donc son utilité, et ce n'est
  pas un pis-aller.

C'est la distinction que le docstring de `uq_batched_transport_1d.py` posait
déjà : « un PINN retire ses points de collocation à chaque époque, donc la
fonction doit rester appelable ; une quadrature FEM, elle, ne bouge pas ».

**Les deux cohabitent sur le même modèle** : `f_rhs` reste appelable pour le
résidu, l'encodeur lit des valeurs tabulées. Cela met aussi le coût au bon
endroit — aujourd'hui c'est l'encodeur qui paie le registre (1024 lectures par
EDP et par époque) alors que c'est lui qui n'en a pas besoin.

⚠ **La voie tabulée existe déjà, mais du mauvais côté du pont.**
`AbstractFieldModel.get_fields` traite un attribut `AbstractApproxSpace` comme
un champ DYNAMIQUE, porté par des DOFs donc batchable — c'est la tabulation, et
elle sert aux formes faibles FEM/DG. Les résidus, eux, ne l'ont pas :
`F_RHS_TYPE = NDARRAYS_FUNC_TYPE | AbstractFunctionalField | None`. Or les
PhysicNO lisent des RÉSIDUS. À élargir plutôt qu'à réécrire.

## 4. À faire, dans cet ordre

1. ~~Appliquer le correctif~~ **FAIT** : la source est emballée dans un
   `SOURCE_FIELD = make_functional_field_class(...)` déclaré **une fois au
   niveau module**. Vérifié : `func_id = [0 1 2 3]`, et l'encodeur sous `vmap`
   rend exactement ce que rend la boucle python (écart 4,4e-16).
   ⚠ Reste souhaitable : donner à l'encodeur une voie TABULÉE (§3 bis), pour
   qu'il cesse de payer un registre dont il n'a pas besoin. Le registre reste
   nécessaire au résidu physique, lui.
2. **Refaire le balayage** ensuite, car tout ce qui a été balayé l'a été sur un
   encodeur aveugle et ne mesurait rien : canaux (l'encodeur passe de **1** à
   **8** seulement, ce qui est peu — essayer 32, 64), learning rate, nombre de
   couches, échelle de sortie.
3. **Écrire les tests de `GeoFNO`** — il n'en a aucun ; les 19 tests existants
   ne couvrent que `PhysicInformedFNO`. ⚠ Le tout premier doit être : « deux
   EDP différentes donnent deux `alpha` différents SOUS `VMAP` ». C'est ce test
   qui manquait et qui a coûté la journée.
4. **Trancher sur `_construct_rhs`** (§3) : registre partagé ou refus explicite
   d'un `f_rhs` qui n'est pas un `AbstractFunctionalField`. Constat posé, choix
   non fait.

## 5. Réglages actuels

`N_GRID = 32` (grille latente), `N_MODES = 16` (toutes les couches),
`CHANNELS = 8`, `N_LAYERS = 4` (= 3 blocs + la couche finale scindée),
`BASIS = "sine"`, gaussienne de largeur 0,15 à 0,35 sur un disque de rayon 1,
`N_TRAIN/N_TEST = 256/64`, Adam 3e-3, 1200 époques.
