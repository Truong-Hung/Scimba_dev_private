"""10 EDP différentes, 10 PINNs indépendants — vmappés, puis en boucle.

    u'(x) = f(x)   sur [0, 1],   u(0) = 0

Chaque membre a sa PROPRE source ``f`` (un champ gaussien aléatoire) et son
PROPRE réseau ; aucun paramètre n'est partagé. C'est le pendant PINN de
``fem/solve/classical_approach/uq_batched_transport_1d.py``, qui fait la même
chose avec un solveur FEM : un lot d'EDP résolu d'un coup, puis moyenne et
écart-type des solutions.

⚠ Ce n'est PAS un opérateur neuronal. Un ``ContinuousBatchedProjector`` entraînerait UN
réseau prenant l'EDP en entrée, capable de généraliser à une EDP inédite. Ici
les membres s'ignorent — ce qu'exige la quantification d'incertitude, où des
paramètres partagés corréleraient artificiellement les tirages.

Ce que l'exemple mesure
-----------------------
Le même calcul, ordonnancé de deux façons :

* ``EnsemblePINNProjector`` : un ``jax.vmap`` sur ``(espace, optimiseur, EDP)``,
  donc UN programme compilé pour les 10 membres ;
* la boucle : dix ``Projector`` ordinaires, entraînés l'un après l'autre.

Les deux partent des mêmes poids initiaux et voient les mêmes points de
collocation, donc l'écart de temps ne vient que de l'ordonnancement.

⚠ Le coût de COMPILATION est la moitié la plus intéressante, et c'est celle
qu'on oublie en ne chronométrant que la boucle d'époques : la version en boucle
compile **un programme par EDP**, parce que chaque champ fonctionnel porte son
indice dans son ``aux_data`` et donc son propre treedef. Ce coût est en O(N) et
ne dépend pas de la machine.

Mesuré (3000 époques, réseaux 32x32, 400 points, CPU, machine au repos) :

------------------------------------------------------------------
   N     vmap       boucle     rapport    erreur (les deux)
------------------------------------------------------------------
   10       7.3 s     31.4 s      x4.32   4.584e-02
   20      12.2 s     60.1 s      x4.94   4.312e-02
------------------------------------------------------------------

Les erreurs sont IDENTIQUES à N fixé : les deux font les mêmes pas sur les
mêmes poids, seul l'ordonnancement change. C'est le contrôle qui rend le
rapport de temps interprétable — un écart d'erreur signalerait que les deux
chemins ne calculent pas la même chose.

Le gain CROÎT avec N : le vmap fait x1.67 pour x2 de membres (sous-linéaire),
la boucle x1.91. Le coût par pas est dominé par les réseaux, pas par le nombre
d'EDP — jouer sur ``N_PDES`` et ``HIDDEN_SIZES`` ci-dessous pour s'en
convaincre.

⚠ Le gain N'EST PAS général : il culmine à x3.14 pour des réseaux 128x128 puis
retombe à x1.18 à 384x384, où chaque membre sature déjà la machine et où
l'ensemble tient 1863 Mo contre 844 Mo pour la boucle. L'enveloppe complète, et
le découpage en paquets qui la repousse, sont dans le docstring de
``ensemble_projectors``. Ce cas-ci est dans le régime favorable, celui d'un
ensemble UQ : beaucoup de membres, chacun modeste.

⚠ Le ``select_n`` du champ fonctionnel coûte peu, et ce n'est pas une intuition :
à N=20, passer de 1 à 20 sources DISTINCTES fait 2.58 -> 3.38 ms/pas, soit
+31 %, et la valeur SATURE dès 2 sources. Un coût proportionnel au nombre de
branches donnerait un facteur 20. À l'inverse, quadrupler le réseau fait
3.34 -> 8.26 ms. Le calcul est dans les réseaux et leurs dérivées, pas dans f.

⚠ Il a fallu pour cela que l'ensemble garde le MEILLEUR espace de chaque
membre, comme ``Projector.project`` le fait. En gardant le dernier, l'ensemble
sortait à 7.19e-02 contre 4.58e-02 pour la boucle — un écart qui ressemblait à
un défaut du vmap et n'était qu'une différence sur ce qu'on retient.

⚠ Sur CPU, et MACHINE AU REPOS. Une première série, prise pendant que la suite
de tests tournait, donnait 36.2 s à N=20 au lieu de 12.2 s et faisait conclure
à une dégradation en O(N^2) qui n'existe pas.
"""

from __future__ import annotations

import timeit

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.ensemble_projectors import (
    EnsemblePINNProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.ode.anti_derivative import (
    AntiDerivative1D,
    make_grf_and_antiderivative,
)
from scimba_jax.utils.functional_fields import make_functional_field_class

N_PDES = 10
N_EPOCHS = 3000
N_COLLOC = 400
HIDDEN_SIZES = [32, 32]
LEARNING_RATE = 3e-3
SEED = 0

domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
f_class = make_functional_field_class("f")


def make_pdes_and_solutions(key):
    """Tire N_PDES sources GRF et rend les EDP plus leurs primitives exactes.

    Args:
        key: l'état du générateur aléatoire.

    Returns:
        Le couple ``(edp, primitives exactes)``.
    """
    keys = jax.random.split(key, N_PDES)
    pairs = [make_grf_and_antiderivative(k) for k in keys]
    pdes = [AntiDerivative1D(main_domain=domain_x, f_rhs=f_class(f)) for f, _ in pairs]
    return pdes, [exact for _, exact in pairs]


def make_spaces():
    """Un espace d'approximation par membre, tous de même architecture.

    ⚠ Les graines diffèrent d'un membre à l'autre : partir des mêmes poids
    ferait démarrer les dix PINNs au même endroit, ce qui sous-estimerait la
    dispersion qu'on cherche justement à mesurer.

    Returns:
        La liste des espaces.
    """
    return [
        ApproximationSpace(
            {"x": 1},
            [
                (
                    MLP(
                        in_size=1,
                        out_size=1,
                        hidden_sizes=HIDDEN_SIZES,
                        key=jax.random.key(100 + i),
                    ),
                    "scalar",
                    None,
                )
            ],
            model_type="x",
        )
        for i in range(N_PDES)
    ]


def relative_errors(values, exacts, x):
    """Erreur L2 relative de chaque membre contre sa solution exacte.

    Args:
        values: les valeurs prédites, ``(N, n_points, 1)``.
        exacts: les primitives exactes, une par membre.
        x: les points d'évaluation.

    Returns:
        Un tableau de N erreurs relatives.
    """
    reference = jnp.stack([jax.vmap(exact)(x) for exact in exacts])
    return jnp.linalg.norm(values - reference, axis=(1, 2)) / jnp.linalg.norm(
        reference, axis=(1, 2)
    )


def run_ensemble(pdes, spaces, key):
    """Les N PINNs en un seul programme vmappé.

    Args:
        pdes: les modèles physiques.
        spaces: les espaces, un par membre.
        key: l'état du générateur aléatoire.

    Returns:
        ``(projecteur entraîné, temps total)``.
    """
    start = timeit.default_timer()
    ensemble = EnsemblePINNProjector(
        pdes, spaces, sampler, optimizer="Adam", learning_rate=LEARNING_RATE
    )
    _, ensemble = ensemble.project(
        key, N_EPOCHS, n_colloc=N_COLLOC, n_bc_colloc=1, verbose=True
    )
    jax.block_until_ready(ensemble.space)
    return ensemble, timeit.default_timer() - start


def run_loop(pdes, spaces, key):
    """Les N PINNs l'un après l'autre, avec le Projector ordinaire.

    Args:
        pdes: les modèles physiques.
        spaces: les espaces, un par membre.
        key: l'état du générateur aléatoire.

    Returns:
        ``(liste des espaces entraînés, temps total)``.
    """
    start = timeit.default_timer()
    trained = []
    for i, (pde, space) in enumerate(zip(pdes, spaces)):
        projector = Projector(
            pde, space, sampler, optimizer="Adam", learning_rate=LEARNING_RATE
        )
        _, projector = projector.project(
            key, space, N_EPOCHS, n_colloc=N_COLLOC, n_bc_colloc=1
        )
        trained.append(projector.space)
        print(f"  membre {i + 1}/{N_PDES} entraîné")
    jax.block_until_ready(trained[-1])
    return trained, timeit.default_timer() - start


key = jax.random.key(SEED)
key, subkey = jax.random.split(key)
pdes, exacts = make_pdes_and_solutions(subkey)
x_eval = jnp.linspace(0.0, 1.0, 200).reshape(-1, 1)

print(f"@@@ {N_PDES} EDP, {N_EPOCHS} époques, réseaux {HIDDEN_SIZES}\n")

print("--- 1. ensemble vmappé ---")
ensemble, time_ensemble = run_ensemble(pdes, make_spaces(), key)
values_ensemble = ensemble.evaluate(x_eval)
errors_ensemble = relative_errors(values_ensemble, exacts, x_eval)

print("\n--- 2. boucle sur des Projector ordinaires ---")
loop_spaces, time_loop = run_loop(pdes, make_spaces(), key)
values_loop = jnp.stack(
    [jax.vmap(lambda p, s=space: s.models[0](p))(x_eval) for space in loop_spaces]
)
errors_loop = relative_errors(values_loop, exacts, x_eval)

print("\n@@@ Résultats")
print(f"  ensemble vmappé : {time_ensemble:7.1f} s")
print(f"  boucle          : {time_loop:7.1f} s")
print(f"  rapport         : x{time_loop / time_ensemble:5.2f}")
print(
    f"  erreur L2 relative moyenne — vmap {float(jnp.mean(errors_ensemble)):.3e}, "
    f"boucle {float(jnp.mean(errors_loop)):.3e}"
)
print("  par membre (vmap)  : " + ", ".join(f"{float(e):.2e}" for e in errors_ensemble))

# ── l'usage réel : moyenne et dispersion sur la famille d'EDP ────────────────
mean_solution = jnp.mean(values_ensemble, axis=0)[:, 0]
std_solution = jnp.std(values_ensemble, axis=0)[:, 0]

figure, axes = plt.subplots(1, 2, figsize=(11, 4))
for member in range(N_PDES):
    axes[0].plot(x_eval[:, 0], values_ensemble[member, :, 0], lw=0.8, alpha=0.6)
axes[0].set_title(f"les {N_PDES} solutions apprises")
axes[0].set_xlabel("x")

axes[1].plot(x_eval[:, 0], mean_solution, "k", label="moyenne")
axes[1].fill_between(
    x_eval[:, 0],
    mean_solution - std_solution,
    mean_solution + std_solution,
    alpha=0.3,
    label="± un écart-type",
)
axes[1].set_title("incertitude sur la famille d'EDP")
axes[1].set_xlabel("x")
axes[1].legend()
figure.tight_layout()
plt.show()
