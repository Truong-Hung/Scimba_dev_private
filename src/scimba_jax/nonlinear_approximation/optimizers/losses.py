"""A module for handling losses."""

from __future__ import annotations

from typing import Sequence, cast

import numpy as np
from matplotlib.axes import Axes

import scimba
from scimba_jax.utils.paths import (
    DEFAULT_PATH_FOR_SAVING,
    FOLDER_FOR_SAVED_PROJECTORS,
    get_dirpath_for_save,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic
from scimba_jax.utils.typing_protocols import (
    NDARRAY_TYPE,
    OneArgCallable,
    TwoArgsCallable,
)

G_TYPE = OneArgCallable
F_TYPE = TwoArgsCallable


def g_id(arg: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Identity function R -> R.

    Args:
        arg: the input.

    Returns:
        Id(arg)=arg.
    """
    return arg


def _squared_error(left: NDARRAY_TYPE, right: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``(left - right)**2`` (module level, so that losses compare by value)."""
    return (left - right) ** 2


def _absolute_error(left: NDARRAY_TYPE, right: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``|left - right|``."""
    return scimba.xp.abs(left - right)


def _left_only(left: NDARRAY_TYPE, right: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``left``, ignoring ``right``."""
    del right
    return left


class ScimbaLoss(ScimbaPytree):
    """Class for generic losses functions like g((1/N)Sum_i(f(x_i, y_i))).

    Args:
        f: a func: R^2 -> R
        g: a func: R -> R
    """

    def __init__(
        self,
        f: F_TYPE,  # Callable[[NDARRAY_TYPE, NDARRAY_TYPE], NDARRAY_TYPE]
        g: G_TYPE = cast(G_TYPE, g_id),  # Callable[[NDARRAY_TYPE], NDARRAY_TYPE]
    ):
        self.f = f
        self.g = g

    def __call__(self, left: NDARRAY_TYPE, right: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluates g((1/N)Sum_i(f(left_i, right_i)))."""
        return self.g(scimba.xp.mean(self.f(left, right)))


class ScimbaWeightedLoss(ScimbaPytree):
    """Class for generic losses functions like w*(1/N)Sum_i(f(x_i, y_i)).

    Args:
        f: a func: R^2 -> R
        weight: a weight in R
    """

    weight = dynamic()

    def __init__(self, f: F_TYPE, weight: float):
        self.f = f
        self.weight = weight

    def __call__(self, left: NDARRAY_TYPE, right: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluates w*((1/N)Sum_i(f(left_i, right_i)))."""
        return self.weight * scimba.xp.mean(self.f(left, right))


class ScimbaMSE(ScimbaWeightedLoss):
    """Class for weighted MSE loss.

    Args:
        weight: a weight in R, defaults to 1.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__(f=_squared_error, weight=weight)


class ScimbaMean(ScimbaWeightedLoss):
    """Mean of the left-hand side, ``w * (1/N) sum_i lhs_i``: an energy integral.

    The right-hand side is ignored; no square nor absolute value is taken.

    Args:
        weight: a weight in R, defaults to 1.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__(f=_left_only, weight=weight)


class ScimbaMAE(ScimbaWeightedLoss):
    """Class for weighted MAE loss.

    Args:
        weight: a weight in R, defaults to 1.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__(f=_absolute_error, weight=weight)


EVAL_TYPE = dict[str, tuple[tuple[NDARRAY_TYPE, ...], tuple[NDARRAY_TYPE, ...]]]
LOSS_VALUE_TYPE = dict[str, NDARRAY_TYPE]
LOSSES_DICT_TYPE = dict[str, tuple[ScimbaWeightedLoss | ScimbaLoss, ...]]


class ProjectorLosses(ScimbaPytree):
    """Class for dict of losses functions with weights.

    Args:
        losses: The dict of losses functions.
    """

    losses = dynamic()
    losses_history = dynamic()

    def __init__(self, losses: LOSSES_DICT_TYPE):
        self.losses: LOSSES_DICT_TYPE = losses
        self.losses_history: LOSS_VALUE_TYPE = self.get_initial_losses_history(0)

    def save(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        verbose: bool | None = None,
    ) -> None:
        """Saves the current state of the loss to a directory.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)
        n_epochs = scimba.xp.size(self.losses_history["total"], 0)
        metadata = {"n_epochs": n_epochs}

        new_instance = self
        if n_epochs == 0:  # avoid error on arrays of size 0
            new_instance = self.set_initial_losses_history(1)

        new_instance._save(location, metadata, verbose)

    def load(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        verbose: bool | None = None,
    ) -> tuple[int, ProjectorLosses]:
        """Loads the current state of the projector from a directory.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)

        Returns:
            ``(n_epochs, losses)``; ``(0, copy of self)`` when nothing was found.
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)

        success, metadata = self._load_metadata(location, verbose)
        n_epochs = 0
        loaded_loss = self
        if success:  # the directory exists and it was possible to load metadata
            n_epochs = metadata["n_epochs"]
            loaded_loss = self.set_initial_losses_history(
                1 if n_epochs == 0 else n_epochs
            )
        # No directory: a copy of self; a structure mismatch raises.
        _, loaded_loss = loaded_loss._load(location, verbose)
        assert isinstance(loaded_loss, ProjectorLosses)

        if n_epochs == 0:
            loaded_loss = loaded_loss.set_initial_losses_history(0)

        return n_epochs, loaded_loss

    def get_weights(self, key: str) -> NDARRAY_TYPE:
        """Get the weights for a given key.

        Args:
            key: The key.

        Returns:
            the weights as an array.
        """
        return scimba.xp.array(
            [
                loss.weight if isinstance(loss, ScimbaWeightedLoss) else scimba.xp.nan
                for loss in self.losses[key]
            ]
        )

    def set_weights(self, weights: LOSS_VALUE_TYPE) -> ProjectorLosses:
        """New instance carrying the given weights, keeping everything else.

        Args:
            weights: a dict mapping each label to its per-component weights.

        Returns:
            a new ProjectorLosses with the given weights.
        """
        _, treedef = scimba.tree_util.tree_flatten(self.losses)
        mirror = {
            label: tuple(weights[label][i] for i in range(len(self.losses[label])))
            for label in self.losses
        }
        obj = object.__new__(type(self))
        obj.losses = scimba.tree_util.tree_unflatten(
            treedef, scimba.tree_util.tree_leaves(mirror)
        )
        obj.losses_history = self.losses_history
        return obj

    def reweight(
        self,
        cur_losses: LOSS_VALUE_TYPE,
        alpha: float = 0.05,
        eps: float = 1e-8,
    ) -> ProjectorLosses:
        """New instance with the loss terms rebalanced so none dominates.

        ``w_i <- w_i * (mean_j(w_j l_j) / (w_i l_i + eps))**alpha``, then
        ``w_i <- w_i / mean_j(w_j)``, with ``l_i`` the unweighted loss.

        Args:
            cur_losses: the current losses, as returned by ``__call__``.
            alpha: the update exponent; 0 applies the renormalization only.
            eps: guards the division when a term has collapsed to zero.

        Returns:
            a new ProjectorLosses with rebalanced weights.
        """
        weights = {label: self.get_weights(label) for label in self.losses}
        weighted = {label: cur_losses[label] * weights[label] for label in self.losses}

        def _mean_over_all(d: LOSS_VALUE_TYPE) -> NDARRAY_TYPE:
            return scimba.xp.mean(
                scimba.xp.concatenate([d[label].ravel() for label in self.losses])
            )

        mean_weighted_loss = _mean_over_all(weighted)
        new_weights = {
            label: weights[label]
            * (mean_weighted_loss / (weighted[label] + eps)) ** alpha
            for label in self.losses
        }
        mean_weight = _mean_over_all(new_weights)
        new_weights = {label: new_weights[label] / mean_weight for label in self.losses}

        return self.set_weights(new_weights)

    def __call__(self, lhs_rhs_dict: EVAL_TYPE) -> LOSS_VALUE_TYPE:
        """Evaluates the losses at dict of lhs and rhs."""
        losses: LOSS_VALUE_TYPE = {}
        losses["total"] = scimba.xp.array(0.0)

        for key in self.losses:
            lhs = lhs_rhs_dict[key][0]
            rhs = lhs_rhs_dict[key][1]
            losses[key] = scimba.xp.array(
                [lossi(lhs[i], rhs[i]) for i, lossi in enumerate(self.losses[key])]
            )
            # rebinding, not in place: `+=` mutates a torch tensor
            losses["total"] = losses["total"] + losses[key].sum()
            losses[key] = losses[key] / self.get_weights(key)

        return losses

    def get_infinity_losses(self) -> LOSS_VALUE_TYPE:
        """Get a dict of infinite losses values.

        Returns:
            a dict of of infinite losses values.
        """
        losses: LOSS_VALUE_TYPE = {
            label: scimba.xp.array([scimba.xp.inf] * len(self.losses[label]))
            for label in self.losses
        }
        losses["total"] = scimba.xp.array(scimba.xp.inf)

        return losses

    def get_initial_losses_history(self, n_epochs: int) -> LOSS_VALUE_TYPE:
        """Get a dict of infinite losses history.

        Args:
            n_epochs: the lenght of histories.

        Returns:
            a dict of of infinite losses history.
        """
        losses_history: LOSS_VALUE_TYPE = {
            label: scimba.xp.ones((n_epochs, len(self.losses[label]))) * scimba.xp.inf
            for label in self.losses
        }
        losses_history["total"] = scimba.xp.ones((n_epochs,)) * scimba.xp.inf

        return losses_history

    def set_initial_losses_history(self, n_epochs: int) -> ProjectorLosses:
        """New instance with a dict of infinite losses history.

        Args:
            n_epochs: the lenght of histories.

        Returns:
            a dict of of infinite losses history.
        """
        return self.set_losses_history(self.get_initial_losses_history(n_epochs))

    def set_losses_history(self, losses_history: LOSS_VALUE_TYPE) -> ProjectorLosses:
        """New instance carrying the given losses history.

        Args:
            losses_history: the history to attach.

        Returns:
            a new ``ProjectorLosses`` with that history.
        """
        obj = object.__new__(type(self))
        obj.losses = self.losses
        obj.losses_history = losses_history
        return obj

    def concatenate_loss_histories(
        self, histories: Sequence[LOSS_VALUE_TYPE]
    ) -> ProjectorLosses:
        """Concatenate similar losses histories.

        Args:
            histories: the histories to concatenate.

        Returns:
            a dict of losses history.
        """
        losses_history: LOSS_VALUE_TYPE = {
            label: scimba.xp.concatenate([h[label] for h in histories], axis=0)
            for label in self.losses
        }
        losses_history["total"] = scimba.xp.concatenate(
            [h["total"] for h in histories], axis=0
        )
        return self.set_losses_history(losses_history)

    def _update_losses_history(
        self, i: int, cur_losses: LOSS_VALUE_TYPE, losses_history: LOSS_VALUE_TYPE
    ) -> LOSS_VALUE_TYPE:
        """Update a losses history."""
        losses_history["total"] = scimba.at(losses_history["total"])[i].set(
            cur_losses["total"]
        )
        for key in self.losses:
            losses_history[key] = scimba.at(losses_history[key])[i].set(cur_losses[key])
        return losses_history

    def update_losses_history(
        self, i: int, new_losses: LOSS_VALUE_TYPE
    ) -> ProjectorLosses:
        """Update the losses history.

        Args:
            i: the index to update.
            new_losses: the new losses values.

        Returns:
            a projector with updated losses history.
        """
        return self.set_losses_history(
            self._update_losses_history(i, new_losses, self.losses_history)
        )

    def plot(self, ax: Axes, **kwargs) -> Axes:
        """Plots the loss history on the given axis.

        Args:
            ax: The axis on which to plot the loss history.
            **kwargs: Additional keyword arguments.

        Returns:
            The axis with the plotted loss history.
        """
        groups = kwargs.get("loss_groups", [])
        dict_of_grouped_losses: dict["str", np.ndarray | float] = {
            gr: 0.0 for gr in groups
        }

        def is_in_dict_of_grouped_losses(name: str):
            return not all(key not in name for key in dict_of_grouped_losses)

        def key_in_dict_of_grouped_losses(name: str):
            for key in dict_of_grouped_losses:
                if key in name:
                    return key
            return ""

        for name, loss in self.losses_history.items():
            if is_in_dict_of_grouped_losses(name):
                key = key_in_dict_of_grouped_losses(name)
                dict_of_grouped_losses[key] += (
                    scimba.device_get(scimba.xp.sum(loss, axis=-1))
                    if (len(loss) > 0)
                    else 0.0
                )

        minval = (
            np.min(np.array(self.losses_history["total"]))
            if (len(self.losses_history["total"]) > 0)
            else 0.0
        )
        minvals = np.min(
            np.array(
                [
                    (scimba.xp.min(loss) if (len(loss) > 0) else 0.0)
                    for _, loss in self.losses_history.items()
                ]
            )
        )
        minval = np.min([minval, minvals])

        if minval >= 0.0:
            for label, loss in self.losses_history.items():
                if not is_in_dict_of_grouped_losses(label):
                    if (label == "total") or (self.losses_history[label].shape[1] == 1):
                        ax.semilogy(self.losses_history[label], label=label + " loss")
                    else:
                        for i in range(self.losses_history[label].shape[1]):
                            ax.semilogy(
                                self.losses_history[label][:, i],
                                label=label + "%d loss" % i,
                            )

            for key, losses_history in dict_of_grouped_losses.items():
                ax.semilogy(losses_history, label=key)

            ax.set_title("losses history")
        else:
            for name, loss in self.losses_history.items():
                if not is_in_dict_of_grouped_losses(name):
                    if (len(loss) > 0) and scimba.xp.min(loss) < 0.0:
                        ax.semilogy(loss - minval, label=name + " - min")
                    else:
                        ax.semilogy(loss, label=name)

            for key, nloss in dict_of_grouped_losses.items():
                if (len(np.array(nloss)) > 0) and np.min(np.array(nloss)) < 0.0:
                    ax.semilogy(nloss - minval, label=key + " - min")
                else:
                    ax.semilogy(nloss, label=key)

            ax.set_title("losses history, min = %.2e" % minval)
        ax.legend()
        return ax
