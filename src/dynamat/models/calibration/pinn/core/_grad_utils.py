"""Gradient-norm utilities for the JC-PINN trainer.

Role
----
Pure-function family extracted from ``training.py`` (Tier-C F2).
General-purpose torch parameter-iterator utilities — not specific to
the JC-PINN architecture, just lifted out of the trainer so they can
be reused (e.g. by future ensemble diagnostics or research notebooks)
without reaching into a 800-line god class.

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — sole live consumer;
  the trainer's static ``_grad_norm`` / ``_grad_max`` and the
  ``_per_layer_grad_norms`` instance method are 1-line delegators
  to these functions.
- :mod:`dynamat.models.calibration.pinn.core.network` —
  :func:`per_layer_grad_norms` reads ``network.get_linear_layers()``.

Public API
----------
- :func:`grad_norm`
- :func:`grad_max`
- :func:`per_layer_grad_norms`
"""

from collections.abc import Iterable

import torch.nn as nn


def grad_norm(params: Iterable) -> float:
    """L2 norm of the concatenated gradient across an iterable of parameters.

    Parameters with ``grad is None`` (untouched in the latest
    ``backward()``) are skipped; the returned norm reflects only the
    parameters whose gradients exist.

    Parameters
    ----------
    params : Iterable[torch.nn.Parameter]
        Parameters whose gradients to aggregate.

    Returns
    -------
    float
        ``sqrt(sum(p.grad.norm(2)**2 for p))`` with ``None`` grads
        skipped.
    """
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def grad_max(params: Iterable) -> float:
    """L∞ norm (max absolute value) of gradients across an iterable.

    Parameters
    ----------
    params : Iterable[torch.nn.Parameter]
        Parameters whose gradients to aggregate.

    Returns
    -------
    float
        Maximum absolute gradient component across all parameters
        (with ``None`` grads skipped).  ``0.0`` if no parameter has
        a gradient.
    """
    mx = 0.0
    for p in params:
        if p.grad is not None:
            mx = max(mx, p.grad.data.abs().max().item())
    return mx


def per_layer_grad_norms(network) -> list[dict[str, str | float]]:
    """L2 gradient norms for every Linear layer, in long format.

    One dict per Linear layer, with explicit sub-network labelling
    via :meth:`SeparableNetwork.get_linear_layers_named`.  The long
    format scales to any architecture (any ``branch_dims`` /
    ``coupling_dims`` shape) without column-schema drift — mirrors
    the per-layer rows already produced for
    ``logs/network_health.csv``.

    Parameters
    ----------
    network : SeparableNetwork
        Must expose ``get_linear_layers_named() ->
        list[tuple[str, str, nn.Linear]]``.

    Returns
    -------
    list[dict[str, str | float]]
        One row per Linear layer, each with keys ``"sub_network"``
        (e.g. ``"branch_eps"``), ``"layer"`` (e.g. ``"W1"`` /
        ``"Wout"``), and ``"grad_norm"`` (float, ``0.0`` when the
        weight gradient is ``None``).
    """
    rows: list[dict[str, str | float]] = []
    for tag, name, layer in network.get_linear_layers_named():
        if layer.weight.grad is not None:
            norm = layer.weight.grad.data.norm(2).item()
        else:
            norm = 0.0
        rows.append({"sub_network": tag, "layer": name, "grad_norm": norm})
    return rows
