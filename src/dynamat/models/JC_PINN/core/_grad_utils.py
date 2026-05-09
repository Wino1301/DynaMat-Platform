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
- :mod:`dynamat.models.JC_PINN.core.training` — sole live consumer;
  the trainer's static ``_grad_norm`` / ``_grad_max`` and the
  ``_per_layer_grad_norms`` instance method are 1-line delegators
  to these functions.
- :mod:`dynamat.models.JC_PINN.core.network` —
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


def per_layer_grad_norms(network) -> dict[str, float]:
    """L2 gradient norms keyed per Linear layer in a network.

    Layer names follow the trainer's CSV-column convention:
    ``grad_W1``, ``grad_W2``, ..., ``grad_Wout`` (the last Linear
    layer's gradient norm is always ``grad_Wout``).

    Parameters
    ----------
    network : SeparableNetwork
        Must expose ``get_linear_layers() -> list[nn.Linear]`` (any
        torch module that satisfies that contract works; this is not
        strictly tied to :class:`SeparableNetwork`).

    Returns
    -------
    dict[str, float]
        ``{"grad_W1": norm, ..., "grad_Wout": norm}``.  Layers whose
        weight gradient is ``None`` get value ``0.0``.
    """
    linears: list[nn.Linear] = network.get_linear_layers()
    result: dict[str, float] = {}
    names = [f"grad_W{i+1}" for i in range(len(linears) - 1)] + ["grad_Wout"]
    for name, layer in zip(names, linears):
        if layer.weight.grad is not None:
            result[name] = layer.weight.grad.data.norm(2).item()
        else:
            result[name] = 0.0
    return result
