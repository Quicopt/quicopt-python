# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: (c) 2026 Tim Bode, PGI-12, Forschungszentrum Jülich
"""Create PuLP variables in the spelling the installed PuLP accepts.

PuLP 3.3.1 added ``LpProblem.add_variable``, and PuLP 4 removed the
``LpVariable(name, …)`` constructor that every release before 3.3.1 needs. The
tests build their PuLP models through ``variable`` so that they run under both.
"""
import pulp


def variable(prob, name, low=None, up=None, cat="Continuous"):
    """Create a variable of the PuLP problem ``prob``.

    Args:
        prob: The ``LpProblem`` the variable belongs to.
        name: The variable's name.
        low: Its lower bound, or None for none.
        up: Its upper bound, or None for none.
        cat: ``"Continuous"``, ``"Integer"`` or ``"Binary"``.

    Returns:
        The PuLP variable.
    """
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, low, up, cat)
    return pulp.LpVariable(name, low, up, cat)
