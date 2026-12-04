# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: (c) 2026 Tim Bode, PGI-12, Forschungszentrum Jülich
"""
The names a result reports — each variable's own name in the model.

The importers number their variables inside a ``Program`` (``x1``, ``x2``, …) and
send the name each one has in the modeling library as its label, which is what a
result reports it under. These tests pin the labels the Pyomo importer sends and
the rule that keeps reported names apart.

The Pyomo tests skip unless the ``[pyomo]`` extra is installed:
    pip install -e '.[pyomo]'
Run with:
    python3 tests/test_labels.py             # or: pytest tests/
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                       # importable without an install

from quicopt._terms import _labels                          # noqa: E402

try:
    import pyomo.environ as pyo
    from quicopt.pyomo import import_model
except ImportError:                                         # the extra is absent
    pyo = None


def test_a_name_that_identifies_one_variable_is_its_label():
    """Names that differ from each other and from every identifier are all kept."""
    assert _labels(["a", "b", "c"], ["x1", "x2", "x3"]) == ["a", "b", "c"]


def test_a_variable_without_a_name_has_no_label():
    """It is reported under its identifier, here ``x2``."""
    assert _labels(["a", "", "c"], ["x1", "x2", "x3"]) == ["a", "", "c"]


def test_a_shared_name_labels_neither_variable():
    """Two variables called ``a`` would be one key in the solution."""
    assert _labels(["a", "a", "c"], ["x1", "x2", "x3"]) == ["", "", "c"]


def test_a_name_that_is_another_variables_reported_identifier_is_dropped():
    """The second variable is reported as ``x2``, so the first cannot be too."""
    assert _labels(["x2", "", "c"], ["x1", "x2", "x3"]) == ["", "", "c"]


def test_two_variables_named_as_each_others_identifiers_keep_their_labels():
    """Swapped names are still two different reported names."""
    assert _labels(["x2", "x1", "c"], ["x1", "x2", "x3"]) == ["x2", "x1", "c"]


def test_dropping_one_label_can_drop_the_next():
    """``x3`` is taken by the third variable, which frees nothing for the second,
    whose identifier ``x2`` is then taken from the first."""
    assert _labels(["x2", "x3", ""], ["x1", "x2", "x3"]) == ["", "", ""]


def test_a_name_equal_to_the_variables_own_identifier_is_not_sent():
    """The label would repeat what the identifier already says."""
    assert _labels(["x1", "a", "x1"], ["x1", "x2", "x3"]) == ["", "a", ""]


def test_pyomo_variables_are_labelled_with_their_names():
    """Scalars, members of an indexed variable and variables in a block."""
    if pyo is None:
        print("skip  test_pyomo_variables_are_labelled_with_their_names (needs the [pyomo] extra)")
        return
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.NonNegativeIntegers)
    m.flow = pyo.Var(["berlin", "ulm"], [1, 2], bounds=(0, 9))
    m.plant = pyo.Block()
    m.plant.output = pyo.Var(bounds=(0, 1))
    m.cost = pyo.Objective(expr=m.x + sum(m.flow.values()) + m.plant.output)
    decls = import_model(m).vars
    assert [d.name for d in decls] == [f"x{i}" for i in range(1, 7)], decls
    assert [d.label for d in decls] == ["x", "flow[berlin,1]", "flow[berlin,2]", "flow[ulm,1]",
                                        "flow[ulm,2]", "plant.output"], decls


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"ok  {_name}")
    print("all label tests passed")
