import math

from filters.properties import calculate_properties


def test_valid_and_invalid_smiles():
    ethanol = calculate_properties("CCO")
    assert ethanol["ValidMol"] is True
    assert ethanol["Canonical_SMILES"] == "CCO"
    assert math.isclose(ethanol["MW"], 46.069, rel_tol=0, abs_tol=0.001)
    assert calculate_properties("not-a-smiles")["ValidMol"] is False
    assert calculate_properties("")["ValidMol"] is False


def test_known_physicochemical_properties():
    aspirin = calculate_properties("CC(=O)Oc1ccccc1C(=O)O")
    assert math.isclose(aspirin["MW"], 180.159, abs_tol=0.001)
    assert aspirin["HBD"] == 1
    assert aspirin["HBA"] == 3
    assert math.isclose(aspirin["TPSA"], 63.60, abs_tol=0.01)
