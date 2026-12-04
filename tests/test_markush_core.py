"""Synthetic chemistry regressions for the headless Markush core."""

import re

import pytest
from rdkit import Chem

from chem_markush_engine import (analyse_group, assemble_from_labeled_fragments,
                                 automatic_groups, fragment_smiles_with_attachment_labels,
                                 groups_with_exact_count, scaffold_from_match,
                                 substituent_definition_entries)
from chem_review import StructureGroup, grouped_markush, propose_groups, review_group


def _mols(*smiles):
    return [Chem.MolFromSmiles(value) for value in smiles]


def _fragments(molecule, item, sites):
    fragments = {site: [] for site in sites}
    for component in item["components"]:
        value = fragment_smiles_with_attachment_labels(molecule, component, item["match"])
        assert set(map(int, re.findall(r"\[\*:(\d+)\]", value))) == {
            position + 1 for position in component["sites"]}
        fragments[component["sites"]].append(value)
    return fragments


def test_automatic_and_requested_group_counts_cover_all_generic_molecules():
    molecules = _mols("CCO", "CCCO", "CCN", "c1ccccc1", "Cc1ccccc1", "CCCl")
    auto = automatic_groups(molecules)
    assert sorted(index for group in auto for index in group) == list(range(len(molecules)))
    for count in (1, 2, 4, len(molecules)):
        groups = groups_with_exact_count(molecules, count)
        assert len(groups) == count
        assert groups == groups_with_exact_count(molecules, count)
        assert sorted(index for group in groups for index in group) == list(range(len(molecules)))
    for bad in (0, 7, 1.5, True):
        with pytest.raises(ValueError):
            groups_with_exact_count(molecules, bad)


def test_complete_alkyl_branches_and_attachment_indices_survive_atom_renumbering():
    molecules = _mols("c1ccccc1C", "c1ccccc1CC", "c1ccccc1C(C)C")
    molecules = [Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
                 for mol in molecules]
    data = analyse_group(molecules, ["methyl", "ethyl", "isopropyl"], [0, 1, 2])
    assert data["promoted_alkyl_positions"]
    assert data["core"].GetNumAtoms() == 6
    assert not data["variable_labels"]
    assert len(data["substituents"]) == 1
    assert any(index != source_index for item in data["chosen"]
               for index, source_index in enumerate(item["match"]))
    scaffold = scaffold_from_match(molecules[0], data["core"], data["chosen"][0]["match"])
    observed = set()
    for molecule, item in zip(molecules, data["chosen"], strict=True):
        fragments = _fragments(molecule, item, data["substituents"])
        observed.add(next(iter(fragments.values()))[0])
        assert assemble_from_labeled_fragments(
            scaffold, molecule, item["match"], data["variable_labels"], fragments.values()
        ) == Chem.MolToSmiles(molecule)
    assert len(observed) == 3
    assert tuple(name for name, _ in data["observed_assignments"]) == (
        "methyl", "ethyl", "isopropyl")
    assert len({tuple(assignment["R1"]) for _, assignment in data["observed_assignments"]}) == 3
    definitions = substituent_definition_entries(data)
    assert len(definitions) == 1
    assert all(term in definitions[0] for term in ("methyl", "ethyl", "isopropyl"))


def test_variable_atom_and_observed_x_r_pairs_reconstruct_without_cartesian_expansion():
    compounds = [
        {"patent_id": "Compound 1", "original_id": "A", "smiles": "Cc1ccncc1"},
        {"patent_id": "Compound 2", "original_id": "B", "smiles": "CCc1ccccc1"},
    ]
    group = StructureGroup("heteroaryl", ("Compound 1", "Compound 2"))
    review = review_group(compounds, group)
    assert review.reconstructed == group.members
    assert review.columns[2:] == ("X1", "R1")
    assert {row[2] for row in review.rows} == {"C", "N"}
    assert len({row[2:] for row in review.rows}) == 2
    core = analyse_group(_mols(*(item["smiles"] for item in compounds)),
                         list(group.members), [0, 1])
    assert {tuple((assignment["X1"], assignment["R1"]))
            for _, assignment in core["observed_assignments"]} == {
                ("N", ("C[*:1]",)), ("C", ("CC[*:1]",))}
    formula = grouped_markush(compounds, (group,))
    assert formula.formulas[0]["positions"] == ("X1", "R1")
    assert len(formula.formulas[0]["rows"]) == 2
    assert formula.formula_images[0].startswith(b"\x89PNG")


def test_kekule_scaffold_keeps_alternating_ring_bonds_for_drawing():
    molecules = _mols("c1ccccc1C", "c1ccccc1CC")
    data = analyse_group(molecules, ["methyl", "ethyl"], [0, 1])
    scaffold = scaffold_from_match(molecules[0], data["core"], data["chosen"][0]["match"],
                                   kekule=True)
    assert scaffold.GetNumAtoms() == 6
    assert sum(bond.GetBondType() == Chem.BondType.DOUBLE for bond in scaffold.GetBonds()) == 3
    assert all(not bond.GetIsAromatic() for bond in scaffold.GetBonds())


def test_invalid_attachment_map_is_rejected_before_claiming_reconstruction():
    molecules = _mols("c1ccccc1C", "c1ccccc1CC")
    data = analyse_group(molecules, ["methyl", "ethyl"], [0, 1])
    scaffold = scaffold_from_match(molecules[0], data["core"], data["chosen"][0]["match"])
    item = data["chosen"][1]
    fragments = _fragments(molecules[1], item, data["substituents"])
    bad = {site: [re.sub(r"\[\*:\d+\]", "[*:99]", text) for text in values]
           for site, values in fragments.items()}
    with pytest.raises(ValueError, match="attachment index"):
        assemble_from_labeled_fragments(
            scaffold, molecules[1], item["match"], data["variable_labels"], bad.values())


def test_stereochemistry_survives_fragment_reassembly():
    molecules = _mols("C[C@H](F)CC", "C[C@H](F)CCC")
    data = analyse_group(molecules, ["short", "long"], [0, 1])
    scaffold = scaffold_from_match(molecules[0], data["core"], data["chosen"][0]["match"])
    for molecule, item in zip(molecules, data["chosen"], strict=True):
        fragments = _fragments(molecule, item, data["substituents"])
        assert assemble_from_labeled_fragments(
            scaffold, molecule, item["match"], data["variable_labels"], fragments.values()
        ) == Chem.MolToSmiles(molecule, isomericSmiles=True)


def test_four_groups_keep_existing_formula_numbering_pattern():
    compounds = [
        {"patent_id": f"Compound {index}", "original_id": str(index), "smiles": smiles}
        for index, smiles in enumerate(("CCO", "CCC", "c1ccccc1", "CCN"), 1)
    ]
    _, groups = propose_groups(compounds, group_count=4)
    formulas = grouped_markush(compounds, groups)
    assert [formula["name"] for formula in formulas.formulas] == [
        "Formula (I)", "Formula (II)", "Formula (III)", "Formula (IV)"]


def test_incompatible_ring_sizes_are_not_claimed_as_reconstructed():
    compounds = [
        {"patent_id": "Compound 1", "original_id": "A", "smiles": "C1CCCCC1"},
        {"patent_id": "Compound 2", "original_id": "B", "smiles": "C1CCCCCC1"},
    ]
    with pytest.raises(ValueError, match="Compound 1"):
        grouped_markush(compounds, (StructureGroup("rings", ("Compound 1", "Compound 2")),))
