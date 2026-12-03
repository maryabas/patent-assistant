"""Headless scaffold analysis adapted from the chemists' supplied Markush generator."""

from collections import Counter, defaultdict

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFMCS, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

MCS_TIMEOUT = 30
MCS_MAX_MATCHES = 512
MORGAN_RADIUS = 2
MORGAN_FP_SIZE = 2048
CLUSTER_DISTANCE_THRESHOLD = 0.35



def automatic_groups(molecules, threshold=CLUSTER_DISTANCE_THRESHOLD):
    """Morgan fingerprints + Butina clustering; returns index lists."""
    if len(molecules) == 1:
        return [[0]]

    fp_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_FP_SIZE
    )
    fps = [fp_generator.GetFingerprint(mol) for mol in molecules]

    distances = []
    for i in range(1, len(fps)):
        for j in range(i):
            distances.append(1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))

    clusters = Butina.ClusterData(
        distances, len(fps), float(threshold), isDistData=True, reordering=True
    )
    groups = [sorted(list(cluster)) for cluster in clusters]
    groups.sort(key=lambda g: min(g))
    return groups


def find_group_mcs(molecules):
    """Find a common scaffold, allowing variable elements but preserving bond order."""
    if len(molecules) == 1:
        return Chem.Mol(molecules[0]), None

    params = rdFMCS.MCSParameters()
    params.Timeout = MCS_TIMEOUT
    params.AtomCompareParameters.MatchValences = False
    params.AtomCompareParameters.RingMatchesRingOnly = True
    # CompleteRingsOnly=False is intentional: requiring every ring to match
    # as a complete unit can make MCS search explode for bridged/polycyclic
    # scaffolds. Ring atoms are still matched only to ring atoms.
    params.AtomCompareParameters.CompleteRingsOnly = False
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = False
    # AtomCompare.Any allows heteroatom alternatives (e.g. C/N/O) to remain
    # in the common scaffold. They are not printed as [C,N]: below they are
    # rendered explicitly as X1, X2, ... with an element-options table.
    # Bond order remains strict so single/double/aromatic bonds are not merged.
    params.AtomTyper = rdFMCS.AtomCompare.CompareAny
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact

    result = rdFMCS.FindMCS(molecules, params)
    if result.canceled:
        raise RuntimeError("Поиск MCS превысил лимит {} секунд.".format(MCS_TIMEOUT))
    if result.numAtoms < 3:
        raise ValueError("Общий скелет содержит менее 3 атомов; группа слишком неоднородна.")
    core = Chem.MolFromSmarts(result.smartsString)
    if core is None:
        raise ValueError("RDKit не смог преобразовать MCS в SMARTS.")
    return core, result


def get_matches(mol, core):
    # Never assume identity mapping just because atom/bond counts are equal:
    # regioisomers can have identical counts but different atom ordering.
    matches = mol.GetSubstructMatches(core, uniquify=False, maxMatches=MCS_MAX_MATCHES)
    if not matches:
        raise ValueError("Для одной из молекул не найдено соответствие общему скелету.")
    return matches


def external_components_and_sites(mol, match):
    """Return external connected components with MCS attachment positions."""
    core_set = set(match)
    outside = set(range(mol.GetNumAtoms())) - core_set
    unseen = set(outside)
    components = []
    while unseen:
        start = unseen.pop()
        comp = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for nbr in mol.GetAtomWithIdx(current).GetNeighbors():
                ni = nbr.GetIdx()
                if ni in unseen:
                    unseen.remove(ni)
                    comp.add(ni)
                    stack.append(ni)
        edges = []
        sites = set()
        for ext_idx in comp:
            atom = mol.GetAtomWithIdx(ext_idx)
            for bond in atom.GetBonds():
                other = bond.GetOtherAtomIdx(ext_idx)
                if other in core_set:
                    core_pos = match.index(other)
                    sites.add(core_pos)
                    edges.append((ext_idx, other, bond.GetBondType()))
        if edges:
            components.append({"atoms": comp, "edges": edges, "sites": tuple(sorted(sites))})
    return components


def atom_signature(atom):
    """Chemical atom descriptor used to align mappings and detect variable atoms."""
    try:
        total_h = int(atom.GetTotalNumHs(includeNeighbors=True))
    except Exception:
        total_h = int(atom.GetTotalNumHs())
    try:
        valence = int(atom.GetTotalValence())
    except Exception:
        valence = -1
    return (atom.GetSymbol(), bool(atom.GetIsAromatic()), int(atom.GetFormalCharge()), total_h, valence)


def format_atom_signature(signature):
    symbol, aromatic, charge, hydrogens, valence = signature
    return "{}{}; H{}; charge {}; valence {}".format(
        symbol, "(aromatic)" if aromatic else "", hydrogens, charge, valence
    )


def choose_consistent_matches(molecules, core):
    """Greedy symmetry handling: prefer mappings that reuse earlier attachment-site patterns."""
    chosen = []
    site_frequency = Counter()
    ambiguities = []
    reference_symbols = None
    for mi, mol in enumerate(molecules):
        matches = get_matches(mol, core)
        candidates = []
        for match in matches:
            comps = external_components_and_sites(mol, match)
            sites = tuple(sorted(c["sites"] for c in comps))
            site_score = sum(site_frequency[s] for s in sites)
            signatures = tuple(atom_signature(mol.GetAtomWithIdx(int(atom_idx))) for atom_idx in match)
            # Align symmetric matches to the representative by maximizing full
            # atom-property agreement, not merely element identity.
            atom_score = 0 if reference_symbols is None else sum(
                1 for a, b in zip(signatures, reference_symbols) if a == b
            )
            candidates.append((atom_score, site_score, -len(sites), tuple(match), comps, signatures))
        candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        best = candidates[0]
        if reference_symbols is None:
            reference_symbols = best[5]
        chosen.append({"match": best[3], "components": best[4]})
        site_frequency.update(c["sites"] for c in best[4])
        if len(matches) > 1:
            ambiguities.append((mi + 1, len(matches)))
    return chosen, ambiguities


def fragment_smiles_with_attachment_labels(mol, component, match):
    """Create a fragment SMILES retaining dummy attachment atoms and core positions."""
    rw = Chem.RWMol(mol)
    original_component = set(component["atoms"])
    dummy_indices = []
    for ext_idx, core_idx, bond_type in component["edges"]:
        dummy = Chem.Atom(0)
        # Atom-map number identifies the corresponding atom in the MCS query (1-based).
        dummy.SetAtomMapNum(match.index(core_idx) + 1)
        dummy_idx = rw.AddAtom(dummy)
        rw.AddBond(int(ext_idx), int(dummy_idx), bond_type)
        dummy_indices.append(dummy_idx)
    keep = original_component.union(dummy_indices)
    remove = [idx for idx in range(rw.GetNumAtoms()) if idx not in keep]
    for idx in sorted(remove, reverse=True):
        rw.RemoveAtom(idx)
    frag = rw.GetMol()
    try:
        Chem.SanitizeMol(frag)
    except Exception:
        pass
    try:
        return Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
    except Exception:
        return "[SMILES_unavailable]"


def analyse_group(molecules, names, group_members):
    group_mols = [molecules[i] for i in group_members]
    group_names = [names[i] for i in group_members]
    core, mcs_result = find_group_mcs(group_mols)
    chosen, ambiguities = choose_consistent_matches(group_mols, core)

    substituents = defaultdict(lambda: defaultdict(list))
    molecule_components = []
    for local_idx, item in enumerate(chosen):
        mol = group_mols[local_idx]
        comps_for_mol = []
        for comp in item["components"]:
            site = comp["sites"]
            smi = fragment_smiles_with_attachment_labels(mol, comp, item["match"])
            substituents[site][smi].append(group_members[local_idx])
            comps_for_mol.append((site, comp))
        molecule_components.append(comps_for_mol)

    # Identify variable-element positions from the MCS query and the selected
    # molecule-to-core mappings.
    variable_positions = {}
    for atom in core.GetAtoms():
        variable_positions[atom.GetIdx()] = set()
    for local_idx, item in enumerate(chosen):
        mol = group_mols[local_idx]
        for core_idx in variable_positions:
            atom_idx = item["match"][core_idx]
            variable_positions[core_idx].add(atom_signature(mol.GetAtomWithIdx(atom_idx)))

    variable_positions = {
        core_idx: symbols for core_idx, symbols in variable_positions.items()
        if len({signature[0] for signature in symbols}) > 1
    }
    variable_labels = {
        core_idx: "X{}".format(i + 1)
        for i, core_idx in enumerate(sorted(variable_positions))
    }

    return {
        "molecules": group_mols,
        "names": group_names,
        "core": core,
        "mcs_result": mcs_result,
        "chosen": chosen,
        "substituents": dict(substituents),
        "variable_positions": variable_positions,
        "variable_labels": variable_labels,
        "molecule_components": molecule_components,
        "ambiguities": ambiguities,
        "group_members": group_members,
    }
