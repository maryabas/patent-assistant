"""Headless scaffold analysis adapted from the chemists' supplied Markush generator."""

from collections import Counter, defaultdict
from time import perf_counter

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFMCS, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

MCS_TIMEOUT = 30
MCS_MAX_MATCHES = 512
MORGAN_RADIUS = 2
MORGAN_FP_SIZE = 2048
CLUSTER_DISTANCE_THRESHOLD = 0.35



def automatic_groups(molecules, threshold=CLUSTER_DISTANCE_THRESHOLD, *, distances=None):
    """Morgan fingerprints + Butina clustering; returns index lists."""
    if len(molecules) == 1:
        return [[0]]

    if distances is None:
        fp_generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=MORGAN_RADIUS, fpSize=MORGAN_FP_SIZE
        )
        fps = [fp_generator.GetFingerprint(mol) for mol in molecules]
        distances = [1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                     for i in range(1, len(fps)) for j in range(i)]
    if len(distances) != len(molecules) * (len(molecules) - 1) // 2:
        raise ValueError("Tanimoto distance matrix has the wrong size.")

    clusters = Butina.ClusterData(
        distances, len(molecules), float(threshold), isDistData=True, reordering=True
    )
    groups = [sorted(list(cluster)) for cluster in clusters]
    groups.sort(key=lambda g: min(g))
    return groups


def groups_with_exact_count(molecules, n_groups, *, distance_triangle=None):
    """Deterministic average-linkage clustering to a requested group count."""
    n = len(molecules)
    if not isinstance(n_groups, int) or isinstance(n_groups, bool) or not 1 <= n_groups <= n:
        raise ValueError(f"The group count must be an integer between 1 and {n}.")
    if n_groups == n:
        return [[index] for index in range(n)]
    if n_groups == 1:
        return [list(range(n))]

    if distance_triangle is None:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_FP_SIZE)
        fps = [generator.GetFingerprint(mol) for mol in molecules]
        distance_triangle = [1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                             for i in range(1, n) for j in range(i)]
    if len(distance_triangle) != n * (n - 1) // 2:
        raise ValueError("Tanimoto distance matrix has the wrong size.")
    distances = {(j, i): distance_triangle[i * (i - 1) // 2 + j]
                 for i in range(1, n) for j in range(i)}
    clusters = [[index] for index in range(n)]
    while len(clusters) > n_groups:
        pair = min(
            ((i, j) for i in range(len(clusters)) for j in range(i + 1, len(clusters))),
            key=lambda ij: (
                sum(distances[(min(a, b), max(a, b))]
                    for a in clusters[ij[0]] for b in clusters[ij[1]])
                / (len(clusters[ij[0]]) * len(clusters[ij[1]])),
                clusters[ij[0]][0], clusters[ij[1]][0],
            ),
        )
        i, j = pair
        merged = sorted(clusters[i] + clusters[j])
        clusters = [group for k, group in enumerate(clusters) if k not in pair]
        clusters.append(merged)
        clusters.sort(key=lambda group: group[0])
    return clusters


def find_group_mcs(molecules, *, timeout=MCS_TIMEOUT):
    """Find a common scaffold, allowing variable elements but preserving bond order."""
    if len(molecules) == 1:
        return Chem.Mol(molecules[0]), None

    params = rdFMCS.MCSParameters()
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= 600:
        raise ValueError("MCS timeout must be an integer from 1 to 600 seconds.")
    params.Timeout = timeout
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
        raise TimeoutError("Поиск MCS превысил лимит {} секунд; каркас не подтверждён.".format(timeout))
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
        start = min(unseen)
        unseen.remove(start)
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
        for ext_idx in sorted(comp):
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


def detect_variable_terminal_carbon_positions(molecules, chosen):
    """Find complete, variable alkyl branches absorbed into an Any-atom MCS."""
    if not molecules:
        return set()
    candidates = set()
    core_size = len(chosen[0]["match"])
    for core_pos in range(core_size):
        fragments = []
        for mol, item in zip(molecules, chosen, strict=True):
            match = item["match"]
            root = match[core_pos]
            atom = mol.GetAtomWithIdx(root)
            core_set = set(match)
            core_neighbors = sorted(n.GetIdx() for n in atom.GetNeighbors() if n.GetIdx() in core_set)
            if (atom.GetAtomicNum() != 6 or atom.IsInRing() or atom.GetFormalCharge()
                    or len(core_neighbors) != 1):
                break
            neighbor = core_neighbors[0]
            if mol.GetBondBetweenAtoms(root, neighbor).GetBondType() != Chem.BondType.SINGLE:
                break
            retained = tuple(index for pos, index in enumerate(match) if pos != core_pos)
            component = next((part for part in external_components_and_sites(mol, retained)
                              if root in part["atoms"]), None)
            if component is None or len(component["edges"]) != 1 or component["edges"][0][1] != neighbor:
                break
            if any(mol.GetAtomWithIdx(index).GetAtomicNum() != 6
                   or mol.GetAtomWithIdx(index).IsInRing()
                   for index in component["atoms"]):
                break
            if any(bond.GetBondType() != Chem.BondType.SINGLE
                   for index in component["atoms"]
                   for bond in mol.GetAtomWithIdx(index).GetBonds()
                   if bond.GetOtherAtomIdx(index) in component["atoms"]):
                break
            fragments.append(fragment_smiles_with_attachment_labels(mol, component, retained))
        if len(fragments) == len(molecules) and len(set(fragments)) > 1:
            candidates.add(core_pos)
    return candidates


def _connected_core_after_removal(core, removed):
    remaining = [index for index in range(core.GetNumAtoms()) if index not in removed]
    if len(remaining) < 3:
        return False
    rw = Chem.RWMol(core)
    for index in sorted(removed, reverse=True):
        rw.RemoveAtom(index)
    return len(Chem.GetMolFrags(rw.GetMol())) == 1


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


def choose_consistent_matches(molecules, core, *, timings=None):
    """Greedy symmetry handling: prefer mappings that reuse earlier attachment-site patterns."""
    chosen = []
    site_frequency = Counter()
    ambiguities = []
    reference_symbols = None
    for mi, mol in enumerate(molecules):
        started = perf_counter()
        matches = get_matches(mol, core)
        if timings is not None:
            timings["scaffold_matching_s"] = timings.get("scaffold_matching_s", 0.0) + perf_counter() - started
        started = perf_counter()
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
        if timings is not None:
            timings["symmetry_selection_s"] = timings.get("symmetry_selection_s", 0.0) + perf_counter() - started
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


def scaffold_from_match(molecule, core, match, *, kekule=False):
    """Use MCS positions as atom indices, with source bonds and stereochemistry."""
    source = Chem.Mol(molecule)
    if kekule:
        # Kekulize the intact source first; an extracted partial aromatic ring
        # may not itself have a valid Kekule assignment.
        Chem.Kekulize(source, clearAromaticFlags=True)
    scaffold = Chem.RWMol()
    for source_index in match:
        scaffold.AddAtom(Chem.Atom(source.GetAtomWithIdx(source_index)))
    for bond in core.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        actual = source.GetBondBetweenAtoms(match[begin], match[end])
        if actual is None:
            raise ValueError("An MCS bond is absent from the source molecule.")
        scaffold.AddBond(begin, end, actual.GetBondType())
        scaffold.GetBondBetweenAtoms(begin, end).SetIsAromatic(actual.GetIsAromatic())
    return scaffold.GetMol()


def assemble_from_labeled_fragments(scaffold, molecule, match, variable_atoms, groups):
    """Rebuild a molecule using 1-based MCS attachment labels and verify it."""
    structure = Chem.RWMol(scaffold)
    for position in variable_atoms:
        structure.ReplaceAtom(position, Chem.Atom(molecule.GetAtomWithIdx(match[position])))
    for fragments in groups:
        for smiles in fragments:
            fragment = Chem.MolFromSmiles(smiles, sanitize=False)
            if fragment is None:
                raise ValueError(f"Invalid substituent fragment: {smiles}")
            offset = structure.GetNumAtoms()
            structure.InsertMol(fragment)
            dummies = []
            for atom in fragment.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                position = atom.GetAtomMapNum() - 1
                if atom.GetDegree() != 1 or not 0 <= position < len(match):
                    raise ValueError("Invalid substituent attachment index.")
                bond = atom.GetBonds()[0]
                structure.AddBond(position, offset + bond.GetOtherAtomIdx(atom.GetIdx()), bond.GetBondType())
                dummies.append(offset + atom.GetIdx())
            if not dummies:
                raise ValueError("A substituent has no attachment index.")
            for index in sorted(dummies, reverse=True):
                structure.RemoveAtom(index)
    result = structure.GetMol()
    Chem.SanitizeMol(result)
    return Chem.MolToSmiles(result, isomericSmiles=True)


def describe_substituent_fragment(smiles):
    """Describe a verified R fragment without inventing a systematic name."""
    fragment = Chem.MolFromSmiles(smiles)
    if fragment is None:
        return "unclassified substituent (manual review required)"
    dummies = [atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 1 or dummies[0].GetDegree() != 1:
        return "complex substituent (multiple attachment points; manual review required)"
    dummy = dummies[0]
    neighbor = dummy.GetNeighbors()[0]
    bond = fragment.GetBondBetweenAtoms(dummy.GetIdx(), neighbor.GetIdx())
    real = [atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() != 0]
    if (bond.GetBondType() == Chem.BondType.SINGLE
            and all(atom.GetAtomicNum() == 6 and not atom.IsInRing() for atom in real)
            and all(edge.GetBondType() == Chem.BondType.SINGLE for edge in fragment.GetBonds())):
        if len(real) == 1:
            return "methyl (–CH3)"
        if len(real) == 2:
            return "ethyl (–CH2CH3)"
        if len(real) == 3:
            carbon_neighbors = sum(adjacent.GetAtomicNum() == 6 for adjacent in neighbor.GetNeighbors())
            return ("isopropyl [propan-2-yl] (–CH(CH3)2)" if carbon_neighbors == 2
                    else "n-propyl (–CH2CH2CH3)")
    if len(real) == 1:
        symbol = neighbor.GetSymbol()
        if bond.GetBondType() == Chem.BondType.DOUBLE and symbol in {"O", "S"}:
            return "oxo (=O)" if symbol == "O" else "thioxo (=S)"
        if bond.GetBondType() == Chem.BondType.SINGLE:
            if symbol in {"F", "Cl", "Br", "I"}:
                return symbol + " substituent"
            if symbol == "O" and neighbor.GetTotalNumHs() == 1:
                return "hydroxy (–OH)"
            if symbol == "N" and neighbor.GetTotalNumHs() == 2:
                return "amino (–NH2)"
    counts = Counter(atom.GetSymbol() for atom in real)
    formula = "".join(element + (str(count) if count > 1 else "")
                      for element, count in sorted(counts.items())) or "unknown composition"
    topology = "ring-containing" if any(atom.IsInRing() for atom in real) else "acyclic"
    return f"{topology} fragment ({formula}; verify structure and attachment)"


def substituent_definition_entries(analysis):
    """List observed R alternatives and their source molecules."""
    names = dict(zip(analysis["group_members"], analysis["names"], strict=True))
    entries = []
    for site, label in analysis["substituent_labels"].items():
        descriptions = defaultdict(list)
        for fragment, members in analysis["substituents"][site].items():
            for member in members:
                descriptions[describe_substituent_fragment(fragment)].append(names[member])
        alternatives = [f"{description} ({', '.join(dict.fromkeys(members))})"
                        for description, members in descriptions.items()]
        entries.append(f"{label} = {'; '.join(alternatives)}")
    return tuple(entries)


def analyse_group(molecules, names, group_members, *, mcs_timeout=MCS_TIMEOUT, timings=None):
    if not group_members:
        raise ValueError("A Markush group must contain at least one molecule.")
    group_mols = [molecules[i] for i in group_members]
    group_names = [names[i] for i in group_members]
    started = perf_counter()
    core, mcs_result = find_group_mcs(group_mols, timeout=mcs_timeout)
    if timings is not None:
        timings["mcs_s"] = perf_counter() - started
    chosen, ambiguities = choose_consistent_matches(group_mols, core, timings=timings)

    # Keep an alkyl branch whole when the MCS contains only its common first
    # carbon. The retained match, rather than original atom indices, defines
    # every attachment map number after removal.
    started = perf_counter()
    promoted = set()
    for position in sorted(detect_variable_terminal_carbon_positions(group_mols, chosen)):
        if _connected_core_after_removal(core, promoted | {position}):
            promoted.add(position)
    if promoted:
        retained_positions = [index for index in range(core.GetNumAtoms()) if index not in promoted]
        reduced = Chem.RWMol(core)
        for index in sorted(promoted, reverse=True):
            reduced.RemoveAtom(index)
        core = reduced.GetMol()
        chosen = [
            {"match": tuple(item["match"][index] for index in retained_positions),
             "components": external_components_and_sites(
                 mol, tuple(item["match"][index] for index in retained_positions))}
            for mol, item in zip(group_mols, chosen, strict=True)
        ]
    if timings is not None:
        timings["alkyl_promotion_s"] = perf_counter() - started

    started = perf_counter()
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
    if timings is not None:
        timings["r_extraction_s"] = perf_counter() - started

    # Identify variable-element positions from the MCS query and the selected
    # molecule-to-core mappings.
    started = perf_counter()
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
    if timings is not None:
        timings["x_detection_s"] = perf_counter() - started
    started = perf_counter()
    substituent_labels = {
        site: "R{}".format(i + 1)
        for i, site in enumerate(sorted(substituents))
    }
    observed_assignments = []
    for local_idx, item in enumerate(chosen):
        mol = group_mols[local_idx]
        assignment = {label: mol.GetAtomWithIdx(item["match"][position]).GetSymbol()
                      for position, label in variable_labels.items()}
        fragments = defaultdict(list)
        for site, component in molecule_components[local_idx]:
            fragments[site].append(fragment_smiles_with_attachment_labels(
                mol, component, item["match"]))
        assignment.update({label: tuple(sorted(fragments.get(site, ())))
                           for site, label in substituent_labels.items()})
        observed_assignments.append((group_names[local_idx], assignment))
    if timings is not None:
        timings["observations_s"] = perf_counter() - started

    return {
        "molecules": group_mols,
        "names": group_names,
        "core": core,
        "mcs_result": mcs_result,
        "chosen": chosen,
        "substituents": dict(substituents),
        "variable_positions": variable_positions,
        "variable_labels": variable_labels,
        "substituent_labels": substituent_labels,
        "observed_assignments": tuple(observed_assignments),
        "molecule_components": molecule_components,
        "ambiguities": ambiguities,
        "promoted_alkyl_positions": tuple(sorted(promoted)),
        "group_members": group_members,
    }
