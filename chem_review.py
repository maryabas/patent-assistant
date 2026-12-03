"""Build structural review records from the supplied grouping method."""
from base64 import b64encode
from dataclasses import dataclass
from html import escape
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from chem_markush_engine import (analyse_group, automatic_groups, atom_signature,
                                 fragment_smiles_with_attachment_labels)


GROUP_REFERENCE = Path(__file__).with_name("reference") / "ism_chemist_groups.json"


@dataclass(frozen=True)
class StructureGroup:
    name: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class GroupReview:
    group: StructureGroup
    atoms: int
    bonds: int
    smarts: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    reconstructed: tuple[str, ...]
    positions: tuple[tuple[str, str], ...]
    ambiguity: int
    image: bytes


def reference_groups(compounds: list[dict[str, Any]]) -> tuple[StructureGroup, ...]:
    """An ID plus exact canonical structure identifies each reference member."""
    actual = {str(c["original_id"]): (c["patent_id"], sha256(c["smiles"].encode()).hexdigest())
              for c in compounds}
    if GROUP_REFERENCE.is_file():
        reference = json.loads(GROUP_REFERENCE.read_text(encoding="utf-8"))
        if len(actual) == len(compounds) and {key: pair[1] for key, pair in actual.items()} == reference["structure_hashes"]:
            return tuple(
                StructureGroup(group["name"], tuple(actual[key][0] for key in group["source_ids"]))
                for group in reference["groups"]
            )
    return ()


def propose_groups(compounds: list[dict[str, Any]], *, use_reference=True) -> tuple[str, tuple[StructureGroup, ...]]:
    if use_reference and (groups := reference_groups(compounds)):
        return "Материалы химиков · ISM / USP1", groups
    molecules = [Chem.MolFromSmiles(c["smiles"]) for c in compounds]
    clusters = automatic_groups(molecules)
    return "Автоматическая группировка по сходству структур", tuple(
        StructureGroup(f"Группа {number}", tuple(compounds[i]["patent_id"] for i in cluster))
        for number, cluster in enumerate(clusters, 1)
    )


def group_reconstructs(molecule, match, components) -> bool:
    """Verify the cut/assemble map, including isotope and stereochemistry."""
    core = set(match)
    if core | {idx for component in components for idx in component["atoms"]} != set(range(molecule.GetNumAtoms())):
        return False
    edges = [(outer, inner) for component in components for outer, inner, _ in component["edges"]]
    if not edges:
        return True
    cut = [molecule.GetBondBetweenAtoms(outer, inner).GetIdx() for outer, inner in edges]
    try:
        # RDKit renumbers atoms when the joined graph is assembled. Pair unique
        # labels by fragments, not by atom numbers of the original molecule.
        fragmented = Chem.FragmentOnBonds(molecule, cut)
        params = Chem.MolzipParams()
        params.label = Chem.MolzipLabel.FragmentOnBonds
        rejoined = Chem.molzip(fragmented, params)
        Chem.SanitizeMol(rejoined)
        return Chem.MolToSmiles(rejoined) == Chem.MolToSmiles(molecule)
    except (ValueError, RuntimeError):
        return False


def _draw_reference(molecule, match, atom_sites, substituent_sites):
    mol = Chem.Mol(molecule)
    rdDepictor.Compute2DCoords(mol)
    labels = {}
    for idx, label in atom_sites.items():
        labels.setdefault(match[idx], []).append(label)
    for positions, label in substituent_sites.items():
        for idx in positions:
            labels.setdefault(match[idx], []).append(label)
    for idx, notes in labels.items():
        mol.GetAtomWithIdx(idx).SetProp("atomNote", "/".join(notes))
    drawer = rdMolDraw2D.MolDraw2DCairo(960, 500)
    drawer.DrawMolecule(mol, highlightAtoms=list(match),
                        highlightAtomColors={idx: (0.72, 0.88, 0.8) for idx in match})
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def review_group(compounds: list[dict], group: StructureGroup) -> GroupReview:
    by_id = {compound["patent_id"]: compound for compound in compounds}
    chosen = [by_id[identifier] for identifier in group.members]
    mols = [Chem.MolFromSmiles(compound["smiles"]) for compound in chosen]
    core_data = analyse_group(mols, list(group.members), list(range(len(mols))))
    core = core_data["core"]
    locations = core_data["variable_labels"]
    sites = {key: f"R{i}" for i, key in enumerate(sorted(core_data["substituents"]), 1)}
    positions = tuple((label, str(index + 1)) for index, label in locations.items()) + tuple(
        (label, ", ".join(str(idx + 1) for idx in indices)) for indices, label in sites.items()
    )
    columns = ("Compound", "Source ID", *locations.values(), *sites.values())
    rows, verified = [], []
    for mol, compound, row in zip(mols, chosen, core_data["chosen"], strict=True):
        match = row["match"]
        fragments = {key: [] for key in sites}
        for component in row["components"]:
            fragments[component["sites"]].append(fragment_smiles_with_attachment_labels(mol, component, match))
        atom_values = [atom_signature(mol.GetAtomWithIdx(match[idx]))[0] for idx in locations]
        fragment_values = [" + ".join(sorted(fragments[key])) or "—" for key in sites]
        rows.append((compound["patent_id"], str(compound["original_id"]), *atom_values, *fragment_values))
        if group_reconstructs(mol, match, row["components"]):
            verified.append(compound["patent_id"])
    image = _draw_reference(mols[0], core_data["chosen"][0]["match"], locations, sites)
    return GroupReview(
        group, core.GetNumAtoms(), core.GetNumBonds(), Chem.MolToSmarts(core),
        tuple(columns), tuple(rows), tuple(verified), positions, len(core_data["ambiguities"]), image,
    )


def group_report_html(method: str, reviews, errors=()) -> str:
    """Downloadable and readable report; each observed combination stays intact."""
    sections = []
    for review in reviews:
        cols = "".join(f"<th>{escape(title)}</th>" for title in (*review.columns, "Обратная сборка"))
        lines = []
        verified = set(review.reconstructed)
        for row in review.rows:
            cells = (*row, "Совпала" if row[0] in verified else "Проверить")
            lines.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
        positions = ", ".join(f"{escape(label)} → {escape(index)}" for label, index in review.positions)
        picture = b64encode(review.image).decode("ascii")
        sections.append(f"""
<section>
<h2>{escape(review.group.name)} · {len(review.rows)} соединений</h2>
<p>Каркас: {review.atoms} атомов, {review.bonds} связей.
Обратная сборка совпала для {len(verified)} из {len(review.rows)}.
Несколько соответствий каркасу: {review.ambiguity}.</p>
<figure><img alt="Представитель группы с отмеченными позициями" src="data:image/png;base64,{picture}">
<figcaption>Первая молекула группы. Подсветка показывает соответствие общему каркасу.</figcaption></figure>
<p>Номера позиций в каркасе: {positions or "переменные позиции не выделены"}.</p>
<div class="wide"><table><thead><tr>{cols}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>
<details><summary>SMARTS каркаса</summary><code>{escape(review.smarts)}</code></details>
</section>
""")
    issues = "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in errors) + "</ul>" if errors else ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Проверка структурных групп</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f3ec;color:#17332b;font:16px/1.5 system-ui,sans-serif}}
main{{margin:2rem auto;max-width:1180px;padding:0 1rem}}
section{{margin:1rem 0;background:#fff;border:1px solid #d6e4d8;border-radius:12px;padding:1.3rem}}
h1,h2{{line-height:1.15}}h2{{margin:0 0 .7rem}}.wide{{overflow:auto}}figure{{margin:0}}
img{{width:min(100%,660px);display:block}}figcaption{{color:#415e51;font-size:.88rem}}
table{{border-collapse:collapse;min-width:100%}}td,th{{text-align:left;padding:.4rem;border-bottom:1px solid #d6e4d8}}
th{{background:#eaf1e9}}code{{overflow-wrap:anywhere}}details{{margin-top:1rem}}
@media print{{section{{break-before:page;border:none}}}}
</style></head><body><main>
<h1>Проверка структурных групп</h1><p>{escape(method)}</p>
<p>X обозначает переменный атом внутри каркаса. R обозначает внешний фрагмент.
Каждая строка представляет одно исходное соединение. Тире означает, что в этой позиции нет отдельного внешнего фрагмента.
Новые комбинации и данные об активности из этой таблицы не выводятся.</p>
<p>Обратная сборка проверяет выбранное разбиение каждой исходной молекулы. Химическое обоснование формулы
и её использование в Claims требуют отдельной проверки.</p>
{issues}{"".join(sections)}</main></body></html>"""


def _fixed_scaffolds(molecules, names):
    """Use complete, connected rings from the fixed portion of a group scaffold."""
    data = analyse_group(molecules, names, list(range(len(molecules))))
    mol = molecules[0]
    match = data["chosen"][0]["match"]
    fixed = set(match) - {match[index] for index in data["variable_positions"]}
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    while partial := [ring for ring in rings if fixed & ring and not ring <= fixed]:
        fixed.difference_update(*partial)

    parts = []
    remaining = set(fixed)
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        region, frontier = {start}, [start]
        while frontier:
            atom = mol.GetAtomWithIdx(frontier.pop())
            adjacent = {neighbor.GetIdx() for neighbor in atom.GetNeighbors()} & remaining
            frontier.extend(adjacent)
            region.update(adjacent)
            remaining.difference_update(adjacent)
        if len(region) >= 3:
            parts.append(sorted(region))
    return [
        Chem.MolFragmentToSmiles(mol, atomsToUse=indices)
        for indices in sorted(parts, key=lambda group: (-len(group), group))
    ]


def group_markush(compounds, core_smarts=""):
    """Build claim-compatible evidence for a group only if all members are covered."""
    from patent_markush import analyse_markush

    try:
        initial = analyse_markush(compounds, core_smarts)
    except (ValueError, RuntimeError):
        if core_smarts.strip():
            raise
    else:
        if len(initial.rows) == len(compounds):
            return initial, False
    if not core_smarts.strip() and len(compounds) >= 2:
        molecules = [Chem.MolFromSmiles(compound["smiles"]) for compound in compounds]
        names = [compound["patent_id"] for compound in compounds]
        for query in _fixed_scaffolds(molecules, names):
            try:
                fallback = analyse_markush(compounds, query)
            except (ValueError, RuntimeError):
                continue
            if len(fallback.rows) == len(compounds):
                return fallback, True
    raise ValueError("Каркас охватывает не все структуры выбранной группы. Уточните SMARTS.")


@dataclass(frozen=True)
class GroupedMarkush:
    formulas: tuple[dict, ...]
    formula_images: tuple[bytes, ...]

    def model_data(self, variant: str) -> dict:
        if variant != "narrow":
            raise ValueError("Для групповых формул доступны только наблюдавшиеся сочетания.")
        covered = list(dict.fromkeys(row[0] for formula in self.formulas for row in formula["rows"]))
        return {
            "formulas": self.formulas, "scope": variant, "covered_compounds": covered,
            "source_coverage": [len(covered), len(covered)],
            "observed_combination_count": sum(len({row[1:] for row in formula["rows"]})
                                              for formula in self.formulas),
        }


def _assemble(scaffold, molecule, match, variable_atoms, groups):
    structure = Chem.RWMol(scaffold)
    for index in variable_atoms:
        structure.ReplaceAtom(index, molecule.GetAtomWithIdx(match[index]))
    for smiles in chain.from_iterable(groups):
        fragment = Chem.MolFromSmiles(smiles, sanitize=False)
        if fragment is None:
            raise ValueError(f"Фрагмент {smiles} не удалось прочитать.")
        offset = structure.GetNumAtoms()
        structure.InsertMol(fragment)
        dummies = []
        for atom in fragment.GetAtoms():
            if atom.GetAtomicNum() == 0:
                bond = atom.GetBonds()[0]
                structure.AddBond(atom.GetAtomMapNum() - 1,
                                  offset + bond.GetOtherAtomIdx(atom.GetIdx()), bond.GetBondType())
                dummies.append(offset + atom.GetIdx())
        for index in reversed(dummies):
            structure.RemoveAtom(index)
    result = structure.GetMol()
    Chem.SanitizeMol(result)
    return Chem.MolToSmiles(result)


def _draw_formula(scaffold, variable_atoms, sites):
    diagram = Chem.RWMol(scaffold)
    for index, label in variable_atoms.items():
        diagram.GetAtomWithIdx(index).SetProp("atomLabel", f"{label[0]}<sub>{label[1:]}</sub>")
    for indices, label in sites.items():
        for index in indices:
            attachment = diagram.AddAtom(Chem.Atom(0))
            diagram.GetAtomWithIdx(attachment).SetProp("atomLabel", f"{label[0]}<sub>{label[1:]}</sub>:{index + 1}")
            diagram.AddBond(index, attachment, Chem.BondType.UNSPECIFIED)
    diagram.UpdatePropertyCache(strict=False)
    rdDepictor.Compute2DCoords(diagram)
    drawer = rdMolDraw2D.MolDraw2DCairo(960, 400)
    drawer.drawOptions().useBWAtomPalette()
    drawer.drawOptions().prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(diagram)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def grouped_markush(compounds, groups, selected_group=None):
    """Build the numbered X/R formulas and verify each assignment against the SDF."""
    by_id = {compound["patent_id"]: compound for compound in compounds}
    formulas, images = [], []
    for group, number in zip(groups, ("I", "II", "III"), strict=True):
        if selected_group is not None and group.name != selected_group:
            continue
        if any(identifier not in by_id for identifier in group.members):
            raise ValueError(f"{group.name}: отсутствует проверенная структура.")
        molecules = [Chem.MolFromSmiles(by_id[identifier]["smiles"]) for identifier in group.members]
        data = analyse_group(molecules, list(group.members), list(range(len(molecules))))
        variable_atoms = data["variable_labels"]
        sites = {key: f"R{i}" for i, key in enumerate(sorted(data["substituents"]), 1)}
        first = molecules[0]
        first_match = data["chosen"][0]["match"]
        scaffold = Chem.RWMol()
        for index in first_match:
            scaffold.AddAtom(Chem.Atom(first.GetAtomWithIdx(index)))
        for bond in data["core"].GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            actual = first.GetBondBetweenAtoms(first_match[a], first_match[b])
            scaffold.AddBond(a, b, actual.GetBondType())
            scaffold.GetBondBetweenAtoms(a, b).SetIsAromatic(actual.GetIsAromatic())
        rows = []
        for identifier, molecule, mapping in zip(group.members, molecules, data["chosen"], strict=True):
            match = mapping["match"]
            fragments = {key: [] for key in sites}
            for component in mapping["components"]:
                fragments[component["sites"]].append(fragment_smiles_with_attachment_labels(molecule, component, match))
            if _assemble(scaffold, molecule, match, variable_atoms, fragments.values()) != Chem.MolToSmiles(molecule):
                raise ValueError(f"{group.name}: обратная сборка {identifier} не совпала с SDF.")
            values = []
            for index in variable_atoms:
                symbol, aromatic, charge, hydrogens, _ = atom_signature(molecule.GetAtomWithIdx(match[index]))
                charge_label = f", charge {charge:+d}" if charge else ""
                values.append(f"{'aromatic ' if aromatic else ''}{symbol} ({hydrogens} H{charge_label})")
            rows.append((identifier, *values, *(" + ".join(sorted(items)) or "absent" for items in fragments.values())))
        formulas.append({
            "name": f"Formula ({number})", "positions": (*variable_atoms.values(), *sites.values()),
            "attachments": {label: tuple(index + 1 for index in indices) for indices, label in sites.items()},
            "rows": tuple(rows),
        })
        images.append(_draw_formula(scaffold, variable_atoms, sites))
    if not formulas:
        raise ValueError("Выбранная структурная группа отсутствует.")
    return GroupedMarkush(tuple(formulas), tuple(images))
