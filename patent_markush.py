from collections import defaultdict
from dataclasses import dataclass
from math import prod
import re

from rdkit import Chem, rdBase
from rdkit.Chem import rdFMCS, rdRGroupDecomposition


@dataclass(frozen=True)
class MarkushReport:
    core_smarts: str
    core_smiles: str
    positions: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    excluded: tuple[tuple[str, str], ...]
    combinations: tuple[tuple[str, ...], ...]
    allowed_groups: tuple[tuple[str, ...], ...]
    formal_count: int | None

    @property
    def total(self) -> int:
        return len(self.rows) + len(self.excluded)

    def subfamilies(self, limit: int = 4) -> list[dict]:
        """Find proper subsets sharing one observed substituent assignment."""
        subsets = {}
        for index, position in enumerate(self.positions, start=2):
            by_group = defaultdict(list)
            for row in self.rows:
                by_group[row[index]].append(row[0])
            for group, compounds in by_group.items():
                if 2 <= len(compounds) < len(self.rows):
                    subsets.setdefault(tuple(compounds), (position, group))
        ranked = sorted(subsets, key=len, reverse=True)
        return [{"position": subsets[ids][0], "group": subsets[ids][1],
                 "compounds": list(ids)} for ids in ranked[:limit]]

    def model_data(self, variant: str) -> dict:
        """Supply the selected scope and source associations without expanding the series."""
        if variant not in {"narrow", "expanded"}:
            raise ValueError("Выберите вариант формулы.")
        if variant == "expanded" and self.formal_count is None:
            raise ValueError("Позиции связаны. Выберите узкий вариант или уточните каркас.")
        groups = dict(zip(self.positions, self.allowed_groups, strict=True))
        observed = [dict(zip(self.positions, item, strict=True)) for item in self.combinations]
        return {
            "formula": "Formula (I)",
            "core_smiles_with_numbered_attachment_atoms": self.core_smiles,
            "scope": variant,
            "allowed_groups_per_position": groups,
            "observed_combinations": observed,
            "scope_rule": (
                "Only the complete combinations listed in observed_combinations are allowed."
                if variant == "narrow" else
                "Each position can independently use its listed values. Combinations outside "
                "observed_combinations are formal possibilities with no source example."
            ),
            "source_coverage": [len(self.rows), self.total],
            "covered_compounds": [row[0] for row in self.rows],
            "excluded_compounds": [item[0] for item in self.excluded],
            "observed_combination_count": len(self.combinations),
            "structural_subfamilies": self.subfamilies(),
            "scope_combination_count": len(self.combinations) if variant == "narrow" else self.formal_count,
        }


@dataclass(frozen=True)
class FixedStructureReport:
    """Verified scope for a single record, with no variable positions."""

    patent_id: str
    core_smiles: str

    def model_data(self, variant: str) -> dict:
        if variant != "narrow":
            raise ValueError("Для отдельной структуры доступен только подтверждённый охват.")
        return {
            "formula": "Formula (I)", "single_structure": self.patent_id,
            "core_smiles_with_numbered_attachment_atoms": self.core_smiles, "scope": variant,
            "covered_compounds": [self.patent_id],
        }


def _propose_core(molecules) -> str:
    params = rdFMCS.MCSParameters()
    params.Timeout = 6
    params.AtomCompareParameters.RingMatchesRingOnly = True
    params.AtomCompareParameters.CompleteRingsOnly = True
    params.AtomCompareParameters.MatchChiralTag = True
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = True
    result = rdFMCS.FindMCS(molecules, params)
    if result.canceled or not result.smartsString:
        raise ValueError("За отведённое время общий каркас не найден. Введите проверенный SMARTS.")
    return result.smartsString


def _reconstruct(row, expected) -> bool:
    try:
        combined = Chem.molzip(row)
        Chem.SanitizeMol(combined)
        return Chem.MolToSmiles(Chem.RemoveHs(combined)) == Chem.MolToSmiles(expected)
    except (ValueError, RuntimeError):
        return False


def _single_attachment(fragment, position: str) -> bool:
    atoms = [atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0]
    return len(atoms) == 1 and atoms[0].GetAtomMapNum() == int(position[1:]) and atoms[0].GetDegree() == 1


def analyse_markush(compounds: list[dict], core_smarts: str = "") -> MarkushReport:
    """Evaluate a scaffold by R-group decomposition and exact source reconstruction."""
    if len(compounds) < 2:
        raise ValueError("Для проверки формулы загрузите хотя бы две структуры.")
    excluded = {}
    groups = defaultdict(list)
    with rdBase.BlockLogs():
        molecules = [Chem.MolFromSmiles(compound["smiles"]) for compound in compounds]
        if any(molecule is None for molecule in molecules):
            raise ValueError("Некоторые записи содержат некорректный SMILES.")
        core_smarts = core_smarts.strip() or _propose_core(molecules)
        core = Chem.MolFromSmarts(core_smarts)
        if core is None or not core.GetNumBonds():
            raise ValueError("Некорректный SMARTS-каркас. Введите проверенную структуру с хотя бы одной связью.")
        options = rdRGroupDecomposition.RGroupDecompositionParameters()
        options.timeout = 6
        options.removeAllHydrogenRGroups = False
        options.removeAllHydrogenRGroupsAndLabels = False
        options.removeHydrogensPostMatch = False
        try:
            rows, unmatched = rdRGroupDecomposition.RGroupDecompose([core], molecules, options=options)
        except (ValueError, RuntimeError):
            raise ValueError("Не удалось разложить структуры по каркасу. Уточните SMARTS.") from None
        unmatched = set(unmatched)
        for index in unmatched:
            excluded[index] = "Каркас не найден"
        matched = (i for i in range(len(molecules)) if i not in unmatched)
        for index, row in zip(matched, rows, strict=True):
            positions = tuple(sorted((key for key in row if re.fullmatch(r"R\d+", key)),
                                     key=lambda key: int(key[1:])))
            if not positions or not _reconstruct(row, molecules[index]):
                excluded[index] = "Разложение не прошло проверку обратной сборки или не содержит R-групп"
                continue
            scaffold = Chem.MolToSmiles(Chem.RemoveHs(row["Core"]))
            groups[(scaffold, positions)].append((index, row))
        if not groups:
            raise ValueError("Каркас не дал проверяемого разложения с R-группами. Уточните SMARTS.")

        scaffold, positions = max(groups, key=lambda key: len(groups[key]))
        selected = groups.pop((scaffold, positions))
        for group in groups.values():
            for index, _ in group:
                excluded[index] = "Другой размеченный каркас или набор позиций"

        output = []
        independent = True
        for index, row in selected:
            smiles = tuple(Chem.MolToSmiles(Chem.RemoveHs(row[position])) for position in positions)
            independent = independent and all(_single_attachment(row[position], position) for position in positions)
            output.append((compounds[index]["patent_id"], str(compounds[index]["original_id"]), *smiles))

    combinations = tuple(dict.fromkeys(row[2:] for row in output))
    allowed = tuple(tuple(sorted(set(values))) for values in zip(*combinations, strict=True))
    return MarkushReport(
        core_smarts, scaffold, positions, tuple(output),
        tuple((compounds[index]["patent_id"], reason) for index, reason in sorted(excluded.items())),
        combinations, allowed, prod(map(len, allowed)) if independent else None,
    )
