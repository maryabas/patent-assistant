# -*- coding: utf-8 -*-
"""
UNIVERSAL MARKUSH GROUP GENERATOR
Python 3.8+ | RDKit | ReportLab | Tkinter

Features:
- choose any SDF file at launch;
- read NAME property when available, otherwise use record numbers;
- skip invalid SDF records with a report;
- automatically cluster molecules by Morgan/Tanimoto similarity;
- let the user manually create, rename, delete and edit groups;
- calculate a separate element- and bond-order-aware MCS for each group;
- draw a real-atom scaffold from a representative molecule and replace
  external fragments with R labels;
- export PNG, PDF and TXT for each group, plus a group summary.

IMPORTANT CHEMICAL LIMITATION:
This is a semi-automatic scaffold/variable-fragment proposal tool. It does
not replace expert validation of Markush claims, tautomerism, stereochemistry,
attachment valence, symmetric mappings or bridged substituents.
"""

import os
import io
import re
import traceback
from collections import Counter, defaultdict

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFMCS, rdDepictor, AllChem, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.ML.Cluster import Butina

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---------------------------- SETTINGS ----------------------------
MCS_TIMEOUT = 120
MCS_MAX_MATCHES = 512
MORGAN_RADIUS = 2
MORGAN_FP_SIZE = 2048
# Butina uses distance = 1 - Tanimoto similarity.
# 0.35 means that molecules are grouped when their fingerprint distance
# is sufficiently small. Change this value if automatic clusters are too
# fragmented (increase) or too broad (decrease).
CLUSTER_DISTANCE_THRESHOLD = 0.35
IMAGE_WIDTH = 1800
IMAGE_HEIGHT = 1300


# ---------------------------- FILE INPUT ----------------------------
def choose_sdf_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.update()
    filename = filedialog.askopenfilename(
        title="Выберите SDF-файл с молекулами",
        filetypes=[("SDF files", "*.sdf"), ("All files", "*.*")]
    )
    root.destroy()
    if not filename:
        raise RuntimeError("Файл SDF не выбран.")
    return filename


def load_molecules(filename):
    """Read through BytesIO so paths with Cyrillic characters work on Windows."""
    if not os.path.isfile(filename):
        raise FileNotFoundError("SDF-файл не найден: " + filename)

    with open(filename, "rb") as f:
        raw = f.read()
    supplier = Chem.ForwardSDMolSupplier(
        io.BytesIO(raw), sanitize=True, removeHs=False, strictParsing=False
    )

    molecules, names, source_records, skipped = [], [], [], []
    for record_no, mol in enumerate(supplier, start=1):
        if mol is None or mol.GetNumAtoms() == 0:
            skipped.append(record_no)
            continue
        name = mol.GetProp("NAME").strip() if mol.HasProp("NAME") else ""
        if not name:
            name = "Molecule_{}".format(record_no)
        # Work with explicit H atoms removed; this is standard for MCS/fingerprints.
        try:
            mol = Chem.RemoveHs(mol)
        except Exception:
            mol = Chem.Mol(mol)
        molecules.append(mol)
        names.append(name)
        source_records.append(record_no)

    if not molecules:
        raise ValueError("В SDF не найдено ни одной корректно прочитанной молекулы.")
    return molecules, names, source_records, skipped


# ---------------------------- AUTOMATIC CLUSTERING ----------------------------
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


def make_group_records(index_groups):
    return [
        {"name": "Группа {}".format(i + 1), "members": list(group)}
        for i, group in enumerate(index_groups)
    ]


# ---------------------------- MANUAL GROUP EDITOR ----------------------------
def edit_groups_gui(names, initial_groups):
    """Tkinter editor: create/rename/delete groups and move selected molecules."""
    import tkinter as tk
    from tkinter import messagebox, simpledialog

    groups = [{"name": g["name"], "members": list(g["members"])} for g in initial_groups]
    result = {"groups": None}

    root = tk.Tk()
    root.title("Разделение молекул на структурные группы")
    root.geometry("930x600")
    root.minsize(820, 500)

    info = tk.Label(
        root,
        text=("Автоматические группы можно изменить вручную. "
              "Выберите целевую группу слева и одну или несколько молекул справа, "
              "затем нажмите «Переместить»."),
        justify="left", wraplength=880, padx=10, pady=10
    )
    info.pack(fill="x")

    body = tk.Frame(root, padx=10, pady=5)
    body.pack(fill="both", expand=True)

    left = tk.Frame(body)
    left.pack(side="left", fill="both", expand=True, padx=(0, 8))
    right = tk.Frame(body)
    right.pack(side="right", fill="both", expand=True, padx=(8, 0))

    tk.Label(left, text="Группы (выберите целевую)", font=("Arial", 10, "bold")).pack(anchor="w")
    group_list = tk.Listbox(left, height=20, exportselection=False)
    group_list.pack(fill="both", expand=True, pady=5)

    tk.Label(right, text="Молекулы (можно выбрать несколько)", font=("Arial", 10, "bold")).pack(anchor="w")
    mol_list = tk.Listbox(right, height=20, selectmode=tk.EXTENDED, exportselection=False)
    mol_list.pack(fill="both", expand=True, pady=5)

    status = tk.Label(root, text="", anchor="w", padx=10)
    status.pack(fill="x")

    def membership_map():
        mapping = {}
        for gi, g in enumerate(groups):
            for mi in g["members"]:
                mapping[mi] = gi
        return mapping

    def refresh(keep_group=None):
        if keep_group is None:
            current = group_list.curselection()
            keep_group = current[0] if current else None
        group_list.delete(0, tk.END)
        for gi, g in enumerate(groups):
            group_list.insert(tk.END, "{} ({} мол.)".format(g["name"], len(g["members"])))
        mapping = membership_map()
        mol_list.delete(0, tk.END)
        for mi, name in enumerate(names):
            gi = mapping.get(mi)
            assigned = groups[gi]["name"] if gi is not None else "НЕ РАСПРЕДЕЛЕНА"
            mol_list.insert(tk.END, "{:>3}. {}   [{}]".format(mi + 1, name, assigned))
        assigned_count = len(mapping)
        status.config(text="Распределено: {} из {} молекул; групп: {}".format(
            assigned_count, len(names), len(groups)))
        if keep_group is not None and groups:
            group_list.selection_set(min(keep_group, len(groups) - 1))

    def selected_group_index():
        sel = group_list.curselection()
        return sel[0] if sel else None

    def new_group():
        name = simpledialog.askstring("Новая группа", "Название новой группы:", parent=root)
        if name and name.strip():
            groups.append({"name": name.strip(), "members": []})
            refresh()
            group_list.selection_clear(0, tk.END)
            group_list.selection_set(tk.END)

    def rename_group():
        gi = selected_group_index()
        if gi is None:
            messagebox.showwarning("Группа не выбрана", "Сначала выберите группу слева.", parent=root)
            return
        name = simpledialog.askstring("Переименование", "Новое название:", initialvalue=groups[gi]["name"], parent=root)
        if name and name.strip():
            groups[gi]["name"] = name.strip()
            refresh()
            group_list.selection_set(gi)

    def move_selected():
        gi = selected_group_index()
        selected = list(mol_list.curselection())
        if gi is None:
            messagebox.showwarning("Не выбрана группа", "Сначала выберите целевую группу слева.", parent=root)
            return
        if not selected:
            messagebox.showwarning("Не выбраны молекулы", "Выберите молекулы справа.", parent=root)
            return
        for g in groups:
            g["members"] = [mi for mi in g["members"] if mi not in selected]
        groups[gi]["members"].extend(selected)
        groups[gi]["members"] = sorted(set(groups[gi]["members"]))
        refresh(keep_group=gi)
        for mi in selected:
            mol_list.selection_set(mi)

    def delete_group():
        gi = selected_group_index()
        if gi is None:
            return
        if not messagebox.askyesno("Удалить группу", "Удалить группу? Её молекулы станут нераспределёнными.", parent=root):
            return
        groups.pop(gi)
        refresh()

    def reset_auto():
        if not messagebox.askyesno("Автоматическое разделение", "Отменить ручные изменения и восстановить автоматические группы?", parent=root):
            return
        groups[:] = [{"name": g["name"], "members": list(g["members"])} for g in initial_groups]
        refresh()

    def finish():
        mapping = membership_map()
        unassigned = [i for i in range(len(names)) if i not in mapping]
        if unassigned:
            messagebox.showerror(
                "Есть нераспределённые молекулы",
                "Распределите все молекулы по группам. Номера: " +
                ", ".join(str(i + 1) for i in unassigned), parent=root
            )
            return
        groups[:] = [g for g in groups if g["members"]]
        if not groups:
            messagebox.showerror("Нет групп", "Создайте хотя бы одну группу.", parent=root)
            return
        result["groups"] = groups
        root.destroy()

    buttons = tk.Frame(root, padx=10, pady=8)
    buttons.pack(fill="x")
    tk.Button(buttons, text="Новая группа", command=new_group).pack(side="left", padx=3)
    tk.Button(buttons, text="Переименовать", command=rename_group).pack(side="left", padx=3)
    tk.Button(buttons, text="Переместить выбранные →", command=move_selected).pack(side="left", padx=3)
    tk.Button(buttons, text="Удалить группу", command=delete_group).pack(side="left", padx=3)
    tk.Button(buttons, text="Сбросить к авто-группам", command=reset_auto).pack(side="left", padx=3)
    tk.Button(buttons, text="Продолжить", command=finish, bg="#d8ead5").pack(side="right", padx=3)

    refresh()
    if groups:
        group_list.selection_set(0)
    root.mainloop()

    if result["groups"] is None:
        raise RuntimeError("Редактор групп закрыт без подтверждения распределения.")
    return result["groups"]


# ---------------------------- MCS AND MATCHING ----------------------------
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


def fragment_smiles_with_attachment_labels(mol, component):
    """Create a fragment SMILES retaining dummy attachment atoms and core positions."""
    rw = Chem.RWMol(mol)
    original_component = set(component["atoms"])
    dummy_indices = []
    for ext_idx, core_idx, bond_type in component["edges"]:
        dummy = Chem.Atom(0)
        # Atom-map number identifies the corresponding atom in the MCS query (1-based).
        dummy.SetAtomMapNum(int(core_idx) + 1)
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
            smi = fragment_smiles_with_attachment_labels(mol, comp)
            substituents[site][smi].append(group_members[local_idx] + 1)
            comps_for_mol.append((site, comp))
        molecule_components.append(comps_for_mol)

    # Identify variable-element positions from the MCS query and the selected
    # molecule-to-core mappings.
    variable_positions = {}
    for atom in core.GetAtoms():
        numbers = sorted(set(int(x) for x in re.findall(r"#(\d+)", atom.GetSmarts())))
        if len(numbers) > 1:
            variable_positions[atom.GetIdx()] = set()
    for local_idx, item in enumerate(chosen):
        mol = group_mols[local_idx]
        for core_idx in variable_positions:
            atom_idx = item["match"][core_idx]
            variable_positions[core_idx].add(atom_signature(mol.GetAtomWithIdx(atom_idx)))

    variable_positions = {
        core_idx: symbols for core_idx, symbols in variable_positions.items()
        if len(symbols) > 1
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


# ---------------------------- MARKUSH DRAWING ----------------------------
def create_markush_drawing_data(analysis):
    """Use a real representative molecule, replace non-core components by R labels."""
    mol = analysis["molecules"][0]
    match = analysis["chosen"][0]["match"]
    components = analysis["chosen"][0]["components"]
    substituents = analysis["substituents"]
    variable_labels = analysis["variable_labels"]

    sorted_sites = sorted(substituents.keys(), key=lambda s: (len(s), s))
    labels = {site: "R{}".format(i + 1) for i, site in enumerate(sorted_sites)}

    rw = Chem.RWMol(mol)
    core_set = set(match)

    # Replace heteroatom alternatives by generic X labels in the drawing.
    for core_idx, x_label in variable_labels.items():
        original_idx = match[core_idx]
        rw.GetAtomWithIdx(int(original_idx)).SetProp("atomLabel", x_label)

    for comp in components:
        site = comp["sites"]
        label = labels.get(site, "R?")
        for ext_idx, core_idx, bond_type in comp["edges"]:
            dummy = Chem.Atom(0)
            dummy.SetProp("atomLabel", label)
            dummy.SetProp("dummyLabel", label)
            dummy_idx = rw.AddAtom(dummy)
            rw.AddBond(int(core_idx), int(dummy_idx), bond_type)

    remove = [idx for idx in range(mol.GetNumAtoms()) if idx not in core_set]
    for idx in sorted(remove, reverse=True):
        rw.RemoveAtom(idx)

    markush = rw.GetMol()
    try:
        Chem.SanitizeMol(markush)
    except Exception:
        # Keep a drawable graph if query/valence sanitization is not possible.
        pass
    rdDepictor.Compute2DCoords(markush, clearConfs=True)
    return markush, labels


def draw_markush(markush, filename, group_title):
    drawer = rdMolDraw2D.MolDraw2DCairo(IMAGE_WIDTH, IMAGE_HEIGHT)
    options = drawer.drawOptions()
    options.addAtomIndices = False
    options.bondLineWidth = 2.0
    options.padding = 0.08
    options.fixedBondLength = 48
    options.legendFontSize = 34
    drawer.DrawMolecule(markush, legend=group_title)
    drawer.FinishDrawing()
    with open(filename, "wb") as f:
        f.write(drawer.GetDrawingText())


# ---------------------------- REPORTS ----------------------------
def register_font():
    candidates = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    for path in candidates:
        if os.path.isfile(path):
            try:
                if "MarkushArial" not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont("MarkushArial", path))
                return "MarkushArial"
            except Exception:
                pass
    return "Helvetica"


def write_group_txt(analysis, labels, filename, group_name):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("ФОРМУЛА МАРКУША — {}\n".format(group_name))
        f.write("=" * 72 + "\n\n")
        f.write("Молекулы группы:\n")
        for global_idx, name in zip(analysis["group_members"], analysis["names"]):
            f.write("  {}. {}\n".format(global_idx + 1, name))
        result = analysis["mcs_result"]
        f.write("\nОбщий скелет: {} атомов, {} связей\n".format(
            analysis["core"].GetNumAtoms(), analysis["core"].GetNumBonds()))
        if result is not None:
            f.write("MCS SMARTS: {}\n".format(result.smartsString))
        f.write("\nПЕРЕМЕННЫЕ АТОМЫ\n" + "-" * 72 + "\n")
        if analysis["variable_positions"]:
            for core_idx in sorted(analysis["variable_positions"]):
                label = analysis["variable_labels"][core_idx]
                variants = sorted(format_atom_signature(x) for x in analysis["variable_positions"][core_idx])
                f.write("{} (позиция MCS {}): {}\n".format(label, core_idx + 1, " / ".join(variants)))
        else:
            f.write("Не обнаружены.\n")
        f.write("\nПЕРЕМЕННЫЕ ЗАМЕСТИТЕЛИ\n" + "-" * 72 + "\n")
        for site in sorted(analysis["substituents"], key=lambda s: (len(s), s)):
            f.write("\n{}; позиции MCS: {}\n".format(
                labels[site], ", ".join(str(x + 1) for x in site)))
            if len(site) > 1:
                f.write("  ВНИМАНИЕ: фрагмент присоединён к нескольким атомам скелета; на рисунке один и тот же R-ярлык показан на каждой точке присоединения.\n")
            for smi, mol_indices in sorted(analysis["substituents"][site].items()):
                f.write("  {}\n".format(smi))
                f.write("  Исходные молекулы: {}\n".format(", ".join(map(str, sorted(set(mol_indices))))))
        f.write("\nПРОВЕРКА И ОГРАНИЧЕНИЯ\n" + "-" * 72 + "\n")
        if analysis["ambiguities"]:
            f.write("Для некоторых молекул найдено несколько симметрийных соответствий MCS. Выбран вариант, наиболее согласующийся с уже обработанными позициями заместителей.\n")
            for mi, count in analysis["ambiguities"]:
                f.write("  Молекула {}: вариантов соответствия {}\n".format(mi, count))
        else:
            f.write("Неоднозначных соответствий MCS не обнаружено.\n")
        f.write("\nSMILES фрагментов содержит dummy-атомы с atom-map номерами, указывающими позиции присоединения в MCS.\n")
        f.write("Результат является автоматическим предложением. Перед использованием проверьте валентности, порядок связей, таутомерию, стереохимию, симметрийные соответствия и мостиковые заместители.\n")


def create_group_pdf(analysis, labels, png_file, pdf_file, group_name):
    font = register_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("MTitle", parent=styles["Title"], fontName=font,
                                 fontSize=18, leading=22, alignment=TA_CENTER)
    heading_style = ParagraphStyle("MHeading", parent=styles["Heading2"], fontName=font,
                                   fontSize=12, leading=15, textColor=colors.HexColor("#17365D"))
    body_style = ParagraphStyle("MBody", parent=styles["BodyText"], fontName=font,
                                fontSize=8, leading=11)
    doc = SimpleDocTemplate(pdf_file, pagesize=A4, rightMargin=16*mm,
                            leftMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm)
    story = [Paragraph("Формула Маркуша — {}".format(group_name), title_style),
             Spacer(1, 6*mm)]
    img = Image(png_file)
    max_w, max_h = 175*mm, 125*mm
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
    img.drawWidth, img.drawHeight = img.imageWidth*scale, img.imageHeight*scale
    story.extend([img, Spacer(1, 5*mm), Paragraph("Состав группы", heading_style)])
    for i, name in zip(analysis["group_members"], analysis["names"]):
        story.append(Paragraph("{}. {}".format(i+1, name), body_style))
    story.extend([Spacer(1, 3*mm), Paragraph("Переменные атомы", heading_style)])
    if analysis["variable_positions"]:
        for core_idx in sorted(analysis["variable_positions"]):
            label = analysis["variable_labels"][core_idx]
            variants = " / ".join(sorted(format_atom_signature(x) for x in analysis["variable_positions"][core_idx]))
            story.append(Paragraph("{} (позиция MCS {}): {}".format(label, core_idx+1, variants), body_style))
    else:
        story.append(Paragraph("Не обнаружены.", body_style))
    story.extend([Spacer(1, 3*mm), Paragraph("Расшифровка заместителей", heading_style)])
    for site in sorted(analysis["substituents"], key=lambda s: (len(s), s)):
        story.append(Paragraph("<b>{}</b> — позиции MCS: {}".format(
            labels[site], ", ".join(str(x+1) for x in site)), body_style))
        for smi, indices in sorted(analysis["substituents"][site].items()):
            safe = smi.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph("SMILES: {}<br/>Молекулы: {}".format(
                safe, ", ".join(map(str, sorted(set(indices))))), body_style))
    story.append(Spacer(1, 4*mm))
    story.append(Paragraph(
        "Примечание: это автоматическое структурное обобщение, требующее химической проверки.", body_style))
    doc.build(story)


def write_overall_summary(groups, names, source_records, skipped, output_dir):
    path = os.path.join(output_dir, "grouping_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("ОТЧЁТ О РАЗДЕЛЕНИИ SDF НА СТРУКТУРНЫЕ ГРУППЫ\n")
        f.write("=" * 72 + "\n")
        f.write("Всего корректных молекул: {}\n".format(len(names)))
        f.write("Пропущенные записи SDF: {}\n".format(", ".join(map(str, skipped)) if skipped else "нет"))
        f.write("\nГРУППЫ\n")
        for gi, group in enumerate(groups, start=1):
            f.write("\n{}: {} ({} молекул)\n".format(gi, group["name"], len(group["members"])))
            for idx in group["members"]:
                f.write("  Запись SDF {} — {}\n".format(source_records[idx], names[idx]))
    return path


# ---------------------------- MAIN ----------------------------
def main():
    print("=" * 72)
    print("UNIVERSAL MARKUSH GROUP GENERATOR")
    print("=" * 72)
    sdf_file = choose_sdf_file()
    print("\nВыбран файл:", sdf_file)

    molecules, names, source_records, skipped = load_molecules(sdf_file)
    print("Загружено молекул:", len(molecules))
    if skipped:
        print("Пропущены записи SDF:", skipped)

    auto_indices = automatic_groups(molecules)
    groups = make_group_records(auto_indices)
    print("Автоматически найдено групп:", len(groups))
    for g in groups:
        print("  {}: {}".format(g["name"], [i+1 for i in g["members"]]))

    groups = edit_groups_gui(names, groups)

    base = os.path.splitext(os.path.basename(sdf_file))[0]
    output_dir = os.path.join(os.path.dirname(sdf_file), base + "_markush_results")
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    summary_file = write_overall_summary(groups, names, source_records, skipped, output_dir)
    print("\nПапка результатов:", output_dir)

    failures = []
    for group_no, group in enumerate(groups, start=1):
        group_name = group["name"]
        safe_name = re.sub(r"[^A-Za-zА-Яа-яЁё0-9_-]+", "_", group_name).strip("_")
        if not safe_name:
            safe_name = "group_{}".format(group_no)
        prefix = "group_{:02d}_{}".format(group_no, safe_name)
        png_file = os.path.join(output_dir, prefix + ".png")
        txt_file = os.path.join(output_dir, prefix + ".txt")
        pdf_file = os.path.join(output_dir, prefix + ".pdf")

        print("\n" + "-" * 72)
        print("Обработка {}: {}".format(group_no, group_name))
        print("Молекулы:", [i+1 for i in group["members"]])

        try:
            analysis = analyse_group(molecules, names, group["members"])
            markush, labels = create_markush_drawing_data(analysis)
            draw_markush(markush, png_file, group_name)
            write_group_txt(analysis, labels, txt_file, group_name)
            create_group_pdf(analysis, labels, png_file, pdf_file, group_name)
            print("PNG:", png_file)
            print("TXT:", txt_file)
            print("PDF:", pdf_file)
        except Exception as group_error:
            message = "Группа {} ({}): {}".format(group_no, group_name, group_error)
            failures.append(message)
            error_file = os.path.join(output_dir, prefix + "_ERROR.txt")
            with open(error_file, "w", encoding="utf-8") as ef:
                ef.write(message + "\n\n")
                ef.write(traceback.format_exc())
            print("ОШИБКА ГРУППЫ:", message)
            print("Подробности:", error_file)

    status_file = os.path.join(output_dir, "processing_status.txt")
    with open(status_file, "w", encoding="utf-8") as sf:
        sf.write("РЕЗУЛЬТАТ ОБРАБОТКИ ГРУПП\n" + "=" * 60 + "\n")
        sf.write("Успешно: {} из {}\n".format(len(groups) - len(failures), len(groups)))
        if failures:
            sf.write("\nГРУППЫ С ОШИБКАМИ\n")
            for item in failures:
                sf.write(item + "\n")
        else:
            sf.write("Ошибок нет.\n")

    print("\n" + "=" * 72)
    print("ГОТОВО. Результаты сохранены в:")
    print(output_dir)
    print("Сводка распределения:", summary_file)
    print("Статус обработки:", status_file)
    if failures:
        print("Групп с ошибками:", len(failures))
    print("=" * 72)

    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("Готово", "Обработка завершена.\n\nРезультаты:\n" + output_dir)
        root.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nОШИБКА:", exc)
        traceback.print_exc()
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk(); root.withdraw()
            messagebox.showerror("Ошибка", str(exc))
            root.destroy()
        except Exception:
            pass
