import pandas as pd
from rdkit import Chem

# 1. Готовим молекулы (Серия производных 4-анилинохиназолина)
compounds = [
    {
        "id": "CPD-001",
        "name": "N-(3-chloro-4-fluorophenyl)-7-methoxyquinazolin-4-amine",
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1",
    },
    {
        "id": "CPD-002",
        "name": "N-(3-ethynylphenyl)-6,7-bis(2-methoxyethoxy)quinazolin-4-amine",
        "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    },
    {
        "id": "CPD-003",
        "name": "N-(3-bromophenyl)-6,7-dimethoxyquinazolin-4-amine",
        "smiles": "COc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OC",
    },
    {
        "id": "CPD-004",
        "name": "6,7-dimethoxy-N-(4-(trifluoromethyl)phenyl)quinazolin-4-amine",
        "smiles": "COc1cc2ncnc(Nc3ccc(C(F)(F)F)cc3)c2cc1OC",
    },
    {
        "id": "CPD-005",
        "name": "N-(3-chloro-4-fluorophenyl)-6-methoxyquinazolin-4-amine",
        "smiles": "COc1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1",
    }
]

# 2. Создаем test_molecules.sdf
writer = Chem.SDWriter("test_molecules.sdf")
for item in compounds:
    mol = Chem.MolFromSmiles(item["smiles"])
    if mol:
        mol.SetProp("_Name", item["id"])
        mol.SetProp("Compound_Name", item["name"])
        writer.write(mol)
writer.close()
print("Создан: test_molecules.sdf")

# 3. Создаем test_activity.csv
bio_data = [
    {"compound_id": "CPD-001", "IC50_EGFR_nM": 12.5, "Inhibition_percent_1uM": 98.2, "Selectivity_fold": ">50"},
    {"compound_id": "CPD-002", "IC50_EGFR_nM": 3.1,  "Inhibition_percent_1uM": 99.5, "Selectivity_fold": ">100"},
    {"compound_id": "CPD-003", "IC50_EGFR_nM": 45.0, "Inhibition_percent_1uM": 92.0, "Selectivity_fold": ">20"},
    {"compound_id": "CPD-004", "IC50_EGFR_nM": 320.0,"Inhibition_percent_1uM": 64.1, "Selectivity_fold": ">10"},
    {"compound_id": "CPD-005", "IC50_EGFR_nM": 85.0, "Inhibition_percent_1uM": 88.4, "Selectivity_fold": ">15"},
]
df = pd.DataFrame(bio_data)
df.to_csv("test_activity.csv", index=False)
print("Создан: test_activity.csv")

# 4. Создаем test_synthesis.txt
synthesis_text = """General Synthetic Procedure:
4-Chloroquinazoline derivative (1.0 eq) and substituted aniline (1.1 eq) were dissolved in isopropanol (10 mL/mmol). 
The reaction mixture was heated at 80 °C under reflux for 4 to 6 hours until completion monitored by TLC. 
After cooling to room temperature, the precipitated solid was filtered, washed with cold isopropanol, 
and recrystallized from ethanol/water to yield the target quinazoline hydrochlorides.

Analytical Characterization:
CPD-001: Yield 78%. 1H NMR (400 MHz, DMSO-d6): δ 9.85 (s, 1H), 8.52 (s, 1H), 8.35 (d, 1H), 7.95 (dd, 1H), 7.60 (m, 1H), 7.40 (t, 1H), 7.20 (s, 1H), 3.95 (s, 3H). LC-MS (ESI) m/z: [M+H]+ calc. 304.06, found 304.1.
CPD-002: Yield 82%. 1H NMR (400 MHz, CDCl3): δ 8.65 (s, 1H), 7.90 (s, 1H), 7.75 (d, 1H), 7.30 (m, 2H), 7.15 (s, 1H), 4.25 (m, 4H), 3.80 (m, 4H), 3.45 (s, 6H), 3.05 (s, 1H). LC-MS (ESI) m/z: [M+H]+ calc. 394.17, found 394.2.
"""
with open("test_synthesis.txt", "w", encoding="utf-8") as f:
    f.write(synthesis_text)
print("Создан: test_synthesis.txt")

# 5. Создаем test_biology.txt
bio_text = """Biological Assay Protocol:
EGFR Kinase Inhibition Assay:
The enzymatic activity of EGFR (wild-type) was measured using a homogeneous time-resolved fluorescence (HTRF) kinase assay.
Recombinant human EGFR kinase domain was incubated with ATP (10 µM) and biotinylated peptide substrate in kinase reaction buffer
(50 mM HEPES pH 7.5, 10 mM MgCl2, 1 mM EGTA, 0.01% Brij-35) in the presence of varying concentrations of test compounds (0.1 nM to 10 µM).
Reactions were allowed to proceed for 60 min at room temperature and quenched by addition of EDTA and europium-labeled anti-phosphotyrosine antibody.
Fluorescence ratio (665 nm / 620 nm) was measured. IC50 values were calculated via non-linear regression using GraphPad Prism.
"""
with open("test_biology.txt", "w", encoding="utf-8") as f:
    f.write(bio_text)
print("Создан: test_biology.txt")
