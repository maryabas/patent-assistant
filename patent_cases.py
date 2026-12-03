"""Named input sets for local review of the supplied case materials."""
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).parent
CASE_FILES = {
    "ISM / USP1 — набор организаторов": ("ism", "activity.xlsx", None),
    "WO2001057018A1 — сверенная таблица": ("wo", "WO2001057018A1_verified_activity.csv", "reference"),
    "EP3307702B1 — сверенная таблица": ("ep", "EP3307702B1_example1_checked.csv", "reference"),
}


@dataclass(frozen=True)
class CaseFile:
    path: Path

    @property
    def name(self):
        return self.path.name

    def getvalue(self):
        return self.path.read_bytes()


def load_case(label, *, original_table=False):
    folder, table, location = CASE_FILES[label]
    case_dir = ROOT / "case_materials" / folder
    if original_table:
        table_file = case_dir / ("original_activity.xlsx" if location else table)
    else:
        table_file = (ROOT / location if location else case_dir) / table
    return tuple(map(CaseFile, (case_dir / "structures.sdf", table_file,
                                case_dir / "synthesis.docx", case_dir / "biology.docx")))


def available_cases():
    return tuple(label for label in CASE_FILES if all(file.path.is_file() for file in load_case(label)))
