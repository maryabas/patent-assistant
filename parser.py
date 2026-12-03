import codecs
import csv
import io
import re
import unicodedata
from zipfile import BadZipFile

import pandas as pd
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors


EXPLICIT_ID_HEADERS = (
    "compound id",
    "compound no",
    "compound number",
    "source id",
    "internal id",
    "example",
    "пример",
    "идентификатор соединения",
    "код соединения",
    "идентификатор вещества",
    "код вещества",
    "номер соединения",
    "id соединения",
    "идентификатор образца",
    "код образца",
    "sample id",
)
COMPOUND_ID_HEADERS = EXPLICIT_ID_HEADERS + (
    "cmpd",
    "id",
    "code",
    "код",
    "номер",
    "compound",
    "соединение",
    "название соединения",
    "наименование соединения",
    "name",
    "название",
)


def normalize_label(label: str) -> str:
    text = unicodedata.normalize("NFKC", label.replace("№", "номер")).casefold()
    return " ".join(re.findall(r"\w+", text.replace("_", " ")))


def normalize_source_id(value: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())
    number = re.fullmatch(r"(?:(?:compound|example|соединение|пример)\s+)?(\d+)", text)
    if number:
        return str(int(number[1]))
    # A space inside an alphanumeric code (for example XIELP 1-60)
    # is typographical. Do not ignore punctuation, e.g. A-1 and A1.
    if re.fullmatch(r"[a-zа-я]+\s+\d[\w.-]*", text):
        return text.replace(" ", "")
    return text


def _recover_text_structures(text: str):
    """Read only explicitly paired ID/SMILES fields in an unparseable SDF."""
    field_pattern = re.compile(r">[ \t]*<([^>\r\n]+)>[ \t]*\r?\n([^\r\n]+)")
    smiles_by_id = {}
    # A damaged export can put the first field of the next record on the delimiter line.
    records = re.split(r"(?m)^[ \t]*\$\$\$\$[ \t]*", text)
    for record in records:
        source_id = None
        for field in field_pattern.finditer(record):
            name, value = field[1].casefold(), field[2].strip()
            if name == "id":
                source_id = value
            elif name == "smiles" and source_id:
                molecule = Chem.MolFromSmiles(value)
                if molecule is None:
                    raise ValueError(f"SDF: некорректный SMILES для {source_id}.")
                smiles = Chem.MolToSmiles(molecule)
                if source_id in smiles_by_id and smiles_by_id[source_id] != smiles:
                    raise ValueError(f"SDF: противоречивые SMILES для {source_id}.")
                smiles_by_id[source_id] = smiles
                source_id = None
    for source_id, smiles in smiles_by_id.items():
        yield _structure_record(Chem.MolFromSmiles(smiles), source_id, {}, recovered=True)


def _structure_record(molecule, source_id, properties, *, recovered=False):
    return {
        "source_id": source_id,
        "smiles": Chem.MolToSmiles(molecule),
        "formula": Chem.rdMolDescriptors.CalcMolFormula(molecule),
        "mw": round(Descriptors.MolWt(molecule), 2),
        "properties": properties,
        "recovered_from_smiles": recovered,
    }


class DataParser:
    @staticmethod
    def parse_sdf(file_bytes: bytes) -> list[dict]:
        compounds = []
        text = DataParser.parse_text(file_bytes)
        with rdBase.BlockLogs():
            molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(text.encode("utf-8"))))
        for index, molecule in enumerate(molecules, start=1):
            if molecule is None:
                continue
            property_names = {normalize_label(name): name for name in molecule.GetPropNames()}
            source_id = ""
            for alias in EXPLICIT_ID_HEADERS:
                property_name = property_names.get(normalize_label(alias))
                if property_name:
                    source_id = molecule.GetProp(property_name).strip()
                    if source_id:
                        break
            name = molecule.GetProp("_Name").strip() if molecule.HasProp("_Name") else ""
            compounds.append(_structure_record(
                molecule, source_id or name or f"Mol_{index}", molecule.GetPropsAsDict(),
            ))
        if not compounds:
            return list(_recover_text_structures(text))
        return compounds

    @staticmethod
    def activity_records(structures: list[dict]) -> list[dict]:
        from patent_data import parse_assay_label

        records = []
        for compound in structures:
            record = {"source_id": str(compound["source_id"])}
            for key, value in compound.get("properties", {}).items():
                if "category" in normalize_label(key) or not str(value).strip():
                    continue
                label = re.sub(
                    r"(?i)MDA[ _-]*MB[ _-]*436", "MDA-MB-436", str(key).replace("_", " "),
                )
                spec = parse_assay_label(label)
                if spec.parameter:
                    record[f"{spec.target} {spec.parameter} {spec.unit}".strip()] = str(value)
            if len(record) > 1:
                records.append(record)
        return records

    @staticmethod
    def parse_tabular(file_bytes: bytes, filename: str) -> list[dict]:
        if filename.lower().endswith(".csv"):
            text = DataParser.parse_text(file_bytes)
            try:
                delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
            except csv.Error:
                header = next((line for line in text.splitlines() if line.strip()), "")
                try:
                    delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
                except csv.Error:
                    delimiter = ","
            df = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
        else:
            with pd.ExcelFile(io.BytesIO(file_bytes)) as excel:
                preview = pd.read_excel(excel, header=None, nrows=20, dtype=str, keep_default_na=False)
                explicit_headers = {normalize_label(name) for name in EXPLICIT_ID_HEADERS}
                header_row = next(
                    (index for index, row in enumerate(preview.itertuples(index=False, name=None))
                     if any(normalize_label(str(cell)) in explicit_headers for cell in row)),
                    0,
                )
                df = pd.read_excel(excel, header=header_row, dtype=str, keep_default_na=False)

        if not len(df.columns):
            return []
        df.columns = [str(column).strip() for column in df.columns]
        normalized = {
            normalize_label(column): column for column in df.columns
        }
        id_column = next(
            (normalized[key] for alias in COMPOUND_ID_HEADERS
             if (key := normalize_label(alias)) in normalized),
            df.columns[0],
        )

        activity = []
        for row in df.to_dict("records"):
            source_id = row.pop(id_column).strip()
            if not source_id:
                continue
            record = {column: value for column, value in row.items() if value != ""}
            record["source_id"] = source_id
            activity.append(record)
        return activity

    @staticmethod
    def parse_note(file_bytes: bytes, filename: str) -> str:
        if not filename.lower().endswith(".docx"):
            return DataParser.parse_text(file_bytes)

        try:
            document = Document(io.BytesIO(file_bytes))
        except (BadZipFile, PackageNotFoundError, KeyError, ValueError) as error:
            raise ValueError(f"Не удалось прочитать записку {filename}. Проверьте формат DOCX.") from error

        parts = []
        for element in document.element.body:
            if element.tag == qn("w:p"):
                paragraph = Paragraph(element, document).text.strip()
                if paragraph:
                    parts.append(paragraph)
            elif element.tag == qn("w:tbl"):
                table = Table(element, document)
                rows = ["\t".join(cell.text.strip() for cell in row.cells) for row in table.rows]
                if rows:
                    parts.append("\n".join(rows))
        return "\n\n".join(parts)

    @staticmethod
    def parse_text(file_bytes: bytes) -> str:
        if file_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return file_bytes.decode("utf-16")
        try:
            return file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            return file_bytes.decode("cp1251")
