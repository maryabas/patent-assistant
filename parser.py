import codecs
import csv
import io
import re
from zipfile import BadZipFile

import pandas as pd
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from rdkit import Chem
from rdkit.Chem import Descriptors


COMPOUND_ID_HEADERS = (
    "compound id",
    "source id",
    "идентификатор соединения",
    "код соединения",
    "идентификатор вещества",
    "код вещества",
    "номер соединения",
    "id соединения",
    "идентификатор образца",
    "код образца",
    "sample id",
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


class DataParser:
    @staticmethod
    def parse_sdf(file_bytes: bytes) -> list[dict]:
        compounds = []
        text = DataParser.parse_text(file_bytes)
        supplier = Chem.ForwardSDMolSupplier(io.BytesIO(text.encode("utf-8")))
        for index, molecule in enumerate(supplier, start=1):
            if molecule is None:
                continue
            name = molecule.GetProp("_Name").strip() if molecule.HasProp("_Name") else ""
            compounds.append({
                "source_id": name or f"Mol_{index}",
                "smiles": Chem.MolToSmiles(molecule),
                "formula": Chem.rdMolDescriptors.CalcMolFormula(molecule),
                "mw": round(Descriptors.MolWt(molecule), 2),
                "properties": molecule.GetPropsAsDict(),
            })
        return compounds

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
            df = pd.read_excel(io.BytesIO(file_bytes), dtype=str, keep_default_na=False)

        df.columns = [str(column).strip().casefold() for column in df.columns]
        normalized = {
            re.sub(r"[_\s-]+", " ", column): column for column in df.columns
        }
        id_column = next(
            (normalized[alias] for alias in COMPOUND_ID_HEADERS if alias in normalized),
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