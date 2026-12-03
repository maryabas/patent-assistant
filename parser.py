import codecs
import csv
import io
import re
import unicodedata
from dataclasses import dataclass
from zipfile import BadZipFile

import pandas as pd
from docx import Document
from docx.image.image import Image
from docx.image.exceptions import InvalidImageStreamError, UnexpectedEndOfFileError, UnrecognizedImageError
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from patent_schemes import SynthesisScheme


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
SDF_ID_HEADERS = EXPLICIT_ID_HEADERS + ("idnumber", "id number", "id")
SDF_DELIMITER = re.compile(r"(?m)^[ \t]*\$\$\$\$[ \t]*(?:\r?\n)?")
SDF_FIELD = re.compile(r">[ \t]*<([^>\r\n]+)>[ \t]*\r?\n([^\r\n]*(?:\r?\n(?![ \t]*\r?$|[ \t]*>)[^\r\n]+)*)", re.M)
COMPOUND_ID_HEADERS = EXPLICIT_ID_HEADERS + (
    "cmpd",
    "id",
    "sample",
    "образец",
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


@dataclass(frozen=True)
class SdfReadIssue:
    record_number: int
    message: str


def _header_row(preview, labels):
    for index, row in enumerate(preview.itertuples(index=False, name=None)):
        headings = [normalize_label(str(cell)) for cell in row if str(cell).strip()]
        if len(headings) > 1 and labels.intersection(headings):
            return index
    return None


def _recover_text_structures(record, record_number, issues):
    """Keep only attributes inside an explicit ID/SMILES group in this record."""
    groups = []
    id_headers = set(SDF_ID_HEADERS) | {"id"}
    for field in SDF_FIELD.finditer(record):
        name, value = field[1].strip(), field[2].strip()
        if normalize_label(name) in id_headers:
            groups.append((value, {name: {value}}))
        elif groups:
            groups[-1][1].setdefault(name, set()).add(value)
    if not groups:
        issues.append(SdfReadIssue(record_number, "Запись не содержит читаемой структуры или пары ID и SMILES."))
        return
    for identity, attributes in groups:
        candidates = set().union(*(values for name, values in attributes.items()
                                   if normalize_label(name) in {"smiles", "canonical smiles"}))
        if not identity or len(candidates) != 1:
            issues.append(SdfReadIssue(record_number, f"Нет однозначной пары ID и SMILES ({identity or 'без ID'})."))
            continue
        molecule = Chem.MolFromSmiles(next(iter(candidates)))
        if molecule is None or not molecule.GetNumAtoms():
            issues.append(SdfReadIssue(record_number, f"Некорректный SMILES для {identity}."))
            continue
        yield molecule, identity, attributes


def _structure_record(molecule, source_id, properties, *, record_numbers, recovered=False, generated_id=False):
    return {
        "source_id": source_id,
        "smiles": Chem.MolToSmiles(molecule),
        "formula": Chem.rdMolDescriptors.CalcMolFormula(molecule),
        "mw": round(Descriptors.MolWt(molecule), 2),
        "properties": properties,
        "recovered_from_smiles": recovered,
        "record_numbers": record_numbers,
        "generated_source_id": generated_id,
    }


@dataclass(frozen=True)
class NoteBlock:
    text: str
    heading: bool = False
    paragraph: int | None = None
    table: int | None = None


class DataParser:
    @staticmethod
    def parse_sdf(file_bytes: bytes, *, issues: list[SdfReadIssue] | None = None) -> list[dict]:
        findings = issues if issues is not None else []
        compounds = []
        text = DataParser.parse_text(file_bytes)
        recovered = {}
        with rdBase.BlockLogs():
            for index, record in enumerate(SDF_DELIMITER.split(text), start=1):
                if not record.strip():
                    continue
                block = (record.rstrip("\r\n") + "\n\n$$$$\n").encode("utf-8")
                molecule = next(Chem.ForwardSDMolSupplier(io.BytesIO(block)), None)
                if molecule is None or not molecule.GetNumAtoms():
                    for molecule, identity, attributes in _recover_text_structures(record, index, findings):
                        key = (identity, Chem.MolToSmiles(molecule))
                        if key not in recovered:
                            compound = _structure_record(molecule, identity, {}, record_numbers=(), recovered=True)
                            recovered[key] = (compound, set(), {})
                            compounds.append(compound)
                        _, records, properties = recovered[key]
                        records.add(index)
                        for name, values in attributes.items():
                            properties.setdefault(name, set()).update(values)
                    continue
                property_names = {normalize_label(name): name for name in molecule.GetPropNames()}
                source_id = ""
                for alias in SDF_ID_HEADERS:
                    property_name = property_names.get(normalize_label(alias))
                    if property_name and (source_id := molecule.GetProp(property_name).strip()):
                        break
                name = molecule.GetProp("_Name").strip() if molecule.HasProp("_Name") else ""
                compounds.append(_structure_record(
                    molecule, source_id or name or f"Mol_{index}", molecule.GetPropsAsDict(autoConvertStrings=False),
                    record_numbers=(index,), generated_id=not (source_id or name),
                ))
        for compound, records, properties in recovered.values():
            compound["record_numbers"] = tuple(sorted(records))
            for name, values in properties.items():
                if len(values) == 1:
                    compound["properties"][name] = next(iter(values))
                else:
                    variants = "; ".join(sorted(values))
                    findings.append(SdfReadIssue(min(records),
                                                 f"{compound['source_id']}: поле {name} имеет разные значения: {variants}."))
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
                labels = set(COMPOUND_ID_HEADERS)
                header_row = _header_row(preview, labels)
                if header_row is None and len(preview) == 20:
                    full = pd.read_excel(excel, header=None, dtype=str, keep_default_na=False)
                    offset = _header_row(full.iloc[20:], labels)
                    header_row = 20 + offset if offset is not None else None
                df = pd.read_excel(excel, header=header_row or 0, dtype=str, keep_default_na=False)

        if not len(df.columns):
            return []
        df.columns = [str(column).strip() for column in df.columns]
        normalized = [normalize_label(column) for column in df.columns]
        label = next((alias for alias in COMPOUND_ID_HEADERS if alias in normalized), normalized[0])
        if normalized.count(label) > 1:
            raise ValueError("У таблицы несколько одинаковых заголовков идентификатора образца.")
        id_column = df.columns[normalized.index(label)]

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
        return "\n\n".join(part.text for part in DataParser.note_blocks(file_bytes, filename))

    @staticmethod
    def note_blocks(file_bytes: bytes, filename: str, *,
                    schemes: list[SynthesisScheme] | None = None) -> list[NoteBlock]:
        if not filename.lower().endswith(".docx"):
            return [NoteBlock(line.strip(), paragraph=index)
                    for index, line in enumerate(DataParser.parse_text(file_bytes).splitlines(), start=1)
                    if line.strip()]

        document = DataParser._open_docx(file_bytes, filename)

        parts = []
        paragraph_number = table_number = 0
        for element in _body_blocks(document.element.body):
            if element.tag == qn("w:p"):
                paragraph_number += 1
                paragraph = Paragraph(element, document)
                heading = paragraph.style.name.startswith(("Title", "Heading"))
                fragments = ([paragraph.text.strip()] if schemes is None else
                             _synthesis_paragraph(paragraph, schemes, filename, paragraph_number=paragraph_number))
                parts.extend(NoteBlock(text, heading, paragraph_number) for text in fragments if text.strip())
            elif element.tag == qn("w:tbl"):
                table_number += 1
                if schemes is not None and element.xpath(".//a:blip | .//w:pict | .//w:object"):
                    for paragraph in element.xpath(".//w:p"):
                        fragments = _synthesis_paragraph(Paragraph(paragraph, document), schemes, filename,
                                                         table_number=table_number)
                        parts.extend(NoteBlock(text, table=table_number) for text in fragments if text.strip())
                elif (text := _table_text(Table(element, document))).strip():
                    parts.append(NoteBlock(text, table=table_number))
        return parts

    @staticmethod
    def _open_docx(file_bytes, filename):
        try:
            return Document(io.BytesIO(file_bytes))
        except (BadZipFile, PackageNotFoundError, KeyError, ValueError) as error:
            raise ValueError(f"Не удалось прочитать записку {filename}. Проверьте формат DOCX.") from error

    @staticmethod
    def parse_synthesis(file_bytes: bytes, filename: str) -> tuple[str, tuple[SynthesisScheme, ...]]:
        """Preserve text and diagram placements in the document body in source order."""
        if not filename.lower().endswith(".docx"):
            return DataParser.parse_text(file_bytes), ()
        schemes: list[SynthesisScheme] = []
        parts = DataParser.note_blocks(file_bytes, filename, schemes=schemes)
        return "\n\n".join(part.text for part in parts), tuple(schemes)

    @staticmethod
    def parse_text(file_bytes: bytes) -> str:
        if file_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return file_bytes.decode("utf-16")
        try:
            return file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            return file_bytes.decode("cp1251")


def _synthesis_paragraph(paragraph, schemes, filename, *, paragraph_number=None, table_number=None):
    p = paragraph._p
    if not p.xpath(".//a:blip | .//w:pict | .//w:object"):
        yield paragraph.text.strip()
        return
    place = f"абзац {paragraph_number}" if paragraph_number else f"таблица {table_number}"
    if p.xpath(".//w:pict | .//w:object"):
        raise ValueError(f"{filename}, {place}: сохраните объект схемы как встроенный PNG или JPEG.")
    text = []
    for node in p.iter():
        if node.tag == qn("w:t"):
            text.append(node.text or "")
        elif node.tag in {qn("w:br"), qn("w:cr"), qn("w:tab")}:
            text.append("\t" if node.tag == qn("w:tab") else "\n")
        elif node.tag == qn("a:blip"):
            yield "".join(text).strip()
            text.clear()
            relationship = node.get(qn("r:embed"))
            part = paragraph.part.related_parts.get(relationship)
            if part is None:
                raise ValueError(f"{filename}, {place}: схема должна быть встроена в DOCX.")
            try:
                image = Image.from_blob(part.blob)
                if image.content_type not in {"image/png", "image/jpeg"}:
                    raise ValueError("unsupported image type")
            except (InvalidImageStreamError, UnexpectedEndOfFileError, UnrecognizedImageError, ValueError) as error:
                raise ValueError(f"{filename}, {place}: сохраните схему как PNG или JPEG.") from error
            rectangle = node.getparent().find(qn("a:srcRect"))
            crop = (0, 0, 0, 0)
            if rectangle is not None:
                try:
                    crop = tuple(_crop_percentage(rectangle.get(side, "0")) for side in "ltrb")
                except ValueError as error:
                    raise ValueError(f"{filename}, {place}: некорректная обрезка схемы.") from error
            scheme = SynthesisScheme(len(schemes) + 1, part.blob, filename, paragraph_number, table_number, crop)
            schemes.append(scheme)
            yield scheme.marker
    yield "".join(text).strip()


def _body_blocks(container):
    """Include paragraphs and tables inside Word content controls."""
    for element in container:
        if element.tag in {qn("w:p"), qn("w:tbl")}:
            yield element
        elif element.tag == qn("w:sdt"):
            content = element.find(qn("w:sdtContent"))
            if content is not None:
                yield from _body_blocks(content)


def _table_text(table):
    def cell_text(cell):
        pieces = []
        for element in _body_blocks(cell._tc):
            if element.tag == qn("w:p"):
                pieces.append(Paragraph(element, cell).text)
            else:
                pieces.append(_table_text(Table(element, cell)))
        return " ".join(" ".join(pieces).split())

    return "\n".join("\t".join(cell_text(cell) for cell in row.cells) for row in table.rows)


def _crop_percentage(value: str) -> int:
    return round(float(value[:-1]) * 1000) if value.endswith("%") else int(value)
