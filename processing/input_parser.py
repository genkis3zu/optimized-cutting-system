#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel input file parser
パネル入力ファイルのパーサー

Two kinds of text files are understood:

1. Files with a header row. Columns are matched by name, so their order and
   any extra columns do not matter. This covers the production export
   (製造番号 / PI / W / H / 数量 / 色 / 板厚 …, see sample_data/input.txt) and
   plain CSV such as "ID,Width,Height,Quantity,Material,Thickness,PICode".
   The production export names a colour (色) rather than a material: the stock
   material comes from the colour -> material table, or from the material
   table's own names when the colour is spelled like one (KW-90 = KW90).
2. Files without a recognizable header. Values are taken by position:
   the first two numbers are width and height, then quantity and thickness.
"""

import csv
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

FORMAT_AUTO = 'Auto-detect'
FORMAT_CSV = 'CSV'
FORMAT_TSV = 'TSV (Tab)'
FORMAT_CUSTOM = 'Custom Delimiter'

DEFAULT_MATERIAL = 'SGCC'
DEFAULT_THICKNESS = 6.0
DEFAULT_PRIORITY = 5
# Shown when a file has a material column but the cell is empty
UNSPECIFIED_MATERIAL = '未指定'

# Header names (normalized: NFKC, lower case, no spaces/underscores) for each field.
# Earlier names win when a file has several candidates (e.g. 材質 over 色).
HEADER_ALIASES: Dict[str, List[str]] = {
    'id': ['id', 'panelid', 'パネルid', '製造番号', '製番'],
    'pi_code': ['pi', 'picode', 'piコード'],
    'width': ['width', 'w', '幅', 'w寸法', 'finishedwidth', '完成w'],
    'height': ['height', 'h', '高さ', 'h寸法', 'finishedheight', '完成h'],
    'quantity': ['quantity', 'qty', '数量'],
    'material': ['material', 'materialtype', '材質'],
    # Colour of the order. Without a 材質 column the material is derived from it.
    'color': ['color', 'colour', '色'],
    'thickness': ['thickness', 't', '板厚'],
    'priority': ['priority', '優先度'],
    # Row number of the NC program: unique per row, used to tell apart rows of one 製造番号
    'row_key': ['ncno'],
}


@dataclass
class SkippedLine:
    """
    Line of the file that did not become a panel
    パネルにならなかった行
    """
    line_number: int
    text: str
    reason: str


@dataclass
class ParseResult:
    """
    Result of parsing a panel input file
    パネル入力ファイルの解析結果
    """
    rows: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[SkippedLine] = field(default_factory=list)
    has_header: bool = False
    delimiter: str = ','
    # Field name -> header text as written in the file (header files only)
    columns: Dict[str, str] = field(default_factory=dict)


def normalize_key(text: str) -> str:
    """Normalize a header name or material name for comparison"""
    text = unicodedata.normalize('NFKC', text or '').strip().lower()
    return text.replace(' ', '').replace('_', '').replace('-', '')


def canonical_material(name: str, known_materials: Optional[Iterable[str]] = None) -> str:
    """
    Spell a material the way the material table does (e.g. KW-90 -> KW90)
    材質名を材料表の表記に合わせる（例: KW-90 -> KW90）
    """
    name = unicodedata.normalize('NFKC', name or '').strip()
    if not name:
        return name
    for known in known_materials or []:
        if normalize_key(known) == normalize_key(name):
            return known
    return name


def alias_lookup(material_aliases: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Colour -> material table keyed for loose comparison (KWN-20, kwn20 and ＫＷＮ－２０ are one colour)"""
    return {normalize_key(color): material for color, material in (material_aliases or {}).items()}


def resolve_material(
    name: str,
    known_materials: Optional[Iterable[str]] = None,
    material_aliases: Optional[Dict[str, str]] = None
) -> Tuple[str, str]:
    """
    Work out the stock material for a material or colour name
    材質名または色名から、板取りする材質を求める

    Returns:
        (material, color): when the name is a colour in the colour -> material
        table, material is the mapped material and color is the name; otherwise
        material is the name spelled the way the material table does and color is ''.
    """
    name = unicodedata.normalize('NFKC', name or '').strip()
    mapped = alias_lookup(material_aliases).get(normalize_key(name)) if name else None
    if mapped and normalize_key(mapped) != normalize_key(name):
        return canonical_material(mapped, known_materials), name
    return canonical_material(name, known_materials), ''


def detect_delimiter(lines: List[str], format_type: str = FORMAT_AUTO) -> str:
    """Pick the column delimiter for the file"""
    if format_type == FORMAT_CSV:
        return ','
    if format_type == FORMAT_TSV:
        return '\t'

    sample = lines[0] if lines else ''
    for candidate in ('\t', ';', '|'):
        if sample.count(candidate) >= 3:
            return candidate
    return ','


def _split(line: str, delimiter: str) -> List[str]:
    """Split one line into stripped cells (quotes are honoured)"""
    return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]


def _to_number(text: str) -> Optional[float]:
    """Parse a number written with full-width digits or thousands separators"""
    text = unicodedata.normalize('NFKC', text or '').strip().replace(',', '')
    try:
        return float(text)
    except ValueError:
        return None


def _tidy(number: float):
    """968.0 -> 968, 767.5 -> 767.5"""
    return int(number) if float(number).is_integer() else number


def map_header(cells: List[str]) -> Dict[str, int]:
    """
    Map field names to column indexes for a header row
    ヘッダー行から 項目名 -> 列番号 の対応を作る

    Returns an empty dict when the row is not a header (no width and height columns).
    """
    normalized = [normalize_key(cell) for cell in cells]
    mapping: Dict[str, int] = {}

    for field_name, aliases in HEADER_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                mapping[field_name] = normalized.index(alias)  # first column with that name
                break

    if 'width' not in mapping or 'height' not in mapping:
        return {}
    return mapping


def parse_panel_text(
    content: str,
    format_type: str = FORMAT_AUTO,
    known_materials: Optional[Iterable[str]] = None,
    material_aliases: Optional[Dict[str, str]] = None
) -> ParseResult:
    """
    Parse the text of a panel input file into panel rows
    パネル入力ファイルのテキストをパネル行に変換

    Each row is a dict with the keys the panel grid uses:
    id, width, height, quantity, material, color, thickness, priority, rotation, pi_code.
    Size limits are not checked here; that is the Panel model's job.

    material_aliases is the colour -> material table (色と材質の対応): a row whose
    colour is in it gets the mapped material and keeps the colour in "color".
    """
    numbered_lines = [
        (number, line.strip())
        for number, line in enumerate(content.lstrip('\ufeff').splitlines(), start=1)
        if line.strip()
    ]
    if not numbered_lines:
        return ParseResult()

    delimiter = detect_delimiter([line for _, line in numbered_lines], format_type)
    known_materials = list(known_materials or [])

    first_cells = _split(numbered_lines[0][1], delimiter)
    header = map_header(first_cells)
    if header:
        result = ParseResult(
            has_header=True,
            delimiter=delimiter,
            columns={name: first_cells[index] for name, index in header.items()}
        )
        _parse_with_header(numbered_lines[1:], delimiter, header, known_materials, material_aliases, result)
    else:
        result = ParseResult(has_header=False, delimiter=delimiter)
        _parse_by_position(numbered_lines, delimiter, known_materials, material_aliases, result)

    _make_ids_unique(result.rows)
    return result


def _parse_with_header(numbered_lines, delimiter, header, known_materials, material_aliases,
                       result: ParseResult) -> None:
    """Rows of a file whose columns were identified by name"""

    def cell(cells: List[str], name: str) -> str:
        index = header.get(name)
        return cells[index] if index is not None and index < len(cells) else ''

    for line_number, line in numbered_lines:
        cells = _split(line, delimiter)

        width = _to_number(cell(cells, 'width'))
        height = _to_number(cell(cells, 'height'))
        if width is None or height is None:
            result.skipped.append(SkippedLine(line_number, line, '幅・高さが数値ではありません'))
            continue

        quantity_text = cell(cells, 'quantity')
        quantity = _to_number(quantity_text) if quantity_text else 1
        if quantity is None or quantity < 1 or not float(quantity).is_integer():
            result.skipped.append(SkippedLine(line_number, line, f'数量が正しくありません（{quantity_text}）'))
            continue

        thickness_text = cell(cells, 'thickness')
        thickness = _to_number(thickness_text) if thickness_text else DEFAULT_THICKNESS
        if thickness is None or thickness <= 0:
            result.skipped.append(SkippedLine(line_number, line, f'板厚が正しくありません（{thickness_text}）'))
            continue

        priority = _to_number(cell(cells, 'priority'))

        # 材質 column first; without one the colour decides the material
        color = unicodedata.normalize('NFKC', cell(cells, 'color')).strip()
        if cell(cells, 'material'):
            material, alias_color = resolve_material(cell(cells, 'material'), known_materials, material_aliases)
            color = color or alias_color
        elif color:
            material, _ = resolve_material(color, known_materials, material_aliases)
        elif 'material' in header or 'color' in header:
            material = UNSPECIFIED_MATERIAL
        else:
            material = DEFAULT_MATERIAL

        panel_id = cell(cells, 'id')
        row_key = cell(cells, 'row_key')
        if panel_id and row_key:
            panel_id = f'{panel_id}-{row_key}'

        result.rows.append({
            'id': panel_id or f'Panel_{line_number}',
            'width': _tidy(width),
            'height': _tidy(height),
            'quantity': int(quantity),
            'material': material,
            'color': color,
            'thickness': thickness,
            'priority': int(priority) if priority is not None and 1 <= priority <= 10 else DEFAULT_PRIORITY,
            'rotation': True,
            'pi_code': unicodedata.normalize('NFKC', cell(cells, 'pi_code')).strip(),
        })


def _parse_by_position(numbered_lines, delimiter, known_materials, material_aliases,
                       result: ParseResult) -> None:
    """Rows of a file without a recognizable header: values are taken by position"""
    header_names = ['id', 'width', 'height', 'panel', 'quantity', 'material']
    known_material_words = ['SGCC', 'SPCC', 'SS400', 'SUS', 'SECC', 'SE/E']

    for position, (line_number, line) in enumerate(numbered_lines):
        cells = _split(line, delimiter)

        # A first line naming the columns (e.g. a "# Format: ID, Width, ..." comment) is not data
        if position == 0 and any(cell.lower() in header_names for cell in cells):
            continue

        if len(cells) < 3:
            if not line.startswith('#'):
                result.skipped.append(SkippedLine(line_number, line, '列が足りません（幅・高さ・数量が必要です）'))
            continue

        numbers = [number for number in (_to_number(cell) for cell in cells) if number is not None]
        if len(numbers) < 2:
            if not line.startswith('#'):
                result.skipped.append(SkippedLine(line_number, line, '幅・高さが見つかりません'))
            continue

        first_is_number = _to_number(cells[0]) is not None
        row = {
            'id': cells[0] if cells[0] and not first_is_number else f'Panel_{line_number}',
            'width': _tidy(numbers[0]),
            'height': _tidy(numbers[1]),
            'quantity': int(numbers[2]) if len(numbers) >= 3 else 1,
            'material': DEFAULT_MATERIAL,
            'color': '',
            'thickness': numbers[3] if len(numbers) >= 4 else DEFAULT_THICKNESS,
            'priority': DEFAULT_PRIORITY,
            'rotation': True,
            'pi_code': '',
        }

        # Material: a known material word, else the first short text cell that is not the id
        for cell in cells:
            if len(cell) > 1 and _to_number(cell) is None:
                if any(word in cell.upper() for word in known_material_words):
                    row['material'] = cell
                    break
                if cell != row['id'] and len(cell) < 20:
                    row['material'] = cell
                    break
        row['material'], row['color'] = resolve_material(row['material'], known_materials, material_aliases)

        # PI code: an all-digit cell of 8 or more digits
        for cell in cells:
            if cell.isdigit() and len(cell) >= 8:
                row['pi_code'] = cell
                break

        if row['quantity'] < 1:
            result.skipped.append(SkippedLine(line_number, line, f"数量が正しくありません（{row['quantity']}）"))
            continue

        result.rows.append(row)


def _make_ids_unique(rows: List[Dict[str, Any]]) -> None:
    """Give repeated ids a numeric suffix (ID, ID-2, ID-3, ...) so every row can be told apart"""
    used = set()
    for row in rows:
        base = row['id']
        candidate, counter = base, 1
        while candidate in used:
            counter += 1
            candidate = f'{base}-{counter}'
        row['id'] = candidate
        used.add(candidate)
