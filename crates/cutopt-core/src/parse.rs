//! Panel list parsing: shop TSV with Japanese headers, CSV with or without a
//! header row, and JSON.

use csv::ReaderBuilder;

use crate::model::Panel;
use crate::text::{header_key, normalize, parse_bool, parse_number};

/// Parsed panels plus one message for every row that was skipped.
#[derive(Debug, Clone, Default)]
pub struct ParseOutput {
    pub panels: Vec<Panel>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Id,
    Name,
    OrderNo,
    NcNo,
    PiCode,
    Width,
    Height,
    Quantity,
    Material,
    Thickness,
    Rotation,
}

/// Header spellings, already in `header_key` form. The first matching column wins,
/// so `数量` picks the order quantity and not the later `NC数量`.
const ALIASES: &[(Field, &[&str])] = &[
    (Field::Id, &["id", "panelid", "パネルid"]),
    (Field::Name, &["部材名", "name", "panelname", "品名"]),
    (Field::OrderNo, &["製造番号", "製番", "orderno", "order"]),
    (Field::NcNo, &["ncno", "nc番号"]),
    (Field::PiCode, &["pi", "piコード", "picode"]),
    (Field::Width, &["w", "w寸法", "width", "幅"]),
    (Field::Height, &["h", "h寸法", "height", "高さ"]),
    (Field::Quantity, &["数量", "quantity", "qty"]),
    (Field::Material, &["色", "材質", "material"]),
    (Field::Thickness, &["板厚", "thickness", "t"]),
    (
        Field::Rotation,
        &["allowrotation", "rotation", "rotate", "回転"],
    ),
];

/// Column order assumed when the file has no header row.
const POSITIONAL: &[Field] = &[
    Field::Id,
    Field::Width,
    Field::Height,
    Field::Quantity,
    Field::Material,
    Field::Thickness,
    Field::PiCode,
];

struct Columns {
    index: Vec<(Field, usize)>,
}

impl Columns {
    fn from_header(header: &[String]) -> Columns {
        let keys: Vec<String> = header.iter().map(|h| header_key(h)).collect();
        let mut index = Vec::new();
        for (field, names) in ALIASES {
            // Aliases are in priority order: 部材名 beats 品名 when both exist.
            let found = names
                .iter()
                .find_map(|name| keys.iter().position(|k| k == name));
            if let Some(i) = found {
                index.push((*field, i));
            }
        }
        Columns { index }
    }

    fn positional() -> Columns {
        Columns {
            index: POSITIONAL
                .iter()
                .enumerate()
                .map(|(i, f)| (*f, i))
                .collect(),
        }
    }

    fn has(&self, field: Field) -> bool {
        self.index.iter().any(|(f, _)| *f == field)
    }

    fn get<'a>(&self, field: Field, row: &'a [String]) -> &'a str {
        self.index
            .iter()
            .find(|(f, _)| *f == field)
            .and_then(|(_, i)| row.get(*i))
            .map(|s| s.as_str())
            .unwrap_or("")
    }
}

/// Parse a panel list. JSON is detected by a leading `[` or `{`; otherwise the
/// text is read as tab- or comma-separated rows.
pub fn parse_panels(text: &str) -> Result<ParseOutput, String> {
    let text = text.trim_start_matches('\u{FEFF}');
    let first = text.trim_start().chars().next();
    match first {
        None => Err("入力が空です".to_string()),
        Some('[') | Some('{') => parse_json(text),
        Some(_) => parse_delimited(text),
    }
}

fn parse_json(text: &str) -> Result<ParseOutput, String> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Doc {
        List(Vec<Panel>),
        Wrapped { panels: Vec<Panel> },
    }
    let doc: Doc = serde_json::from_str(text).map_err(|e| format!("JSONを読めません: {e}"))?;
    let list = match doc {
        Doc::List(l) => l,
        Doc::Wrapped { panels } => panels,
    };
    let mut out = ParseOutput::default();
    for (i, panel) in list.into_iter().enumerate() {
        match panel.validate() {
            Ok(()) => out.panels.push(panel),
            Err(e) => out
                .warnings
                .push(format!("{}件目 ({}) をスキップ: {e}", i + 1, panel.id)),
        }
    }
    Ok(out)
}

/// Split tab- or comma-separated text into normalized cells. Blank lines and
/// `#` comment lines are dropped. The delimiter is a tab when the first line
/// has one, a comma otherwise.
pub(crate) fn read_table(text: &str) -> Result<Vec<Vec<String>>, String> {
    let text = text.trim_start_matches('\u{FEFF}');
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .collect();
    let Some(first_line) = lines.first() else {
        return Err("入力にデータ行がありません".to_string());
    };
    let delimiter = if first_line.contains('\t') {
        b'\t'
    } else {
        b','
    };

    let joined = lines.join("\n");
    let mut reader = ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(joined.as_bytes());

    let mut rows: Vec<Vec<String>> = Vec::new();
    for record in reader.records() {
        let record = record.map_err(|e| format!("行を読めません: {e}"))?;
        rows.push(record.iter().map(normalize).collect());
    }
    Ok(rows)
}

fn parse_delimited(text: &str) -> Result<ParseOutput, String> {
    let rows = read_table(text)?;

    // A header row has no number in the width position of a plain panel list.
    let headerless = rows[0].get(1).and_then(|s| parse_number(s)).is_some();
    let (columns, data) = if headerless {
        (Columns::positional(), &rows[..])
    } else {
        (Columns::from_header(&rows[0]), &rows[1..])
    };

    for required in [Field::Width, Field::Height] {
        if !columns.has(required) {
            return Err(format!(
                "見出し行に幅(W)と高さ(H)の列が必要です。見つかった見出し: {}",
                rows[0].join(" / ")
            ));
        }
    }

    let mut out = ParseOutput::default();
    for (i, row) in data.iter().enumerate() {
        let line_no = if headerless { i + 1 } else { i + 2 };
        match row_to_panel(&columns, row, line_no) {
            Ok(panel) => out.panels.push(panel),
            Err(e) => out.warnings.push(format!("{line_no}行目をスキップ: {e}")),
        }
    }
    Ok(out)
}

fn row_to_panel(columns: &Columns, row: &[String], line_no: usize) -> Result<Panel, String> {
    let width = parse_number(columns.get(Field::Width, row)).ok_or_else(|| {
        format!(
            "幅 '{}' が数値ではありません",
            columns.get(Field::Width, row)
        )
    })?;
    let height = parse_number(columns.get(Field::Height, row)).ok_or_else(|| {
        format!(
            "高さ '{}' が数値ではありません",
            columns.get(Field::Height, row)
        )
    })?;

    let quantity_text = columns.get(Field::Quantity, row);
    let quantity = if quantity_text.is_empty() {
        1
    } else {
        let q = parse_number(quantity_text)
            .ok_or_else(|| format!("数量 '{quantity_text}' が数値ではありません"))?;
        if q < 0.0 || q.fract() != 0.0 {
            return Err(format!("数量 '{quantity_text}' が正の整数ではありません"));
        }
        q as u32
    };

    let order_no = columns.get(Field::OrderNo, row).to_string();
    let nc_no = columns.get(Field::NcNo, row).to_string();
    let mut id = columns.get(Field::Id, row).to_string();
    if id.is_empty() {
        id = match (order_no.is_empty(), nc_no.is_empty()) {
            (false, false) => format!("{order_no}-{nc_no}"),
            (false, true) => format!("{order_no}-{line_no}"),
            (true, false) => nc_no.clone(),
            (true, true) => format!("row{line_no}"),
        };
    }

    let panel = Panel {
        id,
        name: columns.get(Field::Name, row).to_string(),
        order_no,
        nc_no,
        pi_code: columns.get(Field::PiCode, row).to_string(),
        width,
        height,
        quantity,
        material: columns.get(Field::Material, row).to_string(),
        thickness: parse_number(columns.get(Field::Thickness, row)).unwrap_or(0.0),
        allow_rotation: parse_bool(columns.get(Field::Rotation, row)).unwrap_or(true),
        cut_width: 0.0,
        cut_height: 0.0,
    };
    panel.validate()?;
    Ok(panel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_with_header() {
        let out = parse_panels(
            "ID,Width,Height,Quantity,Material,Thickness,PICode\n\
             Panel_968x712,968,712,12,SGCC,6.0,18131000\n\
             Panel_1200x400,1200,400,4,SGCC,6.0,\n",
        )
        .unwrap();
        assert!(out.warnings.is_empty());
        assert_eq!(out.panels.len(), 2);
        let p = &out.panels[0];
        assert_eq!(
            (p.id.as_str(), p.width, p.height, p.quantity),
            ("Panel_968x712", 968.0, 712.0, 12)
        );
        assert_eq!(
            (p.material.as_str(), p.thickness, p.pi_code.as_str()),
            ("SGCC", 6.0, "18131000")
        );
        assert_eq!(out.panels[1].pi_code, "");
    }

    #[test]
    fn csv_without_header_and_with_comments() {
        let out = parse_panels(
            "# Format: ID, Width, Height, Quantity, Material, Thickness, PICode\n\
             A, 968, 712, 12, SGCC, 6.0, 18131000\n\
             \n\
             B, 300, 500, 20, KW90, 0.5\n",
        )
        .unwrap();
        assert_eq!(out.panels.len(), 2);
        assert_eq!(out.panels[1].id, "B");
        assert_eq!(out.panels[1].material, "KW90");
        assert_eq!(out.panels[1].thickness, 0.5);
    }

    #[test]
    fn japanese_tsv() {
        let text = "製造番号\tPI\t部材名\tW\tH\t寸法3\t数量\t識別番号\t品名\t色\t板厚\t開始時刻\tNCNO\tNCPI\tNC部材名\tNC数量\tNC板厚\n\
                    562210\t77131000\tLUXﾊﾟﾈﾙ\t892\t576\t0\t16\t60\tＬＵＸﾊﾟﾈﾙ(鋼板)\tKW-300\t0.5\t8:40\t88049\t77131000\tLUXﾊﾟﾈﾙ\t99\t0.9\n\
                    553471\t77131000\tLUXﾊﾟﾈﾙ\t767.5\t571\t0\t2\t310\tＬＵＸﾊﾟﾈﾙ(鋼板)\tKW-90\t0.5\t8:48\t88698\t77131000\tLUXﾊﾟﾈﾙ\t2\t0.5\n";
        let out = parse_panels(text).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(out.panels.len(), 2);
        let p = &out.panels[0];
        assert_eq!(p.id, "562210-88049");
        assert_eq!(p.name, "LUXﾊﾟﾈﾙ");
        assert_eq!((p.width, p.height, p.quantity), (892.0, 576.0, 16));
        assert_eq!((p.material.as_str(), p.thickness), ("KW-300", 0.5));
        assert_eq!(p.pi_code, "77131000");
        assert_eq!(out.panels[1].width, 767.5);
    }

    #[test]
    fn full_width_headers() {
        let text = "製番\tＰＩコード\t品名\tＷ寸法\tＨ寸法\tNCNO\t数量\t色\t板厚\n\
                    559683\t77131000\tLUXﾊﾟﾈﾙ\t1192\t571\t87254\t2\tKW-90\t0.5\n";
        let out = parse_panels(text).unwrap();
        assert_eq!(out.panels.len(), 1);
        assert_eq!(out.panels[0].name, "LUXﾊﾟﾈﾙ");
        assert_eq!(out.panels[0].width, 1192.0);
    }

    #[test]
    fn bad_rows_are_reported_not_fatal() {
        let out = parse_panels(
            "id,width,height,quantity,material,thickness\n\
             ok,500,600,1,SGCC,6\n\
             tiny,10,600,1,SGCC,6\n\
             wide,3200,300,1,SGCC,6\n\
             nan,abc,300,1,SGCC,6\n\
             zero,500,600,0,SGCC,6\n",
        )
        .unwrap();
        assert_eq!(out.panels.len(), 1);
        assert_eq!(out.warnings.len(), 4);
        assert!(out.warnings[0].starts_with("3行目"));
    }

    #[test]
    fn panel_that_fits_when_turned_is_accepted_unless_rotation_is_off() {
        let out = parse_panels(
            "id,width,height,quantity,material,thickness,rotation\n\
             strip,1932,171,4,SGCC,0.5,1\n\
             fixed,1932,171,4,SGCC,0.5,0\n\
             square,1600,1600,1,SGCC,0.5,1\n",
        )
        .unwrap();
        let ids: Vec<&str> = out.panels.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["strip"]);
        assert_eq!(out.warnings.len(), 2);
        assert!(out.warnings[0].contains("幅 1932mm"));
    }

    #[test]
    fn json_list() {
        let out = parse_panels(
            r#"[{"id":"A","width":500,"height":600,"quantity":3,"material":"SGCC","thickness":6.0},
                {"id":"B","width":5,"height":600,"quantity":3}]"#,
        )
        .unwrap();
        assert_eq!(out.panels.len(), 1);
        assert!(out.panels[0].allow_rotation);
        assert_eq!(out.warnings.len(), 1);
    }

    #[test]
    fn missing_size_columns_is_an_error() {
        assert!(parse_panels("name,material\nfoo,SGCC\n").is_err());
        assert!(parse_panels("   ").is_err());
    }
}
