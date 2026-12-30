//! Master data: PI codes (blank expansion), material aliases and stock sheets.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::model::{fmt_mm, StockSheet, EPS};
use crate::parse::read_table;
use crate::text::{header_key, normalize, parse_bool, parse_number};

/// Expansion added to the finished size to get the blank size for one PI code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PiCode {
    pub pi_code: String,
    #[serde(default)]
    pub w_expansion: f64,
    #[serde(default)]
    pub h_expansion: f64,
    #[serde(default)]
    pub description: String,
}

/// PI code table.
#[derive(Debug, Clone, Default)]
pub struct PiTable {
    codes: HashMap<String, PiCode>,
}

impl PiTable {
    /// Load from the JSON array used by the existing system (`data/pi_codes.json`).
    pub fn from_json(json: &str) -> Result<Self, String> {
        let list: Vec<PiCode> =
            serde_json::from_str(json).map_err(|e| format!("PIコードJSONを読めません: {e}"))?;
        Ok(Self::from_codes(list))
    }

    pub fn from_codes(list: Vec<PiCode>) -> Self {
        let codes = list
            .into_iter()
            .map(|c| (normalize(&c.pi_code), c))
            .collect();
        PiTable { codes }
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn get(&self, code: &str) -> Option<&PiCode> {
        self.codes.get(&normalize(code))
    }

    /// Blank size for a finished size, or `None` when the code is unknown.
    pub fn expand(&self, code: &str, width: f64, height: f64) -> Option<(f64, f64)> {
        self.get(code)
            .map(|c| (width + c.w_expansion, height + c.h_expansion))
    }
}

/// Maps what an order calls a material to the name used in the inventory:
/// other spellings (`KW-90`, `ＫＷ９０` → `KW90`) and colours that are cut from
/// a material with another name (`KWN-20` → `SECC`).
#[derive(Debug, Clone, Default)]
pub struct MaterialMap {
    aliases: HashMap<String, String>,
    /// The pairs as written, sorted by alias, for editing and saving.
    entries: Vec<(String, String)>,
}

impl MaterialMap {
    /// Load from a JSON object of `alias: canonical` pairs
    /// (`config/material_mapping.json`).
    pub fn from_json(json: &str) -> Result<Self, String> {
        let raw: HashMap<String, String> = serde_json::from_str(json)
            .map_err(|e| format!("材質マッピングJSONを読めません: {e}"))?;
        Ok(Self::from_entries(raw))
    }

    /// Build from `(alias, canonical)` pairs. A later pair replaces an earlier
    /// one with the same alias.
    pub fn from_entries(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut by_key: HashMap<String, (String, String)> = HashMap::new();
        for (alias, material) in pairs {
            by_key.insert(
                Self::key(&alias),
                (alias.trim().to_string(), material.trim().to_string()),
            );
        }
        let aliases = by_key
            .iter()
            .map(|(key, (_, material))| (key.clone(), normalize(material)))
            .collect();
        let mut entries: Vec<(String, String)> = by_key.into_values().collect();
        entries.sort();
        MaterialMap { aliases, entries }
    }

    /// The `(alias, canonical)` pairs, sorted by alias.
    pub fn entries(&self) -> &[(String, String)] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The master file: a JSON object of `alias: canonical` pairs.
    pub fn to_json(&self) -> String {
        let object: serde_json::Map<String, serde_json::Value> = self
            .entries
            .iter()
            .map(|(alias, material)| (alias.clone(), material.clone().into()))
            .collect();
        serde_json::to_string_pretty(&object).expect("plain values always serialize")
    }

    /// The form two names are compared in: `kw-90` and `ＫＷ－９０` are one alias.
    pub fn key(s: &str) -> String {
        normalize(s).to_uppercase()
    }

    /// Canonical material name. Unknown names are returned normalized and
    /// upper-cased so that `kw90` and `KW90` still meet.
    pub fn canonical(&self, material: &str) -> String {
        let key = Self::key(material);
        match self.aliases.get(&key) {
            Some(v) => v.clone(),
            None => key,
        }
    }
}

/// Stock sheets on hand.
#[derive(Debug, Clone, Default)]
pub struct Inventory {
    sheets: Vec<StockSheet>,
}

impl Inventory {
    /// Load from the JSON array used by the existing system
    /// (`config/material_inventory.json`).
    pub fn from_json(json: &str) -> Result<Self, String> {
        let sheets: Vec<StockSheet> =
            serde_json::from_str(json).map_err(|e| format!("材料在庫JSONを読めません: {e}"))?;
        Ok(Inventory { sheets })
    }

    pub fn from_sheets(sheets: Vec<StockSheet>) -> Self {
        Inventory { sheets }
    }

    /// Every registered sheet, in file order.
    pub fn sheets(&self) -> &[StockSheet] {
        &self.sheets
    }

    pub fn len(&self) -> usize {
        self.sheets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sheets.is_empty()
    }

    /// Stock sizes for one material block, smallest area first. `materials`
    /// folds the stock's own material name, so a sheet registered as `SE/E24`
    /// serves a block named `SECC` when the alias table says so.
    pub fn stocks_for(
        &self,
        materials: &MaterialMap,
        material: &str,
        thickness: f64,
    ) -> Vec<StockSheet> {
        let mut out: Vec<StockSheet> = self
            .sheets
            .iter()
            .filter(|s| {
                s.enabled
                    && s.availability > 0
                    && (s.thickness - thickness).abs() < EPS
                    && materials
                        .canonical(&s.material)
                        .eq_ignore_ascii_case(material)
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| a.area().total_cmp(&b.area()).then(a.code.cmp(&b.code)));
        out
    }

    /// The master file: a JSON array with the key names the existing data uses.
    pub fn to_json(&self) -> String {
        let rows: Vec<serde_json::Value> = self
            .sheets
            .iter()
            .map(|s| {
                let mut row = serde_json::json!({
                    "material_code": s.code,
                    "material_type": s.material,
                    "thickness": s.thickness,
                    "width": s.width,
                    "height": s.height,
                    "area": s.area(),
                    "cost_per_sheet": s.cost,
                    "enabled": s.enabled,
                });
                // No number means "as many as needed".
                if s.availability != u32::MAX {
                    row["availability"] = s.availability.into();
                }
                row
            })
            .collect();
        serde_json::to_string_pretty(&rows).expect("plain values always serialize")
    }

    /// The table as tab- or comma-separated text with Japanese headers, for
    /// spreadsheets.
    pub fn to_table(&self, delimiter: char) -> String {
        let field = |text: &str| {
            if text.contains([delimiter, '"', '\n', '\r']) {
                format!("\"{}\"", text.replace('"', "\"\""))
            } else {
                text.to_string()
            }
        };
        let mut out = TABLE_HEADER.join(&delimiter.to_string());
        out.push('\n');
        for s in &self.sheets {
            let cells = [
                if s.enabled { "1" } else { "0" }.to_string(),
                field(&s.code),
                field(&s.material),
                fmt_mm(s.thickness),
                fmt_mm(s.width),
                fmt_mm(s.height),
                fmt_mm(s.cost),
                if s.availability == u32::MAX {
                    String::new()
                } else {
                    s.availability.to_string()
                },
            ];
            out.push_str(&cells.join(&delimiter.to_string()));
            out.push('\n');
        }
        out
    }

    /// Read a material table from tab- or comma-separated text. The header
    /// row is required; 材質, 板厚, 幅 and 高さ (or T / W / H) must be there.
    /// Rows that cannot be used are skipped with a message.
    pub fn from_table(text: &str) -> Result<(Inventory, Vec<String>), String> {
        let rows = read_table(text)?;
        let keys: Vec<String> = rows[0].iter().map(|h| header_key(h)).collect();
        let column = |names: &[&str]| {
            names
                .iter()
                .find_map(|name| keys.iter().position(|k| k == name))
        };
        let code = column(&["資材コード", "資材コー", "materialcode", "code"]);
        let material = column(&["材質", "materialtype", "material"]);
        let thickness = column(&["板厚", "t", "thickness"]);
        let width = column(&["幅", "w", "width"]);
        let height = column(&["高さ", "h", "height"]);
        let cost = column(&["単価", "costpersheet", "cost"]);
        let availability = column(&["在庫数", "在庫", "availability"]);
        let enabled = column(&["使用", "enabled"]);
        let (Some(material), Some(thickness), Some(width), Some(height)) =
            (material, thickness, width, height)
        else {
            return Err(format!(
                "見出し行に 材質・板厚・幅・高さ の列が必要です。見つかった見出し: {}",
                rows[0].join(" / ")
            ));
        };

        let mut sheets = Vec::new();
        let mut warnings = Vec::new();
        for (i, row) in rows.iter().enumerate().skip(1) {
            let cell = |index: Option<usize>| {
                index
                    .and_then(|i| row.get(i))
                    .map(|s| s.as_str())
                    .unwrap_or("")
            };
            let number = |index: usize, name: &str| {
                parse_number(cell(Some(index)))
                    .filter(|v| *v > 0.0)
                    .ok_or_else(|| {
                        format!("{name} '{}' が正の数値ではありません", cell(Some(index)))
                    })
            };
            let parsed = (|| {
                let name = cell(Some(material));
                if name.is_empty() {
                    return Err("材質が空です".to_string());
                }
                let availability = match cell(availability) {
                    "" => u32::MAX,
                    text => parse_number(text)
                        .filter(|v| *v >= 0.0 && v.fract() == 0.0)
                        .map(|v| v as u32)
                        .ok_or_else(|| format!("在庫数 '{text}' が 0 以上の整数ではありません"))?,
                };
                let cost = match cell(cost) {
                    "" => 0.0,
                    text => parse_number(text)
                        .filter(|v| *v >= 0.0)
                        .ok_or_else(|| format!("単価 '{text}' が 0 以上の数値ではありません"))?,
                };
                Ok(StockSheet {
                    code: cell(code).to_string(),
                    material: name.to_string(),
                    thickness: number(thickness, "板厚")?,
                    width: number(width, "幅")?,
                    height: number(height, "高さ")?,
                    cost,
                    availability,
                    enabled: parse_bool(cell(enabled)).unwrap_or(true),
                    remnant: false,
                })
            })();
            match parsed {
                Ok(sheet) => sheets.push(sheet),
                Err(e) => warnings.push(format!("{}行目をスキップ: {e}", i + 1)),
            }
        }
        Ok((Inventory { sheets }, warnings))
    }
}

/// Column headers written by [`Inventory::to_table`].
pub const TABLE_HEADER: [&str; 8] = [
    "使用",
    "資材コード",
    "材質",
    "板厚",
    "幅",
    "高さ",
    "単価",
    "在庫数",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_expansion() {
        let table = PiTable::from_json(
            r#"[{"pi_code":"77131000","h_expansion":41.0,"w_expansion":76.0,"description":"LUX"}]"#,
        )
        .unwrap();
        assert_eq!(table.expand("77131000", 892.0, 571.0), Some((968.0, 612.0)));
        assert_eq!(
            table.expand("７７１３１０００", 892.0, 571.0),
            Some((968.0, 612.0))
        );
        assert_eq!(table.expand("00000000", 892.0, 571.0), None);
    }

    #[test]
    fn material_map_round_trips_through_json() {
        let map = MaterialMap::from_json(r#"{"KW-90":"KW90","KWN-20":"SECC"}"#).unwrap();
        assert_eq!(
            map.entries(),
            [
                ("KW-90".to_string(), "KW90".to_string()),
                ("KWN-20".to_string(), "SECC".to_string())
            ]
        );
        let again = MaterialMap::from_json(&map.to_json()).unwrap();
        assert_eq!(again.entries(), map.entries());
        assert_eq!(again.canonical("ｋｗｎ－２０"), "SECC");

        // A later pair replaces an earlier one with the same name.
        let map = MaterialMap::from_entries([
            ("NT-43".to_string(), "SECC".to_string()),
            ("nt-43".to_string(), "KW90".to_string()),
        ]);
        assert_eq!(map.len(), 1);
        assert_eq!(map.canonical("NT-43"), "KW90");
    }

    #[test]
    fn material_aliases() {
        let map = MaterialMap::from_json(r#"{"KW-90":"KW90","SE/E24":"SECC"}"#).unwrap();
        assert_eq!(map.canonical("KW-90"), "KW90");
        assert_eq!(map.canonical("ｋｗ-９０"), "KW90");
        assert_eq!(map.canonical("se/e24"), "SECC");
        assert_eq!(map.canonical("unknown-x"), "UNKNOWN-X");
    }

    #[test]
    fn inventory_lookup() {
        let inv = Inventory::from_json(
            r#"[
              {"material_code":"A","material_type":"KW90","thickness":0.5,"width":968,"height":2062,"cost_per_sheet":15000,"availability":999},
              {"material_code":"B","material_type":"KW90","thickness":0.5,"width":968,"height":612,"availability":999},
              {"material_code":"C","material_type":"KW90","thickness":0.6,"width":968,"height":612,"availability":999},
              {"material_code":"D","material_type":"KW90","thickness":0.5,"width":968,"height":900,"availability":0}
            ]"#,
        )
        .unwrap();
        let stocks = inv.stocks_for(&MaterialMap::default(), "KW90", 0.5);
        assert_eq!(
            stocks.iter().map(|s| s.code.as_str()).collect::<Vec<_>>(),
            ["B", "A"]
        );
        assert_eq!(stocks[1].label(), "KW90 0.5X968X2062");
    }

    #[test]
    fn stock_material_names_are_folded_like_panel_ones() {
        let map = MaterialMap::from_json(r#"{"SE/E24":"SECC","KW-90":"KW90"}"#).unwrap();
        let (inv, warnings) = Inventory::from_table(
            "資材コード\t材質\tT\tW\tH\n021251\tSE/E24\t0.60 \t968\t2062\n064711\tKW-90\t0.5\t968\t2062\n",
        )
        .unwrap();
        assert!(warnings.is_empty());
        let stocks = inv.stocks_for(&map, "SECC", 0.6);
        assert_eq!(stocks.len(), 1);
        // The sheet keeps the name it was registered under.
        assert_eq!(stocks[0].label(), "SE/E24 0.6X968X2062");
        assert_eq!(inv.stocks_for(&map, "KW90", 0.5)[0].code, "064711");
        assert!(inv.stocks_for(&map, "SECC", 0.5).is_empty());
    }

    #[test]
    fn table_and_json_round_trip() {
        let (inv, warnings) = Inventory::from_table(
            "使用,資材コード,材質,板厚,幅,高さ,単価,在庫数\n\
             1,A-1,KW90,0.5,968,2062,15000,999\n\
             0,\"B,2\",KW90,0.5,1268,3000.5,,\n\
             1,C,,0.5,968,2062,1,1\n\
             1,D,KW90,x,968,2062,1,1\n\
             1,E,KW90,0.5,968,2062,1,-3\n",
        )
        .unwrap();
        assert_eq!(inv.len(), 2);
        assert_eq!(warnings.len(), 3);
        assert!(warnings[0].starts_with("4行目"));
        let b = &inv.sheets()[1];
        assert_eq!(
            (b.code.as_str(), b.enabled, b.availability, b.cost),
            ("B,2", false, u32::MAX, 0.0)
        );
        assert_eq!(b.height, 3000.5);

        for delimiter in [',', '\t'] {
            let text = inv.to_table(delimiter);
            assert!(text.starts_with("使用"));
            let (back, warnings) = Inventory::from_table(&text).unwrap();
            assert!(warnings.is_empty());
            assert_eq!(back.sheets(), inv.sheets());
        }
        let back = Inventory::from_json(&inv.to_json()).unwrap();
        assert_eq!(back.sheets(), inv.sheets());
        // Files written before the 使用 column existed load as "in use".
        let old = Inventory::from_json(r#"[{"material_code":"A","material_type":"KW90","thickness":0.5,"width":968,"height":2062}]"#).unwrap();
        assert!(old.sheets()[0].enabled);

        assert!(Inventory::from_table("資材コード,材質\nA,KW90\n").is_err());
    }
}
