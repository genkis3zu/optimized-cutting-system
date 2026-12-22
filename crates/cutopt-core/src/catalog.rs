//! Master data: PI codes (blank expansion), material aliases and stock sheets.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::model::{StockSheet, EPS};
use crate::text::normalize;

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

/// Maps the many spellings of a material (`KW-90`, `ＫＷ９０`) to the name used
/// in the inventory (`KW90`).
#[derive(Debug, Clone, Default)]
pub struct MaterialMap {
    aliases: HashMap<String, String>,
}

impl MaterialMap {
    /// Load from a JSON object of `alias: canonical` pairs
    /// (`config/material_mapping.json`).
    pub fn from_json(json: &str) -> Result<Self, String> {
        let raw: HashMap<String, String> = serde_json::from_str(json)
            .map_err(|e| format!("材質マッピングJSONを読めません: {e}"))?;
        let aliases = raw
            .into_iter()
            .map(|(k, v)| (Self::key(&k), normalize(&v)))
            .collect();
        Ok(MaterialMap { aliases })
    }

    fn key(s: &str) -> String {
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

    pub fn len(&self) -> usize {
        self.sheets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sheets.is_empty()
    }

    /// Stock sizes for one material block, smallest area first.
    pub fn stocks_for(&self, material: &str, thickness: f64) -> Vec<StockSheet> {
        let mut out: Vec<StockSheet> = self
            .sheets
            .iter()
            .filter(|s| {
                s.availability > 0
                    && s.material.eq_ignore_ascii_case(material)
                    && (s.thickness - thickness).abs() < EPS
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| a.area().total_cmp(&b.area()).then(a.code.cmp(&b.code)));
        out
    }
}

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
        let stocks = inv.stocks_for("KW90", 0.5);
        assert_eq!(
            stocks.iter().map(|s| s.code.as_str()).collect::<Vec<_>>(),
            ["B", "A"]
        );
        assert_eq!(stocks[1].label(), "KW90 0.5X968X2062");
    }
}
