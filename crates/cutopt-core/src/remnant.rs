//! Remnants in stock (残材在庫): leftovers of earlier plans that later plans
//! cut from before opening a new sheet.
//!
//! A plan lists what it leaves on every sheet ([`SheetLayout::offcuts`]).
//! [`RemnantStock::carry_over`] closes the loop when a plan is confirmed: the
//! remnants the plan cut from leave the stock, and the leftovers worth keeping
//! enter it.

use serde::{Deserialize, Serialize};

use crate::catalog::MaterialMap;
use crate::model::{fmt_mm, Solution, StockSheet, EPS};
use crate::parse::read_table;
use crate::text::{header_key, parse_bool, parse_number};

/// One kind of leftover piece on hand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Remnant {
    /// Number written on the piece (残材番号), unique in the stock.
    pub id: String,
    /// Material as the sheet it came from was registered.
    pub material: String,
    pub thickness: f64,
    /// Size along the original sheet's width and height (mm). Kept as cut, so
    /// panels that may not be turned stay in the right direction.
    pub width: f64,
    pub height: f64,
    /// Pieces of this size on hand.
    #[serde(default = "one")]
    pub quantity: u32,
    /// Unticked rows stay registered but are not cut from.
    #[serde(default = "yes")]
    pub enabled: bool,
    /// Date the piece entered the stock, as text (登録日).
    #[serde(default)]
    pub registered_on: String,
    /// Plan and sheet it was left by (由来).
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub note: String,
}

fn one() -> u32 {
    1
}

fn yes() -> bool {
    true
}

impl Remnant {
    pub fn area(&self) -> f64 {
        self.width * self.height
    }

    fn check(&self, row_no: usize) -> Result<(), String> {
        let positive = |value: f64, name: &str| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(format!("{row_no}行目: {name}は正の数値で入力してください"))
            }
        };
        if self.id.trim().is_empty() {
            return Err(format!("{row_no}行目: 残材番号を入力してください"));
        }
        if self.material.trim().is_empty() {
            return Err(format!("{row_no}行目: 材質を入力してください"));
        }
        positive(self.thickness, "板厚")?;
        positive(self.width, "幅")?;
        positive(self.height, "高さ")
    }
}

/// Leftovers of one size that a plan leaves on sheets of one material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffcutGroup {
    /// Material of the sheets they are left on, as registered.
    pub material: String,
    pub thickness: f64,
    pub width: f64,
    pub height: f64,
    pub count: u32,
    /// Sheet size they come from (the first one, when several leave this size).
    #[serde(default)]
    pub from: String,
}

impl OffcutGroup {
    pub fn short_side(&self) -> f64 {
        self.width.min(self.height)
    }

    fn same_size(&self, other: &OffcutGroup) -> bool {
        self.material == other.material
            && (self.thickness - other.thickness).abs() <= EPS
            && (self.width - other.width).abs() <= EPS
            && (self.height - other.height).abs() <= EPS
    }
}

/// What a plan leaves, grouped by material and size, largest first.
pub fn offcut_groups(solution: &Solution) -> Vec<OffcutGroup> {
    let mut out: Vec<OffcutGroup> = Vec::new();
    for sheet in solution.materials.iter().flat_map(|m| &m.sheets) {
        for offcut in &sheet.offcuts {
            let group = OffcutGroup {
                material: sheet.stock.material.clone(),
                thickness: sheet.stock.thickness,
                width: offcut.w,
                height: offcut.h,
                count: 1,
                from: sheet.stock.label(),
            };
            match out.iter_mut().find(|g| g.same_size(&group)) {
                Some(found) => found.count += 1,
                None => out.push(group),
            }
        }
    }
    out.sort_by(|a, b| {
        (b.width * b.height)
            .total_cmp(&(a.width * a.height))
            .then(a.material.cmp(&b.material))
            .then(a.thickness.total_cmp(&b.thickness))
    });
    out
}

/// Pieces of one remnant that a plan cuts from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsedRemnant {
    pub id: String,
    pub label: String,
    pub count: u32,
}

/// The remnants a plan cuts from, in the order the plan lists them.
pub fn used_remnants(solution: &Solution) -> Vec<UsedRemnant> {
    let mut out: Vec<UsedRemnant> = Vec::new();
    for sheet in solution.materials.iter().flat_map(|m| &m.sheets) {
        if !sheet.stock.remnant {
            continue;
        }
        match out.iter_mut().find(|u| u.id == sheet.stock.code) {
            Some(found) => found.count += 1,
            None => out.push(UsedRemnant {
                id: sheet.stock.code.clone(),
                label: sheet.stock.label(),
                count: 1,
            }),
        }
    }
    out
}

/// What [`RemnantStock::carry_over`] did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CarryOver {
    /// Pieces taken out of the stock because the plan cuts from them.
    pub used: u32,
    /// Pieces put into the stock.
    pub added: u32,
    /// Numbers given to the new rows.
    pub added_ids: Vec<String>,
    /// Things that did not match the stock, e.g. a remnant the plan cuts from
    /// that is no longer registered.
    pub problems: Vec<String>,
}

/// The remnants on hand.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RemnantStock {
    items: Vec<Remnant>,
}

/// Column headers written by [`RemnantStock::to_table`].
pub const REMNANT_HEADER: [&str; 10] = [
    "使用",
    "残材番号",
    "材質",
    "板厚",
    "幅",
    "高さ",
    "枚数",
    "登録日",
    "由来",
    "メモ",
];

impl RemnantStock {
    /// Check the rows and build the stock. Numbers must be unique because a
    /// plan names the remnants it cuts from by number.
    pub fn from_items(items: Vec<Remnant>) -> Result<Self, String> {
        for (i, item) in items.iter().enumerate() {
            item.check(i + 1)?;
            if let Some(first) = items[..i]
                .iter()
                .position(|other| other.id.trim() == item.id.trim())
            {
                return Err(format!(
                    "{}行目: 残材番号 {} は {}行目と重複しています",
                    i + 1,
                    item.id.trim(),
                    first + 1
                ));
            }
        }
        let items = items
            .into_iter()
            .map(|mut item| {
                item.id = item.id.trim().to_string();
                item.material = item.material.trim().to_string();
                item
            })
            .collect();
        Ok(RemnantStock { items })
    }

    /// Load the stock file: a JSON array of remnants.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let items: Vec<Remnant> =
            serde_json::from_str(json).map_err(|e| format!("残材在庫JSONを読めません: {e}"))?;
        Self::from_items(items)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.items).expect("plain values always serialize")
    }

    pub fn items(&self) -> &[Remnant] {
        &self.items
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Pieces on hand in ticked rows.
    pub fn pieces(&self) -> u32 {
        self.items
            .iter()
            .filter(|r| r.enabled)
            .map(|r| r.quantity)
            .sum()
    }

    /// The remnants a material block can be cut from, as stock sheets,
    /// smallest first. Material names are folded like the material table's.
    pub fn stocks_for(
        &self,
        materials: &MaterialMap,
        material: &str,
        thickness: f64,
    ) -> Vec<StockSheet> {
        let mut out: Vec<StockSheet> = self
            .items
            .iter()
            .filter(|r| {
                r.enabled
                    && r.quantity > 0
                    && (r.thickness - thickness).abs() < EPS
                    && materials
                        .canonical(&r.material)
                        .eq_ignore_ascii_case(material)
            })
            .map(|r| StockSheet {
                code: r.id.clone(),
                material: r.material.clone(),
                thickness: r.thickness,
                width: r.width,
                height: r.height,
                cost: 0.0,
                availability: r.quantity,
                enabled: true,
                remnant: true,
            })
            .collect();
        out.sort_by(|a, b| a.area().total_cmp(&b.area()).then(a.code.cmp(&b.code)));
        out
    }

    /// The next free number of the form `R-0001`.
    pub fn next_id(&self) -> String {
        let highest = self
            .items
            .iter()
            .filter_map(|r| r.id.strip_prefix("R-")?.parse::<u32>().ok())
            .max()
            .unwrap_or(0);
        format!("R-{:04}", highest + 1)
    }

    /// Apply a confirmed plan: take out the remnants it cuts from and register
    /// the leftovers in `keep` (a selection of [`offcut_groups`], counts may be
    /// lowered). Leftovers the plan does not leave are ignored. `registered_on`
    /// and `source` are written to the new rows as given.
    pub fn carry_over(
        &mut self,
        solution: &Solution,
        keep: &[OffcutGroup],
        registered_on: &str,
        source: &str,
    ) -> CarryOver {
        let mut result = CarryOver::default();
        // Numbers continue after the highest one in the stock as it was, so a
        // number the plan uses up is not handed out again right away.
        let mut next_number = self
            .next_id()
            .trim_start_matches("R-")
            .parse::<u32>()
            .unwrap_or(1);

        for used in used_remnants(solution) {
            let Some(item) = self.items.iter_mut().find(|r| r.id == used.id) else {
                result.problems.push(format!(
                    "残材 {} は在庫表にないため、引き落とせませんでした",
                    used.id
                ));
                continue;
            };
            let taken = used.count.min(item.quantity);
            item.quantity -= taken;
            result.used += taken;
            if taken < used.count {
                result.problems.push(format!(
                    "残材 {} は在庫が {}枚しかなく、計画の {}枚に足りません",
                    used.id, taken, used.count
                ));
            }
        }
        // A row whose last piece the plan used is gone.
        let used_up: Vec<String> = used_remnants(solution).into_iter().map(|u| u.id).collect();
        self.items
            .retain(|r| r.quantity > 0 || !used_up.contains(&r.id));

        let left = offcut_groups(solution);
        for wanted in keep {
            let Some(group) = left.iter().find(|g| g.same_size(wanted)) else {
                continue;
            };
            let count = wanted.count.min(group.count);
            if count == 0 {
                continue;
            }
            let id = format!("R-{next_number:04}");
            next_number += 1;
            self.items.push(Remnant {
                id: id.clone(),
                material: group.material.clone(),
                thickness: group.thickness,
                width: group.width,
                height: group.height,
                quantity: count,
                enabled: true,
                registered_on: registered_on.to_string(),
                source: if source.is_empty() {
                    group.from.clone()
                } else {
                    format!("{source} / {}", group.from)
                },
                note: String::new(),
            });
            result.added += count;
            result.added_ids.push(id);
        }
        result
    }

    /// The stock as tab- or comma-separated text with Japanese headers.
    pub fn to_table(&self, delimiter: char) -> String {
        let field = |text: &str| {
            if text.contains([delimiter, '"', '\n', '\r']) {
                format!("\"{}\"", text.replace('"', "\"\""))
            } else {
                text.to_string()
            }
        };
        let separator = delimiter.to_string();
        let mut out = REMNANT_HEADER.join(&separator);
        out.push('\n');
        for r in &self.items {
            let cells = [
                if r.enabled { "1" } else { "0" }.to_string(),
                field(&r.id),
                field(&r.material),
                fmt_mm(r.thickness),
                fmt_mm(r.width),
                fmt_mm(r.height),
                r.quantity.to_string(),
                field(&r.registered_on),
                field(&r.source),
                field(&r.note),
            ];
            out.push_str(&cells.join(&separator));
            out.push('\n');
        }
        out
    }

    /// Read a remnant table from tab- or comma-separated text with a header
    /// row. 材質, 板厚, 幅 and 高さ are required; rows without a number get the
    /// next free one. Rows that cannot be used are skipped with a message.
    pub fn from_table(text: &str) -> Result<(RemnantStock, Vec<String>), String> {
        let rows = read_table(text)?;
        let keys: Vec<String> = rows[0].iter().map(|h| header_key(h)).collect();
        let column = |names: &[&str]| {
            names
                .iter()
                .find_map(|name| keys.iter().position(|k| k == name))
        };
        let id = column(&["残材番号", "番号", "id"]);
        let material = column(&["材質", "material"]);
        let thickness = column(&["板厚", "t", "thickness"]);
        let width = column(&["幅", "w", "残材w", "width"]);
        let height = column(&["高さ", "h", "残材h", "height"]);
        let quantity = column(&["枚数", "数量", "quantity"]);
        let enabled = column(&["使用", "enabled"]);
        let registered_on = column(&["登録日", "registeredon"]);
        let source = column(&["由来", "source"]);
        let note = column(&["メモ", "備考", "note"]);
        let (Some(material), Some(thickness), Some(width), Some(height)) =
            (material, thickness, width, height)
        else {
            return Err(format!(
                "見出し行に 材質・板厚・幅・高さ の列が必要です。見つかった見出し: {}",
                rows[0].join(" / ")
            ));
        };

        let mut stock = RemnantStock::default();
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
                let quantity = match cell(quantity) {
                    "" => 1,
                    text => parse_number(text)
                        .filter(|v| *v >= 0.0 && v.fract() == 0.0)
                        .map(|v| v as u32)
                        .ok_or_else(|| format!("枚数 '{text}' が 0 以上の整数ではありません"))?,
                };
                let number_text = cell(id);
                if !number_text.is_empty() && stock.items.iter().any(|r| r.id == number_text) {
                    return Err(format!("残材番号 {number_text} が重複しています"));
                }
                let remnant = Remnant {
                    id: if number_text.is_empty() {
                        stock.next_id()
                    } else {
                        number_text.to_string()
                    },
                    material: cell(Some(material)).to_string(),
                    thickness: number(thickness, "板厚")?,
                    width: number(width, "幅")?,
                    height: number(height, "高さ")?,
                    quantity,
                    enabled: parse_bool(cell(enabled)).unwrap_or(true),
                    registered_on: cell(registered_on).to_string(),
                    source: cell(source).to_string(),
                    note: cell(note).to_string(),
                };
                if remnant.material.is_empty() {
                    return Err("材質が空です".to_string());
                }
                Ok(remnant)
            })();
            match parsed {
                Ok(remnant) => stock.items.push(remnant),
                Err(e) => warnings.push(format!("{}行目をスキップ: {e}", i + 1)),
            }
        }
        Ok((stock, warnings))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remnant(id: &str, material: &str, w: f64, h: f64, quantity: u32) -> Remnant {
        Remnant {
            id: id.to_string(),
            material: material.to_string(),
            thickness: 0.5,
            width: w,
            height: h,
            quantity,
            enabled: true,
            registered_on: "2026-12-30".to_string(),
            source: String::new(),
            note: String::new(),
        }
    }

    #[test]
    fn rows_are_checked() {
        let ok = RemnantStock::from_items(vec![
            remnant(" R-0001 ", " KW90 ", 500.0, 800.0, 2),
            remnant("R-0002", "KW90", 300.0, 300.0, 0),
        ])
        .unwrap();
        assert_eq!(ok.items()[0].id, "R-0001");
        assert_eq!(ok.items()[0].material, "KW90");
        assert_eq!(ok.pieces(), 2);
        assert_eq!(ok.next_id(), "R-0003");

        let duplicate = RemnantStock::from_items(vec![
            remnant("R-0001", "KW90", 500.0, 800.0, 1),
            remnant("R-0001", "KW90", 300.0, 300.0, 1),
        ]);
        assert!(duplicate.unwrap_err().starts_with("2行目"));
        for bad in [
            remnant("", "KW90", 500.0, 800.0, 1),
            remnant("R-1", " ", 500.0, 800.0, 1),
            remnant("R-1", "KW90", 0.0, 800.0, 1),
            remnant("R-1", "KW90", 500.0, f64::NAN, 1),
        ] {
            assert!(RemnantStock::from_items(vec![bad]).is_err());
        }
        assert_eq!(RemnantStock::default().next_id(), "R-0001");
    }

    #[test]
    fn stock_sheets_for_a_block() {
        let map = MaterialMap::from_json(r#"{"KW-90":"KW90"}"#).unwrap();
        let mut off = remnant("R-0003", "KW90", 900.0, 900.0, 1);
        off.enabled = false;
        let mut thick = remnant("R-0004", "KW90", 900.0, 900.0, 1);
        thick.thickness = 0.6;
        let stock = RemnantStock::from_items(vec![
            remnant("R-0001", "KW-90", 500.0, 800.0, 2),
            remnant("R-0002", "KW90", 300.0, 400.0, 1),
            off,
            thick,
            remnant("R-0005", "KW90", 700.0, 700.0, 0),
            remnant("R-0006", "SECC", 700.0, 700.0, 1),
        ])
        .unwrap();
        let sheets = stock.stocks_for(&map, "KW90", 0.5);
        assert_eq!(
            sheets
                .iter()
                .map(|s| (s.code.as_str(), s.availability))
                .collect::<Vec<_>>(),
            [("R-0002", 1), ("R-0001", 2)]
        );
        assert!(sheets.iter().all(|s| s.remnant && s.cost == 0.0));
        assert_eq!(sheets[1].label(), "残材 KW-90 0.5X500X800");
    }

    #[test]
    fn table_and_json_round_trip() {
        let mut noted = remnant("R-0002", "SE/E8", 300.5, 400.0, 3);
        noted.enabled = false;
        noted.source = "切断計画 A, B / KW90 0.5X968X2062".to_string();
        noted.note = "角に\"傷\"".to_string();
        let stock =
            RemnantStock::from_items(vec![remnant("R-0001", "KW90", 500.0, 800.0, 2), noted])
                .unwrap();

        let back = RemnantStock::from_json(&stock.to_json()).unwrap();
        assert_eq!(back, stock);
        for delimiter in [',', '\t'] {
            let text = stock.to_table(delimiter);
            assert!(text.starts_with("使用"));
            let (back, warnings) = RemnantStock::from_table(&text).unwrap();
            assert!(warnings.is_empty(), "{warnings:?}");
            assert_eq!(back, stock);
        }

        // The plan's own offcut TSV columns are accepted; numbers are assigned.
        let (stock, warnings) = RemnantStock::from_table(
            "材質\t板厚\t残材W\t残材H\t枚数\nKW90\t0.5\t968\t315\t2\nKW90\t0.5\tx\t315\t1\n\t0.5\t100\t100\t1\n",
        )
        .unwrap();
        assert_eq!(stock.len(), 1);
        assert_eq!(
            (stock.items()[0].id.as_str(), stock.items()[0].quantity),
            ("R-0001", 2)
        );
        assert_eq!(warnings.len(), 2);
        assert!(RemnantStock::from_table("材質,板厚\nKW90,0.5\n").is_err());
        assert!(RemnantStock::from_json(
            r#"[{"id":"R-1","material":"KW90","thickness":0.5,"width":0,"height":5}]"#
        )
        .is_err());
    }
}
