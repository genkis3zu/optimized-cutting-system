//! Turns a panel list into cut sheets.
//!
//! Panels are grouped into material blocks (material + thickness). Each block
//! is cut one sheet at a time: every stock size of the block is packed with
//! the pieces still open, and the sheet with the best yield is kept.

use std::collections::BTreeMap;

use crate::catalog::{Inventory, MaterialMap, PiTable};
use crate::guillotine::{FitRule, Orientation, Piece, Placed, SheetPacker, SplitRule, Strategy};
use crate::model::{
    fmt_mm, Cut, MaterialResult, Panel, Placement, Settings, SheetLayout, Solution, StockSheet,
    Unplaced, EPS,
};

/// Master data used by [`optimize`].
#[derive(Debug, Clone, Default)]
pub struct Catalog {
    pub pi: PiTable,
    pub materials: MaterialMap,
    pub inventory: Inventory,
}

/// Name shown for panels whose material column is empty.
pub const NO_MATERIAL: &str = "材質未指定";

const SORTS: [SortRule; 4] = [
    SortRule::Area,
    SortRule::Height,
    SortRule::Width,
    SortRule::LongSide,
];
const FITS: [FitRule; 3] = [
    FitRule::BestArea,
    FitRule::BestShortSide,
    FitRule::BottomLeft,
];
const SPLITS: [SplitRule; 4] = [
    SplitRule::Horizontal,
    SplitRule::Vertical,
    SplitRule::ShorterLeftover,
    SplitRule::LongerLeftover,
];
const ORIENTATIONS: [Orientation; 3] =
    [Orientation::Any, Orientation::Upright, Orientation::Turned];

#[derive(Debug, Clone, Copy)]
enum SortRule {
    Area,
    Height,
    Width,
    LongSide,
}

impl SortRule {
    fn key(self, p: &Piece) -> (f64, f64) {
        match self {
            SortRule::Area => (p.area(), p.h.max(p.w)),
            SortRule::Height => (p.h, p.w),
            SortRule::Width => (p.w, p.h),
            SortRule::LongSide => (p.w.max(p.h), p.w.min(p.h)),
        }
    }
}

/// Pieces of one panel that still have to be cut.
#[derive(Debug, Clone, Copy)]
struct Open {
    piece: Piece,
    count: u32,
}

struct PackedSheet {
    placed: Vec<Placed>,
    /// Pieces used per entry of the open list.
    taken: Vec<u32>,
    cuts: Vec<Cut>,
    used_area: f64,
}

/// Optimize all panels. Never fails: problems end up in `Solution::warnings`
/// and `MaterialResult::unplaced`.
pub fn optimize(panels: &[Panel], catalog: &Catalog, settings: &Settings) -> Solution {
    let mut warnings = Vec::new();
    let mut panels: Vec<Panel> = panels.to_vec();

    // Blank sizes from the PI table.
    let mut unknown_pi: BTreeMap<String, u32> = BTreeMap::new();
    for panel in &mut panels {
        let expanded = if panel.pi_code.is_empty() {
            None
        } else {
            let e = catalog.pi.expand(&panel.pi_code, panel.width, panel.height);
            if e.is_none() && !catalog.pi.is_empty() {
                *unknown_pi.entry(panel.pi_code.clone()).or_default() += 1;
            }
            e
        };
        let (w, h) = expanded.unwrap_or((panel.width, panel.height));
        panel.cut_width = w;
        panel.cut_height = h;
    }
    for (code, rows) in &unknown_pi {
        warnings.push(format!(
            "PIコード {code} がマスタにありません。{rows}行を完成寸法のまま切断します"
        ));
    }

    // Material blocks, in a stable order.
    let mut blocks: BTreeMap<(String, u64), Vec<usize>> = BTreeMap::new();
    for (i, panel) in panels.iter().enumerate() {
        let mut material = catalog.materials.canonical(&panel.material);
        if material.is_empty() {
            material = NO_MATERIAL.to_string();
        }
        blocks
            .entry((material, panel.thickness.to_bits()))
            .or_default()
            .push(i);
    }

    let mut materials = Vec::new();
    for ((material, thickness_bits), indices) in blocks {
        let thickness = f64::from_bits(thickness_bits);
        materials.push(optimize_block(
            &panels,
            &indices,
            &material,
            thickness,
            catalog,
            settings,
            &mut warnings,
        ));
    }

    let pieces_requested = panels.iter().map(|p| p.quantity).sum();
    let pieces_placed = materials.iter().map(|m| m.pieces_placed).sum();
    let used_area: f64 = materials.iter().map(|m| m.used_area).sum();
    let sheet_area: f64 = materials.iter().map(|m| m.sheet_area).sum();
    Solution {
        settings: settings.clone(),
        total_sheets: materials.iter().map(|m| m.sheets.len()).sum(),
        pieces_requested,
        pieces_placed,
        used_area,
        sheet_area,
        efficiency: ratio(used_area, sheet_area),
        total_cost: materials.iter().map(|m| m.cost).sum(),
        panels,
        materials,
        warnings,
    }
}

fn optimize_block(
    panels: &[Panel],
    indices: &[usize],
    material: &str,
    thickness: f64,
    catalog: &Catalog,
    settings: &Settings,
    warnings: &mut Vec<String>,
) -> MaterialResult {
    let mut stocks = catalog.inventory.stocks_for(material, thickness);
    if stocks.is_empty() {
        if let Some((width, height)) = settings.default_sheet {
            warnings.push(format!(
                "{material} t{} の在庫がないため、標準鋼板 {}×{} で計算します",
                fmt_mm(thickness),
                fmt_mm(width),
                fmt_mm(height)
            ));
            stocks.push(StockSheet {
                code: "STANDARD".to_string(),
                material: material.to_string(),
                thickness,
                width,
                height,
                cost: 0.0,
                availability: u32::MAX,
            });
        }
    }

    let margin = settings.edge_margin;
    let mut open: Vec<Open> = Vec::new();
    let mut unplaced: Vec<Unplaced> = Vec::new();
    for &i in indices {
        let panel = &panels[i];
        let piece = Piece {
            panel: i,
            w: panel.cut_width,
            h: panel.cut_height,
            can_rotate: settings.allow_rotation && panel.allow_rotation,
        };
        let fits_some = stocks
            .iter()
            .any(|s| piece.fits(s.width - 2.0 * margin, s.height - 2.0 * margin));
        if fits_some {
            open.push(Open {
                piece,
                count: panel.quantity,
            });
        } else {
            let reason = if stocks.is_empty() {
                format!("{material} t{} の在庫がありません", fmt_mm(thickness))
            } else {
                format!(
                    "切断寸法 {}×{} が入る鋼板がありません",
                    fmt_mm(piece.w),
                    fmt_mm(piece.h)
                )
            };
            unplaced.push(Unplaced {
                panel: i,
                panel_id: panel.id.clone(),
                quantity: panel.quantity,
                reason,
            });
        }
    }

    let mut sheets: Vec<SheetLayout> = Vec::new();
    while !open.is_empty() {
        // Pack every stock size and keep the sheet with the best yield.
        let mut best: Option<(usize, PackedSheet, f64)> = None;
        for (si, stock) in stocks.iter().enumerate() {
            if stock.availability == 0 {
                continue;
            }
            let Some(packed) = pack_sheet(&open, stock, settings) else {
                continue;
            };
            let yield_ = packed.used_area / stock.area();
            let better = match &best {
                None => true,
                Some((_, b, by)) => {
                    yield_ > by + 1e-9
                        || ((yield_ - by).abs() <= 1e-9 && packed.used_area > b.used_area + EPS)
                }
            };
            if better {
                best = Some((si, packed, yield_));
            }
        }

        let Some((si, packed, yield_)) = best else {
            // Stock ran out for what is left.
            for left in &open {
                unplaced.push(Unplaced {
                    panel: left.piece.panel,
                    panel_id: panels[left.piece.panel].id.clone(),
                    quantity: left.count,
                    reason: "入る鋼板の在庫が足りません".to_string(),
                });
            }
            break;
        };

        if stocks[si].availability != u32::MAX {
            stocks[si].availability -= 1;
        }
        let placements = packed
            .placed
            .iter()
            .map(|p| Placement {
                panel: p.panel,
                panel_id: panels[p.panel].id.clone(),
                x: p.x,
                y: p.y,
                w: p.w,
                h: p.h,
                rotated: p.rotated,
            })
            .collect();
        sheets.push(SheetLayout {
            stock: stocks[si].clone(),
            placements,
            cuts: packed.cuts,
            used_area: packed.used_area,
            efficiency: yield_,
        });

        for (entry, used) in open.iter_mut().zip(&packed.taken) {
            entry.count -= used;
        }
        open.retain(|entry| entry.count > 0);
    }

    let pieces_placed = sheets.iter().map(|s| s.placements.len() as u32).sum();
    let used_area: f64 = sheets.iter().map(|s| s.used_area).sum();
    let sheet_area: f64 = sheets.iter().map(|s| s.stock.area()).sum();
    MaterialResult {
        material: material.to_string(),
        thickness,
        cost: sheets.iter().map(|s| s.stock.cost).sum(),
        sheets,
        unplaced,
        pieces_placed,
        used_area,
        sheet_area,
        efficiency: ratio(used_area, sheet_area),
    }
}

/// Best single-sheet packing of the open pieces over all sort, fit, split and
/// orientation rules. `None` when no piece fits the sheet.
fn pack_sheet(open: &[Open], stock: &StockSheet, settings: &Settings) -> Option<PackedSheet> {
    let mut best: Option<PackedSheet> = None;
    for sort in SORTS {
        let mut order: Vec<usize> = (0..open.len()).collect();
        order.sort_by(|&a, &b| {
            let (ka, kb) = (sort.key(&open[a].piece), sort.key(&open[b].piece));
            kb.0.total_cmp(&ka.0)
                .then(kb.1.total_cmp(&ka.1))
                .then(a.cmp(&b))
        });
        for fit in FITS {
            for split in SPLITS {
                for orientation in ORIENTATIONS {
                    let strategy = Strategy {
                        fit,
                        split,
                        orientation,
                    };
                    let mut packer = SheetPacker::new(
                        stock.width,
                        stock.height,
                        settings.kerf,
                        settings.edge_margin,
                        strategy,
                    );
                    let mut taken = vec![0u32; open.len()];
                    // Free space only shrinks, so once a panel type fails
                    // its remaining pieces cannot fit this sheet either.
                    for &index in &order {
                        let entry = &open[index];
                        while taken[index] < entry.count && packer.place(&entry.piece) {
                            taken[index] += 1;
                        }
                    }
                    if packer.placed.is_empty() {
                        continue;
                    }
                    let better = match &best {
                        None => true,
                        Some(b) => {
                            packer.used_area > b.used_area + EPS
                                || ((packer.used_area - b.used_area).abs() <= EPS
                                    && packer.cuts.len() < b.cuts.len())
                        }
                    };
                    if better {
                        best = Some(PackedSheet {
                            placed: packer.placed,
                            taken,
                            cuts: packer.cuts,
                            used_area: packer.used_area,
                        });
                    }
                }
            }
        }
    }
    best
}

fn ratio(used: f64, total: f64) -> f64 {
    if total > 0.0 {
        used / total
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::PiCode;
    use crate::guillotine::check_layout;

    fn panel(id: &str, w: f64, h: f64, quantity: u32, material: &str, thickness: f64) -> Panel {
        Panel {
            id: id.to_string(),
            name: String::new(),
            order_no: String::new(),
            nc_no: String::new(),
            pi_code: String::new(),
            width: w,
            height: h,
            quantity,
            material: material.to_string(),
            thickness,
            allow_rotation: true,
            cut_width: 0.0,
            cut_height: 0.0,
        }
    }

    fn stock(
        code: &str,
        material: &str,
        thickness: f64,
        w: f64,
        h: f64,
        availability: u32,
    ) -> StockSheet {
        StockSheet {
            code: code.to_string(),
            material: material.to_string(),
            thickness,
            width: w,
            height: h,
            cost: 1000.0,
            availability,
        }
    }

    fn assert_valid(solution: &Solution) {
        for material in &solution.materials {
            for sheet in &material.sheets {
                let rects: Vec<_> = sheet
                    .placements
                    .iter()
                    .map(|p| (p.x, p.y, p.w, p.h))
                    .collect();
                check_layout(
                    &rects,
                    sheet.stock.width,
                    sheet.stock.height,
                    solution.settings.kerf,
                )
                .unwrap_or_else(|e| panic!("{}: {e}", sheet.stock.label()));
            }
        }
        let unplaced: u32 = solution
            .materials
            .iter()
            .flat_map(|m| &m.unplaced)
            .map(|u| u.quantity)
            .sum();
        assert_eq!(solution.pieces_placed + unplaced, solution.pieces_requested);
    }

    #[test]
    fn rotation_fits_six_per_standard_sheet() {
        // 712 × 968 turned: 2 across (1427 mm) × 3 up (2910 mm) on 1500 × 3100.
        let panels = [panel("P", 968.0, 712.0, 12, "SGCC", 6.0)];
        let solution = optimize(&panels, &Catalog::default(), &Settings::default());
        assert_valid(&solution);
        assert_eq!(solution.pieces_placed, 12);
        assert_eq!(solution.total_sheets, 2);
        assert!(solution.efficiency > 0.88, "{}", solution.efficiency);

        let no_rotation = Settings {
            allow_rotation: false,
            ..Settings::default()
        };
        let solution = optimize(&panels, &Catalog::default(), &no_rotation);
        assert_valid(&solution);
        assert_eq!(solution.total_sheets, 3);
        assert!(solution.materials[0]
            .sheets
            .iter()
            .all(|s| s.placements.len() == 4));
    }

    #[test]
    fn materials_are_never_mixed_on_a_sheet() {
        let panels = [
            panel("A", 600.0, 900.0, 3, "SGCC", 6.0),
            panel("B", 600.0, 900.0, 3, "SPCC", 4.5),
            panel("C", 600.0, 900.0, 3, "SGCC", 3.2),
        ];
        let solution = optimize(&panels, &Catalog::default(), &Settings::default());
        assert_valid(&solution);
        assert_eq!(solution.materials.len(), 3);
        for material in &solution.materials {
            let ids: Vec<_> = material
                .sheets
                .iter()
                .flat_map(|s| s.placements.iter().map(|p| p.panel_id.clone()))
                .collect();
            assert_eq!(ids.len(), 3);
            assert!(ids.iter().all(|id| id == &ids[0]));
        }
    }

    #[test]
    fn pi_expansion_and_stock_selection() {
        // 892 × 571 becomes a 968 × 612 blank, which is a stocked size.
        let mut p = panel("LUX", 892.0, 571.0, 18, "KW-90", 0.5);
        p.pi_code = "77131000".to_string();
        let catalog = Catalog {
            pi: PiTable::from_codes(vec![PiCode {
                pi_code: "77131000".to_string(),
                w_expansion: 76.0,
                h_expansion: 41.0,
                description: String::new(),
            }]),
            materials: MaterialMap::from_json(r#"{"KW-90":"KW90"}"#).unwrap(),
            inventory: Inventory::from_sheets(vec![
                stock("064766", "KW90", 0.5, 968.0, 612.0, 999),
                stock("064714", "KW90", 0.5, 968.0, 2456.0, 999),
                stock("OTHER", "KW300", 0.5, 968.0, 612.0, 999),
            ]),
        };
        let solution = optimize(&[p], &catalog, &Settings::default());
        assert_valid(&solution);
        assert_eq!(
            (solution.panels[0].cut_width, solution.panels[0].cut_height),
            (968.0, 612.0)
        );
        let block = &solution.materials[0];
        assert_eq!(block.material, "KW90");
        assert_eq!(block.sheets.len(), 18);
        assert!(block.sheets.iter().all(|s| s.stock.code == "064766"));
        assert!((solution.efficiency - 1.0).abs() < 1e-9);
        assert_eq!(solution.total_cost, 18_000.0);
        assert!(solution.warnings.is_empty(), "{:?}", solution.warnings);
    }

    #[test]
    fn limited_stock_falls_back_to_the_next_size() {
        let panels = [panel("P", 968.0, 612.0, 5, "KW90", 0.5)];
        let catalog = Catalog {
            inventory: Inventory::from_sheets(vec![
                stock("SMALL", "KW90", 0.5, 968.0, 612.0, 2),
                stock("LONG", "KW90", 0.5, 968.0, 2456.0, 1),
            ]),
            ..Catalog::default()
        };
        let no_rotation = Settings {
            allow_rotation: false,
            ..Settings::default()
        };
        let solution = optimize(&panels, &catalog, &no_rotation);
        assert_valid(&solution);
        let block = &solution.materials[0];
        let codes: Vec<_> = block.sheets.iter().map(|s| s.stock.code.as_str()).collect();
        assert_eq!(codes, ["SMALL", "SMALL", "LONG"]);
        // The long sheet takes three (3 × 612 + 2 × 3 = 1842), so nothing is left over.
        assert_eq!(block.pieces_placed, 5);
        assert!(block.unplaced.is_empty());

        let panels = [panel("P", 968.0, 612.0, 9, "KW90", 0.5)];
        let solution = optimize(&panels, &catalog, &no_rotation);
        assert_valid(&solution);
        let block = &solution.materials[0];
        assert_eq!(block.pieces_placed, 5);
        assert_eq!(block.unplaced.len(), 1);
        assert_eq!(block.unplaced[0].quantity, 4);
    }

    #[test]
    fn oversize_and_unstocked_panels_are_reported() {
        let panels = [
            panel("FITS", 500.0, 600.0, 2, "KW90", 0.5),
            panel("TOO_BIG", 1400.0, 3000.0, 1, "KW90", 0.5),
            panel("NO_STOCK", 500.0, 600.0, 3, "SGCC", 6.0),
            panel("UNKNOWN_PI", 500.0, 600.0, 1, "KW90", 0.5),
        ];
        let mut panels = panels.to_vec();
        panels[3].pi_code = "99999999".to_string();
        let catalog = Catalog {
            pi: PiTable::from_codes(vec![PiCode {
                pi_code: "1".to_string(),
                w_expansion: 0.0,
                h_expansion: 0.0,
                description: String::new(),
            }]),
            inventory: Inventory::from_sheets(vec![stock("S", "KW90", 0.5, 968.0, 2062.0, 999)]),
            ..Catalog::default()
        };
        let settings = Settings {
            default_sheet: None,
            ..Settings::default()
        };
        let solution = optimize(&panels, &catalog, &settings);
        assert_valid(&solution);
        assert_eq!(solution.pieces_requested, 7);
        assert_eq!(solution.pieces_placed, 3);
        let reasons: Vec<_> = solution
            .materials
            .iter()
            .flat_map(|m| &m.unplaced)
            .map(|u| (u.panel_id.as_str(), u.quantity))
            .collect();
        assert_eq!(reasons, [("TOO_BIG", 1), ("NO_STOCK", 3)]);
        assert!(solution.warnings.iter().any(|w| w.contains("99999999")));
    }

    #[test]
    fn mixed_sizes_share_sheets_and_stay_valid() {
        let panels = [
            panel("A", 968.0, 712.0, 12, "SGCC", 6.0),
            panel("B", 750.0, 800.0, 6, "SGCC", 6.0),
            panel("C", 1200.0, 400.0, 4, "SGCC", 6.0),
            panel("D", 300.0, 500.0, 20, "SGCC", 6.0),
            panel("E", 120.0, 90.0, 40, "SGCC", 6.0),
        ];
        let solution = optimize(&panels, &Catalog::default(), &Settings::default());
        assert_valid(&solution);
        assert_eq!(solution.pieces_placed, 82);
        // Total blank area is 17.2 m², a standard sheet is 4.65 m²: 4 is the floor.
        assert!(
            solution.total_sheets <= 5,
            "{} sheets",
            solution.total_sheets
        );
        assert!(solution.efficiency > 0.74, "{}", solution.efficiency);
        for sheet in &solution.materials[0].sheets {
            assert!(!sheet.cuts.is_empty());
            assert!(sheet.cuts.iter().enumerate().all(|(i, c)| c.seq == i + 1));
        }
    }

    #[test]
    fn empty_input() {
        let solution = optimize(&[], &Catalog::default(), &Settings::default());
        assert_eq!(solution.total_sheets, 0);
        assert_eq!(solution.efficiency, 0.0);
    }
}
