//! Turns a panel list into cut sheets.
//!
//! Panels are grouped into material blocks (material + thickness). Each block
//! is cut one sheet at a time: every stock size of the block is packed with
//! the pieces still open, and the best sheet is kept (least waste, or most
//! pieces when sheets are to be saved).

use std::collections::BTreeMap;

use crate::catalog::{Inventory, MaterialMap, PiTable};
use crate::guillotine::{FitRule, Orientation, Piece, Placed, SheetPacker, SplitRule, Strategy};
use crate::model::{
    fmt_mm, Algorithm, Cut, MaterialResult, Offcut, Panel, Placement, RemnantUse, Settings,
    SheetLayout, Solution, StockChoice, StockSheet, Unplaced, EPS, MIN_OFFCUT_SIZE,
};
use crate::remnant::RemnantStock;

/// Master data used by [`optimize`].
#[derive(Debug, Clone, Default)]
pub struct Catalog {
    pub pi: PiTable,
    pub materials: MaterialMap,
    pub inventory: Inventory,
    /// Leftovers of earlier plans on hand (残材在庫).
    pub remnants: RemnantStock,
}

/// Name shown for panels whose material column is empty.
pub const NO_MATERIAL: &str = "材質未指定";

const SORTS: [SortRule; 4] = [
    SortRule::Area,
    SortRule::Height,
    SortRule::Width,
    SortRule::LongSide,
];
const FITS: [FitRule; 4] = [
    FitRule::First,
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

/// One way to fill a sheet: the order pieces are tried in and how they are placed.
type Plan = (SortRule, Strategy);

/// The single plan behind each fixed algorithm.
fn fixed_plan(algorithm: Algorithm) -> Option<Plan> {
    let plan = |sort, fit, split| {
        let strategy = Strategy {
            fit,
            split,
            orientation: Orientation::Any,
        };
        (sort, strategy)
    };
    match algorithm {
        Algorithm::Auto => None,
        Algorithm::Ffd => Some(plan(
            SortRule::Area,
            FitRule::First,
            SplitRule::ShorterLeftover,
        )),
        Algorithm::Bfd => Some(plan(
            SortRule::Area,
            FitRule::BestArea,
            SplitRule::ShorterLeftover,
        )),
        Algorithm::Blf => Some(plan(
            SortRule::Height,
            FitRule::BottomLeft,
            SplitRule::Horizontal,
        )),
    }
}

/// Every combination of ordering and placement rule.
fn all_plans() -> Vec<Plan> {
    let mut plans = Vec::new();
    for sort in SORTS {
        for fit in FITS {
            for split in SPLITS {
                for orientation in ORIENTATIONS {
                    let strategy = Strategy {
                        fit,
                        split,
                        orientation,
                    };
                    plans.push((sort, strategy));
                }
            }
        }
    }
    plans
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    /// Remainders of the sheet as `(x, y, w, h)`.
    offcuts: Vec<(f64, f64, f64, f64)>,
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
        blocks.entry(block_key(panel, catalog)).or_default().push(i);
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

/// One material block of an order: what the material table has to supply.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BlockNeed {
    pub material: String,
    pub thickness: f64,
    pub pieces: u32,
    /// Stock sizes registered and ticked for this block.
    pub stock_sizes: usize,
    /// Remnant pieces on hand for this block.
    #[serde(default)]
    pub remnant_pieces: u32,
}

/// The material blocks the panels fall into, in the order results list them.
pub fn material_blocks(panels: &[Panel], catalog: &Catalog) -> Vec<BlockNeed> {
    let mut blocks: BTreeMap<(String, u64), u32> = BTreeMap::new();
    for panel in panels {
        *blocks.entry(block_key(panel, catalog)).or_default() += panel.quantity;
    }
    blocks
        .into_iter()
        .map(|((material, bits), pieces)| {
            let thickness = f64::from_bits(bits);
            let stock_sizes = catalog
                .inventory
                .stocks_for(&catalog.materials, &material, thickness)
                .len();
            let remnant_pieces = catalog
                .remnants
                .stocks_for(&catalog.materials, &material, thickness)
                .iter()
                .map(|s| s.availability)
                .sum();
            BlockNeed {
                material,
                thickness,
                pieces,
                stock_sizes,
                remnant_pieces,
            }
        })
        .collect()
}

fn block_key(panel: &Panel, catalog: &Catalog) -> (String, u64) {
    let mut material = catalog.materials.canonical(&panel.material);
    if material.is_empty() {
        material = NO_MATERIAL.to_string();
    }
    (material, panel.thickness.to_bits())
}

/// Totals of one algorithm, for showing the choices side by side.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AlgorithmSummary {
    pub algorithm: Algorithm,
    pub label: String,
    pub sheets: usize,
    pub pieces_placed: u32,
    pub pieces_requested: u32,
    pub efficiency: f64,
    pub cost: f64,
}

/// Run every algorithm on the same input and settings.
pub fn compare_algorithms(
    panels: &[Panel],
    catalog: &Catalog,
    settings: &Settings,
) -> Vec<AlgorithmSummary> {
    Algorithm::ALL
        .into_iter()
        .map(|algorithm| {
            let settings = Settings {
                algorithm,
                ..settings.clone()
            };
            let solution = optimize(panels, catalog, &settings);
            AlgorithmSummary {
                algorithm,
                label: algorithm.label().to_string(),
                sheets: solution.total_sheets,
                pieces_placed: solution.pieces_placed,
                pieces_requested: solution.pieces_requested,
                efficiency: solution.efficiency,
                cost: solution.total_cost,
            }
        })
        .collect()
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
    let mut stocks = catalog
        .inventory
        .stocks_for(&catalog.materials, material, thickness);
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
                enabled: true,
                remnant: false,
            });
        }
    }
    if settings.remnants != RemnantUse::Off {
        stocks.extend(
            catalog
                .remnants
                .stocks_for(&catalog.materials, material, thickness),
        );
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

    // The automatic mode searches every plan and also runs each fixed
    // algorithm, so its result is never worse than choosing one by hand.
    let mut candidates: Vec<(Vec<SheetLayout>, Vec<Open>)> = Vec::new();
    match fixed_plan(settings.algorithm) {
        Some(plan) => candidates.push(cut_block(panels, &open, &stocks, settings, &[plan])),
        None => {
            candidates.push(cut_block(panels, &open, &stocks, settings, &all_plans()));
            for algorithm in Algorithm::ALL {
                if let Some(plan) = fixed_plan(algorithm) {
                    candidates.push(cut_block(panels, &open, &stocks, settings, &[plan]));
                }
            }
        }
    }
    // Most pieces placed, then (when sheets are to be saved) fewest sheets,
    // then least sheet area, then lowest cost. Where remnants go first, only
    // new sheets count: a remnant put to use is material saved.
    let counts = |s: &SheetLayout| settings.remnants != RemnantUse::First || !s.stock.remnant;
    let score = |c: &(Vec<SheetLayout>, Vec<Open>)| {
        let left: u32 = c.1.iter().map(|o| o.count).sum();
        let sheets = match settings.stock_choice {
            StockChoice::Pieces => c.0.iter().filter(|s| counts(s)).count(),
            StockChoice::Yield => 0,
        };
        let area: f64 =
            c.0.iter()
                .filter(|s| counts(s))
                .map(|s| s.stock.area())
                .sum();
        let cost: f64 = c.0.iter().map(|s| s.stock.cost).sum();
        (left, sheets, area, cost)
    };
    let mut best = 0;
    for i in 1..candidates.len() {
        let (a, b) = (score(&candidates[i]), score(&candidates[best]));
        let better = (a.0, a.1) < (b.0, b.1)
            || ((a.0, a.1) == (b.0, b.1)
                && (a.2 < b.2 - EPS || ((a.2 - b.2).abs() <= EPS && a.3 < b.3 - EPS)));
        if better {
            best = i;
        }
    }
    let (sheets, left) = candidates.swap_remove(best);
    for entry in &left {
        unplaced.push(Unplaced {
            panel: entry.piece.panel,
            panel_id: panels[entry.piece.panel].id.clone(),
            quantity: entry.count,
            reason: "入る鋼板の在庫が足りません".to_string(),
        });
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

/// Cut the open pieces of one block sheet by sheet: every stock size is
/// packed with what is still open and the best sheet is kept, by yield or by
/// number of pieces as `Settings::stock_choice` says. Remnants go first when
/// `Settings::remnants` says so.
/// Returns the sheets and whatever could not be cut because stock ran out.
fn cut_block(
    panels: &[Panel],
    open: &[Open],
    stocks: &[StockSheet],
    settings: &Settings,
    plans: &[Plan],
) -> (Vec<SheetLayout>, Vec<Open>) {
    let mut open = open.to_vec();
    let mut stocks = stocks.to_vec();
    let mut sheets: Vec<SheetLayout> = Vec::new();
    while !open.is_empty() {
        let mut best: Option<(usize, PackedSheet, f64)> = None;
        for (si, stock) in stocks.iter().enumerate() {
            if stock.availability == 0 {
                continue;
            }
            let Some(packed) = pack_sheet(&open, stock, settings, plans) else {
                continue;
            };
            let yield_ = packed.used_area / stock.area();
            let better = match &best {
                None => true,
                // A remnant that takes a piece goes before any new sheet.
                Some((bi, _, _))
                    if settings.remnants == RemnantUse::First
                        && stock.remnant != stocks[*bi].remnant =>
                {
                    stock.remnant
                }
                Some((_, b, by)) => {
                    let higher_yield = yield_ > by + 1e-9;
                    let same_yield = (yield_ - by).abs() <= 1e-9;
                    match settings.stock_choice {
                        StockChoice::Yield => {
                            higher_yield || (same_yield && packed.used_area > b.used_area + EPS)
                        }
                        StockChoice::Pieces => {
                            packed.placed.len() > b.placed.len()
                                || (packed.placed.len() == b.placed.len() && higher_yield)
                        }
                    }
                }
            };
            if better {
                best = Some((si, packed, yield_));
            }
        }

        // Stock ran out for what is left.
        let Some((si, packed, yield_)) = best else {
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
            offcuts: packed
                .offcuts
                .iter()
                .map(|&(x, y, w, h)| Offcut { x, y, w, h })
                .collect(),
        });

        for (entry, used) in open.iter_mut().zip(&packed.taken) {
            entry.count -= used;
        }
        open.retain(|entry| entry.count > 0);
    }
    (sheets, open)
}

/// Best single-sheet packing of the open pieces over the given plans. `None`
/// when no piece fits the sheet.
fn pack_sheet(
    open: &[Open],
    stock: &StockSheet,
    settings: &Settings,
    plans: &[Plan],
) -> Option<PackedSheet> {
    let mut best: Option<PackedSheet> = None;
    let mut sorted: Option<(SortRule, Vec<usize>)> = None;
    for &(sort, strategy) in plans {
        // Plans come grouped by sort rule, so the order is reused.
        if sorted.as_ref().map(|(rule, _)| *rule) != Some(sort) {
            let mut order: Vec<usize> = (0..open.len()).collect();
            order.sort_by(|&a, &b| {
                let (ka, kb) = (sort.key(&open[a].piece), sort.key(&open[b].piece));
                kb.0.total_cmp(&ka.0)
                    .then(kb.1.total_cmp(&ka.1))
                    .then(a.cmp(&b))
            });
            sorted = Some((sort, order));
        }
        let order = &sorted.as_ref().expect("set above").1;

        let mut packer = SheetPacker::new(
            stock.width,
            stock.height,
            settings.kerf,
            settings.edge_margin,
            strategy,
        );
        let mut taken = vec![0u32; open.len()];
        // Free space only shrinks, so once a panel type fails its remaining
        // pieces cannot fit this sheet either.
        for &index in order {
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
                offcuts: packer.offcuts(MIN_OFFCUT_SIZE),
                placed: packer.placed,
                taken,
                cuts: packer.cuts,
                used_area: packer.used_area,
            });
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
            enabled: true,
            remnant: false,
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
            ..Catalog::default()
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
    fn every_algorithm_gives_valid_layouts_and_auto_is_never_worse() {
        let panels = [
            panel("A", 968.0, 712.0, 12, "SGCC", 6.0),
            panel("B", 750.0, 800.0, 6, "SGCC", 6.0),
            panel("C", 1200.0, 400.0, 4, "SGCC", 6.0),
            panel("D", 300.0, 500.0, 20, "SGCC", 6.0),
            panel("E", 120.0, 90.0, 40, "SGCC", 6.0),
            panel("F", 600.0, 900.0, 7, "SPCC", 4.5),
        ];
        let mut area = Vec::new();
        for algorithm in Algorithm::ALL {
            let settings = Settings {
                algorithm,
                ..Settings::default()
            };
            let solution = optimize(&panels, &Catalog::default(), &settings);
            assert_valid(&solution);
            assert_eq!(solution.pieces_placed, 89, "{algorithm:?}");
            assert_eq!(solution.settings.algorithm, algorithm);
            area.push(solution.sheet_area);
        }
        assert!(
            area[1..].iter().all(|fixed| area[0] <= *fixed + EPS),
            "{area:?}"
        );

        let summary = compare_algorithms(&panels, &Catalog::default(), &Settings::default());
        assert_eq!(summary.len(), 4);
        assert_eq!(summary[0].algorithm, Algorithm::Auto);
        assert!(summary
            .iter()
            .all(|s| s.pieces_placed == 89 && s.pieces_requested == 89));
        assert!(summary[1..].iter().all(|s| summary[0].sheets <= s.sheets));
    }

    #[test]
    fn disabled_stock_is_not_used() {
        let panels = [panel("P", 968.0, 612.0, 4, "KW90", 0.5)];
        let mut small = stock("SMALL", "KW90", 0.5, 968.0, 612.0, 999);
        let long = stock("LONG", "KW90", 0.5, 968.0, 2456.0, 999);
        let run = |stocks: Vec<StockSheet>| {
            let catalog = Catalog {
                inventory: Inventory::from_sheets(stocks),
                ..Catalog::default()
            };
            let settings = Settings {
                default_sheet: None,
                ..Settings::default()
            };
            optimize(&panels, &catalog, &settings)
        };
        let solution = run(vec![small.clone(), long.clone()]);
        assert!(solution.materials[0]
            .sheets
            .iter()
            .all(|s| s.stock.code == "SMALL"));
        small.enabled = false;
        let solution = run(vec![small.clone(), long.clone()]);
        assert_valid(&solution);
        assert_eq!(solution.pieces_placed, 4);
        assert!(solution.materials[0]
            .sheets
            .iter()
            .all(|s| s.stock.code == "LONG"));
        // With every size unticked the block has no stock at all.
        let mut long_off = long.clone();
        long_off.enabled = false;
        let solution = run(vec![small, long_off]);
        assert_eq!(solution.pieces_placed, 0);
        assert_eq!(solution.materials[0].unplaced[0].quantity, 4);
    }

    #[test]
    fn what_is_left_of_a_sheet_is_reported_as_offcuts() {
        // Two 1268 × 612 blanks on a 1268 × 2062 sheet leave a 1268 × 832 strip
        // (2062 - 2 × 612 - 2 × 3 for the blade).
        let panels = [panel("A", 1268.0, 612.0, 2, "KW90", 0.5)];
        let catalog = Catalog {
            inventory: Inventory::from_sheets(vec![stock("L", "KW90", 0.5, 1268.0, 2062.0, 999)]),
            ..Catalog::default()
        };
        let solution = optimize(&panels, &catalog, &Settings::default());
        assert_valid(&solution);
        let sheet = &solution.materials[0].sheets[0];
        assert_eq!(
            sheet.offcuts,
            [Offcut {
                x: 0.0,
                y: 1230.0,
                w: 1268.0,
                h: 832.0
            }]
        );

        // An exact fit leaves nothing, and slivers under 50 mm are not listed.
        let panels = [
            panel("FULL", 968.0, 612.0, 1, "KW90", 0.5),
            panel("SLIVER", 940.0, 2030.0, 1, "KW90", 0.6),
        ];
        let catalog = Catalog {
            inventory: Inventory::from_sheets(vec![
                stock("S", "KW90", 0.5, 968.0, 612.0, 999),
                stock("T", "KW90", 0.6, 968.0, 2062.0, 999),
            ]),
            ..Catalog::default()
        };
        let solution = optimize(&panels, &catalog, &Settings::default());
        assert_valid(&solution);
        for block in &solution.materials {
            assert!(block.sheets[0].offcuts.is_empty(), "{}", block.thickness);
        }
    }

    #[test]
    fn leftover_of_a_sheet_takes_other_panel_sizes() {
        // From the shop's output: 2 × 1268 × 612 on a 1268 × 2062 sheet, and
        // 2 × 589 × 612 (marked 残材/多数子 there) from what that sheet leaves.
        let panels = [
            panel("LARGE", 1268.0, 612.0, 2, "KW90", 0.5),
            panel("SMALL", 589.0, 612.0, 2, "KW90", 0.5),
        ];
        let catalog = Catalog {
            inventory: Inventory::from_sheets(vec![stock("L", "KW90", 0.5, 1268.0, 2062.0, 999)]),
            ..Catalog::default()
        };
        let solution = optimize(&panels, &catalog, &Settings::default());
        assert_valid(&solution);
        assert_eq!(solution.total_sheets, 1);
        assert_eq!(solution.pieces_placed, 4);
    }

    #[test]
    fn stock_choice_trades_sheets_for_yield() {
        // 18 blanks of 968 × 612: 18 exact-size sheets waste nothing, long
        // sheets take 4 each (5 sheets, some waste).
        let panels = [panel("A", 968.0, 612.0, 18, "KW90", 0.5)];
        let catalog = Catalog {
            inventory: Inventory::from_sheets(vec![
                stock("EXACT", "KW90", 0.5, 968.0, 612.0, 999),
                stock("LONG", "KW90", 0.5, 968.0, 2500.0, 999),
            ]),
            ..Catalog::default()
        };
        let kerf_free = Settings {
            kerf: 0.0,
            ..Settings::default()
        };

        let by_yield = optimize(&panels, &catalog, &kerf_free);
        assert_valid(&by_yield);
        assert_eq!(by_yield.total_sheets, 18);
        assert!((by_yield.efficiency - 1.0).abs() < 1e-9);

        let by_pieces = optimize(
            &panels,
            &catalog,
            &Settings {
                stock_choice: StockChoice::Pieces,
                ..kerf_free
            },
        );
        assert_valid(&by_pieces);
        assert_eq!(by_pieces.pieces_placed, 18);
        assert_eq!(by_pieces.total_sheets, 5);
        assert!(by_pieces.materials[0]
            .sheets
            .iter()
            .take(4)
            .all(|s| s.stock.code == "LONG" && s.placements.len() == 4));
    }

    fn remnant(id: &str, material: &str, w: f64, h: f64, quantity: u32) -> crate::remnant::Remnant {
        crate::remnant::Remnant {
            id: id.to_string(),
            material: material.to_string(),
            thickness: 0.5,
            width: w,
            height: h,
            quantity,
            enabled: true,
            registered_on: String::new(),
            source: String::new(),
            note: String::new(),
        }
    }

    #[test]
    fn remnants_are_cut_before_new_sheets() {
        // Four 400 × 300 pieces. A 968 × 2062 sheet takes all of them; the
        // remnant on hand takes two (2 × 400 + 3 = 803 ≤ 810).
        let panels = [panel("P", 400.0, 300.0, 4, "KW90", 0.5)];
        let catalog = |remnants: Vec<crate::remnant::Remnant>| Catalog {
            inventory: Inventory::from_sheets(vec![stock("NEW", "KW90", 0.5, 968.0, 2062.0, 999)]),
            remnants: RemnantStock::from_items(remnants).unwrap(),
            ..Catalog::default()
        };
        let no_rotation = |remnants| Settings {
            allow_rotation: false,
            remnants,
            ..Settings::default()
        };

        let without = optimize(&panels, &catalog(vec![]), &no_rotation(RemnantUse::First));
        assert_eq!((without.total_sheets, without.remnant_sheets()), (1, 0));

        let on_hand = vec![remnant("R-0001", "KW90", 810.0, 310.0, 1)];
        let first = optimize(
            &panels,
            &catalog(on_hand.clone()),
            &no_rotation(RemnantUse::First),
        );
        assert_valid(&first);
        assert_eq!(first.pieces_placed, 4);
        assert_eq!((first.total_sheets, first.remnant_sheets()), (2, 1));
        let sheets = &first.materials[0].sheets;
        assert!(sheets[0].stock.remnant, "the remnant is cut first");
        assert_eq!(sheets[0].stock.code, "R-0001");
        assert_eq!(sheets[0].stock.label(), "残材 KW90 0.5X810X310");
        assert_eq!(sheets[0].placements.len(), 2);
        assert_eq!(first.total_cost, 1000.0, "remnants cost nothing");

        // Compared by yield the remnant still wins here (77% against 24%) …
        let compare = optimize(
            &panels,
            &catalog(on_hand.clone()),
            &no_rotation(RemnantUse::Compare),
        );
        assert_eq!(compare.remnant_sheets(), 1);
        // … but a remnant that would be mostly wasted loses to the new sheet
        // unless remnants go first.
        let big = vec![remnant("R-0002", "KW90", 900.0, 3000.0, 1)];
        let compare = optimize(
            &panels,
            &catalog(big.clone()),
            &no_rotation(RemnantUse::Compare),
        );
        assert_eq!((compare.total_sheets, compare.remnant_sheets()), (1, 0));
        let first = optimize(
            &panels,
            &catalog(big.clone()),
            &no_rotation(RemnantUse::First),
        );
        assert_valid(&first);
        assert_eq!((first.total_sheets, first.remnant_sheets()), (1, 1));
        // Switched off, remnants are not touched.
        let off = optimize(&panels, &catalog(big), &no_rotation(RemnantUse::Off));
        assert_eq!((off.total_sheets, off.remnant_sheets()), (1, 0));
    }

    #[test]
    fn a_remnant_is_used_only_as_often_as_it_is_on_hand() {
        let panels = [panel("P", 400.0, 300.0, 6, "KW-90", 0.5)];
        let mut unticked = remnant("R-0003", "KW90", 810.0, 310.0, 5);
        unticked.enabled = false;
        let catalog = Catalog {
            materials: MaterialMap::from_json(r#"{"KW-90":"KW90"}"#).unwrap(),
            remnants: RemnantStock::from_items(vec![
                remnant("R-0001", "KW90", 810.0, 310.0, 2),
                remnant("R-0002", "SECC", 810.0, 310.0, 9),
                unticked,
            ])
            .unwrap(),
            ..Catalog::default()
        };
        let settings = Settings {
            allow_rotation: false,
            ..Settings::default()
        };
        let solution = optimize(&panels, &catalog, &settings);
        assert_valid(&solution);
        assert_eq!(solution.pieces_placed, 6);
        // Two remnant pieces take four panels; the rest goes to the standard sheet.
        assert_eq!(solution.remnant_sheets(), 2);
        let block = &solution.materials[0];
        assert!(block
            .sheets
            .iter()
            .filter(|s| s.stock.remnant)
            .all(|s| s.stock.code == "R-0001"));
        assert_eq!(block.sheets.iter().filter(|s| !s.stock.remnant).count(), 1);
        assert_eq!(material_blocks(&panels, &catalog)[0].remnant_pieces, 2);

        // With no sheet size at all, panels a remnant cannot take stay unplaced.
        let none = Settings {
            default_sheet: None,
            ..settings
        };
        let solution = optimize(&panels, &catalog, &none);
        assert_valid(&solution);
        assert_eq!(solution.pieces_placed, 4);
        assert_eq!(solution.materials[0].unplaced[0].quantity, 2);
    }

    #[test]
    fn empty_input() {
        let solution = optimize(&[], &Catalog::default(), &Settings::default());
        assert_eq!(solution.total_sheets, 0);
        assert_eq!(solution.efficiency, 0.0);
    }
}
