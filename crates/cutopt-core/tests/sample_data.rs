//! Runs the shop's sample order through the whole pipeline with the real
//! master data that ships in this repository.

use cutopt_core::guillotine::check_layout;
use cutopt_core::{
    optimize, parse_panels, report, Catalog, Inventory, MaterialMap, PiTable, Settings, StockChoice,
};

const INPUT: &str = include_str!("../../../sample_data/input.txt");
const PI: &str = include_str!("../../../data/pi_codes.json");
const INVENTORY: &str = include_str!("../../../config/material_inventory.json");
const MAPPING: &str = include_str!("../../../config/material_mapping.json");

fn catalog() -> Catalog {
    Catalog {
        pi: PiTable::from_json(PI).unwrap(),
        inventory: Inventory::from_json(INVENTORY).unwrap(),
        materials: MaterialMap::from_json(MAPPING).unwrap(),
        ..Catalog::default()
    }
}

#[test]
fn sample_order_is_fully_cut_with_valid_layouts() {
    let parsed = parse_panels(INPUT).unwrap();
    // 66 data rows. One is 1932 × 171: wider than a sheet, cut turned.
    assert_eq!(parsed.panels.len(), 66);
    assert!(parsed.warnings.is_empty());

    for settings in [
        Settings::default(),
        Settings {
            kerf: 0.0,
            ..Settings::default()
        },
        Settings {
            allow_rotation: false,
            edge_margin: 5.0,
            ..Settings::default()
        },
    ] {
        let solution = optimize(&parsed.panels, &catalog(), &settings);
        let unplaced: u32 = solution
            .materials
            .iter()
            .flat_map(|m| &m.unplaced)
            .map(|u| u.quantity)
            .sum();
        assert_eq!(solution.pieces_requested, 477);
        assert_eq!(solution.pieces_placed + unplaced, 477);

        let mut per_panel = vec![0u32; solution.panels.len()];
        for block in &solution.materials {
            for sheet in &block.sheets {
                let rects: Vec<_> = sheet
                    .placements
                    .iter()
                    .map(|p| (p.x, p.y, p.w, p.h))
                    .collect();
                check_layout(&rects, sheet.stock.width, sheet.stock.height, settings.kerf)
                    .unwrap_or_else(|e| panic!("{}: {e}", sheet.stock.label()));
                for p in &sheet.placements {
                    per_panel[p.panel] += 1;
                    let panel = &solution.panels[p.panel];
                    // Every piece has its panel's blank size, turned or not.
                    let (w, h) = if p.rotated { (p.h, p.w) } else { (p.w, p.h) };
                    assert_eq!((w, h), (panel.cut_width, panel.cut_height));
                    assert!(!p.rotated || settings.allow_rotation);
                    // The sheet belongs to the panel's material block.
                    assert_eq!(sheet.stock.thickness, panel.thickness);
                    assert!(p.x >= settings.edge_margin && p.y >= settings.edge_margin);
                }
                assert!(sheet.efficiency > 0.0 && sheet.efficiency <= 1.0 + 1e-9);

                // Offcuts are free space: on the sheet, clear of every piece and
                // of each other, and the whole layout still cuts apart.
                let mut all = rects.clone();
                for o in &sheet.offcuts {
                    assert!(o.w >= 50.0 - 1e-6 && o.h >= 50.0 - 1e-6);
                    all.push((o.x, o.y, o.w, o.h));
                }
                check_layout(&all, sheet.stock.width, sheet.stock.height, 0.0)
                    .unwrap_or_else(|e| panic!("{} with offcuts: {e}", sheet.stock.label()));
                let offcut_area: f64 = sheet.offcuts.iter().map(|o| o.area()).sum();
                assert!(sheet.used_area + offcut_area <= sheet.stock.area() + 1e-6);
            }
        }
        // Nobody gets more pieces than ordered.
        for (panel, placed) in solution.panels.iter().zip(&per_panel) {
            assert!(*placed <= panel.quantity, "{}", panel.id);
        }
    }
}

#[test]
fn default_settings_place_everything_with_good_yield_on_stocked_material() {
    let parsed = parse_panels(INPUT).unwrap();
    let solution = optimize(&parsed.panels, &catalog(), &Settings::default());
    assert_eq!(solution.pieces_placed, 477);

    let kw90 = solution
        .materials
        .iter()
        .find(|m| m.material == "KW90")
        .expect("KW-90 maps to the KW90 stock");
    assert_eq!(kw90.pieces_placed, 224);
    assert!(kw90.efficiency > 0.9, "KW90 yield {}", kw90.efficiency);
    // PI 77131000 turns 892 × 576 into a 968 × 617 blank.
    assert_eq!(
        (solution.panels[0].cut_width, solution.panels[0].cut_height),
        (968.0, 617.0)
    );
}

#[test]
fn reports_cover_every_panel() {
    let parsed = parse_panels(INPUT).unwrap();
    let solution = optimize(&parsed.panels, &catalog(), &Settings::default());

    let tsv = report::panel_tsv(&solution);
    assert!(tsv.lines().count() > solution.panels.len());
    assert!(tsv.contains("KW90 0.5X968X2456\t064714"));

    let html = report::html_report(&solution, "切断計画 <test>");
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("切断計画 &lt;test&gt;"));
    assert_eq!(html.matches("<svg").count(), html.matches("</svg>").count());
    let patterns: usize = solution
        .materials
        .iter()
        .map(|m| report::patterns(m).len())
        .sum();
    assert_eq!(html.matches("<svg").count(), patterns);

    // The list of sheets to pull adds up to the totals.
    let usage = report::stock_usage(&solution);
    assert_eq!(
        usage.iter().map(|u| u.sheets).sum::<usize>(),
        solution.total_sheets
    );
    assert_eq!(
        usage.iter().map(|u| u.pieces as u32).sum::<u32>(),
        solution.pieces_placed
    );
    assert!(html.contains("使用鋼板一覧"));
    let stock_tsv = report::stock_tsv(&solution);
    assert_eq!(stock_tsv.lines().count(), usage.len() + 1);
    assert!(stock_tsv.contains("KW90\t0.5\tKW90 0.5X968X2456\t064714\t"));

    let summary = report::text_summary(&solution);
    assert!(summary.contains("配置 477/477"));

    // The JSON result round-trips.
    let json = serde_json::to_string(&solution).unwrap();
    let back: cutopt_core::Solution = serde_json::from_str(&json).unwrap();
    assert_eq!(back.total_sheets, solution.total_sheets);
}

/// `sample_data/output.txt` is what the shop actually cut: for every order
/// line it lists the finished size and the blank size (展開W / 展開H).
#[test]
fn pi_expansion_matches_the_shops_own_output() {
    const OUTPUT: &str = include_str!("../../../sample_data/output.txt");
    let pi = PiTable::from_json(PI).unwrap();

    let mut lines = OUTPUT.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("column {name}"))
    };
    let (code, w, h, cut_h, cut_w) = (
        column("ＰＩコード"),
        column("Ｗ寸法"),
        column("Ｈ寸法"),
        column("展開Ｈ"),
        column("展開Ｗ"),
    );

    let mut checked = 0;
    for (i, line) in lines.enumerate() {
        let cells: Vec<&str> = line.split('\t').collect();
        let number = |index: usize| cells.get(index).and_then(|c| c.trim().parse::<f64>().ok());
        let (Some(w), Some(h), Some(cut_w), Some(cut_h)) =
            (number(w), number(h), number(cut_w), number(cut_h))
        else {
            continue;
        };
        assert_eq!(
            pi.expand(cells[code], w, h),
            Some((cut_w, cut_h)),
            "line {}: PI {} {w}×{h}",
            i + 2,
            cells[code]
        );
        checked += 1;
    }
    assert_eq!(checked, 27);
}

/// In the shop's output, colour KWN-20 (painted panels) is cut from SE/E8
/// sheets, which this master files under SECC.
#[test]
fn painted_colour_is_cut_from_its_base_material() {
    let order = "製造番号\tPI\t部材名\tW\tH\t数量\t色\t板厚\tNCNO\n\
                 556940\t77134100\tSLUXﾊﾟﾈﾙ ﾇﾘ\t892\t471\t2\tKWN-20\t0.5\t86893\n";
    let parsed = parse_panels(order).unwrap();
    let solution = optimize(&parsed.panels, &catalog(), &Settings::default());
    assert!(solution.warnings.is_empty(), "{:?}", solution.warnings);
    assert_eq!(solution.pieces_placed, 2);
    assert_eq!(
        (solution.panels[0].cut_width, solution.panels[0].cut_height),
        (963.0, 512.0)
    );
    // The colour stays on the panel; the block is the stock material.
    assert_eq!(solution.panels[0].material, "KWN-20");
    let block = &solution.materials[0];
    assert_eq!((block.material.as_str(), block.thickness), ("SECC", 0.5));
    assert!(block.sheets.iter().all(|s| s.stock.code != "STANDARD"));
}

/// The 1932 × 171 strip of the sample order only fits a sheet turned.
#[test]
fn strip_longer_than_the_sheet_width_is_cut_turned() {
    let parsed = parse_panels(INPUT).unwrap();
    let strip = parsed
        .panels
        .iter()
        .position(|p| p.width == 1932.0)
        .expect("the 1932 mm row");

    let solution = optimize(&parsed.panels, &catalog(), &Settings::default());
    let placed: Vec<_> = solution
        .materials
        .iter()
        .flat_map(|m| &m.sheets)
        .flat_map(|s| &s.placements)
        .filter(|p| p.panel == strip)
        .collect();
    assert_eq!(placed.len(), 4);
    assert!(placed.iter().all(|p| p.rotated));

    // With rotation switched off it cannot be cut, and says so.
    let fixed = Settings {
        allow_rotation: false,
        ..Settings::default()
    };
    let solution = optimize(&parsed.panels, &catalog(), &fixed);
    let unplaced: Vec<_> = solution
        .materials
        .iter()
        .flat_map(|m| &m.unplaced)
        .collect();
    assert_eq!(unplaced.len(), 1);
    assert_eq!((unplaced[0].panel, unplaced[0].quantity), (strip, 4));
}

#[test]
fn saving_sheets_uses_fewer_sheets_than_saving_material() {
    let parsed = parse_panels(INPUT).unwrap();
    let by_yield = optimize(&parsed.panels, &catalog(), &Settings::default());
    let by_pieces = optimize(
        &parsed.panels,
        &catalog(),
        &Settings {
            stock_choice: StockChoice::Pieces,
            ..Settings::default()
        },
    );
    assert_eq!(by_pieces.pieces_placed, 477);
    assert!(by_pieces.total_sheets < by_yield.total_sheets);
    assert!(by_yield.efficiency > by_pieces.efficiency);
}

#[test]
fn unused_offcuts_are_listed() {
    let parsed = parse_panels(INPUT).unwrap();
    let solution = optimize(&parsed.panels, &catalog(), &Settings::default());

    let lines = report::offcut_lines(&solution);
    assert!(!lines.is_empty());
    let listed: usize = lines.iter().map(|l| l.count).sum();
    let on_sheets: usize = solution
        .materials
        .iter()
        .flat_map(|m| &m.sheets)
        .map(|s| s.offcuts.len())
        .sum();
    assert_eq!(listed, on_sheets);

    let tsv = report::offcut_tsv(&solution);
    assert_eq!(tsv.lines().count(), lines.len() + 1);
    assert!(tsv.starts_with("材質\t板厚\t鋼板サイズ\t資材コード\t残材W\t残材H\t枚数\t面積(m2)\n"));

    let html = report::html_report(&solution, "残材");
    assert!(html.contains("未使用の残材"));
    assert_eq!(html.matches(r#"class="offcut""#).count(), {
        let patterns: usize = solution
            .materials
            .iter()
            .flat_map(report::patterns)
            .map(|p| p.sheet.offcuts.len())
            .sum();
        patterns
    });
}
