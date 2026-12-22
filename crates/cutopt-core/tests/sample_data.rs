//! Runs the shop's sample order through the whole pipeline with the real
//! master data that ships in this repository.

use cutopt_core::guillotine::check_layout;
use cutopt_core::{
    optimize, parse_panels, report, Catalog, Inventory, MaterialMap, PiTable, Settings,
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
    }
}

#[test]
fn sample_order_is_fully_cut_with_valid_layouts() {
    let parsed = parse_panels(INPUT).unwrap();
    // 66 data rows; one is wider than the 1500 mm panel limit.
    assert_eq!(parsed.panels.len(), 65);
    assert_eq!(parsed.warnings.len(), 1);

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
        assert_eq!(solution.pieces_requested, 473);
        assert_eq!(solution.pieces_placed + unplaced, 473);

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
    assert_eq!(solution.pieces_placed, 473);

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
    assert!(summary.contains("配置 473/473"));

    // The JSON result round-trips.
    let json = serde_json::to_string(&solution).unwrap();
    let back: cutopt_core::Solution = serde_json::from_str(&json).unwrap();
    assert_eq!(back.total_sheets, solution.total_sheets);
}
