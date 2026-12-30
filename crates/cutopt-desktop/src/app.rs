//! What the window's commands do, kept free of Tauri types so it can be tested
//! without opening a window.

use std::time::Instant;

use cutopt_core::{
    material_blocks, offcut_groups, optimize, parse_panels, report, used_remnants, Algorithm,
    AlgorithmSummary, BlockNeed, Catalog, Inventory, OffcutGroup, Panel, RemnantStock, RemnantUse,
    Settings, Solution, StockChoice, UsedRemnant,
};
use serde::Serialize;

/// A panel list the user opened, pasted or dropped.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct InputFile {
    pub name: String,
    pub text: String,
}

/// The order that ships with the app, for a first try.
pub fn sample_input() -> InputFile {
    InputFile {
        name: "サンプル (input.txt)".to_string(),
        text: include_str!("../../../sample_data/input.txt").to_string(),
    }
}

/// Parsed input for the table on the input tab.
#[derive(Debug, Clone, Serialize)]
pub struct InputPreview {
    pub panels: Vec<Panel>,
    pub pieces: u32,
    pub warnings: Vec<String>,
    /// Material blocks of the order and how many stock sizes serve each.
    pub blocks: Vec<BlockNeed>,
}

pub fn preview(text: &str, catalog: &Catalog) -> Result<InputPreview, String> {
    let parsed = parse_panels(text)?;
    Ok(InputPreview {
        pieces: parsed.panels.iter().map(|p| p.quantity).sum(),
        blocks: material_blocks(&parsed.panels, catalog),
        panels: parsed.panels,
        warnings: parsed.warnings,
    })
}

/// The choices for the algorithm list, with the names shown to the user.
#[derive(Debug, Clone, Serialize)]
pub struct AlgorithmChoice {
    pub key: &'static str,
    pub label: &'static str,
}

pub fn algorithm_choices() -> Vec<AlgorithmChoice> {
    Algorithm::ALL
        .into_iter()
        .map(|a| AlgorithmChoice {
            key: a.key(),
            label: a.label(),
        })
        .collect()
}

/// The choices for how the next stock size is picked.
pub fn stock_choices() -> Vec<AlgorithmChoice> {
    StockChoice::ALL
        .into_iter()
        .map(|c| AlgorithmChoice {
            key: c.key(),
            label: c.label(),
        })
        .collect()
}

pub fn remnant_uses() -> Vec<AlgorithmChoice> {
    RemnantUse::ALL
        .into_iter()
        .map(|c| AlgorithmChoice {
            key: c.key(),
            label: c.label(),
        })
        .collect()
}

/// Reject settings the optimizer cannot work with.
pub fn check_settings(settings: &Settings) -> Result<(), String> {
    let ok = |v: f64| v.is_finite() && v >= 0.0;
    if !ok(settings.kerf) {
        return Err("切断代は 0 以上の数値で指定してください".to_string());
    }
    if !ok(settings.edge_margin) {
        return Err("端部余白は 0 以上の数値で指定してください".to_string());
    }
    if let Some((w, h)) = settings.default_sheet {
        if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
            return Err("標準鋼板の幅と高さは正の数値で指定してください".to_string());
        }
    }
    Ok(())
}

/// What the result tab needs after a run.
#[derive(Debug, Clone, Serialize)]
pub struct RunOutput {
    /// Report markup, already escaped.
    pub body: String,
    pub sheets: usize,
    pub placed: u32,
    pub requested: u32,
    pub efficiency: f64,
    pub elapsed_ms: f64,
    /// The same input under every algorithm, the chosen one included.
    pub comparison: Vec<AlgorithmSummary>,
    /// Sheets of the plan that are remnants from stock.
    pub remnant_sheets: usize,
}

fn summarize(solution: &Solution) -> AlgorithmSummary {
    let algorithm = solution.settings.algorithm;
    AlgorithmSummary {
        algorithm,
        label: algorithm.label().to_string(),
        sheets: solution.total_sheets,
        pieces_placed: solution.pieces_placed,
        pieces_requested: solution.pieces_requested,
        efficiency: solution.efficiency,
        cost: solution.total_cost,
    }
}

pub fn run(
    text: &str,
    title: &str,
    settings: &Settings,
    catalog: &Catalog,
) -> Result<(Solution, RunOutput), String> {
    check_settings(settings)?;
    let started = Instant::now();
    let parsed = parse_panels(text)?;
    if parsed.panels.is_empty() {
        return Err("読み込めるパネルがありません。入力タブの注意を確認してください".to_string());
    }
    let mut solution = optimize(&parsed.panels, catalog, settings);
    // Skipped input rows come first: they are the ones to fix in the source.
    let mut warnings = parsed.warnings;
    warnings.append(&mut solution.warnings);
    solution.warnings = warnings;

    let comparison = Algorithm::ALL
        .into_iter()
        .map(|algorithm| {
            if algorithm == settings.algorithm {
                summarize(&solution)
            } else {
                let other = Settings {
                    algorithm,
                    ..settings.clone()
                };
                summarize(&optimize(&parsed.panels, catalog, &other))
            }
        })
        .collect();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    let output = RunOutput {
        body: report::report_body(&solution, title),
        sheets: solution.total_sheets,
        placed: solution.pieces_placed,
        requested: solution.pieces_requested,
        efficiency: solution.efficiency,
        elapsed_ms,
        comparison,
        remnant_sheets: solution.remnant_sheets(),
    };
    Ok((solution, output))
}

/// What confirming a plan would do to the remnant stock, for the dialog.
#[derive(Debug, Clone, Serialize)]
pub struct CarryOverPreview {
    /// Remnants the plan cuts from; they leave the stock.
    pub used: Vec<UsedRemnant>,
    /// Leftovers of the plan that can be registered, largest first.
    pub groups: Vec<OffcutGroup>,
}

pub fn carry_over_preview(solution: &Solution) -> CarryOverPreview {
    CarryOverPreview {
        used: used_remnants(solution),
        groups: offcut_groups(solution),
    }
}

/// The remnant stock as a CSV file that Excel opens with the right encoding.
pub fn remnant_csv(stock: &RemnantStock) -> String {
    format!("\u{FEFF}{}", stock.to_table(','))
}

/// File formats the result can be saved as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Html,
    Tsv,
    Stocks,
    Offcuts,
    Json,
}

impl ExportKind {
    pub fn parse(kind: &str) -> Result<Self, String> {
        match kind {
            "html" => Ok(ExportKind::Html),
            "tsv" => Ok(ExportKind::Tsv),
            "stocks" => Ok(ExportKind::Stocks),
            "offcuts" => Ok(ExportKind::Offcuts),
            "json" => Ok(ExportKind::Json),
            other => Err(format!("未対応の保存形式です: {other}")),
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportKind::Html => "html",
            ExportKind::Tsv | ExportKind::Stocks | ExportKind::Offcuts => "tsv",
            ExportKind::Json => "json",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ExportKind::Html => "HTMLレポート",
            ExportKind::Tsv => "パネル別TSV",
            ExportKind::Stocks => "使用鋼板一覧TSV",
            ExportKind::Offcuts => "未使用の残材TSV",
            ExportKind::Json => "結果JSON",
        }
    }

    /// Added to the file name so the TSV files do not overwrite each other.
    fn suffix(self) -> &'static str {
        match self {
            ExportKind::Tsv => " パネル別",
            ExportKind::Stocks => " 使用鋼板",
            ExportKind::Offcuts => " 残材",
            ExportKind::Html | ExportKind::Json => "",
        }
    }
}

/// File content for one export format.
pub fn export_content(
    solution: &Solution,
    title: &str,
    kind: ExportKind,
) -> Result<String, String> {
    match kind {
        ExportKind::Html => Ok(report::html_report(solution, title)),
        ExportKind::Tsv => Ok(report::panel_tsv(solution)),
        ExportKind::Stocks => Ok(report::stock_tsv(solution)),
        ExportKind::Offcuts => Ok(report::offcut_tsv(solution)),
        ExportKind::Json => serde_json::to_string_pretty(solution).map_err(|e| e.to_string()),
    }
}

/// The material table as a CSV file that Excel opens with the right
/// encoding (UTF-8 with a byte order mark).
pub fn inventory_csv(inventory: &Inventory) -> String {
    format!("\u{FEFF}{}", inventory.to_table(','))
}

/// A file name that is safe on Windows, built from the report title.
pub fn export_file_name(title: &str, kind: ExportKind) -> String {
    let stem: String = title
        .chars()
        .map(|c| match c {
            '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    let stem = stem.trim().trim_end_matches('.');
    let stem = if stem.is_empty() {
        "切断計画"
    } else {
        stem
    };
    format!("{stem}{}.{}", kind.suffix(), kind.extension())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::master;

    #[test]
    fn sample_runs_end_to_end() {
        let (catalog, _) = master::load(&master::MasterPaths::default());
        let sample = sample_input();
        let preview = preview(&sample.text, &catalog).unwrap();
        assert_eq!(preview.panels.len(), 66);
        assert_eq!(preview.pieces, 477);
        assert!(preview.warnings.is_empty());
        assert_eq!(preview.blocks.iter().map(|b| b.pieces).sum::<u32>(), 477);
        let kw90 = preview
            .blocks
            .iter()
            .find(|b| b.material == "KW90")
            .unwrap();
        assert_eq!((kw90.pieces, kw90.stock_sizes), (224, 31));
        let unknown = preview
            .blocks
            .iter()
            .find(|b| b.material == "材質未指定")
            .unwrap();
        assert_eq!(unknown.stock_sizes, 0);

        let (solution, output) = run(
            &sample.text,
            "切断計画 テスト",
            &Settings::default(),
            &catalog,
        )
        .unwrap();
        assert_eq!((output.placed, output.requested), (477, 477));
        assert_eq!(output.sheets, solution.total_sheets);
        assert!(output.body.starts_with(r#"<div class="report">"#));
        assert!(output.body.ends_with("</div>"));
        assert!(!output.body.contains("<html"));

        let html = export_content(&solution, "切断計画 テスト", ExportKind::Html).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>") && html.contains(&output.body));
        let tsv = export_content(&solution, "x", ExportKind::Tsv).unwrap();
        assert!(tsv.starts_with("製番\t"));
        let offcuts = export_content(&solution, "x", ExportKind::Offcuts).unwrap();
        assert!(offcuts.starts_with("材質\t板厚\t鋼板サイズ\t資材コード\t残材W\t残材H\t"));
        assert!(offcuts.lines().count() > 1);
        assert!(output.body.contains("未使用の残材"));
        let stocks = export_content(&solution, "x", ExportKind::Stocks).unwrap();
        assert!(stocks.starts_with("材質\t板厚\t鋼板サイズ"));

        // The comparison lists every algorithm; the chosen one matches the result.
        assert_eq!(output.comparison.len(), 4);
        assert_eq!(output.comparison[0].sheets, output.sheets);
        assert!(output.comparison.iter().all(|c| c.pieces_requested == 477));
        let ffd = Settings {
            algorithm: Algorithm::Ffd,
            ..Settings::default()
        };
        let (_, by_ffd) = run(&sample.text, "t", &ffd, &catalog).unwrap();
        assert_eq!(by_ffd.sheets, output.comparison[1].sheets);
        assert_eq!(by_ffd.comparison[0].sheets, output.sheets);
        assert!(by_ffd.body.contains("アルゴリズム FFD"));
        let json = export_content(&solution, "x", ExportKind::Json).unwrap();
        let back: Solution = serde_json::from_str(&json).unwrap();
        assert_eq!(back.pieces_placed, 477);
    }

    #[test]
    fn bad_input_and_settings_are_errors() {
        let (catalog, _) = master::load(&master::MasterPaths::default());
        let good = "id,width,height,quantity,material,thickness\nA,500,600,2,SGCC,6\n";
        assert!(run("", "t", &Settings::default(), &catalog).is_err());
        assert!(run(
            "id,width,height\nA,5,5\n",
            "t",
            &Settings::default(),
            &catalog
        )
        .is_err());
        for bad in [
            Settings {
                kerf: -1.0,
                ..Settings::default()
            },
            Settings {
                kerf: f64::NAN,
                ..Settings::default()
            },
            Settings {
                edge_margin: -0.5,
                ..Settings::default()
            },
            Settings {
                default_sheet: Some((0.0, 3100.0)),
                ..Settings::default()
            },
        ] {
            assert!(run(good, "t", &bad, &catalog).is_err(), "{bad:?}");
        }
        let (_, output) = run(good, "t", &Settings::default(), &catalog).unwrap();
        assert_eq!(output.placed, 2);
    }

    #[test]
    fn settings_arrive_from_the_window_as_json() {
        let settings: Settings = serde_json::from_str(
            r#"{"kerf":2.5,"edge_margin":5,"allow_rotation":false,"default_sheet":[1219,2438]}"#,
        )
        .unwrap();
        assert_eq!(settings.default_sheet, Some((1219.0, 2438.0)));
        assert!(!settings.allow_rotation);
        assert_eq!(
            settings.algorithm,
            Algorithm::Auto,
            "older saved settings have no algorithm"
        );
        let chosen: Settings = serde_json::from_str(
            r#"{"kerf":3,"edge_margin":0,"allow_rotation":true,"default_sheet":null,"algorithm":"bfd"}"#,
        )
        .unwrap();
        assert_eq!(chosen.algorithm, Algorithm::Bfd);
        assert_eq!(
            algorithm_choices()
                .iter()
                .map(|c| c.key)
                .collect::<Vec<_>>(),
            ["auto", "ffd", "bfd", "blf"]
        );
        let none: Settings = serde_json::from_str(
            r#"{"kerf":3,"edge_margin":0,"allow_rotation":true,"default_sheet":null}"#,
        )
        .unwrap();
        assert_eq!(none.default_sheet, None);
    }

    #[test]
    fn stock_choice_is_offered_and_changes_the_plan() {
        let keys: Vec<_> = stock_choices().iter().map(|c| c.key).collect();
        assert_eq!(keys, ["yield", "pieces"]);

        let (catalog, _) = master::load(&master::MasterPaths::default());
        let sample = sample_input();
        // The window sends the key; older saved settings have none.
        let by_pieces: Settings = serde_json::from_str(
            r#"{"kerf":3,"edge_margin":0,"allow_rotation":true,"default_sheet":[1500,3100],"algorithm":"auto","stock_choice":"pieces"}"#,
        )
        .unwrap();
        let old: Settings = serde_json::from_str(
            r#"{"kerf":3,"edge_margin":0,"allow_rotation":true,"default_sheet":[1500,3100],"algorithm":"auto"}"#,
        )
        .unwrap();
        assert_eq!(old, Settings::default());

        let (fewer, output) = run(&sample.text, "t", &by_pieces, &catalog).unwrap();
        let (default, _) = run(&sample.text, "t", &old, &catalog).unwrap();
        assert!(fewer.total_sheets < default.total_sheets);
        assert!(output.body.contains("鋼板の選び方 枚数優先"));
        // The comparison keeps the chosen stock rule for every algorithm.
        assert!(output.comparison.iter().all(|c| c.pieces_placed == 477));
    }

    #[test]
    fn confirm_preview_lists_what_a_plan_uses_and_leaves() {
        let (mut catalog, _) = master::load(&master::MasterPaths::default());
        let order = "id,width,height,quantity,material,thickness\nP,400,300,8,KW90,0.5\n";
        let no_rotation = Settings {
            allow_rotation: false,
            ..Settings::default()
        };
        catalog.remnants = RemnantStock::from_table(
            "残材番号,材質,板厚,幅,高さ,枚数\nR-0001,KW90,0.5,810,700,1\n",
        )
        .unwrap()
        .0;
        let (solution, output) = run(order, "切断計画 P", &no_rotation, &catalog).unwrap();
        assert_eq!(output.remnant_sheets, 1);
        assert!(output.body.contains("ほかに残材 1枚"));
        assert_eq!(output.sheets, solution.total_sheets);
        assert!(report::text_summary(&solution).contains(" + 残材 1枚 / "));
        assert!(output.body.contains("残材 KW90 0.5X810X700"));
        assert!(output.body.contains("残材を先に使う"));

        let preview = carry_over_preview(&solution);
        assert_eq!(preview.used.len(), 1);
        assert_eq!(
            (preview.used[0].id.as_str(), preview.used[0].count),
            ("R-0001", 1)
        );
        assert!(!preview.groups.is_empty());
        assert!(preview
            .groups
            .iter()
            .all(|g| g.count > 0 && g.material == "KW90"));

        let off = Settings {
            remnants: RemnantUse::Off,
            ..no_rotation
        };
        let (solution, output) = run(order, "切断計画 P", &off, &catalog).unwrap();
        assert_eq!(output.remnant_sheets, 0);
        assert!(carry_over_preview(&solution).used.is_empty());
        assert_eq!(
            remnant_uses().iter().map(|c| c.key).collect::<Vec<_>>(),
            ["first", "compare", "off"]
        );

        let csv = remnant_csv(&catalog.remnants);
        assert!(csv.starts_with("\u{FEFF}使用,残材番号,材質"));
        assert_eq!(RemnantStock::from_table(&csv).unwrap().0, catalog.remnants);
    }

    #[test]
    fn export_names() {
        assert_eq!(
            export_file_name("切断計画 input.txt", ExportKind::Html),
            "切断計画 input.txt.html"
        );
        assert_eq!(
            export_file_name("a/b:c*?.", ExportKind::Tsv),
            "a_b_c__ パネル別.tsv"
        );
        assert_eq!(
            export_file_name("計画", ExportKind::Stocks),
            "計画 使用鋼板.tsv"
        );
        assert_eq!(
            export_file_name("計画", ExportKind::Offcuts),
            "計画 残材.tsv"
        );
        assert_eq!(ExportKind::parse("offcuts"), Ok(ExportKind::Offcuts));
        assert_eq!(export_file_name("  ", ExportKind::Json), "切断計画.json");
        assert!(ExportKind::parse("pdf").is_err());

        let (catalog, _) = master::load(&master::MasterPaths::default());
        let csv = inventory_csv(&catalog.inventory);
        assert!(csv.starts_with("\u{FEFF}使用,資材コード,材質"));
        let (back, warnings) = master::parse_inventory_file(&csv).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(back.sheets(), catalog.inventory.sheets());
    }
}
