//! What the window's commands do, kept free of Tauri types so it can be tested
//! without opening a window.

use std::time::Instant;

use cutopt_core::{parse_panels, plan, report, Catalog, Panel, Settings, Solution};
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
}

pub fn preview(text: &str) -> Result<InputPreview, String> {
    let parsed = parse_panels(text)?;
    Ok(InputPreview {
        pieces: parsed.panels.iter().map(|p| p.quantity).sum(),
        panels: parsed.panels,
        warnings: parsed.warnings,
    })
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
}

pub fn run(
    text: &str,
    title: &str,
    settings: &Settings,
    catalog: &Catalog,
) -> Result<(Solution, RunOutput), String> {
    check_settings(settings)?;
    let started = Instant::now();
    let solution = plan(text, catalog, settings)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if solution.panels.is_empty() {
        return Err("読み込めるパネルがありません。入力タブの注意を確認してください".to_string());
    }
    let output = RunOutput {
        body: report::report_body(&solution, title),
        sheets: solution.total_sheets,
        placed: solution.pieces_placed,
        requested: solution.pieces_requested,
        efficiency: solution.efficiency,
        elapsed_ms,
    };
    Ok((solution, output))
}

/// File formats the result can be saved as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Html,
    Tsv,
    Json,
}

impl ExportKind {
    pub fn parse(kind: &str) -> Result<Self, String> {
        match kind {
            "html" => Ok(ExportKind::Html),
            "tsv" => Ok(ExportKind::Tsv),
            "json" => Ok(ExportKind::Json),
            other => Err(format!("未対応の保存形式です: {other}")),
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportKind::Html => "html",
            ExportKind::Tsv => "tsv",
            ExportKind::Json => "json",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ExportKind::Html => "HTMLレポート",
            ExportKind::Tsv => "パネル別TSV",
            ExportKind::Json => "結果JSON",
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
        ExportKind::Json => serde_json::to_string_pretty(solution).map_err(|e| e.to_string()),
    }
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
    format!("{stem}.{}", kind.extension())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::master;

    #[test]
    fn sample_runs_end_to_end() {
        let (catalog, _) = master::load(None);
        let sample = sample_input();
        let preview = preview(&sample.text).unwrap();
        assert_eq!(preview.panels.len(), 65);
        assert_eq!(preview.pieces, 473);
        assert_eq!(preview.warnings.len(), 1);

        let (solution, output) = run(
            &sample.text,
            "切断計画 テスト",
            &Settings::default(),
            &catalog,
        )
        .unwrap();
        assert_eq!((output.placed, output.requested), (473, 473));
        assert_eq!(output.sheets, solution.total_sheets);
        assert!(output.body.starts_with(r#"<div class="report">"#));
        assert!(output.body.ends_with("</div>"));
        assert!(!output.body.contains("<html"));

        let html = export_content(&solution, "切断計画 テスト", ExportKind::Html).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>") && html.contains(&output.body));
        let tsv = export_content(&solution, "x", ExportKind::Tsv).unwrap();
        assert!(tsv.starts_with("製番\t"));
        let json = export_content(&solution, "x", ExportKind::Json).unwrap();
        let back: Solution = serde_json::from_str(&json).unwrap();
        assert_eq!(back.pieces_placed, 473);
    }

    #[test]
    fn bad_input_and_settings_are_errors() {
        let (catalog, _) = master::load(None);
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
        let none: Settings = serde_json::from_str(
            r#"{"kerf":3,"edge_margin":0,"allow_rotation":true,"default_sheet":null}"#,
        )
        .unwrap();
        assert_eq!(none.default_sheet, None);
    }

    #[test]
    fn export_names() {
        assert_eq!(
            export_file_name("切断計画 input.txt", ExportKind::Html),
            "切断計画 input.txt.html"
        );
        assert_eq!(export_file_name("a/b:c*?.", ExportKind::Tsv), "a_b_c__.tsv");
        assert_eq!(export_file_name("  ", ExportKind::Json), "切断計画.json");
        assert!(ExportKind::parse("pdf").is_err());
    }
}
