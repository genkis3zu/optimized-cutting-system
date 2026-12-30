//! Human readable output: console summary, per-panel TSV and an HTML report
//! with a drawing of every sheet.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::model::{fmt_mm, CutDirection, MaterialResult, SheetLayout, Solution, EPS};

/// Sheets of one block that share stock size and layout, with their count.
pub struct Pattern<'a> {
    pub sheet: &'a SheetLayout,
    pub count: usize,
}

/// Group identical sheets of a block, keeping first-seen order.
pub fn patterns(block: &MaterialResult) -> Vec<Pattern<'_>> {
    let mut seen: Vec<(String, Pattern)> = Vec::new();
    for sheet in &block.sheets {
        let mut key = sheet.stock.code.clone();
        for p in &sheet.placements {
            let _ = write!(key, "|{}:{}:{}:{}:{}", p.panel, p.x, p.y, p.w, p.h);
        }
        match seen.iter_mut().find(|(k, _)| *k == key) {
            Some((_, pattern)) => pattern.count += 1,
            None => seen.push((key, Pattern { sheet, count: 1 })),
        }
    }
    seen.into_iter().map(|(_, p)| p).collect()
}

/// For every panel: the stock sizes its pieces are cut from, as
/// `(stock label, stock code, pieces)`.
pub fn panel_stocks(solution: &Solution) -> Vec<Vec<(String, String, u32)>> {
    let mut per_panel: Vec<BTreeMap<(String, String), u32>> =
        vec![BTreeMap::new(); solution.panels.len()];
    for block in &solution.materials {
        for sheet in &block.sheets {
            for p in &sheet.placements {
                *per_panel[p.panel]
                    .entry((sheet.stock.label(), sheet.stock.code.clone()))
                    .or_default() += 1;
            }
        }
    }
    per_panel
        .into_iter()
        .map(|m| m.into_iter().map(|((l, c), n)| (l, c, n)).collect())
        .collect()
}

/// One line of the list of sheets to pull from stock.
#[derive(Debug, Clone, PartialEq)]
pub struct StockUsage {
    pub material: String,
    pub thickness: f64,
    pub label: String,
    pub code: String,
    pub sheets: usize,
    pub pieces: usize,
    pub used_area: f64,
    pub sheet_area: f64,
    pub cost: f64,
}

impl StockUsage {
    pub fn efficiency(&self) -> f64 {
        if self.sheet_area > 0.0 {
            self.used_area / self.sheet_area
        } else {
            0.0
        }
    }
}

/// Sheets used per stock size, grouped by material block, smallest size first.
pub fn stock_usage(solution: &Solution) -> Vec<StockUsage> {
    let mut out: Vec<StockUsage> = Vec::new();
    for block in &solution.materials {
        let start = out.len();
        for sheet in &block.sheets {
            let found = out[start..]
                .iter()
                .position(|u| u.code == sheet.stock.code && u.label == sheet.stock.label());
            let index = match found {
                Some(i) => start + i,
                None => {
                    out.push(StockUsage {
                        material: block.material.clone(),
                        thickness: block.thickness,
                        label: sheet.stock.label(),
                        code: sheet.stock.code.clone(),
                        sheets: 0,
                        pieces: 0,
                        used_area: 0.0,
                        sheet_area: 0.0,
                        cost: 0.0,
                    });
                    out.len() - 1
                }
            };
            let usage = &mut out[index];
            usage.sheets += 1;
            usage.pieces += sheet.placements.len();
            usage.used_area += sheet.used_area;
            usage.sheet_area += sheet.stock.area();
            usage.cost += sheet.stock.cost;
        }
        out[start..].sort_by(|a, b| {
            (a.sheet_area / a.sheets as f64)
                .total_cmp(&(b.sheet_area / b.sheets as f64))
                .then(a.code.cmp(&b.code))
        });
    }
    out
}

/// The list of sheets to pull from stock as tab-separated text.
pub fn stock_tsv(solution: &Solution) -> String {
    let mut out =
        String::from("材質\t板厚\t鋼板サイズ\t資材コード\t枚数\t配置数\t歩留まり\t材料費\n");
    for u in stock_usage(solution) {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            u.material,
            fmt_mm(u.thickness),
            u.label,
            u.code,
            u.sheets,
            u.pieces,
            pct(u.efficiency()),
            u.cost.round() as i64
        );
    }
    out
}

/// One kind of unused remainder: the same size left on the same stock size.
#[derive(Debug, Clone, PartialEq)]
pub struct OffcutLine {
    pub material: String,
    pub thickness: f64,
    /// Stock size the remainder is left on.
    pub label: String,
    pub code: String,
    pub w: f64,
    pub h: f64,
    /// How many remainders of this size the plan leaves.
    pub count: usize,
}

impl OffcutLine {
    /// Area of all remainders of this line.
    pub fn area(&self) -> f64 {
        self.w * self.h * self.count as f64
    }
}

/// Unused remainders the plan leaves (未使用の残材), grouped by material block,
/// largest first. Only remainders the layouts list are included, i.e. both
/// edges at least `MIN_OFFCUT_SIZE`.
pub fn offcut_lines(solution: &Solution) -> Vec<OffcutLine> {
    let mut out: Vec<OffcutLine> = Vec::new();
    for block in &solution.materials {
        let start = out.len();
        for sheet in &block.sheets {
            let label = sheet.stock.label();
            for offcut in &sheet.offcuts {
                let found = out[start..].iter_mut().find(|line| {
                    line.code == sheet.stock.code
                        && line.label == label
                        && (line.w - offcut.w).abs() <= EPS
                        && (line.h - offcut.h).abs() <= EPS
                });
                match found {
                    Some(line) => line.count += 1,
                    None => out.push(OffcutLine {
                        material: block.material.clone(),
                        thickness: block.thickness,
                        label: label.clone(),
                        code: sheet.stock.code.clone(),
                        w: offcut.w,
                        h: offcut.h,
                        count: 1,
                    }),
                }
            }
        }
        out[start..].sort_by(|a, b| {
            (b.w * b.h)
                .total_cmp(&(a.w * a.h))
                .then(a.label.cmp(&b.label))
        });
    }
    out
}

/// The unused remainders as tab-separated text.
pub fn offcut_tsv(solution: &Solution) -> String {
    let mut out =
        String::from("材質\t板厚\t鋼板サイズ\t資材コード\t残材W\t残材H\t枚数\t面積(m2)\n");
    for line in offcut_lines(solution) {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}",
            line.material,
            fmt_mm(line.thickness),
            line.label,
            line.code,
            fmt_mm(line.w),
            fmt_mm(line.h),
            line.count,
            line.area() / 1_000_000.0
        );
    }
    out
}

/// How many remnants from stock the plan cuts from, wrapped in the given
/// text. Empty when it uses none. The sheet count next to it is then the new
/// sheets only.
fn remnant_note(solution: &Solution, before: &str, after: &str) -> String {
    match solution.remnant_sheets() {
        0 => String::new(),
        n => format!("{before}{n}{after}"),
    }
}

fn unplaced_total(solution: &Solution) -> u32 {
    solution
        .materials
        .iter()
        .flat_map(|m| &m.unplaced)
        .map(|u| u.quantity)
        .sum()
}

fn pct(v: f64) -> String {
    format!("{:.1}%", v * 100.0)
}

fn yen(v: f64) -> String {
    let digits = format!("{}", v.round() as i64);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    format!("¥{out}")
}

/// Short summary for the terminal.
pub fn text_summary(solution: &Solution) -> String {
    let mut out = String::new();
    for block in &solution.materials {
        let requested: u32 =
            block.pieces_placed + block.unplaced.iter().map(|u| u.quantity).sum::<u32>();
        let _ = writeln!(
            out,
            "{} t{}: 鋼板 {}枚 / 配置 {}/{} / 歩留まり {}",
            block.material,
            fmt_mm(block.thickness),
            block.sheets.len(),
            block.pieces_placed,
            requested,
            pct(block.efficiency)
        );
        let mut by_stock: BTreeMap<String, usize> = BTreeMap::new();
        for sheet in &block.sheets {
            *by_stock.entry(sheet.stock.label()).or_default() += 1;
        }
        for (label, count) in by_stock {
            let _ = writeln!(out, "    {label} × {count}");
        }
        for u in &block.unplaced {
            let _ = writeln!(
                out,
                "    未配置 {} × {}: {}",
                u.panel_id, u.quantity, u.reason
            );
        }
    }
    let _ = writeln!(
        out,
        "合計: 鋼板 {}枚{} / 配置 {}/{} / 歩留まり {} / 材料費 {}",
        solution.total_sheets - solution.remnant_sheets(),
        remnant_note(solution, " + 残材 ", "枚"),
        solution.pieces_placed,
        solution.pieces_requested,
        pct(solution.efficiency),
        yen(solution.total_cost)
    );
    for warning in &solution.warnings {
        let _ = writeln!(out, "注意: {warning}");
    }
    out
}

/// One row per input panel in the shop's result layout
/// (製番, PIコード, 品名, W, H, NCNO, 数量, 色, 板厚, 展開H, 展開W, 鋼板サイズ, 資材コード, 枚取り).
pub fn panel_tsv(solution: &Solution) -> String {
    let stocks = panel_stocks(solution);
    let mut out = String::from(
        "製番\tPIコード\t品名\tW寸法\tH寸法\tNCNO\t数量\t色\t板厚\t展開H\t展開W\t鋼板サイズ\t資材コード\t配置数\n",
    );
    for (panel, used) in solution.panels.iter().zip(&stocks) {
        let head = format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            if panel.order_no.is_empty() {
                &panel.id
            } else {
                &panel.order_no
            },
            panel.pi_code,
            panel.name,
            fmt_mm(panel.width),
            fmt_mm(panel.height),
            panel.nc_no,
            panel.quantity,
            panel.material,
            fmt_mm(panel.thickness),
            fmt_mm(panel.cut_height),
            fmt_mm(panel.cut_width),
        );
        if used.is_empty() {
            let _ = writeln!(out, "{head}\t未配置\t\t0");
        }
        for (label, code, pieces) in used {
            let _ = writeln!(out, "{head}\t{label}\t{code}\t{pieces}");
        }
    }
    out
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn piece_color(panel: usize) -> String {
    format!("hsl({} 55% 72%)", (panel * 47 + 200) % 360)
}

/// SVG drawing of one sheet. The origin is the bottom-left corner, as on the
/// shop floor.
pub fn sheet_svg(solution: &Solution, sheet: &SheetLayout) -> String {
    let (sw, sh) = (sheet.stock.width, sheet.stock.height);
    let display_w = 250.0;
    let display_h = display_w * sh / sw;
    let mut svg = format!(
        r#"<svg viewBox="0 0 {sw} {sh}" width="{display_w:.0}" height="{display_h:.0}" role="img" aria-label="{}">"#,
        esc(&sheet.stock.label())
    );
    let _ = write!(
        svg,
        r#"<rect class="sheet" x="0" y="0" width="{sw}" height="{sh}"/>"#
    );
    for offcut in &sheet.offcuts {
        let y = sh - offcut.y - offcut.h;
        let size = format!("{}×{}", fmt_mm(offcut.w), fmt_mm(offcut.h));
        let _ = write!(
            svg,
            r#"<g><title>残材 {size}</title><rect class="offcut" x="{}" y="{y}" width="{}" height="{}"/>"#,
            offcut.x, offcut.w, offcut.h
        );
        // Written along the longer edge, so narrow strips can carry their size too.
        let upright = offcut.h > offcut.w;
        let (long, short) = if upright {
            (offcut.h, offcut.w)
        } else {
            (offcut.w, offcut.h)
        };
        let font = (long / 7.0).min(short / 1.6).min(sw / 16.0);
        if font * display_w / sw >= 6.5 {
            let cx = offcut.x + offcut.w / 2.0;
            let cy = y + offcut.h / 2.0;
            let turn = if upright {
                format!(r#" transform="rotate(-90 {cx} {cy})""#)
            } else {
                String::new()
            };
            let _ = write!(
                svg,
                r#"<text class="offcut-text" x="{cx}" y="{}" font-size="{font:.0}"{turn}>残 {size}</text>"#,
                cy + font * 0.35
            );
        }
        svg.push_str("</g>");
    }
    for p in &sheet.placements {
        let panel = &solution.panels[p.panel];
        let y = sh - p.y - p.h;
        let title = format!(
            "{} {} / 切断 {}×{}{} / 位置 ({}, {})",
            panel.id,
            panel.name,
            fmt_mm(p.w),
            fmt_mm(p.h),
            if p.rotated { " (90°回転)" } else { "" },
            fmt_mm(p.x),
            fmt_mm(p.y)
        );
        let _ = write!(
            svg,
            r#"<g><title>{}</title><rect class="piece" x="{}" y="{}" width="{}" height="{}" fill="{}"/>"#,
            esc(&title),
            p.x,
            y,
            p.w,
            p.h,
            piece_color(p.panel)
        );
        let font = (p.w / 9.0).min(p.h / 2.6).min(sw / 14.0);
        if font * display_w / sw >= 6.5 {
            let cx = p.x + p.w / 2.0;
            let cy = y + p.h / 2.0;
            let _ = write!(
                svg,
                r#"<text x="{cx}" y="{}" font-size="{font:.0}">{}</text><text x="{cx}" y="{}" font-size="{:.0}">{}×{}{}</text>"#,
                cy - font * 0.15,
                esc(&panel.id),
                cy + font * 0.95,
                font * 0.85,
                fmt_mm(p.w),
                fmt_mm(p.h),
                if p.rotated { "↻" } else { "" }
            );
        }
        svg.push_str("</g>");
    }
    svg.push_str("</svg>");
    svg
}

/// Colours shared by the report and any page that embeds it.
pub const PALETTE_STYLE: &str = r#"
:root { --bg:#f6f7f9; --card:#fff; --ink:#1c2430; --muted:#667085; --line:#e3e6ec; --accent:#1f6feb; --warn-bg:#fff6e0; --warn-ink:#7a5200; --sheet:#e9ecf1; --sheet-line:#8b95a5; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#12161c; --card:#1b212a; --ink:#e7ebf1; --muted:#9aa5b5; --line:#2c3440; --accent:#6ea8ff; --warn-bg:#3a2f12; --warn-ink:#ffd98a; --sheet:#262d38; --sheet-line:#5c6778; }
}
"#;

/// Styles for the markup produced by [`report_body`]. Every rule is scoped to
/// `.report`, so the body can be embedded in another page.
pub const REPORT_STYLE: &str = r#"
.report { color:var(--ink); font:14px/1.6 "BIZ UDPGothic","Meiryo","Yu Gothic UI","Hiragino Sans","Noto Sans JP",sans-serif; }
.report * { box-sizing:border-box; }
.report h1 { font-size:22px; margin:0 0 4px; }
.report h2 { font-size:17px; margin:32px 0 10px; display:flex; flex-wrap:wrap; gap:6px 14px; align-items:baseline; }
.report h2 small, .report .sub { color:var(--muted); font-weight:400; font-size:13px; }
.report .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:18px 0; }
.report .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
.report .card b { display:block; font-size:24px; line-height:1.3; font-variant-numeric:tabular-nums; }
.report .card span { color:var(--muted); font-size:12px; }
.report .warn { background:var(--warn-bg); color:var(--warn-ink); border-radius:10px; padding:10px 16px; margin:12px 0; }
.report .warn ul { margin:4px 0; padding-left:20px; }
.report .sheets { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:14px; align-items:start; }
.report .sheetcard { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }
.report .sheetcard header { display:flex; justify-content:space-between; gap:8px; align-items:baseline; margin-bottom:8px; }
.report .sheetcard header strong { font-size:13px; }
.report .count { background:var(--accent); color:#fff; border-radius:999px; padding:0 9px; font-size:12px; font-weight:700; white-space:nowrap; }
.report .sheetcard svg { display:block; margin:0 auto 8px; max-width:100%; height:auto; }
.report .sheet { fill:var(--sheet); stroke:var(--sheet-line); stroke-width:6; }
.report .piece { stroke:#1c2430; stroke-width:4; }
.report .offcut { fill:none; stroke:var(--sheet-line); stroke-width:4; stroke-dasharray:24 16; }
.report svg text.offcut-text { fill:var(--muted); }
.report svg text { text-anchor:middle; fill:#1c2430; font-family:inherit; pointer-events:none; }
.report .meta { color:var(--muted); font-size:12px; }
.report details { margin-top:8px; font-size:12px; }
.report summary { cursor:pointer; color:var(--accent); }
.report ol { margin:6px 0 0; padding-left:22px; }
.report .tablewrap { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:10px; }
.report table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
.report th, .report td { padding:6px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }
.report th { color:var(--muted); font-weight:600; font-size:12px; }
.report td.n, .report th.n { text-align:right; }
.report tr:last-child td { border-bottom:0; }
.report .bad { color:#d1242f; font-weight:600; }
.report tr.total td { font-weight:700; border-top:2px solid var(--line); }
@media print { .report .sheetcard, .report .card { break-inside:avoid; } .report h2 { break-after:avoid; } .report details { display:none; } }
"#;

const PAGE_STYLE: &str = r#"
body { margin:0; padding:24px; background:var(--bg); }
@media print { body { padding:0; background:#fff; } }
"#;

/// Self-contained HTML report.
pub fn html_report(solution: &Solution, title: &str) -> String {
    format!(
        r#"<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{}</title><style>{PALETTE_STYLE}{PAGE_STYLE}{REPORT_STYLE}</style></head><body>{}</body></html>"#,
        esc(title),
        report_body(solution, title)
    )
}

/// The report as an HTML fragment: one `<div class="report">` to style with
/// [`PALETTE_STYLE`] and [`REPORT_STYLE`].
pub fn report_body(solution: &Solution, title: &str) -> String {
    let mut h = String::new();
    let s = &solution.settings;
    h.push_str(r#"<div class="report">"#);
    let _ = write!(
        h,
        r#"<h1>{}</h1><div class="sub">切断代 {}mm ・ 端部余白 {}mm ・ 回転 {} ・ アルゴリズム {} ・ 鋼板の選び方 {} ・ {}</div>"#,
        esc(title),
        fmt_mm(s.kerf),
        fmt_mm(s.edge_margin),
        if s.allow_rotation { "可" } else { "不可" },
        esc(s.algorithm.label()),
        esc(s.stock_choice.label()),
        esc(s.remnants.label())
    );

    let unplaced = unplaced_total(solution);
    let _ = write!(
        h,
        r#"<div class="cards"><div class="card"><b>{}</b><span>歩留まり</span></div><div class="card"><b>{}</b><span>使用鋼板(枚){}</span></div><div class="card"><b>{} / {}</b><span>配置済み / 必要数</span></div><div class="card"><b{}>{}</b><span>未配置</span></div><div class="card"><b>{}</b><span>材料費</span></div></div>"#,
        pct(solution.efficiency),
        solution.total_sheets - solution.remnant_sheets(),
        remnant_note(solution, " ・ ほかに残材 ", "枚"),
        solution.pieces_placed,
        solution.pieces_requested,
        if unplaced > 0 { r#" class="bad""# } else { "" },
        unplaced,
        yen(solution.total_cost)
    );

    if !solution.warnings.is_empty() {
        h.push_str(r#"<div class="warn"><strong>注意</strong><ul>"#);
        for w in &solution.warnings {
            let _ = write!(h, "<li>{}</li>", esc(w));
        }
        h.push_str("</ul></div>");
    }

    let usage = stock_usage(solution);
    if !usage.is_empty() {
        h.push_str(r#"<h2>使用鋼板一覧</h2><div class="tablewrap"><table><thead><tr><th>材質</th><th class="n">板厚</th><th>鋼板サイズ</th><th>資材コード</th><th class="n">枚数</th><th class="n">配置数</th><th class="n">歩留まり</th><th class="n">材料費</th></tr></thead><tbody>"#);
        for u in &usage {
            let _ = write!(
                h,
                r#"<tr><td>{}</td><td class="n">{}</td><td>{}</td><td>{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td></tr>"#,
                esc(&u.material),
                fmt_mm(u.thickness),
                esc(&u.label),
                esc(&u.code),
                u.sheets,
                u.pieces,
                pct(u.efficiency()),
                yen(u.cost)
            );
        }
        let _ = write!(
            h,
            r#"<tr class="total"><td colspan="4">合計</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td></tr></tbody></table></div>"#,
            solution.total_sheets,
            solution.pieces_placed,
            pct(solution.efficiency),
            yen(solution.total_cost)
        );
    }

    for block in &solution.materials {
        let _ = write!(
            h,
            r#"<h2>{} t{} <small>鋼板 {}枚 ・ 配置 {}個 ・ 歩留まり {}</small></h2>"#,
            esc(&block.material),
            fmt_mm(block.thickness),
            block.sheets.len(),
            block.pieces_placed,
            pct(block.efficiency)
        );
        if !block.unplaced.is_empty() {
            h.push_str(r#"<div class="warn"><strong>未配置</strong><ul>"#);
            for u in &block.unplaced {
                let _ = write!(
                    h,
                    "<li>{} × {}: {}</li>",
                    esc(&u.panel_id),
                    u.quantity,
                    esc(&u.reason)
                );
            }
            h.push_str("</ul></div>");
        }
        h.push_str(r#"<div class="sheets">"#);
        for pattern in patterns(block) {
            let sheet = pattern.sheet;
            let _ = write!(
                h,
                r#"<div class="sheetcard"><header><strong>{}</strong><span class="count">× {}枚</span></header>{}<div class="meta">資材コード {} ・ 歩留まり {} ・ {}個取り ・ 切断長 {}mm{}</div><details><summary>切断手順 ({}カット)</summary><ol>"#,
                esc(&sheet.stock.label()),
                pattern.count,
                sheet_svg(solution, sheet),
                esc(&sheet.stock.code),
                pct(sheet.efficiency),
                sheet.placements.len(),
                fmt_mm(sheet.cut_length().round()),
                if sheet.offcuts.is_empty() {
                    String::new()
                } else {
                    format!(
                        " ・ 残材 {}",
                        sheet
                            .offcuts
                            .iter()
                            .map(|o| format!("{}×{}", fmt_mm(o.w), fmt_mm(o.h)))
                            .collect::<Vec<_>>()
                            .join("、")
                    )
                },
                sheet.cuts.len()
            );
            for cut in &sheet.cuts {
                let line = match cut.direction {
                    CutDirection::Horizontal => format!(
                        "横切り: 下端から {}mm の位置 (X {}〜{})",
                        fmt_mm(cut.position),
                        fmt_mm(cut.from),
                        fmt_mm(cut.to)
                    ),
                    CutDirection::Vertical => format!(
                        "縦切り: 左端から {}mm の位置 (Y {}〜{})",
                        fmt_mm(cut.position),
                        fmt_mm(cut.from),
                        fmt_mm(cut.to)
                    ),
                };
                let _ = write!(h, "<li>{line}</li>");
            }
            h.push_str("</ol></details></div>");
        }
        h.push_str("</div>");
    }

    h.push_str(r#"<h2>パネル別の使用鋼板</h2><div class="tablewrap"><table><thead><tr><th>製番 / ID</th><th>PIコード</th><th>品名</th><th class="n">W</th><th class="n">H</th><th class="n">数量</th><th>色</th><th class="n">板厚</th><th class="n">展開W</th><th class="n">展開H</th><th>鋼板サイズ</th><th>資材コード</th><th class="n">配置数</th></tr></thead><tbody>"#);
    let stocks = panel_stocks(solution);
    for (panel, used) in solution.panels.iter().zip(&stocks) {
        let head = format!(
            r#"<td>{}</td><td>{}</td><td>{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td><td>{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td>"#,
            esc(&panel.id),
            esc(&panel.pi_code),
            esc(&panel.name),
            fmt_mm(panel.width),
            fmt_mm(panel.height),
            panel.quantity,
            esc(&panel.material),
            fmt_mm(panel.thickness),
            fmt_mm(panel.cut_width),
            fmt_mm(panel.cut_height)
        );
        if used.is_empty() {
            let _ = write!(
                h,
                r#"<tr>{head}<td class="bad">未配置</td><td></td><td class="n">0</td></tr>"#
            );
        }
        for (label, code, pieces) in used {
            let _ = write!(
                h,
                r#"<tr>{head}<td>{}</td><td>{}</td><td class="n">{}</td></tr>"#,
                esc(label),
                esc(code),
                pieces
            );
        }
    }
    h.push_str("</tbody></table></div>");

    let offcuts = offcut_lines(solution);
    if !offcuts.is_empty() {
        h.push_str(r#"<h2>未使用の残材 <small>どのパネルにも使われずに残る部分 (各辺 50mm 以上)</small></h2><div class="tablewrap"><table><thead><tr><th>材質</th><th class="n">板厚</th><th>鋼板サイズ</th><th>資材コード</th><th class="n">残材W</th><th class="n">残材H</th><th class="n">枚数</th><th class="n">面積(m²)</th></tr></thead><tbody>"#);
        for line in &offcuts {
            let _ = write!(
                h,
                r#"<tr><td>{}</td><td class="n">{}</td><td>{}</td><td>{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{}</td><td class="n">{:.3}</td></tr>"#,
                esc(&line.material),
                fmt_mm(line.thickness),
                esc(&line.label),
                esc(&line.code),
                fmt_mm(line.w),
                fmt_mm(line.h),
                line.count,
                line.area() / 1_000_000.0
            );
        }
        h.push_str("</tbody></table></div>");
    }
    h.push_str("</div>");
    h
}
