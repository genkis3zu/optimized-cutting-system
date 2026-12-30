use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use cutopt_core::{
    offcut_groups, plan, report, Algorithm, Catalog, Inventory, MaterialMap, PiTable, RemnantStock,
    RemnantUse, Settings, StockChoice,
};

/// 鋼板切断最適化 (ギロチンカット)
#[derive(Parser, Debug)]
#[command(name = "cutopt", version)]
struct Args {
    /// パネル一覧 (TSV / CSV / JSON)
    input: PathBuf,

    /// PIコードマスタ JSON (展開寸法)
    #[arg(long, value_name = "FILE")]
    pi: Option<PathBuf>,

    /// 材料在庫 JSON (鋼板サイズ)
    #[arg(long, value_name = "FILE")]
    inventory: Option<PathBuf>,

    /// 材質名の読み替え JSON
    #[arg(long, value_name = "FILE")]
    mapping: Option<PathBuf>,

    /// マスタ一式のフォルダ (pi_codes.json / material_inventory.json / material_mapping.json)
    #[arg(long, value_name = "DIR")]
    master: Option<PathBuf>,

    /// 切断代 mm
    #[arg(long, default_value_t = 3.0)]
    kerf: f64,

    /// 鋼板の端部余白 mm
    #[arg(long, default_value_t = 0.0)]
    margin: f64,

    /// パネルを回転させない
    #[arg(long)]
    no_rotation: bool,

    /// 配置アルゴリズム: auto (全パターンから最良) / ffd / bfd / blf
    #[arg(long, default_value = "auto")]
    algorithm: String,

    /// 鋼板サイズの選び方: yield (歩留まり優先) / pieces (枚数優先)
    #[arg(long, default_value = "yield")]
    stock_choice: String,

    /// 残材在庫 (JSON、または見出しつきのCSV/TSV)
    #[arg(long, value_name = "FILE")]
    remnants: Option<PathBuf>,

    /// 残材の使い方: first (残材を先に使う) / compare (鋼板と同じ基準で選ぶ) / off (使わない)
    #[arg(long, default_value = "first")]
    remnant_use: String,

    /// この計画を確定した後の残材在庫 (JSON) の出力先。使った残材を引き、残った端材を登録する。
    /// --remnants と同じファイルを指定すると在庫を更新できる
    #[arg(long, value_name = "FILE")]
    remnants_out: Option<PathBuf>,

    /// 残材として登録する端材の短辺の下限 mm
    #[arg(long, default_value_t = 100.0)]
    min_remnant: f64,

    /// 残材の登録日として記録する文字列 (例 2026-12-30)
    #[arg(long, default_value = "")]
    date: String,

    /// 在庫にない材質に使う鋼板サイズ (例 1500x3100)。none で未配置にする
    #[arg(long, default_value = "1500x3100", value_name = "WxH")]
    default_sheet: String,

    /// HTMLレポートの出力先
    #[arg(long, value_name = "FILE")]
    html: Option<PathBuf>,

    /// 結果JSONの出力先
    #[arg(long, value_name = "FILE")]
    json: Option<PathBuf>,

    /// パネル別の使用鋼板TSVの出力先
    #[arg(long, value_name = "FILE")]
    tsv: Option<PathBuf>,

    /// 使用鋼板一覧TSV (鋼板サイズごとの枚数) の出力先
    #[arg(long, value_name = "FILE")]
    stock_tsv: Option<PathBuf>,

    /// 未使用の残材TSV (使われずに残る部分の寸法と枚数) の出力先
    #[arg(long, value_name = "FILE")]
    offcut_tsv: Option<PathBuf>,
}

fn read(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("{} を読めません: {e}", path.display()))?;
    Ok(cutopt_core::text::decode(&bytes))
}

fn write(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("{} を作れません: {e}", parent.display()))?;
    }
    fs::write(path, content).map_err(|e| format!("{} に書けません: {e}", path.display()))
}

fn parse_sheet(text: &str) -> Result<Option<(f64, f64)>, String> {
    if text.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    let parts: Vec<&str> = text.split(['x', 'X', '×']).collect();
    let size = match parts.as_slice() {
        [w, h] => w
            .trim()
            .parse::<f64>()
            .ok()
            .zip(h.trim().parse::<f64>().ok()),
        _ => None,
    };
    match size {
        Some((w, h)) if w > 0.0 && h > 0.0 => Ok(Some((w, h))),
        _ => Err(format!(
            "鋼板サイズ '{text}' は 1500x3100 の形で指定してください"
        )),
    }
}

/// An explicit file wins; otherwise the file is taken from the master folder
/// when it exists there.
fn master_file(
    explicit: &Option<PathBuf>,
    master: &Option<PathBuf>,
    name: &str,
) -> Option<PathBuf> {
    explicit.clone().or_else(|| {
        master
            .as_ref()
            .map(|dir| dir.join(name))
            .filter(|p| p.is_file())
    })
}

/// A remnant stock file: the JSON the tools write, or a table with headers.
fn read_remnants(text: &str) -> Result<RemnantStock, String> {
    if text
        .trim_start_matches('\u{FEFF}')
        .trim_start()
        .starts_with('[')
    {
        return RemnantStock::from_json(text);
    }
    let (stock, warnings) = RemnantStock::from_table(text)?;
    for warning in warnings {
        eprintln!("残材在庫: {warning}");
    }
    Ok(stock)
}

fn run(args: Args) -> Result<bool, String> {
    if args.kerf < 0.0 || args.margin < 0.0 {
        return Err("切断代と端部余白は 0 以上で指定してください".to_string());
    }
    if !(args.min_remnant.is_finite() && args.min_remnant >= 0.0) {
        return Err("残材の短辺の下限は 0 以上で指定してください".to_string());
    }
    let settings = Settings {
        kerf: args.kerf,
        edge_margin: args.margin,
        allow_rotation: !args.no_rotation,
        default_sheet: parse_sheet(&args.default_sheet)?,
        algorithm: Algorithm::parse(&args.algorithm).ok_or_else(|| {
            format!(
                "アルゴリズム '{}' は auto / ffd / bfd / blf のいずれかで指定してください",
                args.algorithm
            )
        })?,
        stock_choice: StockChoice::parse(&args.stock_choice).ok_or_else(|| {
            format!(
                "鋼板の選び方 '{}' は yield / pieces のいずれかで指定してください",
                args.stock_choice
            )
        })?,
        remnants: RemnantUse::parse(&args.remnant_use).ok_or_else(|| {
            format!(
                "残材の使い方 '{}' は first / compare / off のいずれかで指定してください",
                args.remnant_use
            )
        })?,
    };

    let mut catalog = Catalog::default();
    if let Some(path) = master_file(&args.pi, &args.master, "pi_codes.json") {
        catalog.pi = PiTable::from_json(&read(&path)?)?;
    }
    if let Some(path) = master_file(&args.inventory, &args.master, "material_inventory.json") {
        catalog.inventory = Inventory::from_json(&read(&path)?)?;
    }
    if let Some(path) = master_file(&args.mapping, &args.master, "material_mapping.json") {
        catalog.materials = MaterialMap::from_json(&read(&path)?)?;
    }

    if let Some(path) = master_file(&args.remnants, &args.master, "remnants.json") {
        catalog.remnants = read_remnants(&read(&path)?)?;
    }

    let input = read(&args.input)?;
    let started = Instant::now();
    let solution = plan(&input, &catalog, &settings)?;
    let elapsed = started.elapsed();

    print!("{}", report::text_summary(&solution));
    println!(
        "マスタ: PIコード {}件 / 鋼板サイズ {}件 / 残材 {}枚 ・ 計算時間 {:.0}ms",
        catalog.pi.len(),
        catalog.inventory.len(),
        catalog.remnants.pieces(),
        elapsed.as_secs_f64() * 1000.0
    );

    let input_name = args
        .input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if let Some(path) = &args.remnants_out {
        let keep: Vec<_> = offcut_groups(&solution)
            .into_iter()
            .filter(|g| g.short_side() >= args.min_remnant)
            .collect();
        let mut stock = catalog.remnants.clone();
        let done = stock.carry_over(
            &solution,
            &keep,
            &args.date,
            &format!("切断計画 {input_name}"),
        );
        write(path, &stock.to_json())?;
        println!(
            "残材在庫: 使用 {}枚を引き、{}枚を登録 (短辺 {}mm 以上) → 在庫 {}枚: {}",
            done.used,
            done.added,
            args.min_remnant,
            stock.pieces(),
            path.display()
        );
        for problem in &done.problems {
            println!("注意: {problem}");
        }
    }

    if let Some(path) = &args.html {
        let title = format!("切断計画 {input_name}");
        write(path, &report::html_report(&solution, &title))?;
        println!("HTMLレポート: {}", path.display());
    }
    if let Some(path) = &args.json {
        let json = serde_json::to_string_pretty(&solution).map_err(|e| e.to_string())?;
        write(path, &json)?;
        println!("JSON: {}", path.display());
    }
    if let Some(path) = &args.offcut_tsv {
        write(path, &report::offcut_tsv(&solution))?;
        println!("未使用の残材TSV: {}", path.display());
    }
    if let Some(path) = &args.stock_tsv {
        write(path, &report::stock_tsv(&solution))?;
        println!("使用鋼板一覧TSV: {}", path.display());
    }
    if let Some(path) = &args.tsv {
        write(path, &report::panel_tsv(&solution))?;
        println!("TSV: {}", path.display());
    }

    Ok(solution.pieces_placed == solution.pieces_requested)
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        // Exit code 2 tells scripts that some pieces could not be placed.
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(message) => {
            eprintln!("エラー: {message}");
            ExitCode::FAILURE
        }
    }
}
