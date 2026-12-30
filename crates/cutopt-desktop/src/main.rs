// No console window behind the app on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod master;

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use cutopt_core::report::{PALETTE_STYLE, REPORT_STYLE};
use cutopt_core::text::decode;
use cutopt_core::{CarryOver, OffcutGroup, Remnant, RemnantStock, Settings, Solution};
use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use app::{AlgorithmChoice, CarryOverPreview, ExportKind, InputFile, InputPreview, RunOutput};
use master::{AliasRow, MasterInfo, MasterPaths, StockRow};

/// The last result, kept for the save buttons and for confirming it.
struct LastPlan {
    solution: Solution,
    title: String,
    /// Set once the plan has been applied to the remnant stock, so that it
    /// cannot be applied twice.
    confirmed: bool,
}

#[derive(Default)]
struct AppState {
    last: Mutex<Option<LastPlan>>,
}

fn paths(app: &AppHandle, folder: &Option<String>) -> MasterPaths {
    MasterPaths {
        folder: folder
            .as_deref()
            .filter(|f| !f.trim().is_empty())
            .map(PathBuf::from),
        data_dir: app.path().app_data_dir().ok(),
    }
}

/// Styles for the report markup, so the window and saved reports look the same.
#[tauri::command]
fn report_style() -> String {
    format!("{PALETTE_STYLE}{REPORT_STYLE}")
}

#[tauri::command]
fn algorithms() -> Vec<AlgorithmChoice> {
    app::algorithm_choices()
}

#[tauri::command]
fn stock_choices() -> Vec<AlgorithmChoice> {
    app::stock_choices()
}

#[tauri::command]
fn master_info(app: AppHandle, folder: Option<String>) -> MasterInfo {
    master::load(&paths(&app, &folder)).1
}

#[tauri::command]
async fn pick_master_folder(app: AppHandle) -> Result<Option<String>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title("マスタのフォルダを選択")
        .blocking_pick_folder();
    match picked {
        None => Ok(None),
        Some(path) => {
            let path = path.into_path().map_err(|e| e.to_string())?;
            Ok(Some(path.display().to_string()))
        }
    }
}

/// The material table in use.
#[tauri::command]
fn inventory_rows(app: AppHandle, folder: Option<String>) -> Vec<StockRow> {
    master::inventory_rows(&paths(&app, &folder))
}

/// Store the edited material table and report what is now in use. The rows
/// come back with their material block filled in.
#[derive(Serialize)]
struct SavedInventory {
    info: MasterInfo,
    rows: Vec<StockRow>,
}

#[tauri::command]
fn save_inventory(
    app: AppHandle,
    folder: Option<String>,
    rows: Vec<StockRow>,
) -> Result<SavedInventory, String> {
    let paths = paths(&app, &folder);
    master::save_inventory(&paths, &rows)?;
    let (catalog, info) = master::load(&paths);
    Ok(SavedInventory {
        info,
        rows: master::rows_of(&catalog.inventory, &catalog.materials),
    })
}

/// Go back to the built-in material table.
#[tauri::command]
fn reset_inventory(app: AppHandle, folder: Option<String>) -> Result<SavedInventory, String> {
    let paths = paths(&app, &folder);
    master::reset_inventory(&paths)?;
    let (catalog, info) = master::load(&paths);
    Ok(SavedInventory {
        info,
        rows: master::rows_of(&catalog.inventory, &catalog.materials),
    })
}

/// The material name table (色と材質の対応) in use.
#[tauri::command]
fn alias_rows(app: AppHandle, folder: Option<String>) -> Vec<AliasRow> {
    master::alias_rows(&paths(&app, &folder))
}

/// What is in use after the material name table changed.
#[derive(Serialize)]
struct SavedAliases {
    info: MasterInfo,
    rows: Vec<AliasRow>,
}

#[tauri::command]
fn save_aliases(
    app: AppHandle,
    folder: Option<String>,
    rows: Vec<AliasRow>,
) -> Result<SavedAliases, String> {
    let paths = paths(&app, &folder);
    master::save_mapping(&paths, &rows)?;
    let (catalog, info) = master::load(&paths);
    Ok(SavedAliases {
        info,
        rows: master::rows_of_mapping(&catalog.materials),
    })
}

/// Go back to the built-in material name table.
#[tauri::command]
fn reset_aliases(app: AppHandle, folder: Option<String>) -> Result<SavedAliases, String> {
    let paths = paths(&app, &folder);
    master::reset_mapping(&paths)?;
    let (catalog, info) = master::load(&paths);
    Ok(SavedAliases {
        info,
        rows: master::rows_of_mapping(&catalog.materials),
    })
}

/// Rows read from a material table file, not stored yet.
#[derive(Serialize)]
struct ImportedInventory {
    name: String,
    rows: Vec<StockRow>,
    warnings: Vec<String>,
}

#[tauri::command]
async fn import_inventory(
    app: AppHandle,
    folder: Option<String>,
) -> Result<Option<ImportedInventory>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title("材料表を取り込む")
        .add_filter(
            "材料表 (csv, tsv, txt, json)",
            &["csv", "tsv", "txt", "json"],
        )
        .add_filter("すべてのファイル", &["*"])
        .blocking_pick_file();
    let Some(path) = picked else {
        return Ok(None);
    };
    let path = path.into_path().map_err(|e| e.to_string())?;
    let bytes = fs::read(&path).map_err(|e| format!("{} を読めません: {e}", path.display()))?;
    let (inventory, warnings) = master::parse_inventory_file(&decode(&bytes))?;
    let (catalog, _) = master::load(&paths(&app, &folder));
    Ok(Some(ImportedInventory {
        name: file_name(&path),
        rows: master::rows_of(&inventory, &catalog.materials),
        warnings,
    }))
}

/// Save the material table as CSV for a spreadsheet. `None` when cancelled.
#[tauri::command]
async fn export_inventory(app: AppHandle, rows: Vec<StockRow>) -> Result<Option<String>, String> {
    let inventory = master::inventory_of(&rows)?;
    let picked = app
        .dialog()
        .file()
        .set_title("材料表をCSVで保存")
        .set_file_name("材料表.csv")
        .add_filter("CSV", &["csv"])
        .blocking_save_file();
    let Some(path) = picked else {
        return Ok(None);
    };
    let mut path = path.into_path().map_err(|e| e.to_string())?;
    if path.extension().is_none() {
        path.set_extension("csv");
    }
    fs::write(&path, app::inventory_csv(&inventory))
        .map_err(|e| format!("{} に保存できません: {e}", path.display()))?;
    Ok(Some(path.display().to_string()))
}

fn file_name(path: &std::path::Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

#[tauri::command]
async fn pick_input(app: AppHandle) -> Result<Option<InputFile>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title("パネル一覧を開く")
        .add_filter(
            "パネル一覧 (txt, tsv, csv, json)",
            &["txt", "tsv", "csv", "json"],
        )
        .add_filter("すべてのファイル", &["*"])
        .blocking_pick_file();
    let Some(path) = picked else {
        return Ok(None);
    };
    let path = path.into_path().map_err(|e| e.to_string())?;
    let bytes = fs::read(&path).map_err(|e| format!("{} を読めません: {e}", path.display()))?;
    Ok(Some(InputFile {
        name: file_name(&path),
        text: decode(&bytes),
    }))
}

/// Text of a file dropped on the window (UTF-8, UTF-16 or Shift_JIS).
#[tauri::command]
fn decode_file(bytes: Vec<u8>) -> String {
    decode(&bytes)
}

#[tauri::command]
fn sample_input() -> InputFile {
    app::sample_input()
}

#[tauri::command]
fn preview_input(
    app: AppHandle,
    text: String,
    master_folder: Option<String>,
) -> Result<InputPreview, String> {
    let (catalog, _) = master::load(&paths(&app, &master_folder));
    app::preview(&text, &catalog)
}

#[tauri::command]
async fn run_optimize(
    app: AppHandle,
    state: State<'_, AppState>,
    text: String,
    name: String,
    settings: Settings,
    master_folder: Option<String>,
) -> Result<RunOutput, String> {
    let (catalog, _) = master::load(&paths(&app, &master_folder));
    let title = format!("切断計画 {name}");
    let (solution, output) = app::run(&text, &title, &settings, &catalog)?;
    *state.last.lock().map_err(|e| e.to_string())? = Some(LastPlan {
        solution,
        title,
        confirmed: false,
    });
    Ok(output)
}

/// Ask where to save and write the last result there. `None` when the user
/// cancels the dialog.
#[tauri::command]
async fn export_result(
    app: AppHandle,
    state: State<'_, AppState>,
    kind: String,
) -> Result<Option<String>, String> {
    let kind = ExportKind::parse(&kind)?;
    let (content, file_name) = {
        let last = state.last.lock().map_err(|e| e.to_string())?;
        let Some(plan) = last.as_ref() else {
            return Err("先に最適化を実行してください".to_string());
        };
        (
            app::export_content(&plan.solution, &plan.title, kind)?,
            app::export_file_name(&plan.title, kind),
        )
    };
    let picked = app
        .dialog()
        .file()
        .set_title(format!("{}を保存", kind.label()))
        .set_file_name(file_name)
        .add_filter(kind.label(), &[kind.extension()])
        .blocking_save_file();
    let Some(path) = picked else {
        return Ok(None);
    };
    let mut path = path.into_path().map_err(|e| e.to_string())?;
    if path.extension().is_none() {
        path.set_extension(kind.extension());
    }
    fs::write(&path, content).map_err(|e| format!("{} に保存できません: {e}", path.display()))?;
    Ok(Some(path.display().to_string()))
}

#[tauri::command]
fn remnant_uses() -> Vec<AlgorithmChoice> {
    app::remnant_uses()
}

/// The remnant stock in use (残材在庫).
#[tauri::command]
fn remnant_rows(app: AppHandle, folder: Option<String>) -> Vec<Remnant> {
    master::remnant_rows(&paths(&app, &folder))
}

/// The remnant stock after a change, with what the window shows about it.
#[derive(Serialize)]
struct SavedRemnants {
    info: MasterInfo,
    rows: Vec<Remnant>,
}

fn saved_remnants(paths: &MasterPaths) -> SavedRemnants {
    let (catalog, info) = master::load(paths);
    SavedRemnants {
        info,
        rows: catalog.remnants.items().to_vec(),
    }
}

#[tauri::command]
fn save_remnants(
    app: AppHandle,
    folder: Option<String>,
    rows: Vec<Remnant>,
) -> Result<SavedRemnants, String> {
    let paths = paths(&app, &folder);
    master::save_remnants(&paths, &rows)?;
    Ok(saved_remnants(&paths))
}

/// Save the remnant stock as CSV for a spreadsheet. `None` when cancelled.
#[tauri::command]
async fn export_remnants(app: AppHandle, rows: Vec<Remnant>) -> Result<Option<String>, String> {
    let stock = RemnantStock::from_items(rows)?;
    let picked = app
        .dialog()
        .file()
        .set_title("残材在庫をCSVで保存")
        .set_file_name("残材在庫.csv")
        .add_filter("CSV", &["csv"])
        .blocking_save_file();
    let Some(path) = picked else {
        return Ok(None);
    };
    let mut path = path.into_path().map_err(|e| e.to_string())?;
    if path.extension().is_none() {
        path.set_extension("csv");
    }
    fs::write(&path, app::remnant_csv(&stock))
        .map_err(|e| format!("{} に保存できません: {e}", path.display()))?;
    Ok(Some(path.display().to_string()))
}

/// What confirming the last result would take out of and put into the
/// remnant stock.
#[tauri::command]
fn carry_over_preview(state: State<'_, AppState>) -> Result<CarryOverPreview, String> {
    let last = state.last.lock().map_err(|e| e.to_string())?;
    let Some(plan) = last.as_ref() else {
        return Err("先に最適化を実行してください".to_string());
    };
    Ok(app::carry_over_preview(&plan.solution))
}

/// The remnant stock after a plan was confirmed.
#[derive(Serialize)]
struct ConfirmedPlan {
    done: CarryOver,
    info: MasterInfo,
    rows: Vec<Remnant>,
}

/// Confirm the last result: take the remnants it cuts from out of the stock
/// and register the leftovers in `keep`. A plan is applied once.
#[tauri::command]
fn confirm_plan(
    app: AppHandle,
    state: State<'_, AppState>,
    folder: Option<String>,
    keep: Vec<OffcutGroup>,
    date: String,
) -> Result<ConfirmedPlan, String> {
    let paths = paths(&app, &folder);
    let mut last = state.last.lock().map_err(|e| e.to_string())?;
    let Some(plan) = last.as_mut() else {
        return Err("先に最適化を実行してください".to_string());
    };
    if plan.confirmed {
        return Err("この結果は確定済みです".to_string());
    }
    let done = master::confirm_plan(&paths, &plan.solution, &keep, &date, &plan.title)?;
    plan.confirmed = true;
    let saved = saved_remnants(&paths);
    Ok(ConfirmedPlan {
        done,
        info: saved.info,
        rows: saved.rows,
    })
}

/// Take back a confirmation: put the remnant stock back as it was before
/// (`rows`) and let the result be confirmed again.
#[tauri::command]
fn cancel_confirmation(
    app: AppHandle,
    state: State<'_, AppState>,
    folder: Option<String>,
    rows: Vec<Remnant>,
) -> Result<SavedRemnants, String> {
    let paths = paths(&app, &folder);
    master::save_remnants(&paths, &rows)?;
    if let Some(plan) = state.last.lock().map_err(|e| e.to_string())?.as_mut() {
        plan.confirmed = false;
    }
    Ok(saved_remnants(&paths))
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            report_style,
            algorithms,
            stock_choices,
            master_info,
            pick_master_folder,
            inventory_rows,
            save_inventory,
            reset_inventory,
            import_inventory,
            export_inventory,
            alias_rows,
            save_aliases,
            reset_aliases,
            pick_input,
            decode_file,
            sample_input,
            preview_input,
            run_optimize,
            export_result,
            remnant_uses,
            remnant_rows,
            save_remnants,
            export_remnants,
            carry_over_preview,
            confirm_plan,
            cancel_confirmation,
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the cutopt window");
}
