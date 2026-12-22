// No console window behind the app on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod master;

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use cutopt_core::report::{PALETTE_STYLE, REPORT_STYLE};
use cutopt_core::text::decode;
use cutopt_core::{Settings, Solution};
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use app::{ExportKind, InputFile, InputPreview, RunOutput};
use master::MasterInfo;

/// The last result, kept for the save buttons.
#[derive(Default)]
struct AppState {
    last: Mutex<Option<(Solution, String)>>,
}

fn folder_path(folder: &Option<String>) -> Option<PathBuf> {
    folder
        .as_deref()
        .filter(|f| !f.trim().is_empty())
        .map(PathBuf::from)
}

/// Styles for the report markup, so the window and saved reports look the same.
#[tauri::command]
fn report_style() -> String {
    format!("{PALETTE_STYLE}{REPORT_STYLE}")
}

#[tauri::command]
fn master_info(folder: Option<String>) -> MasterInfo {
    master::load(folder_path(&folder).as_deref()).1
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
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    Ok(Some(InputFile {
        name,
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
fn preview_input(text: String) -> Result<InputPreview, String> {
    app::preview(&text)
}

#[tauri::command]
async fn run_optimize(
    state: State<'_, AppState>,
    text: String,
    name: String,
    settings: Settings,
    master_folder: Option<String>,
) -> Result<RunOutput, String> {
    let (catalog, _) = master::load(folder_path(&master_folder).as_deref());
    let title = format!("切断計画 {name}");
    let (solution, output) = app::run(&text, &title, &settings, &catalog)?;
    *state.last.lock().map_err(|e| e.to_string())? = Some((solution, title));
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
        let Some((solution, title)) = last.as_ref() else {
            return Err("先に最適化を実行してください".to_string());
        };
        (
            app::export_content(solution, title, kind)?,
            app::export_file_name(title, kind),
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

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            report_style,
            master_info,
            pick_master_folder,
            pick_input,
            decode_file,
            sample_input,
            preview_input,
            run_optimize,
            export_result,
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the cutopt window");
}
