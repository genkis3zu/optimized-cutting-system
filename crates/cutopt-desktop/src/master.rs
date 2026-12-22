//! Master data. Each file is looked for in the folder the user picked, then
//! among the edits saved on this PC, and falls back to the copy built into
//! the app.

use std::fs;
use std::path::PathBuf;

use cutopt_core::text::decode;
use cutopt_core::{Catalog, Inventory, MaterialMap, PiTable, StockSheet};
use serde::{Deserialize, Serialize};

const BUILTIN_PI: &str = include_str!("../../../data/pi_codes.json");
const BUILTIN_INVENTORY: &str = include_str!("../../../config/material_inventory.json");
const BUILTIN_MAPPING: &str = include_str!("../../../config/material_mapping.json");

pub const PI_FILE: &str = "pi_codes.json";
pub const INVENTORY_FILE: &str = "material_inventory.json";
pub const MAPPING_FILE: &str = "material_mapping.json";

/// Where master files may live.
#[derive(Debug, Clone, Default)]
pub struct MasterPaths {
    /// Folder the user picked in the settings panel.
    pub folder: Option<PathBuf>,
    /// The app's own data folder, where edits made in the app are kept.
    pub data_dir: Option<PathBuf>,
}

impl MasterPaths {
    /// Where an edited material table is written: the picked folder when
    /// there is one, the app's data folder otherwise.
    pub fn inventory_target(&self) -> Option<PathBuf> {
        self.folder
            .as_ref()
            .or(self.data_dir.as_ref())
            .map(|dir| dir.join(INVENTORY_FILE))
    }
}

/// Which copy of a master file is in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Folder,
    Edited,
    Builtin,
}

/// What the window shows about the master data in use.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MasterInfo {
    pub pi_codes: usize,
    pub stock_sizes: usize,
    /// Stock sizes ticked for use.
    pub stock_enabled: usize,
    /// Folder the user picked, if any.
    pub folder: Option<String>,
    /// Files taken from the folder.
    pub from_folder: Vec<String>,
    pub inventory_source: Source,
    /// Files that were found but could not be used.
    pub problems: Vec<String>,
}

/// Read one master file. Returns the built-in copy when no usable file is found.
fn read_file<T>(
    paths: &MasterPaths,
    name: &str,
    builtin: &str,
    parse: impl Fn(&str) -> Result<T, String>,
    info: &mut MasterInfo,
) -> (T, Source) {
    let candidates = [
        (paths.folder.as_ref(), Source::Folder),
        (paths.data_dir.as_ref(), Source::Edited),
    ];
    for (dir, source) in candidates {
        let Some(path) = dir.map(|d| d.join(name)).filter(|p| p.is_file()) else {
            continue;
        };
        let parsed = fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|bytes| parse(&decode(&bytes)));
        match parsed {
            Ok(value) => {
                if source == Source::Folder {
                    info.from_folder.push(name.to_string());
                }
                return (value, source);
            }
            Err(e) => info.problems.push(format!(
                "{} を使えないため読み飛ばします: {e}",
                path.display()
            )),
        }
    }
    let value = parse(builtin).expect("built-in master data is valid");
    (value, Source::Builtin)
}

/// Load the master data.
pub fn load(paths: &MasterPaths) -> (Catalog, MasterInfo) {
    let mut info = MasterInfo {
        pi_codes: 0,
        stock_sizes: 0,
        stock_enabled: 0,
        folder: paths.folder.as_ref().map(|f| f.display().to_string()),
        from_folder: Vec::new(),
        inventory_source: Source::Builtin,
        problems: Vec::new(),
    };
    if let Some(dir) = &paths.folder {
        if !dir.is_dir() {
            info.problems
                .push(format!("フォルダ {} が見つかりません", dir.display()));
        }
    }

    let (pi, _) = read_file(paths, PI_FILE, BUILTIN_PI, PiTable::from_json, &mut info);
    let (inventory, inventory_source) = read_file(
        paths,
        INVENTORY_FILE,
        BUILTIN_INVENTORY,
        Inventory::from_json,
        &mut info,
    );
    let (materials, _) = read_file(
        paths,
        MAPPING_FILE,
        BUILTIN_MAPPING,
        MaterialMap::from_json,
        &mut info,
    );

    info.pi_codes = pi.len();
    info.stock_sizes = inventory.len();
    info.stock_enabled = inventory.sheets().iter().filter(|s| s.enabled).count();
    info.inventory_source = inventory_source;
    (
        Catalog {
            pi,
            materials,
            inventory,
        },
        info,
    )
}

/// One line of the material table as the window edits it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StockRow {
    pub enabled: bool,
    pub code: String,
    pub material: String,
    pub thickness: f64,
    pub width: f64,
    pub height: f64,
    pub cost: f64,
    /// `None` = no limit.
    pub availability: Option<u32>,
    /// Material block this row serves (after alias folding). Filled in when
    /// rows are sent to the window, ignored when they come back.
    #[serde(default)]
    pub block: String,
}

impl StockRow {
    pub fn from_sheet(sheet: &StockSheet, materials: &MaterialMap) -> StockRow {
        StockRow {
            enabled: sheet.enabled,
            code: sheet.code.clone(),
            material: sheet.material.clone(),
            thickness: sheet.thickness,
            width: sheet.width,
            height: sheet.height,
            cost: sheet.cost,
            availability: (sheet.availability != u32::MAX).then_some(sheet.availability),
            block: materials.canonical(&sheet.material),
        }
    }

    /// Check the row and turn it into a stock sheet.
    pub fn to_sheet(&self, row_no: usize) -> Result<StockSheet, String> {
        let positive = |value: f64, name: &str| {
            if value.is_finite() && value > 0.0 {
                Ok(value)
            } else {
                Err(format!("{row_no}行目: {name}は正の数値で入力してください"))
            }
        };
        let material = self.material.trim();
        if material.is_empty() {
            return Err(format!("{row_no}行目: 材質を入力してください"));
        }
        if !(self.cost.is_finite() && self.cost >= 0.0) {
            return Err(format!(
                "{row_no}行目: 単価は 0 以上の数値で入力してください"
            ));
        }
        Ok(StockSheet {
            code: self.code.trim().to_string(),
            material: material.to_string(),
            thickness: positive(self.thickness, "板厚")?,
            width: positive(self.width, "幅")?,
            height: positive(self.height, "高さ")?,
            cost: self.cost,
            availability: self.availability.unwrap_or(u32::MAX),
            enabled: self.enabled,
        })
    }
}

/// The material table in use, for the window.
pub fn inventory_rows(paths: &MasterPaths) -> Vec<StockRow> {
    let (catalog, _) = load(paths);
    rows_of(&catalog.inventory, &catalog.materials)
}

pub fn rows_of(inventory: &Inventory, materials: &MaterialMap) -> Vec<StockRow> {
    inventory
        .sheets()
        .iter()
        .map(|sheet| StockRow::from_sheet(sheet, materials))
        .collect()
}

pub fn inventory_of(rows: &[StockRow]) -> Result<Inventory, String> {
    let sheets = rows
        .iter()
        .enumerate()
        .map(|(i, row)| row.to_sheet(i + 1))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Inventory::from_sheets(sheets))
}

/// Check and store the material table. Nothing is written when a row is invalid.
pub fn save_inventory(paths: &MasterPaths, rows: &[StockRow]) -> Result<(), String> {
    let inventory = inventory_of(rows)?;
    let target = paths
        .inventory_target()
        .ok_or_else(|| "材料表の保存先が決まっていません".to_string())?;
    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{} を作れません: {e}", dir.display()))?;
    }
    fs::write(&target, inventory.to_json())
        .map_err(|e| format!("{} に保存できません: {e}", target.display()))
}

/// Drop the edits kept on this PC so the built-in table is used again. A file
/// in the user's own folder is never deleted.
pub fn reset_inventory(paths: &MasterPaths) -> Result<(), String> {
    let Some(path) = paths.data_dir.as_ref().map(|d| d.join(INVENTORY_FILE)) else {
        return Ok(());
    };
    if path.is_file() {
        fs::remove_file(&path).map_err(|e| format!("{} を削除できません: {e}", path.display()))?;
    }
    Ok(())
}

/// Read a material table file the user picked: the JSON master format or a
/// CSV/TSV table with headers.
pub fn parse_inventory_file(text: &str) -> Result<(Inventory, Vec<String>), String> {
    if text
        .trim_start_matches('\u{FEFF}')
        .trim_start()
        .starts_with('[')
    {
        Inventory::from_json(text).map(|inventory| (inventory, Vec::new()))
    } else {
        Inventory::from_table(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cutopt-master-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn folder(dir: &Path) -> MasterPaths {
        MasterPaths {
            folder: Some(dir.to_path_buf()),
            data_dir: None,
        }
    }

    #[test]
    fn builtin_master_loads() {
        let (catalog, info) = load(&MasterPaths::default());
        assert!(info.pi_codes > 200);
        assert_eq!((info.stock_sizes, info.stock_enabled), (162, 162));
        assert_eq!(info.inventory_source, Source::Builtin);
        assert!(info.from_folder.is_empty() && info.problems.is_empty());
        assert_eq!(catalog.materials.canonical("KW-90"), "KW90");
    }

    #[test]
    fn folder_files_replace_builtin_ones() {
        let dir = temp_dir("replace");
        fs::write(
            dir.join(INVENTORY_FILE),
            r#"[{"material_code":"X1","material_type":"KW90","thickness":0.5,"width":1000,"height":2000}]"#,
        )
        .unwrap();
        let (catalog, info) = load(&folder(&dir));
        assert_eq!(info.stock_sizes, 1);
        assert_eq!(info.from_folder, [INVENTORY_FILE]);
        assert_eq!(info.inventory_source, Source::Folder);
        assert!(
            info.pi_codes > 200,
            "PI codes still come from the built-in copy"
        );
        assert!(info.problems.is_empty());
        assert_eq!(catalog.inventory.sheets()[0].code, "X1");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn broken_or_missing_folder_falls_back_with_a_message() {
        let dir = temp_dir("broken");
        fs::write(dir.join(PI_FILE), "not json").unwrap();
        let (_, info) = load(&folder(&dir));
        assert!(info.pi_codes > 200);
        assert!(info.from_folder.is_empty());
        assert_eq!(info.problems.len(), 1);
        assert!(info.problems[0].contains(PI_FILE));
        fs::remove_dir_all(&dir).unwrap();

        let (_, info) = load(&folder(&dir));
        assert_eq!(info.problems.len(), 1);
        assert_eq!(info.stock_sizes, 162);
    }

    #[test]
    fn edits_are_saved_on_this_pc_and_can_be_reset() {
        let data = temp_dir("edits");
        let paths = MasterPaths {
            folder: None,
            data_dir: Some(data.join("nested")),
        };
        let mut rows = inventory_rows(&paths);
        assert_eq!(rows.len(), 162);
        assert_eq!(rows[0].block, "SECC");
        assert_eq!(rows[0].availability, Some(999));

        rows[0].enabled = false;
        rows[1].width = 1000.5;
        rows.truncate(10);
        rows.push(StockRow {
            enabled: true,
            code: " NEW ".to_string(),
            material: "KW-90".to_string(),
            thickness: 0.5,
            width: 1219.0,
            height: 2438.0,
            cost: 0.0,
            availability: None,
            block: String::new(),
        });
        save_inventory(&paths, &rows).unwrap();

        let (catalog, info) = load(&paths);
        assert_eq!((info.stock_sizes, info.stock_enabled), (11, 10));
        assert_eq!(info.inventory_source, Source::Edited);
        let saved = rows_of(&catalog.inventory, &catalog.materials);
        assert!(!saved[0].enabled);
        assert_eq!(saved[1].width, 1000.5);
        assert_eq!(
            (saved[10].code.as_str(), saved[10].block.as_str()),
            ("NEW", "KW90")
        );
        assert_eq!(saved[10].availability, None);
        // The new size is found for KW-90 panels through the alias table.
        assert_eq!(
            catalog
                .inventory
                .stocks_for(&catalog.materials, "KW90", 0.5)
                .len(),
            1
        );

        // An invalid row stops the save and leaves the stored table alone.
        rows[3].height = 0.0;
        let error = save_inventory(&paths, &rows).unwrap_err();
        assert!(error.starts_with("4行目"), "{error}");
        rows[3].height = 100.0;
        rows[4].material = "  ".to_string();
        assert!(save_inventory(&paths, &rows)
            .unwrap_err()
            .starts_with("5行目"));
        assert_eq!(load(&paths).1.stock_sizes, 11);

        reset_inventory(&paths).unwrap();
        let (_, info) = load(&paths);
        assert_eq!(
            (info.stock_sizes, info.inventory_source),
            (162, Source::Builtin)
        );
        reset_inventory(&paths).unwrap();
        fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn a_picked_folder_wins_over_edits_and_receives_new_edits() {
        let dir = temp_dir("both");
        let paths = MasterPaths {
            folder: Some(dir.join("picked")),
            data_dir: Some(dir.join("data")),
        };
        fs::create_dir_all(dir.join("picked")).unwrap();
        // An edit made before the folder was picked.
        let local = MasterPaths {
            folder: None,
            data_dir: paths.data_dir.clone(),
        };
        let mut rows = inventory_rows(&local);
        rows.truncate(5);
        save_inventory(&local, &rows).unwrap();
        // The folder has no table yet, so the edits on this PC still apply.
        assert_eq!(load(&paths).1.inventory_source, Source::Edited);

        rows.truncate(2);
        save_inventory(&paths, &rows).unwrap();
        assert!(dir.join("picked").join(INVENTORY_FILE).is_file());
        let (_, info) = load(&paths);
        assert_eq!(
            (info.stock_sizes, info.inventory_source),
            (2, Source::Folder)
        );
        // Resetting only drops the copy on this PC.
        reset_inventory(&paths).unwrap();
        assert!(dir.join("picked").join(INVENTORY_FILE).is_file());
        assert_eq!(load(&local).1.stock_sizes, 162);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn table_files_in_either_format_are_read() {
        let (inventory, warnings) = parse_inventory_file(
            "\u{FEFF}資材コード,材質,板厚,幅,高さ\nA,KW90,0.5,968,2062\nB,KW90,x,1,1\n",
        )
        .unwrap();
        assert_eq!((inventory.len(), warnings.len()), (1, 1));
        let (inventory, warnings) = parse_inventory_file(BUILTIN_INVENTORY).unwrap();
        assert_eq!((inventory.len(), warnings.len()), (162, 0));
        assert!(parse_inventory_file("資材コード,材質\nA,KW90\n").is_err());
    }
}
