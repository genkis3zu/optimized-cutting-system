//! Master data. Each file is looked for in the folder the user picked, then
//! among the edits saved on this PC, and falls back to the copy built into
//! the app.

use std::fs;
use std::path::PathBuf;

use cutopt_core::text::decode;
use cutopt_core::{
    CarryOver, Catalog, Inventory, MaterialMap, OffcutGroup, PiTable, Remnant, RemnantStock,
    Solution, StockSheet,
};
use serde::{Deserialize, Serialize};

const BUILTIN_PI: &str = include_str!("../../../data/pi_codes.json");
const BUILTIN_INVENTORY: &str = include_str!("../../../config/material_inventory.json");
const BUILTIN_MAPPING: &str = include_str!("../../../config/material_mapping.json");

pub const PI_FILE: &str = "pi_codes.json";
pub const INVENTORY_FILE: &str = "material_inventory.json";
pub const MAPPING_FILE: &str = "material_mapping.json";
/// Remnants on hand (残材在庫). Has no built-in copy: the stock starts empty.
pub const REMNANT_FILE: &str = "remnants.json";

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

    /// Where an edited material name table is written, by the same rule.
    pub fn mapping_target(&self) -> Option<PathBuf> {
        self.folder
            .as_ref()
            .or(self.data_dir.as_ref())
            .map(|dir| dir.join(MAPPING_FILE))
    }

    /// Where the remnant stock is written, by the same rule.
    pub fn remnant_target(&self) -> Option<PathBuf> {
        self.folder
            .as_ref()
            .or(self.data_dir.as_ref())
            .map(|dir| dir.join(REMNANT_FILE))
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
    /// Entries of the material name table (色と材質の対応).
    pub aliases: usize,
    pub mapping_source: Source,
    /// Rows of the remnant stock (残材在庫).
    pub remnants: usize,
    /// Remnant pieces on hand in ticked rows.
    pub remnant_pieces: u32,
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
        aliases: 0,
        mapping_source: Source::Builtin,
        remnants: 0,
        remnant_pieces: 0,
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
    let (materials, mapping_source) = read_file(
        paths,
        MAPPING_FILE,
        BUILTIN_MAPPING,
        MaterialMap::from_json,
        &mut info,
    );

    let (remnants, _) = read_file(
        paths,
        REMNANT_FILE,
        "[]",
        RemnantStock::from_json,
        &mut info,
    );

    info.pi_codes = pi.len();
    info.stock_sizes = inventory.len();
    info.stock_enabled = inventory.sheets().iter().filter(|s| s.enabled).count();
    info.inventory_source = inventory_source;
    info.aliases = materials.len();
    info.mapping_source = mapping_source;
    info.remnants = remnants.len();
    info.remnant_pieces = remnants.pieces();
    (
        Catalog {
            pi,
            materials,
            inventory,
            remnants,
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
            remnant: false,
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

/// One line of the material name table (色と材質の対応) as the window edits it:
/// what an order calls the material, and the stock material it is cut from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AliasRow {
    pub alias: String,
    pub material: String,
}

/// The material name table in use, for the window.
pub fn alias_rows(paths: &MasterPaths) -> Vec<AliasRow> {
    let (catalog, _) = load(paths);
    rows_of_mapping(&catalog.materials)
}

pub fn rows_of_mapping(materials: &MaterialMap) -> Vec<AliasRow> {
    materials
        .entries()
        .iter()
        .map(|(alias, material)| AliasRow {
            alias: alias.clone(),
            material: material.clone(),
        })
        .collect()
}

/// Check the rows and turn them into a material map. Rows that are entirely
/// empty are dropped; a row with only one side filled in is an error.
pub fn mapping_of(rows: &[AliasRow]) -> Result<MaterialMap, String> {
    let mut seen = std::collections::HashSet::new();
    let mut pairs = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let (alias, material) = (row.alias.trim(), row.material.trim());
        if alias.is_empty() && material.is_empty() {
            continue;
        }
        let row_no = i + 1;
        if alias.is_empty() {
            return Err(format!("{row_no}行目: 色・別名を入力してください"));
        }
        if material.is_empty() {
            return Err(format!("{row_no}行目 ({alias}): 材質を入力してください"));
        }
        if !seen.insert(MaterialMap::key(alias)) {
            return Err(format!("{row_no}行目: {alias} が重複しています"));
        }
        pairs.push((alias.to_string(), material.to_string()));
    }
    Ok(MaterialMap::from_entries(pairs))
}

/// Check and store the material name table. Nothing is written when a row is invalid.
pub fn save_mapping(paths: &MasterPaths, rows: &[AliasRow]) -> Result<(), String> {
    let mapping = mapping_of(rows)?;
    let target = paths
        .mapping_target()
        .ok_or_else(|| "色と材質の対応表の保存先が決まっていません".to_string())?;
    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{} を作れません: {e}", dir.display()))?;
    }
    fs::write(&target, mapping.to_json())
        .map_err(|e| format!("{} に保存できません: {e}", target.display()))
}

/// Drop the edits kept on this PC so the built-in table is used again. A file
/// in the user's own folder is never deleted.
pub fn reset_mapping(paths: &MasterPaths) -> Result<(), String> {
    let Some(path) = paths.data_dir.as_ref().map(|d| d.join(MAPPING_FILE)) else {
        return Ok(());
    };
    if path.is_file() {
        fs::remove_file(&path).map_err(|e| format!("{} を削除できません: {e}", path.display()))?;
    }
    Ok(())
}

/// The remnant stock in use, for the window.
pub fn remnant_rows(paths: &MasterPaths) -> Vec<Remnant> {
    load(paths).0.remnants.items().to_vec()
}

fn write_remnants(paths: &MasterPaths, stock: &RemnantStock) -> Result<(), String> {
    let target = paths
        .remnant_target()
        .ok_or_else(|| "残材在庫の保存先が決まっていません".to_string())?;
    if let Some(dir) = target.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{} を作れません: {e}", dir.display()))?;
    }
    fs::write(&target, stock.to_json())
        .map_err(|e| format!("{} に保存できません: {e}", target.display()))
}

/// Check and store the remnant stock. Nothing is written when a row is invalid.
pub fn save_remnants(paths: &MasterPaths, rows: &[Remnant]) -> Result<(), String> {
    let stock = RemnantStock::from_items(rows.to_vec())?;
    write_remnants(paths, &stock)
}

/// Confirm a plan against the remnant stock on disk: the remnants it cuts
/// from are taken out, the leftovers in `keep` are registered, and the stock
/// is written back.
pub fn confirm_plan(
    paths: &MasterPaths,
    solution: &Solution,
    keep: &[OffcutGroup],
    registered_on: &str,
    source: &str,
) -> Result<CarryOver, String> {
    let mut stock = load(paths).0.remnants;
    let done = stock.carry_over(solution, keep, registered_on, source);
    write_remnants(paths, &stock)?;
    Ok(done)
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
    fn alias_table_is_edited_and_reset() {
        let data = temp_dir("aliases");
        let paths = MasterPaths {
            folder: None,
            data_dir: Some(data.clone()),
        };

        let (catalog, info) = load(&paths);
        assert_eq!(info.mapping_source, Source::Builtin);
        assert_eq!(info.aliases, catalog.materials.len());
        // From the shop's output: colour KWN-20 is cut from SE/E8, filed under SECC here.
        assert_eq!(catalog.materials.canonical("KWN-20"), "SECC");
        assert_eq!(catalog.materials.canonical("ｋｗｎ-20"), "SECC");

        let mut rows = alias_rows(&paths);
        assert!(rows.contains(&AliasRow {
            alias: "KWN-20".to_string(),
            material: "SECC".to_string()
        }));
        assert_eq!(catalog.materials.canonical("NT-99"), "NT-99");
        rows.push(AliasRow {
            alias: " NT-99 ".to_string(),
            material: "KW90".to_string(),
        });
        // A row left empty in the window is not an entry.
        rows.push(AliasRow {
            alias: String::new(),
            material: " ".to_string(),
        });
        save_mapping(&paths, &rows).unwrap();

        let (catalog, info) = load(&paths);
        assert_eq!(info.mapping_source, Source::Edited);
        assert_eq!(info.aliases, rows.len() - 1);
        assert_eq!(catalog.materials.canonical("nt-99"), "KW90");
        // Stock registered as KW90 now serves NT-99 panels.
        assert!(!catalog
            .inventory
            .stocks_for(
                &catalog.materials,
                &catalog.materials.canonical("NT-99"),
                0.5
            )
            .is_empty());

        reset_mapping(&paths).unwrap();
        let (catalog, info) = load(&paths);
        assert_eq!(info.mapping_source, Source::Builtin);
        assert_eq!(catalog.materials.canonical("NT-99"), "NT-99");
        let _ = fs::remove_dir_all(&data);
    }

    #[test]
    fn alias_rows_are_checked_before_saving() {
        let row = |alias: &str, material: &str| AliasRow {
            alias: alias.to_string(),
            material: material.to_string(),
        };
        let error = |rows: &[AliasRow]| mapping_of(rows).unwrap_err();
        assert!(error(&[row("KWN-20", "")]).contains("材質を入力"));
        assert!(error(&[row("", "SECC")]).contains("色・別名を入力"));
        // Full-width and lower-case spellings are the same name.
        assert!(error(&[row("KWN-20", "SECC"), row("ｋｗｎ-20", "KW90")]).contains("重複"));

        let data = temp_dir("aliases-invalid");
        let paths = MasterPaths {
            folder: None,
            data_dir: Some(data.clone()),
        };
        assert!(save_mapping(&paths, &[row("KWN-20", "")]).is_err());
        assert!(!data.join(MAPPING_FILE).exists());
        let _ = fs::remove_dir_all(&data);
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
    fn remnant_stock_starts_empty_and_follows_confirmed_plans() {
        let dir = temp_dir("remnants");
        let paths = MasterPaths {
            folder: None,
            data_dir: Some(dir.join("data")),
        };
        let (catalog, info) = load(&paths);
        assert!(catalog.remnants.is_empty());
        assert_eq!((info.remnants, info.remnant_pieces), (0, 0));
        assert!(info.problems.is_empty());

        // First plan: confirm and keep everything with a short side of 300 mm or more.
        let panels = cutopt_core::parse_panels(include_str!("../../../sample_data/input.txt"))
            .unwrap()
            .panels;
        let settings = cutopt_core::Settings::default();
        let first = cutopt_core::optimize(&panels, &catalog, &settings);
        let keep: Vec<_> = cutopt_core::offcut_groups(&first)
            .into_iter()
            .filter(|g| g.short_side() >= 300.0)
            .collect();
        assert!(!keep.is_empty());
        let done = confirm_plan(&paths, &first, &keep, "2026-12-30", "切断計画 A").unwrap();
        assert_eq!(done.used, 0);
        assert!(done.added > 0);
        assert!(dir.join("data").join(REMNANT_FILE).is_file());

        let (catalog, info) = load(&paths);
        assert_eq!(info.remnants, keep.len());
        assert_eq!(info.remnant_pieces, done.added);
        let rows = remnant_rows(&paths);
        assert_eq!(rows[0].id, "R-0001");
        assert_eq!(rows[0].registered_on, "2026-12-30");

        // Second plan cuts from the stock; confirming it takes those pieces out.
        let second = cutopt_core::optimize(&panels, &catalog, &settings);
        assert!(second.remnant_sheets() > 0);
        let done = confirm_plan(&paths, &second, &[], "2026-12-31", "切断計画 B").unwrap();
        assert_eq!(done.used as usize, second.remnant_sheets());
        assert_eq!(done.added, 0);
        assert!(done.problems.is_empty());
        assert_eq!(
            load(&paths).1.remnant_pieces,
            info.remnant_pieces - done.used
        );

        // Edits from the window: checked before anything is written.
        let mut rows = remnant_rows(&paths);
        let kept = rows.len();
        rows[0].quantity = 7;
        rows[0].enabled = false;
        save_remnants(&paths, &rows).unwrap();
        let saved = remnant_rows(&paths);
        assert_eq!((saved[0].quantity, saved[0].enabled), (7, false));
        rows[1].id = rows[0].id.clone();
        assert!(save_remnants(&paths, &rows).unwrap_err().contains("重複"));
        rows[1].id = "X".to_string();
        rows[1].width = -1.0;
        assert!(save_remnants(&paths, &rows)
            .unwrap_err()
            .starts_with("2行目"));
        assert_eq!(remnant_rows(&paths).len(), kept);

        // With a master folder picked, the stock lives there.
        let picked = MasterPaths {
            folder: Some(dir.join("picked")),
            data_dir: paths.data_dir.clone(),
        };
        fs::create_dir_all(dir.join("picked")).unwrap();
        save_remnants(&picked, &rows[..1]).unwrap();
        assert!(dir.join("picked").join(REMNANT_FILE).is_file());
        let (_, info) = load(&picked);
        assert_eq!(info.remnants, 1);
        assert!(info.from_folder.contains(&REMNANT_FILE.to_string()));
        // A broken file is reported and the stock counts as empty.
        fs::write(dir.join("picked").join(REMNANT_FILE), "{").unwrap();
        let (catalog, info) = load(&picked);
        assert_eq!(info.problems.len(), 1);
        assert_eq!(
            catalog.remnants.len(),
            kept,
            "falls back to the copy on this PC"
        );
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
