//! Master data: the copy built into the app, optionally replaced file by file
//! from a folder the user picks.

use std::fs;
use std::path::Path;

use cutopt_core::text::decode;
use cutopt_core::{Catalog, Inventory, MaterialMap, PiTable};
use serde::Serialize;

const BUILTIN_PI: &str = include_str!("../../../data/pi_codes.json");
const BUILTIN_INVENTORY: &str = include_str!("../../../config/material_inventory.json");
const BUILTIN_MAPPING: &str = include_str!("../../../config/material_mapping.json");

pub const PI_FILE: &str = "pi_codes.json";
pub const INVENTORY_FILE: &str = "material_inventory.json";
pub const MAPPING_FILE: &str = "material_mapping.json";

/// What the settings panel shows about the master data in use.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MasterInfo {
    pub pi_codes: usize,
    pub stock_sizes: usize,
    /// Folder the user picked, if any.
    pub folder: Option<String>,
    /// Files taken from the folder. Everything else is the built-in copy.
    pub from_folder: Vec<String>,
    /// Files in the folder that could not be used.
    pub problems: Vec<String>,
}

/// Read one master file from the folder. `None` means "use the built-in copy":
/// either the file is not there, or it is broken and a problem was recorded.
fn from_folder<T>(
    folder: Option<&Path>,
    name: &str,
    parse: impl Fn(&str) -> Result<T, String>,
    info: &mut MasterInfo,
) -> Option<T> {
    let path = folder?.join(name);
    if !path.is_file() {
        return None;
    }
    let parsed = fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|bytes| parse(&decode(&bytes)));
    match parsed {
        Ok(value) => {
            info.from_folder.push(name.to_string());
            Some(value)
        }
        Err(e) => {
            info.problems
                .push(format!("{name} を使えないため内蔵データで代用します: {e}"));
            None
        }
    }
}

/// Load the master data, preferring files found in `folder`.
pub fn load(folder: Option<&Path>) -> (Catalog, MasterInfo) {
    let mut info = MasterInfo {
        pi_codes: 0,
        stock_sizes: 0,
        folder: folder.map(|f| f.display().to_string()),
        from_folder: Vec::new(),
        problems: Vec::new(),
    };
    if let Some(dir) = folder {
        if !dir.is_dir() {
            info.problems
                .push(format!("フォルダ {} が見つかりません", dir.display()));
        }
    }

    let builtin = "built-in master data is valid";
    let pi = from_folder(folder, PI_FILE, PiTable::from_json, &mut info)
        .unwrap_or_else(|| PiTable::from_json(BUILTIN_PI).expect(builtin));
    let inventory = from_folder(folder, INVENTORY_FILE, Inventory::from_json, &mut info)
        .unwrap_or_else(|| Inventory::from_json(BUILTIN_INVENTORY).expect(builtin));
    let materials = from_folder(folder, MAPPING_FILE, MaterialMap::from_json, &mut info)
        .unwrap_or_else(|| MaterialMap::from_json(BUILTIN_MAPPING).expect(builtin));

    info.pi_codes = pi.len();
    info.stock_sizes = inventory.len();
    (
        Catalog {
            pi,
            materials,
            inventory,
        },
        info,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("cutopt-master-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn builtin_master_loads() {
        let (catalog, info) = load(None);
        assert!(info.pi_codes > 200);
        assert_eq!(info.stock_sizes, 162);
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
        let (catalog, info) = load(Some(&dir));
        assert_eq!(info.stock_sizes, 1);
        assert_eq!(info.from_folder, [INVENTORY_FILE]);
        assert!(
            info.pi_codes > 200,
            "PI codes still come from the built-in copy"
        );
        assert!(info.problems.is_empty());
        assert_eq!(catalog.inventory.stocks_for("KW90", 0.5)[0].code, "X1");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn broken_or_missing_folder_falls_back_with_a_message() {
        let dir = temp_dir("broken");
        fs::write(dir.join(PI_FILE), "not json").unwrap();
        let (_, info) = load(Some(&dir));
        assert!(info.pi_codes > 200);
        assert!(info.from_folder.is_empty());
        assert_eq!(info.problems.len(), 1);
        assert!(info.problems[0].contains(PI_FILE));
        fs::remove_dir_all(&dir).unwrap();

        let (_, info) = load(Some(&dir));
        assert_eq!(info.problems.len(), 1);
        assert_eq!(info.stock_sizes, 162);
    }
}
