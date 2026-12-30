//! Steel panel cutting optimization with guillotine cuts.
//!
//! The crate does no file or network I/O: callers hand in text and get data
//! back, so the same code runs in a CLI, a server or WebAssembly.
//!
//! ```
//! use cutopt_core::{optimize, parse_panels, Catalog, Settings};
//!
//! let input = parse_panels("id,width,height,quantity,material,thickness\nA,968,712,12,SGCC,6.0\n").unwrap();
//! let solution = optimize(&input.panels, &Catalog::default(), &Settings::default());
//! assert_eq!(solution.total_sheets, 2);
//! ```

pub mod catalog;
pub mod guillotine;
pub mod model;
pub mod optimize;
pub mod parse;
pub mod remnant;
pub mod report;
pub mod text;

pub use catalog::{Inventory, MaterialMap, PiCode, PiTable};
pub use model::{
    Algorithm, Cut, CutDirection, MaterialResult, Offcut, Panel, Placement, RemnantUse, Settings,
    SheetLayout, Solution, StockChoice, StockSheet, Unplaced,
};
pub use optimize::{
    compare_algorithms, material_blocks, optimize, AlgorithmSummary, BlockNeed, Catalog,
};
pub use parse::{parse_panels, ParseOutput};
pub use remnant::{
    offcut_groups, used_remnants, CarryOver, OffcutGroup, Remnant, RemnantStock, UsedRemnant,
};

/// Parse a panel list and optimize it. Messages about skipped input rows are
/// put in front of the optimizer's warnings.
pub fn plan(text: &str, catalog: &Catalog, settings: &Settings) -> Result<Solution, String> {
    let parsed = parse_panels(text)?;
    let mut solution = optimize(&parsed.panels, catalog, settings);
    let mut warnings = parsed.warnings;
    warnings.append(&mut solution.warnings);
    solution.warnings = warnings;
    Ok(solution)
}
