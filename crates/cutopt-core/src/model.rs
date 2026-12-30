//! Data model shared by the parser, the optimizer and the reports.

use serde::{Deserialize, Serialize};

/// Smallest finished panel edge the shop can handle (mm).
pub const MIN_PANEL_SIZE: f64 = 50.0;
/// Largest finished panel width (mm).
pub const MAX_PANEL_WIDTH: f64 = 1500.0;
/// Largest finished panel height (mm).
pub const MAX_PANEL_HEIGHT: f64 = 3100.0;
/// Smallest edge of an unused remainder worth keeping (mm). Anything narrower
/// than the smallest panel is scrap.
pub const MIN_OFFCUT_SIZE: f64 = MIN_PANEL_SIZE;
/// Standard sheet used when the inventory has no stock for a material.
pub const STANDARD_SHEET: (f64, f64) = (1500.0, 3100.0);

/// Tolerance for comparing millimetre values.
pub const EPS: f64 = 1e-6;

/// One input row: a panel type and how many of it are needed.
///
/// `width`/`height` are finished dimensions. `cut_width`/`cut_height` are the
/// blank dimensions actually cut from the sheet (finished + PI expansion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Panel {
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// 製造番号
    #[serde(default)]
    pub order_no: String,
    /// NC number
    #[serde(default)]
    pub nc_no: String,
    #[serde(default)]
    pub pi_code: String,
    pub width: f64,
    pub height: f64,
    pub quantity: u32,
    /// Material as written in the input (before alias mapping).
    #[serde(default)]
    pub material: String,
    #[serde(default)]
    pub thickness: f64,
    #[serde(default = "default_true")]
    pub allow_rotation: bool,
    /// Blank width after PI expansion. Filled in by the optimizer.
    #[serde(default)]
    pub cut_width: f64,
    /// Blank height after PI expansion. Filled in by the optimizer.
    #[serde(default)]
    pub cut_height: f64,
}

fn default_true() -> bool {
    true
}

impl Panel {
    /// Check the finished size against the shop limits.
    ///
    /// The limits are those of the sheet: 1500 wide, 3100 long. A panel that
    /// may be turned only has to fit one way round, so a 1932 × 171 strip is
    /// accepted; with rotation off its width has to be within 1500.
    pub fn validate(&self) -> Result<(), String> {
        let fits = |width: f64, height: f64| {
            (MIN_PANEL_SIZE..=MAX_PANEL_WIDTH).contains(&width)
                && (MIN_PANEL_SIZE..=MAX_PANEL_HEIGHT).contains(&height)
        };
        let turned_fits = self.allow_rotation && fits(self.height, self.width);
        if !fits(self.width, self.height) && !turned_fits {
            if !(MIN_PANEL_SIZE..=MAX_PANEL_WIDTH).contains(&self.width) {
                return Err(format!(
                    "幅 {}mm は {}〜{}mm の範囲外です",
                    self.width, MIN_PANEL_SIZE, MAX_PANEL_WIDTH
                ));
            }
            return Err(format!(
                "高さ {}mm は {}〜{}mm の範囲外です",
                self.height, MIN_PANEL_SIZE, MAX_PANEL_HEIGHT
            ));
        }
        if self.quantity == 0 {
            return Err("数量が 0 です".to_string());
        }
        Ok(())
    }
}

/// A stock sheet size that can be bought/pulled for one material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StockSheet {
    #[serde(alias = "material_code")]
    pub code: String,
    #[serde(alias = "material_type")]
    pub material: String,
    pub thickness: f64,
    pub width: f64,
    pub height: f64,
    #[serde(default, alias = "cost_per_sheet")]
    pub cost: f64,
    #[serde(default = "default_availability")]
    pub availability: u32,
    /// Unticked rows of the material table stay registered but are not cut from.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// A leftover from an earlier plan (残材) rather than a sheet size to buy.
    /// `code` is then the remnant's number and `availability` how many pieces
    /// of it are on hand.
    #[serde(default)]
    pub remnant: bool,
}

fn default_availability() -> u32 {
    u32::MAX
}

impl StockSheet {
    pub fn area(&self) -> f64 {
        self.width * self.height
    }

    /// Label in the shop's notation, e.g. `KW90 0.5X968X2062`. Remnants are
    /// marked: `残材 KW90 0.5X500X800`.
    pub fn label(&self) -> String {
        format!(
            "{}{} {}X{}X{}",
            if self.remnant { "残材 " } else { "" },
            self.material,
            fmt_mm(self.thickness),
            fmt_mm(self.width),
            fmt_mm(self.height)
        )
    }
}

/// How pieces are arranged on a sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Algorithm {
    /// Try every combination of ordering and placement rule and keep the
    /// best sheet. Slowest, never worse than the fixed rules below.
    #[default]
    Auto,
    /// First Fit Decreasing: largest piece first, into the first gap it fits.
    Ffd,
    /// Best Fit Decreasing: largest piece first, into the gap it fills best.
    Bfd,
    /// Bottom-Left Fill: tallest piece first, as low and as far left as possible.
    Blf,
}

impl Algorithm {
    pub const ALL: [Algorithm; 4] = [
        Algorithm::Auto,
        Algorithm::Ffd,
        Algorithm::Bfd,
        Algorithm::Blf,
    ];

    /// Name used in settings files and on the command line.
    pub fn key(self) -> &'static str {
        match self {
            Algorithm::Auto => "auto",
            Algorithm::Ffd => "ffd",
            Algorithm::Bfd => "bfd",
            Algorithm::Blf => "blf",
        }
    }

    pub fn parse(key: &str) -> Option<Algorithm> {
        Algorithm::ALL
            .into_iter()
            .find(|a| a.key().eq_ignore_ascii_case(key.trim()))
    }

    /// Name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            Algorithm::Auto => "自動 (全パターンから最良)",
            Algorithm::Ffd => "FFD (大きい順・最初に入る場所)",
            Algorithm::Bfd => "BFD (大きい順・最も無駄の少ない場所)",
            Algorithm::Blf => "BLF (左下詰め)",
        }
    }
}

/// Which stock size to cut next when a material has several.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StockChoice {
    /// The sheet with the least waste. May use many short sheets.
    #[default]
    Yield,
    /// The sheet that takes the most pieces. Fewer sheets and cuts.
    Pieces,
}

impl StockChoice {
    pub const ALL: [StockChoice; 2] = [StockChoice::Yield, StockChoice::Pieces];

    /// Name used in settings files and on the command line.
    pub fn key(self) -> &'static str {
        match self {
            StockChoice::Yield => "yield",
            StockChoice::Pieces => "pieces",
        }
    }

    pub fn parse(key: &str) -> Option<StockChoice> {
        StockChoice::ALL
            .into_iter()
            .find(|c| c.key().eq_ignore_ascii_case(key.trim()))
    }

    /// Name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            StockChoice::Yield => "歩留まり優先",
            StockChoice::Pieces => "枚数優先",
        }
    }
}

/// How remnants in stock (残材) take part in a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RemnantUse {
    /// A remnant that takes at least one piece is cut before any new sheet.
    #[default]
    First,
    /// Remnants and new sheets are compared by the same rule
    /// ([`StockChoice`]).
    Compare,
    /// Remnants are left alone.
    Off,
}

impl RemnantUse {
    pub const ALL: [RemnantUse; 3] = [RemnantUse::First, RemnantUse::Compare, RemnantUse::Off];

    /// Name used in settings files and on the command line.
    pub fn key(self) -> &'static str {
        match self {
            RemnantUse::First => "first",
            RemnantUse::Compare => "compare",
            RemnantUse::Off => "off",
        }
    }

    pub fn parse(key: &str) -> Option<RemnantUse> {
        RemnantUse::ALL
            .into_iter()
            .find(|c| c.key().eq_ignore_ascii_case(key.trim()))
    }

    /// Name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            RemnantUse::First => "残材を先に使う",
            RemnantUse::Compare => "鋼板と同じ基準で選ぶ",
            RemnantUse::Off => "残材を使わない",
        }
    }
}

/// Optimizer settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Blade width lost between two neighbouring pieces (mm).
    pub kerf: f64,
    /// Unusable border trimmed off every sheet edge (mm).
    pub edge_margin: f64,
    /// Global switch. When false no panel is rotated, whatever its own flag says.
    pub allow_rotation: bool,
    /// Sheet used for materials the inventory does not stock. `None` leaves
    /// those panels unplaced.
    pub default_sheet: Option<(f64, f64)>,
    #[serde(default)]
    pub algorithm: Algorithm,
    #[serde(default)]
    pub stock_choice: StockChoice,
    #[serde(default)]
    pub remnants: RemnantUse,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            kerf: 3.0,
            edge_margin: 0.0,
            allow_rotation: true,
            default_sheet: Some(STANDARD_SHEET),
            algorithm: Algorithm::Auto,
            stock_choice: StockChoice::Yield,
            remnants: RemnantUse::First,
        }
    }
}

/// One piece placed on a sheet. Coordinates are mm from the bottom-left corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// Index into `Solution::panels`.
    pub panel: usize,
    pub panel_id: String,
    pub x: f64,
    pub y: f64,
    /// Size as placed (already swapped when `rotated`).
    pub w: f64,
    pub h: f64,
    pub rotated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CutDirection {
    /// Blade runs along X at a fixed Y.
    Horizontal,
    /// Blade runs along Y at a fixed X.
    Vertical,
}

/// One guillotine cut. Cuts are listed in an order that can be executed as is:
/// every cut spans the full width of the part it is made on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cut {
    pub seq: usize,
    pub direction: CutDirection,
    /// Fixed coordinate: Y for horizontal cuts, X for vertical cuts.
    pub position: f64,
    /// Start and end along the blade's travel.
    pub from: f64,
    pub to: f64,
}

impl Cut {
    pub fn length(&self) -> f64 {
        (self.to - self.from).abs()
    }
}

/// Unused rectangle left on a cut sheet (残材). Coordinates are mm from the
/// bottom-left corner, like [`Placement`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Offcut {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Offcut {
    pub fn area(&self) -> f64 {
        self.w * self.h
    }
}

/// One cut sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetLayout {
    pub stock: StockSheet,
    pub placements: Vec<Placement>,
    pub cuts: Vec<Cut>,
    pub used_area: f64,
    /// used_area / sheet area, 0..=1.
    pub efficiency: f64,
    /// What is left of the sheet once every piece is cut out: the pieces the
    /// cut list ends up with that are not panels, largest first. Only
    /// remainders with both edges of at least [`MIN_OFFCUT_SIZE`] are listed.
    #[serde(default)]
    pub offcuts: Vec<Offcut>,
}

impl SheetLayout {
    pub fn cut_length(&self) -> f64 {
        self.cuts.iter().map(Cut::length).sum()
    }
}

/// Pieces that could not be cut, with the reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Unplaced {
    pub panel: usize,
    pub panel_id: String,
    pub quantity: u32,
    pub reason: String,
}

/// Result for one material block (material + thickness).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialResult {
    pub material: String,
    pub thickness: f64,
    pub sheets: Vec<SheetLayout>,
    pub unplaced: Vec<Unplaced>,
    pub pieces_placed: u32,
    pub used_area: f64,
    pub sheet_area: f64,
    /// used_area / sheet_area over all sheets of the block, 0..=1.
    pub efficiency: f64,
    pub cost: f64,
}

/// Full result of one optimization run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Solution {
    pub settings: Settings,
    /// Input panels with their cutting dimensions filled in.
    pub panels: Vec<Panel>,
    pub materials: Vec<MaterialResult>,
    pub total_sheets: usize,
    pub pieces_requested: u32,
    pub pieces_placed: u32,
    pub used_area: f64,
    pub sheet_area: f64,
    pub efficiency: f64,
    pub total_cost: f64,
    pub warnings: Vec<String>,
}

impl Solution {
    /// Sheets of the plan that are remnants from stock, not new sheets.
    pub fn remnant_sheets(&self) -> usize {
        self.materials
            .iter()
            .flat_map(|m| &m.sheets)
            .filter(|s| s.stock.remnant)
            .count()
    }
}

/// Format a millimetre value without a trailing `.0`.
pub fn fmt_mm(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{:.2}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
