//! Small text helpers for Japanese shop data.

/// Convert full-width ASCII (`Ｗ`, `１`, `／`, …) and the ideographic space to
/// their half-width forms and trim the result. Kana are left untouched.
pub fn normalize(s: &str) -> String {
    let converted: String = s
        .chars()
        .map(|c| match c {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            '\u{3000}' => ' ',
            _ => c,
        })
        .collect();
    converted.trim().to_string()
}

/// Key used to compare column headers: normalized, lower case, no spaces,
/// underscores or hyphens.
pub fn header_key(s: &str) -> String {
    normalize(s)
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
        .collect()
}

/// Parse a number that may be written with full-width digits or thousands
/// separators.
pub fn parse_number(s: &str) -> Option<f64> {
    let n = normalize(s).replace(',', "");
    if n.is_empty() {
        return None;
    }
    n.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse a yes/no style flag. Unknown text gives `None`.
pub fn parse_bool(s: &str) -> Option<bool> {
    match normalize(s).to_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "可" | "○" | "有" => Some(true),
        "0" | "false" | "no" | "n" | "不可" | "×" | "無" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_width_is_folded() {
        assert_eq!(normalize("　Ｗ寸法１２ "), "W寸法12");
        assert_eq!(header_key("ＰＩコード"), "piコード");
        assert_eq!(header_key("PI_Code"), "picode");
    }

    #[test]
    fn numbers() {
        assert_eq!(parse_number("767.5"), Some(767.5));
        assert_eq!(parse_number("0.60 "), Some(0.6));
        assert_eq!(parse_number("１，２００"), Some(1200.0));
        assert_eq!(parse_number(""), None);
        assert_eq!(parse_number("abc"), None);
    }
}
