//! Small text helpers for Japanese shop data.

/// Decode a text file as exported on a Japanese Windows PC: UTF-8 or UTF-16
/// when a byte order mark says so, plain UTF-8 when the bytes are valid UTF-8,
/// and Shift_JIS (CP932) otherwise.
pub fn decode(bytes: &[u8]) -> String {
    if let Some((encoding, bom_len)) = encoding_rs::Encoding::for_bom(bytes) {
        return encoding
            .decode_without_bom_handling(&bytes[bom_len..])
            .0
            .into_owned();
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => encoding_rs::SHIFT_JIS
            .decode_without_bom_handling(bytes)
            .0
            .into_owned(),
    }
}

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
    fn decode_detects_the_encoding() {
        let text = "製造番号\tW\tH\n562210\t892\t576\n";
        assert_eq!(decode(text.as_bytes()), text);
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(text.as_bytes());
        assert_eq!(decode(&with_bom), text);
        let (sjis, _, _) = encoding_rs::SHIFT_JIS.encode(text);
        assert!(std::str::from_utf8(&sjis).is_err());
        assert_eq!(decode(&sjis), text);
        let mut utf16 = vec![0xFF, 0xFE];
        utf16.extend(text.encode_utf16().flat_map(|u| u.to_le_bytes()));
        assert_eq!(decode(&utf16), text);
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
