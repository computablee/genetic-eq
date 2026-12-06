//! Importing an existing EQ to start a session from: Equalizer APO / AutoEQ / Peace
//! parametric text, or this app's own JSON profile.

use crate::dsp::{Filter, FilterKind};
use crate::export::Profile;

#[derive(Clone, Debug, Default)]
pub struct Imported {
    pub filters: Vec<Filter>,
    /// The file's preamp, if any. Informational only: sessions loudness-match anyway.
    pub preamp_db: Option<f64>,
    /// Lines or features that were skipped or approximated.
    pub warnings: Vec<String>,
}

pub fn parse(text: &str) -> Result<Imported, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') {
        let p: Profile =
            serde_json::from_str(trimmed).map_err(|e| format!("Not a valid Genetic EQ JSON profile: {e}"))?;
        return Ok(Imported { filters: p.filters, preamp_db: Some(p.preamp_db), warnings: vec![] });
    }
    parse_apo(text)
}

fn parse_apo(text: &str) -> Result<Imported, String> {
    let mut out = Imported::default();
    let mut legacy_shelf_warned = false;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let lineno = n + 1;
        if lower.starts_with("graphiceq:") {
            return Err("GraphicEQ files can't be imported yet. Use a parametric (Filter …) file.".into());
        }
        if let Some(rest) = lower.strip_prefix("preamp:") {
            out.preamp_db = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            continue;
        }
        if lower.starts_with("channel:") {
            out.warnings.push(format!(
                "Line {lineno}: per-channel sections aren't supported; all filters apply to both channels."
            ));
            continue;
        }
        if !lower.starts_with("filter") {
            out.warnings.push(format!("Line {lineno}: ignored \"{line}\""));
            continue;
        }
        let Some((_, body)) = line.split_once(':') else {
            out.warnings.push(format!("Line {lineno}: couldn't parse \"{line}\""));
            continue;
        };
        let tokens: Vec<&str> = body.split_whitespace().collect();
        match tokens.first().map(|t| t.to_ascii_uppercase()) {
            Some(s) if s == "ON" => {}
            Some(s) if s == "OFF" => continue,
            _ => {
                out.warnings.push(format!("Line {lineno}: couldn't parse \"{line}\""));
                continue;
            }
        }
        let ty = tokens.get(1).map(|t| t.to_ascii_uppercase()).unwrap_or_default();
        let (kind, default_q) = match ty.as_str() {
            "PK" | "PEQ" | "MODAL" => (FilterKind::Peak, None),
            "LSC" => (FilterKind::LowShelf, Some(0.707)),
            "HSC" => (FilterKind::HighShelf, Some(0.707)),
            "LS" | "HS" => {
                if !legacy_shelf_warned {
                    out.warnings.push(format!(
                        "Line {lineno}: {ty} shelves are approximated as {ty}C (centre-frequency) shelves."
                    ));
                    legacy_shelf_warned = true;
                }
                let k = if ty == "LS" { FilterKind::LowShelf } else { FilterKind::HighShelf };
                (k, Some(0.707))
            }
            other => {
                out.warnings.push(format!("Line {lineno}: filter type \"{other}\" isn't supported; skipped."));
                continue;
            }
        };
        let num_after = |key: &str| -> Option<f64> {
            let i = tokens.iter().position(|t| t.eq_ignore_ascii_case(key))?;
            tokens.get(i + 1)?.parse().ok()
        };
        let freq = num_after("Fc");
        let gain = num_after("Gain");
        let q = num_after("Q").or_else(|| {
            // "BW Oct 1.0" → Q
            let i = tokens.iter().position(|t| t.eq_ignore_ascii_case("BW"))?;
            let bw: f64 = tokens.get(i + 2)?.parse().ok()?;
            let r = 2f64.powf(bw);
            Some(r.sqrt() / (r - 1.0))
        });
        let (Some(freq), Some(gain_db)) = (freq, gain) else {
            out.warnings.push(format!("Line {lineno}: missing Fc or Gain; skipped."));
            continue;
        };
        let Some(q) = q.or(default_q) else {
            out.warnings.push(format!("Line {lineno}: peak filter without Q; skipped."));
            continue;
        };
        if !(10.0..=24_000.0).contains(&freq) || !(0.05..=30.0).contains(&q) || gain_db.abs() > 30.0 {
            out.warnings.push(format!("Line {lineno}: values out of range; skipped."));
            continue;
        }
        out.filters.push(Filter::new(kind, freq, gain_db, q));
    }
    if out.filters.is_empty() {
        return Err("No usable filters found. Expected lines like \"Filter 1: ON PK Fc 1000 Hz Gain -3 dB Q 1.4\".".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{apo_parametric, Format};

    #[test]
    fn parses_autoeq_style_file() {
        let txt = "Preamp: -6.2 dB\r\n\
                   Filter 1: ON LSC Fc 105 Hz Gain 6.0 dB Q 0.70\r\n\
                   Filter 2: ON PK Fc 3415 Hz Gain -4.1 dB Q 2.37\r\n\
                   Filter 3: ON HSC Fc 10000 Hz Gain -2.5 dB Q 0.70\r\n\
                   Filter 4: OFF PK Fc 50 Hz Gain 9 dB Q 1\r\n";
        let imp = parse(txt).unwrap();
        assert_eq!(imp.preamp_db, Some(-6.2));
        assert_eq!(imp.filters.len(), 3);
        assert_eq!(imp.filters[1], Filter::new(FilterKind::Peak, 3415.0, -4.1, 2.37));
        assert_eq!(imp.filters[0].kind, FilterKind::LowShelf);
        assert!(imp.warnings.is_empty());
    }

    #[test]
    fn round_trips_our_own_exports() {
        let p = Profile::new(
            "x",
            &[
                Filter::new(FilterKind::LowShelf, 105.0, 3.0, 0.71),
                Filter::new(FilterKind::Peak, 4500.0, -2.5, 2.0),
            ],
        );
        assert_eq!(parse(&apo_parametric(&p)).unwrap().filters, p.filters);
        assert_eq!(parse(&Format::Json.render(&p)).unwrap().filters, p.filters);
    }

    #[test]
    fn handles_variants_and_warns() {
        let txt = "Device: Headphones\n\
                   Channel: L\n\
                   Filter: ON PK Fc 1000 Hz Gain -3 dB BW Oct 1.0\n\
                   Filter 2: ON LS Fc 100 Hz Gain 4 dB\n\
                   Filter 3: ON LP Fc 18000 Hz\n\
                   # a comment\n";
        let imp = parse(txt).unwrap();
        assert_eq!(imp.filters.len(), 2);
        assert!((imp.filters[0].q - 1.414).abs() < 0.01);
        assert_eq!(imp.warnings.len(), 4, "{:?}", imp.warnings);
    }

    #[test]
    fn rejects_graphic_eq_and_empty_files() {
        assert!(parse("GraphicEQ: 20 -1; 30 -2").is_err());
        assert!(parse("hello").is_err());
    }
}
