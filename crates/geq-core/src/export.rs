//! Exporters for common parametric/graphic EQ formats.

use crate::curve::{log_grid, max_boost_db, ANALYSIS_FS};
use crate::dsp::{response_db, Filter, FilterKind};
use serde::{Deserialize, Serialize};

/// A finished EQ, ready to export.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    /// Negative gain that keeps the largest boost from clipping.
    pub preamp_db: f64,
    pub filters: Vec<Filter>,
}

impl Profile {
    pub fn new(name: impl Into<String>, filters: &[Filter]) -> Self {
        let filters: Vec<Filter> =
            filters.iter().copied().filter(|f| f.gain_db.abs() >= 0.05).collect();
        let boost = max_boost_db(&filters);
        Self {
            name: name.into(),
            preamp_db: -(boost * 10.0).ceil() / 10.0,
            filters,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Equalizer APO / Peace / AutoEQ `ParametricEQ.txt`.
    ApoParametric,
    /// Equalizer APO `GraphicEQ:` line, also used by Wavelet (Android).
    GraphicEq,
    /// CamillaDSP (v3) YAML filters + pipeline.
    CamillaDsp,
    /// This app's own JSON.
    Json,
}

impl Format {
    pub const ALL: [Format; 4] =
        [Format::ApoParametric, Format::GraphicEq, Format::CamillaDsp, Format::Json];

    pub fn label(self) -> &'static str {
        match self {
            Format::ApoParametric => "Equalizer APO / Peace / AutoEQ parametric",
            Format::GraphicEq => "GraphicEQ (Equalizer APO, Wavelet)",
            Format::CamillaDsp => "CamillaDSP YAML",
            Format::Json => "Genetic EQ JSON",
        }
    }

    pub fn file_suffix(self) -> &'static str {
        match self {
            Format::ApoParametric => " ParametricEQ.txt",
            Format::GraphicEq => " GraphicEQ.txt",
            Format::CamillaDsp => " CamillaDSP.yml",
            Format::Json => ".geq.json",
        }
    }

    pub fn render(self, p: &Profile) -> String {
        match self {
            Format::ApoParametric => apo_parametric(p),
            Format::GraphicEq => graphic_eq(p),
            Format::CamillaDsp => camilladsp(p),
            Format::Json => serde_json::to_string_pretty(p).unwrap(),
        }
    }
}

pub fn apo_parametric(p: &Profile) -> String {
    let mut out = format!("Preamp: {:.1} dB\n", p.preamp_db);
    for (i, f) in p.filters.iter().enumerate() {
        let kind = match f.kind {
            FilterKind::Peak => "PK",
            FilterKind::LowShelf => "LSC",
            FilterKind::HighShelf => "HSC",
        };
        out += &format!(
            "Filter {}: ON {} Fc {:.0} Hz Gain {:.1} dB Q {:.2}\n",
            i + 1,
            kind,
            f.freq,
            f.gain_db,
            f.q
        );
    }
    out
}

pub fn graphic_eq(p: &Profile) -> String {
    // 1/12-octave points, rounded to whole Hz like AutoEQ's GraphicEQ output.
    let mut freqs: Vec<f64> = log_grid(20.0, 20_000.0, 12.0).iter().map(|f| f.round()).collect();
    freqs.dedup();
    let points: Vec<String> = freqs
        .iter()
        .map(|&f| {
            let g = response_db(&p.filters, f, ANALYSIS_FS) + p.preamp_db;
            format!("{:.0} {:.1}", f, g)
        })
        .collect();
    format!("GraphicEQ: {}\n", points.join("; "))
}

pub fn camilladsp(p: &Profile) -> String {
    let mut out = String::from("filters:\n");
    out += &format!(
        "  preamp:\n    type: Gain\n    parameters:\n      gain: {:.1}\n",
        p.preamp_db
    );
    let mut names = vec!["preamp".to_string()];
    for (i, f) in p.filters.iter().enumerate() {
        let name = format!("peq{}", i + 1);
        let kind = match f.kind {
            FilterKind::Peak => "Peaking",
            FilterKind::LowShelf => "Lowshelf",
            FilterKind::HighShelf => "Highshelf",
        };
        out += &format!(
            "  {name}:\n    type: Biquad\n    parameters:\n      type: {kind}\n      freq: {:.1}\n      gain: {:.2}\n      q: {:.3}\n",
            f.freq, f.gain_db, f.q
        );
        names.push(name);
    }
    out += &format!(
        "pipeline:\n  - type: Filter\n    channels: [0, 1]\n    names: [{}]\n",
        names.join(", ")
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Profile {
        Profile::new(
            "Test",
            &[
                Filter::new(FilterKind::LowShelf, 105.0, 3.04, 0.71),
                Filter::new(FilterKind::Peak, 4500.0, -2.5, 2.0),
                Filter::new(FilterKind::HighShelf, 6000.0, 0.01, 0.71),
            ],
        )
    }

    #[test]
    fn apo_format() {
        let txt = apo_parametric(&sample());
        assert_eq!(
            txt,
            "Preamp: -3.1 dB\n\
             Filter 1: ON LSC Fc 105 Hz Gain 3.0 dB Q 0.71\n\
             Filter 2: ON PK Fc 4500 Hz Gain -2.5 dB Q 2.00\n"
        );
    }

    #[test]
    fn graphic_eq_never_boosts() {
        let txt = graphic_eq(&sample());
        assert!(txt.starts_with("GraphicEQ: 20 "));
        for pair in txt.trim_start_matches("GraphicEQ: ").trim().split("; ") {
            let g: f64 = pair.split(' ').nth(1).unwrap().parse().unwrap();
            assert!(g <= 0.05, "{pair}");
        }
    }

    #[test]
    fn camilla_lists_all_filters() {
        let y = camilladsp(&sample());
        assert!(y.contains("names: [preamp, peq1, peq2]"));
        assert!(y.contains("type: Lowshelf"));
    }
}
