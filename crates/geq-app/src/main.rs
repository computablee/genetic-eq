//! MLEQ (machine-learned EQ): find a headphone EQ by blind A/B preference.

// No console window behind the app on Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod decode;
mod engine;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("MLEQ")
            .with_inner_size([1100.0, 760.0])
            .with_min_inner_size([800.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native("MLEQ", options, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}
