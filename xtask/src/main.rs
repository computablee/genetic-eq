//! Build helper. `cargo app` (alias for `cargo xtask app`):
//!
//! * builds `geq-app` in release mode;
//! * on macOS, packages it as `target/release/Genetic EQ.app` (Info.plist, a generated
//!   icon, ad-hoc code signature) so it can be launched from Finder or the Dock;
//! * with `--install` (macOS), also copies the app into `~/Applications`.
//!
//! Cargo has no post-build hooks, which is why this lives in a separate helper.

use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const APP_NAME: &str = "Genetic EQ";
const BUNDLE_ID: &str = "local.genetic-eq";
const BIN: &str = "geq-app";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("app") => {
            let install = args.iter().any(|a| a == "--install");
            if let Err(e) = app(install) {
                eprintln!("error: {e}");
                exit(1);
            }
        }
        _ => {
            eprintln!("usage: cargo app [--install]");
            exit(2);
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("target"))
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd.status().map_err(|e| format!("couldn't run {cmd:?}: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("{cmd:?} failed ({status})")) }
}

fn app(install: bool) -> Result<(), String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    run(Command::new(cargo)
        .current_dir(workspace_root())
        .args(["build", "--release", "--package", BIN]))?;
    let release = target_dir().join("release");
    let exe = release.join(if cfg!(windows) { format!("{BIN}.exe") } else { BIN.to_string() });

    if !cfg!(target_os = "macos") {
        println!("Built {}", exe.display());
        if install {
            println!("(--install only applies on macOS.)");
        }
        return Ok(());
    }

    let app = release.join(format!("{APP_NAME}.app"));
    bundle(&exe, &app)?;
    println!("Built {}", app.display());
    if install {
        let home = std::env::var_os("HOME").ok_or("HOME isn't set")?;
        let apps = PathBuf::from(home).join("Applications");
        std::fs::create_dir_all(&apps).map_err(|e| e.to_string())?;
        let dest = apps.join(format!("{APP_NAME}.app"));
        if dest.exists() {
            std::fs::remove_dir_all(&dest).map_err(|e| format!("removing old {}: {e}", dest.display()))?;
        }
        run(Command::new("ditto").arg(&app).arg(&dest))?;
        println!("Installed {}", dest.display());
    }
    Ok(())
}

fn bundle(exe: &Path, app: &Path) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    if app.exists() {
        std::fs::remove_dir_all(app).map_err(io)?;
    }
    let contents = app.join("Contents");
    let macos = contents.join("MacOS");
    let resources = contents.join("Resources");
    std::fs::create_dir_all(&macos).map_err(io)?;
    std::fs::create_dir_all(&resources).map_err(io)?;
    std::fs::copy(exe, macos.join(BIN)).map_err(io)?;
    std::fs::write(contents.join("Info.plist"), info_plist(&version())).map_err(io)?;

    // Icon: render an .iconset and let iconutil build the .icns.
    let iconset = target_dir().join("AppIcon.iconset");
    if iconset.exists() {
        std::fs::remove_dir_all(&iconset).map_err(io)?;
    }
    std::fs::create_dir_all(&iconset).map_err(io)?;
    for (size, name) in [
        (16, "icon_16x16"),
        (32, "icon_16x16@2x"),
        (32, "icon_32x32"),
        (64, "icon_32x32@2x"),
        (128, "icon_128x128"),
        (256, "icon_128x128@2x"),
        (256, "icon_256x256"),
        (512, "icon_256x256@2x"),
        (512, "icon_512x512"),
        (1024, "icon_512x512@2x"),
    ] {
        std::fs::write(iconset.join(format!("{name}.png")), png(size, &icon(size))).map_err(io)?;
    }
    run(Command::new("iconutil")
        .args(["-c", "icns", "-o"])
        .arg(resources.join("AppIcon.icns"))
        .arg(&iconset))?;
    std::fs::remove_dir_all(&iconset).ok();

    // Ad-hoc signature so the bundle (not just the binary) is consistently signed.
    run(Command::new("codesign").args(["--force", "--sign", "-", "--timestamp=none"]).arg(app))
}

fn version() -> String {
    let toml = std::fs::read_to_string(workspace_root().join("crates/geq-app/Cargo.toml")).unwrap_or_default();
    toml.lines()
        .find_map(|l| l.trim().strip_prefix("version = \""))
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or("0.0.0")
        .to_string()
}

fn info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>{APP_NAME}</string>
    <key>CFBundleDisplayName</key><string>{APP_NAME}</string>
    <key>CFBundleIdentifier</key><string>{BUNDLE_ID}</string>
    <key>CFBundleExecutable</key><string>{BIN}</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>{version}</string>
    <key>CFBundleVersion</key><string>{version}</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#
    )
}

// ----- icon ------------------------------------------------------------------------------

/// RGBA pixels of the app icon at `size`×`size`: a rounded navy tile with a faint grid,
/// a dashed flat line and a warm EQ curve. 4×4 supersampled.
fn icon(size: usize) -> Vec<u8> {
    const SS: usize = 4;
    let mut px = vec![0u8; size * size * 4];
    let s = size as f64;
    // macOS icon grid: the tile occupies ~80% of the canvas.
    let (inset, tile) = (0.1 * s, 0.8 * s);
    let radius = 0.225 * tile;
    let curve = |x: f64| -> f64 {
        // x in 0..1 across the tile, returns y in 0..1 (0 = top)
        let bass = 0.16 * (-((x - 0.12) / 0.16).powi(2)).exp();
        let dip = -0.11 * (-((x - 0.62) / 0.07).powi(2)).exp();
        let air = 0.07 * (-((x - 0.88) / 0.08).powi(2)).exp();
        0.56 - (bass + dip + air)
    };
    for py in 0..size {
        for pxi in 0..size {
            let mut acc = [0f64; 4];
            for sy in 0..SS {
                for sx in 0..SS {
                    let x = pxi as f64 + (sx as f64 + 0.5) / SS as f64;
                    let y = py as f64 + (sy as f64 + 0.5) / SS as f64;
                    // Rounded-rect coverage.
                    let (lx, ly) = (x - inset, y - inset);
                    let cx = lx.clamp(radius, tile - radius);
                    let cy = ly.clamp(radius, tile - radius);
                    let inside = lx >= 0.0
                        && ly >= 0.0
                        && lx <= tile
                        && ly <= tile
                        && (lx - cx).powi(2) + (ly - cy).powi(2) <= radius * radius;
                    if !inside {
                        continue;
                    }
                    let (u, v) = (lx / tile, ly / tile);
                    // Background: vertical gradient.
                    let mut c = [
                        0.10 + 0.08 * v,
                        0.13 + 0.10 * v,
                        0.24 + 0.18 * v,
                    ];
                    // Faint grid.
                    let grid = |t: f64| ((t * 6.0).fract() - 0.5).abs() > 0.49;
                    if size >= 128 && (grid(u) || grid(v)) && (0.08..0.92).contains(&u) && (0.08..0.92).contains(&v) {
                        c = [c[0] + 0.04, c[1] + 0.05, c[2] + 0.07];
                    }
                    // Dashed flat reference line.
                    if (v - 0.56).abs() < 0.008 && (u * 20.0).fract() < 0.55 && (0.08..0.92).contains(&u) {
                        c = [0.55, 0.62, 0.78];
                    }
                    // EQ curve, thickness ~3.5% of the tile.
                    if (0.07..0.93).contains(&u) {
                        let h = 1e-3;
                        let slope = (curve(u + h) - curve(u - h)) / (2.0 * h);
                        let d = (v - curve(u)).abs() / (1.0 + slope * slope).sqrt();
                        if d < 0.018 {
                            c = [1.0, 0.70, 0.28];
                        }
                    }
                    acc[0] += c[0];
                    acc[1] += c[1];
                    acc[2] += c[2];
                    acc[3] += 1.0;
                }
            }
            let n = (SS * SS) as f64;
            let i = (py * size + pxi) * 4;
            if acc[3] > 0.0 {
                for k in 0..3 {
                    px[i + k] = ((acc[k] / acc[3]).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                px[i + 3] = (acc[3] / n * 255.0).round() as u8;
            }
        }
    }
    px
}

// ----- minimal PNG encoder (RGBA8, stored deflate) ----------------------------------------

fn png(size: usize, rgba: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(size * (size * 4 + 1));
    for row in rgba.chunks(size * 4) {
        raw.push(0); // filter: none
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65_535).peekable();
    while let Some(block) = chunks.next() {
        z.push(u8::from(chunks.peek().is_none()));
        let len = block.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(size as u32).to_be_bytes());
    ihdr.extend_from_slice(&(size as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

fn chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}
