//! Direct DiT no-cache graph parity against the exported component fixtures.
//!
//! `scripts/export_dit_probe.py` records the inputs and the PyTorch velocity for
//! one point (`t = 1`, `r = 0`, `offset = 0`). These fixtures are independent of
//! the `streaming_v1` conditions: they prove the graph wrapper and tensor shapes
//! before the BN-buffer/runtime integration is exercised.
//!
//! Both graphs are loaded into one ONNX Runtime environment because ONNX Runtime
//! permits exactly one environment per process.

use exvc1_decoder::{DitPreset, DitSession};
use std::path::{Path, PathBuf};

/// Gate for the exported velocity fixture. The measured errors are ~2e-6.
const VELOCITY_TOL: f32 = 1e-5;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{} is not float32", path.display());
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "velocity length");
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn velocity_matches_every_exported_dit_fixture() {
    let root = workspace_root();
    let assets = root.join("assets/onnx");
    let environment = ort::init()
        .with_name("exvc1-dit-parity")
        .build()
        .expect("ORT environment");

    for (preset, stem, frames) in [
        (DitPreset::Ms40, "dit_40ms", 8usize),
        (DitPreset::Ms120, "dit_120ms", 16usize),
    ] {
        let mut session = DitSession::load_with_environment(
            &assets.join(format!("{stem}_no_cache.onnx")),
            &environment,
        )
        .expect("load DiT");

        let x = read_f32(&assets.join(format!("{stem}_x.bin")));
        let cond = read_f32(&assets.join(format!("{stem}_cond.bin")));
        let spks = read_f32(&assets.join(format!("{stem}_spks.bin")));
        let expected = read_f32(&assets.join(format!("{stem}_velocity.bin")));
        assert_eq!(x.len(), frames * 80);
        assert_eq!(cond.len(), frames * 256);
        assert_eq!(spks.len(), 256);
        assert_eq!(expected.len(), frames * 80);

        let actual = session
            .infer(preset.ms(), &x, 1.0, 0.0, &cond, &spks, 0)
            .expect("velocity inference");
        let error = max_abs(&actual, &expected);
        println!("{stem} velocity: max_abs={error:.4e}");
        assert!(
            error <= VELOCITY_TOL,
            "{stem}: {error:.4e} > {VELOCITY_TOL:.1e}"
        );
    }
}
