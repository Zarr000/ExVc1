//! M5-B B4 Rust sequential parity harness.
//!
//! Opt-in: the independent Python reference lives in the Git-ignored report
//! tree, so this test skips cleanly when it is absent. Generate it with
//! `scripts/reference/b4_sequential_parity.py` and run:
//!
//! ```text
//! EXVC1_B4_REFERENCE_DIR=reports/dit_kv_v1/b4_reference \
//! cargo test --locked -p exvc1-decoder --lib b4_rust_sequential_parity -- --nocapture
//! ```
//!
//! Expected tensors are read only from the Python-produced `.npy` files. The
//! test lives in a child module of the crate root so it can seed the
//! `DitOde` offset/noise state for the seeded 4000-frame reset-boundary probe
//! without widening the public API.

use super::*;
use crate::kv_cache::caps;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// Cross-framework tolerance for Rust (Rust GTM projection + ONNX Runtime CPU,
// decomposed RMSNorm) against the Python upstream runtime (torch CPU, native
// RMSNorm). B2-B's validator already fixed this contract at 1e-4 after measuring
// a worst graph-vs-runtime max abs of 1.562e-5 and normalized relative error of
// 2.636e-6 (`scripts/validate_dit_cache_streaming.py`). B4's fresh-seed run
// measures 1.287e-5 max abs and 2.697e-6 normalized relative max; this gate
// passes only because the cross-framework budget matches that documented band.
const CROSS_TOL: f64 = 1e-4;
const GTM_TOL: f64 = 1e-5;
const NO_CACHE_TOL: f64 = 1e-5;
const EXACT_TOL: f64 = 0.0;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn environment() -> &'static ort::environment::Environment {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("exvc1-b4-parity")
            .build()
            .expect("ORT environment")
    })
}

fn resolve_path(value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        path
    } else {
        workspace_root().join(path)
    }
}

fn reference_dir() -> PathBuf {
    std::env::var("EXVC1_B4_REFERENCE_DIR")
        .map(|value| resolve_path(&value))
        .unwrap_or_else(|_| workspace_root().join("reports/dit_kv_v1/b4_reference"))
}

fn report_path() -> PathBuf {
    std::env::var("EXVC1_B4_REPORT")
        .map(|value| resolve_path(&value))
        .unwrap_or_else(|_| {
            workspace_root().join("reports/dit_kv_v1/b4_report/rust_parity_report.json")
        })
}

fn parse_npy(path: &Path, expected_dtype: &str, itemsize: usize) -> (Vec<usize>, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "not NPY: {}", path.display());
    let (header_len, header_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        other => panic!("unsupported NPY version {other}"),
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .expect("NPY header utf8");
    assert!(
        header.contains(expected_dtype),
        "{}: expected dtype {expected_dtype}, header {header}",
        path.display()
    );
    assert!(
        header.contains("'fortran_order': False"),
        "{}: expected C order, header {header}",
        path.display()
    );
    let shape_start = header.find("'shape':").expect("shape key") + "'shape':".len();
    let shape_text = &header[shape_start..];
    let open = shape_text.find('(').expect("shape open") + 1;
    let close = shape_text.find(')').expect("shape close");
    let shape: Vec<usize> = shape_text[open..close]
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("shape dimension"))
        .collect();
    let data = &bytes[header_start + header_len..];
    let expected_bytes = shape.iter().product::<usize>() * itemsize;
    assert_eq!(
        data.len(),
        expected_bytes,
        "{}: payload size mismatch for shape {shape:?}",
        path.display()
    );
    (shape, data.to_vec())
}

fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let (shape, data) = parse_npy(path, "'<f4'", 4);
    let values = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (shape, values)
}

fn read_npy_i64(path: &Path) -> (Vec<usize>, Vec<i64>) {
    let (shape, data) = parse_npy(path, "'<i8'", 8);
    let values = data
        .chunks_exact(8)
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect();
    (shape, values)
}

#[derive(Default)]
struct Checker {
    failures: Vec<String>,
    comparisons: usize,
}

impl Checker {
    fn fail(&mut self, label: &str, message: String) {
        self.failures.push(format!("{label}: {message}"));
    }

    fn tensor_path(
        &mut self,
        label: &str,
        actual: &[f32],
        actual_shape: &[usize],
        path: &Path,
        tolerance: f64,
    ) -> Value {
        if !path.is_file() {
            self.fail(label, format!("missing reference {}", path.display()));
            return json!({"missing": path.display().to_string(), "passed": false});
        }
        let (expected_shape, expected) = read_npy_f32(path);
        self.tensor_slices(
            label,
            actual,
            actual_shape,
            &expected,
            &expected_shape,
            tolerance,
        )
    }

    fn tensor_slices(
        &mut self,
        label: &str,
        actual: &[f32],
        actual_shape: &[usize],
        expected: &[f32],
        expected_shape: &[usize],
        tolerance: f64,
    ) -> Value {
        self.comparisons += 1;
        let shape_match = actual_shape == expected_shape;
        let len_match = actual.len() == expected.len();
        let actual_finite = actual.iter().all(|value| value.is_finite());
        let expected_finite = expected.iter().all(|value| value.is_finite());

        let mut max_abs = None;
        let mut mean_abs = None;
        let mut relative_l2 = None;
        let mut relative_max = None;
        let mut max_abs_expected = None;
        let mut bitwise_equal = false;

        let passed = if shape_match && len_match {
            bitwise_equal = actual
                .iter()
                .zip(expected)
                .all(|(a, e)| a.to_bits() == e.to_bits());
            let mut max_err = 0.0_f64;
            let mut sum_err = 0.0_f64;
            let mut max_exp = 0.0_f64;
            let mut sum_sq_err = 0.0_f64;
            let mut sum_sq_exp = 0.0_f64;
            for (&a, &e) in actual.iter().zip(expected) {
                let af = a as f64;
                let ef = e as f64;
                let err = (af - ef).abs();
                max_err = max_err.max(err);
                sum_err += err;
                max_exp = max_exp.max(ef.abs());
                sum_sq_err += (af - ef) * (af - ef);
                sum_sq_exp += ef * ef;
            }
            let count = actual.len() as f64;
            let mean_err = if count > 0.0 { sum_err / count } else { 0.0 };
            max_abs = Some(max_err);
            mean_abs = Some(mean_err);
            max_abs_expected = Some(max_exp);
            relative_l2 = if sum_sq_exp > 0.0 {
                Some((sum_sq_err / sum_sq_exp).sqrt())
            } else if sum_sq_err == 0.0 {
                Some(0.0)
            } else {
                None
            };
            relative_max = if max_exp > 0.0 {
                Some(max_err / max_exp)
            } else if max_err == 0.0 {
                Some(0.0)
            } else {
                None
            };
            let numeric_ok = max_err <= tolerance && (tolerance > 0.0 || bitwise_equal);
            actual_finite && expected_finite && numeric_ok
        } else {
            false
        };

        if !passed {
            self.fail(
                label,
                format!(
                    "shape actual {actual_shape:?} expected {expected_shape:?}, \
                     max_abs={max_abs:?}, tolerance={tolerance}, finite={actual_finite}/{expected_finite}"
                ),
            );
        }
        json!({
            "shape": actual_shape,
            "expected_shape": expected_shape,
            "elements": actual.len(),
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "relative_l2": relative_l2,
            "relative_max": relative_max,
            "max_abs_expected": max_abs_expected,
            "bitwise_equal": bitwise_equal,
            "tolerance": tolerance,
            "passed": passed,
        })
    }

    fn exact_f32_slices(&mut self, label: &str, actual: &[f32], expected: &[f32]) -> Value {
        self.comparisons += 1;
        let kv_unit = KV_HEADS * KV_DIM_HEAD;
        let shape_of = |values: &[f32]| -> Vec<usize> {
            if values.len() % kv_unit == 0 {
                vec![1, KV_HEADS, values.len() / kv_unit, KV_DIM_HEAD]
            } else {
                vec![values.len()]
            }
        };
        let actual_shape = shape_of(actual);
        let expected_shape = shape_of(expected);
        let len_match = actual.len() == expected.len();
        let actual_finite = actual.iter().all(|value| value.is_finite());
        let expected_finite = expected.iter().all(|value| value.is_finite());
        let bitwise_equal = len_match
            && actual
                .iter()
                .zip(expected)
                .all(|(a, e)| a.to_bits() == e.to_bits());
        let passed = len_match && actual_finite && expected_finite && bitwise_equal;
        let (max_abs, mean_abs, relative_l2, relative_max) = if len_match {
            let mut max_err = 0.0_f64;
            let mut sum_err = 0.0_f64;
            let mut max_exp = 0.0_f64;
            let mut sum_sq_err = 0.0_f64;
            let mut sum_sq_exp = 0.0_f64;
            for (&a, &e) in actual.iter().zip(expected) {
                let af = a as f64;
                let ef = e as f64;
                let err = (af - ef).abs();
                max_err = max_err.max(err);
                sum_err += err;
                max_exp = max_exp.max(ef.abs());
                sum_sq_err += (af - ef) * (af - ef);
                sum_sq_exp += ef * ef;
            }
            let count = actual.len() as f64;
            (
                Some(max_err),
                Some(if count > 0.0 { sum_err / count } else { 0.0 }),
                if sum_sq_exp > 0.0 {
                    Some((sum_sq_err / sum_sq_exp).sqrt())
                } else if sum_sq_err == 0.0 {
                    Some(0.0)
                } else {
                    None
                },
                if max_exp > 0.0 {
                    Some(max_err / max_exp)
                } else if max_err == 0.0 {
                    Some(0.0)
                } else {
                    None
                },
            )
        } else {
            (None, None, None, None)
        };
        if !passed {
            self.fail(
                label,
                format!(
                    "bitwise mismatch (actual len {}, expected len {}, max_abs={max_abs:?})",
                    actual.len(),
                    expected.len()
                ),
            );
        }
        json!({
            "shape": actual_shape,
            "expected_shape": expected_shape,
            "elements": actual.len(),
            "expected_elements": expected.len(),
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "relative_l2": relative_l2,
            "relative_max": relative_max,
            "bitwise_equal": bitwise_equal,
            "tolerance": EXACT_TOL,
            "passed": passed,
        })
    }

    fn i64_path(&mut self, label: &str, actual: &[i64], path: &Path) -> Value {
        if !path.is_file() {
            self.fail(label, format!("missing reference {}", path.display()));
            return json!({"missing": path.display().to_string(), "passed": false});
        }
        let (expected_shape, expected) = read_npy_i64(path);
        self.i64_slice(label, actual, &expected, &expected_shape)
    }

    fn i64_slice(
        &mut self,
        label: &str,
        actual: &[i64],
        expected: &[i64],
        expected_shape: &[usize],
    ) -> Value {
        self.comparisons += 1;
        let passed = actual == expected;
        if !passed {
            self.fail(label, format!("actual {actual:?} expected {expected:?}"));
        }
        json!({
            "actual": actual,
            "expected": expected,
            "expected_shape": expected_shape,
            "tolerance": EXACT_TOL,
            "passed": passed,
        })
    }

    fn i64_scalar(&mut self, label: &str, actual: i64, expected: i64) -> Value {
        self.comparisons += 1;
        let passed = actual == expected;
        if !passed {
            self.fail(label, format!("actual {actual} expected {expected}"));
        }
        json!({
            "actual": actual,
            "expected": expected,
            "tolerance": EXACT_TOL,
            "passed": passed,
        })
    }

    fn require(&mut self, label: &str, passed: bool, detail: Value) -> Value {
        self.comparisons += 1;
        if !passed {
            self.fail(label, format!("assertion failed: {detail}"));
        }
        let mut object = Map::new();
        object.insert("passed".to_string(), json!(passed));
        if let Value::Object(detail) = detail {
            for (key, value) in detail {
                object.insert(key, value);
            }
        }
        Value::Object(object)
    }
}

fn preset_files(preset: DitPreset) -> (&'static str, &'static str, &'static str) {
    match preset {
        DitPreset::Ms40 => ("40ms", "dit_40ms_cache_v2.onnx", "dit_40ms_no_cache.onnx"),
        DitPreset::Ms120 => (
            "120ms",
            "dit_120ms_cache_v2.onnx",
            "dit_120ms_no_cache.onnx",
        ),
    }
}

fn checkpoint_path(stem: &str) -> PathBuf {
    workspace_root()
        .join("assets/upstream-models")
        .join(format!("meanvc2_{stem}_40ms.safetensors"))
}

fn graph_path(graph: &str) -> PathBuf {
    workspace_root().join("assets/onnx").join(graph)
}

fn load_f32_checked(
    chk: &mut Checker,
    label: &str,
    path: &Path,
    expected_shape: &[usize],
) -> Vec<f32> {
    if !path.is_file() {
        chk.fail(label, format!("missing input {}", path.display()));
        return Vec::new();
    }
    let (shape, values) = read_npy_f32(path);
    chk.require(
        &format!("{label}_input_shape"),
        shape == expected_shape,
        json!({"path": path.display().to_string(), "shape": shape, "expected_shape": expected_shape}),
    );
    values
}

fn frames_i64(frames: &[usize; KV_DEPTH]) -> Vec<i64> {
    frames.iter().map(|&value| value as i64).collect()
}

fn cache_state(
    cache: &KvCache,
) -> (
    [Vec<f32>; KV_DEPTH],
    [Vec<f32>; KV_DEPTH],
    [usize; KV_DEPTH],
) {
    let k = std::array::from_fn(|layer| cache.layer(layer).k().to_vec());
    let v = std::array::from_fn(|layer| cache.layer(layer).v().to_vec());
    let frames = std::array::from_fn(|layer| cache.layer(layer).frames());
    (k, v, frames)
}

fn snapshot_state(
    snapshot: &KvSnapshot,
) -> (
    [Vec<f32>; KV_DEPTH],
    [Vec<f32>; KV_DEPTH],
    [usize; KV_DEPTH],
) {
    let k = std::array::from_fn(|layer| snapshot.layer(layer).k().to_vec());
    let v = std::array::from_fn(|layer| snapshot.layer(layer).v().to_vec());
    let frames = std::array::from_fn(|layer| snapshot.frames(layer));
    (k, v, frames)
}

fn layer_shape(frames: usize) -> Vec<usize> {
    vec![1, KV_HEADS, frames, KV_DIM_HEAD]
}

#[allow(clippy::too_many_arguments)]
fn compare_kv_bundle(
    chk: &mut Checker,
    label_prefix: &str,
    folder: &Path,
    file_prefix: &str,
    k: &[Vec<f32>; KV_DEPTH],
    v: &[Vec<f32>; KV_DEPTH],
    frames: &[usize; KV_DEPTH],
    tolerance: f64,
) -> Value {
    let mut bundle = Map::new();
    for layer in 0..KV_DEPTH {
        let shape = layer_shape(frames[layer]);
        let k_path = folder.join(format!("{file_prefix}_k{}.npy", layer + 1));
        let v_path = folder.join(format!("{file_prefix}_v{}.npy", layer + 1));
        bundle.insert(
            format!("k{}", layer + 1),
            chk.tensor_path(
                &format!("{label_prefix}_k{}", layer + 1),
                &k[layer],
                &shape,
                &k_path,
                tolerance,
            ),
        );
        bundle.insert(
            format!("v{}", layer + 1),
            chk.tensor_path(
                &format!("{label_prefix}_v{}", layer + 1),
                &v[layer],
                &shape,
                &v_path,
                tolerance,
            ),
        );
    }
    Value::Object(bundle)
}

fn compare_noise_state(
    chk: &mut Checker,
    label: &str,
    actual: Option<&[f32]>,
    reference_path: &Path,
    expected_present: i64,
    block_frames: usize,
) -> Value {
    let actual_present = if actual.is_some() { 1i64 } else { 0i64 };
    let presence = chk.i64_scalar(
        &format!("{label}_present"),
        actual_present,
        expected_present,
    );
    let tensor = match actual {
        Some(values) => chk.tensor_path(
            label,
            values,
            &[block_frames, 80],
            reference_path,
            EXACT_TOL,
        ),
        None => Value::Null,
    };
    json!({"presence": presence, "tensor": tensor})
}

fn final_x_to_mel(final_x: &[f32], chunk: usize) -> Vec<f32> {
    let mut mel = Vec::with_capacity(80 * chunk);
    for bin in 0..80 {
        for frame in 0..chunk {
            mel.push(final_x[frame * 80 + bin]);
        }
    }
    mel
}

fn kv_layers_pair_equal(
    ak: &[Vec<f32>; KV_DEPTH],
    av: &[Vec<f32>; KV_DEPTH],
    bk: &[Vec<f32>; KV_DEPTH],
    bv: &[Vec<f32>; KV_DEPTH],
) -> bool {
    (0..KV_DEPTH).all(|layer| {
        ak[layer].len() == bk[layer].len()
            && av[layer].len() == bv[layer].len()
            && ak[layer]
                .iter()
                .zip(&bk[layer])
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && av[layer]
                .iter()
                .zip(&bv[layer])
                .all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

fn frames_vec_i64(frames: &[usize; KV_DEPTH]) -> Vec<i64> {
    frames.iter().map(|&frame| frame as i64).collect()
}

fn compare_post_against_eval_exact(
    chk: &mut Checker,
    label: &str,
    post_k: &[Vec<f32>; KV_DEPTH],
    post_v: &[Vec<f32>; KV_DEPTH],
    eval: &PostStepKv,
) -> Value {
    let mut map = Map::new();
    for layer in 0..KV_DEPTH {
        map.insert(
            format!("k{}", layer + 1),
            chk.exact_f32_slices(
                &format!("{label}_k{}", layer + 1),
                &post_k[layer],
                &eval.k[layer],
            ),
        );
        map.insert(
            format!("v{}", layer + 1),
            chk.exact_f32_slices(
                &format!("{label}_v{}", layer + 1),
                &post_v[layer],
                &eval.v[layer],
            ),
        );
    }
    Value::Object(map)
}

fn load_i64_checked(
    chk: &mut Checker,
    label: &str,
    path: &Path,
    expected_shape: &[usize],
) -> Vec<i64> {
    if !path.is_file() {
        chk.fail(label, format!("missing metadata {}", path.display()));
        return Vec::new();
    }
    let (shape, values) = read_npy_i64(path);
    chk.require(
        &format!("{label}_shape"),
        shape == expected_shape,
        json!({"path": path.display().to_string(), "shape": shape, "expected_shape": expected_shape}),
    );
    values
}

fn run_preset(preset: DitPreset, reference: &Path, chk: &mut Checker, manifest: &Value) -> Value {
    let (stem, cached_graph, no_cache_graph) = preset_files(preset);
    let preset_dir = reference.join(stem);
    let manifest_preset = &manifest["presets"][stem];
    let manifest_windows = manifest_preset["windows"]
        .as_u64()
        .expect("manifest windows") as usize;
    let frames = preset.cond_frames();
    let chunk = preset.chunk_size();
    let block = preset.block_size();
    let x_shape = vec![1, frames, 80];
    let cond_shape = vec![frames, BN_DIM];

    let spks = load_f32_checked(
        chk,
        &format!("{stem}/spk"),
        &preset_dir.join("spk.npy"),
        &[1, BN_DIM],
    );
    let weights = GtmWeights::load(&checkpoint_path(stem)).expect("load GTM weights");
    let gtm = weights.infer(&spks).expect("project GTM");
    let gtm_report = json!({
        "k": chk.tensor_path(
            &format!("{stem}/gtm_k"),
            &gtm.k,
            &[1, GTM_SLOTS, GTM_DIM],
            &preset_dir.join("gtm_k.npy"),
            GTM_TOL,
        ),
        "v": chk.tensor_path(
            &format!("{stem}/gtm_v"),
            &gtm.v,
            &[1, GTM_SLOTS, GTM_DIM],
            &preset_dir.join("gtm_v.npy"),
            GTM_TOL,
        ),
    });

    let ref_dir = preset_dir.join("reference");
    let meta_dir = ref_dir.join("meta");
    let offset_before = load_i64_checked(
        chk,
        &format!("{stem}/offset_before"),
        &meta_dir.join("offset_before.npy"),
        &[manifest_windows],
    );
    let offset_after = load_i64_checked(
        chk,
        &format!("{stem}/offset_after"),
        &meta_dir.join("offset_after.npy"),
        &[manifest_windows],
    );
    let eval_offset = load_i64_checked(
        chk,
        &format!("{stem}/eval_offset"),
        &meta_dir.join("eval_offset.npy"),
        &[manifest_windows, 2],
    );
    let pre_frames_meta = load_i64_checked(
        chk,
        &format!("{stem}/pre_frames"),
        &meta_dir.join("pre_frames.npy"),
        &[manifest_windows, KV_DEPTH],
    );
    let post_frames_meta = load_i64_checked(
        chk,
        &format!("{stem}/post_frames"),
        &meta_dir.join("post_frames.npy"),
        &[manifest_windows, KV_DEPTH],
    );
    let noise_before_present = load_i64_checked(
        chk,
        &format!("{stem}/noise_before_present"),
        &meta_dir.join("noise_before_present.npy"),
        &[manifest_windows],
    );
    let noise_after_present = load_i64_checked(
        chk,
        &format!("{stem}/noise_after_present"),
        &meta_dir.join("noise_after_present.npy"),
        &[manifest_windows],
    );
    let caps_meta = load_i64_checked(
        chk,
        &format!("{stem}/caps"),
        &meta_dir.join("caps.npy"),
        &[KV_DEPTH],
    );
    let caps_actual: Vec<i64> = caps(preset).iter().map(|&value| value as i64).collect();
    let caps_report = chk.i64_slice(
        &format!("{stem}/caps"),
        &caps_actual,
        &caps_meta,
        &[KV_DEPTH],
    );

    let mut session =
        DitSession::load_cached_with_environment(&graph_path(cached_graph), environment())
            .expect("load cached DiT graph");
    let mut ode = DitOde::load_cached_with_environment(
        &graph_path(cached_graph),
        preset,
        &gtm.k,
        &gtm.v,
        environment(),
    )
    .expect("load cached DitOde");

    let mut manual_cache = KvCache::new(preset);
    let mut manual_noise: Option<Vec<f32>> = None;
    let mut windows = Vec::with_capacity(manifest_windows);
    let failures_before_windows = chk.failures.len();

    for w in 0..manifest_windows {
        let label = format!("{stem}/w{w:04}");
        let w_folder = ref_dir.join(format!("w{w:04}"));
        let cond = load_f32_checked(
            chk,
            &format!("{label}/cond"),
            &preset_dir.join(format!("inputs/cond_{w:04}.npy")),
            &cond_shape,
        );
        let window_noise = load_f32_checked(
            chk,
            &format!("{label}/noise_input"),
            &preset_dir.join(format!("inputs/noise_{w:04}.npy")),
            &[frames, 80],
        );

        let manual_noise_before = manual_noise.clone();
        let noise_before_report = compare_noise_state(
            chk,
            &format!("{label}/noise_before"),
            manual_noise.as_deref(),
            &w_folder.join("noise_before.npy"),
            noise_before_present[w],
            block,
        );
        let mut x = window_noise.clone();
        if let Some(cache) = &manual_noise {
            x[..block * 80].copy_from_slice(cache);
        }
        let next_noise = x[x.len() - block * 80..].to_vec();
        let noise_after_report = chk.tensor_path(
            &format!("{label}/noise_after"),
            &next_noise,
            &[block, 80],
            &w_folder.join("noise_after.npy"),
            EXACT_TOL,
        );
        manual_noise = Some(next_noise.clone());

        let offset_before_report = chk.i64_scalar(
            &format!("{label}/offset_before"),
            manual_cache.offset(),
            offset_before[w],
        );

        let step = manual_cache.begin_step();
        let snapshot = step.snapshot().clone();
        let (pre_k, pre_v, pre_frames) = snapshot_state(&snapshot);
        let pre_frames_report = chk.i64_slice(
            &format!("{label}/pre_frames"),
            &frames_i64(&pre_frames),
            &pre_frames_meta[w * KV_DEPTH..(w + 1) * KV_DEPTH],
            &[KV_DEPTH],
        );
        let eval_offset_expected = &eval_offset[w * 2..(w + 1) * 2];
        let eval_offset_report = chk.i64_slice(
            &format!("{label}/eval_offset"),
            &[snapshot.offset(), snapshot.offset()],
            eval_offset_expected,
            &[2],
        );
        let pre_report = compare_kv_bundle(
            chk,
            &format!("{label}/pre"),
            &w_folder,
            "pre",
            &pre_k,
            &pre_v,
            &pre_frames,
            CROSS_TOL,
        );

        let eval0_x_report = chk.tensor_path(
            &format!("{label}/e0_x"),
            &x,
            &x_shape,
            &w_folder.join("e0_x.npy"),
            CROSS_TOL,
        );
        let eval0 = session
            .infer_cached(
                preset.ms(),
                &x,
                1.0,
                0.5,
                &cond,
                &spks,
                &gtm.k,
                &gtm.v,
                &snapshot,
            )
            .expect("first cached evaluation");
        let eval0_velocity_report = chk.tensor_path(
            &format!("{label}/e0_velocity"),
            &eval0.velocity,
            &x_shape,
            &w_folder.join("e0_velocity.npy"),
            CROSS_TOL,
        );
        let eval0_kv_report = compare_kv_bundle(
            chk,
            &format!("{label}/e0"),
            &w_folder,
            "e0",
            &eval0.cache.k,
            &eval0.cache.v,
            &eval0.cache.frames,
            CROSS_TOL,
        );
        for (value, delta) in x.iter_mut().zip(&eval0.velocity) {
            *value -= 0.5 * delta;
        }

        let eval1_input_x_report = chk.tensor_path(
            &format!("{label}/e1_x"),
            &x,
            &x_shape,
            &w_folder.join("e1_x.npy"),
            CROSS_TOL,
        );
        let eval1 = session
            .infer_cached(
                preset.ms(),
                &x,
                0.5,
                0.0,
                &cond,
                &spks,
                &gtm.k,
                &gtm.v,
                &snapshot,
            )
            .expect("second cached evaluation");
        let eval1_velocity_report = chk.tensor_path(
            &format!("{label}/e1_velocity"),
            &eval1.velocity,
            &x_shape,
            &w_folder.join("e1_velocity.npy"),
            CROSS_TOL,
        );
        let eval1_kv_report = compare_kv_bundle(
            chk,
            &format!("{label}/e1"),
            &w_folder,
            "e1",
            &eval1.cache.k,
            &eval1.cache.v,
            &eval1.cache.frames,
            CROSS_TOL,
        );
        for (value, delta) in x.iter_mut().zip(&eval1.velocity) {
            *value -= 0.5 * delta;
        }
        let final_x_report = chk.tensor_path(
            &format!("{label}/final_x"),
            &x,
            &x_shape,
            &w_folder.join("final_x.npy"),
            CROSS_TOL,
        );
        let mel = final_x_to_mel(&x, chunk);
        let mel_report = chk.tensor_path(
            &format!("{label}/mel"),
            &mel,
            &[1, 80, chunk],
            &w_folder.join("mel.npy"),
            CROSS_TOL,
        );

        let eval1_post = eval1.cache.clone();
        let commit_result = manual_cache.commit_ode_step(step, &[eval0.cache, eval1.cache]);
        let commit_report = chk.require(
            &format!("{label}/commit"),
            commit_result.is_ok(),
            json!({"error": commit_result.err().map(|err| format!("{err:?}"))}),
        );
        let (post_k, post_v, post_frames) = cache_state(&manual_cache);
        let post_frames_report = chk.i64_slice(
            &format!("{label}/post_frames"),
            &frames_i64(&post_frames),
            &post_frames_meta[w * KV_DEPTH..(w + 1) * KV_DEPTH],
            &[KV_DEPTH],
        );
        let post_report = compare_kv_bundle(
            chk,
            &format!("{label}/post"),
            &w_folder,
            "post",
            &post_k,
            &post_v,
            &post_frames,
            CROSS_TOL,
        );
        let post_exact_report = compare_post_against_eval_exact(
            chk,
            &format!("{label}/post_vs_eval1"),
            &post_k,
            &post_v,
            &eval1_post,
        );
        manual_cache.advance_offset();
        let offset_after_report = chk.i64_scalar(
            &format!("{label}/offset_after"),
            manual_cache.offset(),
            offset_after[w],
        );

        // Run the public DitOde cached path on the same window and compare its
        // orchestration result against both Python and the manual protocol.
        let (ode_pre_k, ode_pre_v, ode_pre_frames) = cache_state(ode.kv_cache());
        let ode_noise_before = ode.noise_cache.clone();
        let ode_pre_matches_manual = chk.require(
            &format!("{label}/ode_pre_matches_manual"),
            kv_layers_pair_equal(&ode_pre_k, &ode_pre_v, &pre_k, &pre_v)
                && ode_pre_frames == pre_frames
                && ode.offset() == offset_before[w]
                && ode_noise_before == manual_noise_before,
            json!({
                "cache_equal": kv_layers_pair_equal(&ode_pre_k, &ode_pre_v, &pre_k, &pre_v),
                "frames_equal": ode_pre_frames == pre_frames,
                "offset": ode.offset(),
                "expected_offset": offset_before[w],
                "noise_equal": ode_noise_before == manual_noise_before,
            }),
        );
        let ode_result = ode.step(&cond, &window_noise, &spks);
        let ode_x = match ode_result {
            Ok(result) => result,
            Err(err) => {
                chk.fail(&format!("{label}/ode_step"), format!("{err:?}"));
                Vec::new()
            }
        };
        let ode_final_x_report = chk.tensor_path(
            &format!("{label}/ode_final_x"),
            &ode_x,
            &x_shape,
            &w_folder.join("final_x.npy"),
            CROSS_TOL,
        );
        let ode_mel = final_x_to_mel(&ode_x, chunk);
        let ode_mel_report = chk.tensor_path(
            &format!("{label}/ode_mel"),
            &ode_mel,
            &[1, 80, chunk],
            &w_folder.join("mel.npy"),
            CROSS_TOL,
        );
        let (ode_post_k, ode_post_v, ode_post_frames) = cache_state(ode.kv_cache());
        let ode_post_matches_manual = chk.require(
            &format!("{label}/ode_post_matches_manual"),
            kv_layers_pair_equal(&ode_post_k, &ode_post_v, &post_k, &post_v)
                && ode_post_frames == post_frames,
            json!({
                "cache_equal": kv_layers_pair_equal(&ode_post_k, &ode_post_v, &post_k, &post_v),
                "frames_equal": ode_post_frames == post_frames,
            }),
        );
        let ode_offset_after_report = chk.i64_scalar(
            &format!("{label}/ode_offset_after"),
            ode.offset(),
            offset_after[w],
        );
        let ode_noise_after_report = compare_noise_state(
            chk,
            &format!("{label}/ode_noise_after"),
            ode.noise_cache.as_deref(),
            &w_folder.join("noise_after.npy"),
            noise_after_present[w],
            block,
        );

        windows.push(json!({
            "window": w,
            "offsets": {
                "before": offset_before_report,
                "eval": eval_offset_report,
                "after": offset_after_report,
            },
            "frames": {
                "pre": pre_frames_report,
                "post": post_frames_report,
            },
            "noise": {
                "before": noise_before_report,
                "after": noise_after_report,
            },
            "pre": pre_report,
            "eval0": {
                "x": eval0_x_report,
                "velocity": eval0_velocity_report,
                "cache": eval0_kv_report,
            },
            "eval1": {
                "x": eval1_input_x_report,
                "velocity": eval1_velocity_report,
                "cache": eval1_kv_report,
            },
            "final_x": final_x_report,
            "mel": mel_report,
            "post": post_report,
            "post_vs_eval1_exact": post_exact_report,
            "commit": commit_report,
            "ode_direct": {
                "pre_matches_manual": ode_pre_matches_manual,
                "final_x": ode_final_x_report,
                "mel": ode_mel_report,
                "post_matches_manual": ode_post_matches_manual,
                "offset_after": ode_offset_after_report,
                "noise_after": ode_noise_after_report,
            },
        }));
    }

    let windows_passed = chk.failures.len() == failures_before_windows;

    let failures_before_reset = chk.failures.len();
    let reset_report = run_reset(preset, &preset_dir, chk, manifest_preset, &weights);
    let reset_passed = chk.failures.len() == failures_before_reset;

    let failures_before_regressions = chk.failures.len();
    let regressions_report = run_regressions(
        preset,
        &preset_dir,
        chk,
        &gtm,
        &spks,
        cached_graph,
        no_cache_graph,
    );
    let regressions_passed = chk.failures.len() == failures_before_regressions;

    json!({
        "preset": stem,
        "chunk_size": chunk,
        "block_size": block,
        "cond_frames": frames,
        "caps": caps_report,
        "manifest_windows": manifest_windows,
        "gtm": gtm_report,
        "windows": windows,
        "windows_passed": windows_passed,
        "reset_passed": reset_passed,
        "regressions_passed": regressions_passed,
        "reset": reset_report,
        "regressions": regressions_report,
    })
}

fn run_reset(
    preset: DitPreset,
    preset_dir: &Path,
    chk: &mut Checker,
    manifest_preset: &Value,
    weights: &GtmWeights,
) -> Value {
    let (stem, cached_graph, _) = preset_files(preset);
    let frames = preset.cond_frames();
    let chunk = preset.chunk_size();
    let block = preset.block_size();
    let reset_dir = preset_dir.join("reset");
    let reset_ref = reset_dir.join("reference");
    let meta_dir = reset_ref.join("meta");
    let prefix_dir = reset_dir.join("prefix");
    let prefix_ref = reset_ref.join("prefix");
    let scenario = &manifest_preset["reset_scenario"];
    let prefix_windows = scenario["prefix_windows"].as_u64().expect("prefix windows") as usize;
    let boundary_steps = 3usize;

    let reset_spks = load_f32_checked(
        chk,
        &format!("{stem}/reset_spk"),
        &reset_dir.join("spk.npy"),
        &[1, BN_DIM],
    );
    let reset_gtm = weights.infer(&reset_spks).expect("project reset GTM");
    let reset_gtm_report = json!({
        "k": chk.tensor_path(
            &format!("{stem}/reset_gtm_k"),
            &reset_gtm.k,
            &[1, GTM_SLOTS, GTM_DIM],
            &reset_dir.join("gtm_k.npy"),
            GTM_TOL,
        ),
        "v": chk.tensor_path(
            &format!("{stem}/reset_gtm_v"),
            &reset_gtm.v,
            &[1, GTM_SLOTS, GTM_DIM],
            &reset_dir.join("gtm_v.npy"),
            GTM_TOL,
        ),
        "kind": scenario["kind"],
    });

    let prefix_offset_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_prefix_offset_meta"),
        &meta_dir.join("prefix_offset.npy"),
        &[1],
    );
    let start_offset_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_start_offset_meta"),
        &meta_dir.join("start_offset.npy"),
        &[1],
    );
    let offset_before_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_offset_before_meta"),
        &meta_dir.join("offset_before.npy"),
        &[boundary_steps],
    );
    let offset_used_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_offset_used_meta"),
        &meta_dir.join("offset_used.npy"),
        &[boundary_steps],
    );
    let offset_after_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_offset_after_meta"),
        &meta_dir.join("offset_after.npy"),
        &[boundary_steps],
    );
    let state_before_frames_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_state_before_frames_meta"),
        &meta_dir.join("state_before_frames.npy"),
        &[boundary_steps, KV_DEPTH],
    );
    let snapshot_frames_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_snapshot_frames_meta"),
        &meta_dir.join("snapshot_frames.npy"),
        &[boundary_steps, KV_DEPTH],
    );
    let post_frames_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_post_frames_meta"),
        &meta_dir.join("post_frames.npy"),
        &[boundary_steps, KV_DEPTH],
    );
    let noise_before_present_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_noise_before_present_meta"),
        &meta_dir.join("noise_before_present.npy"),
        &[boundary_steps],
    );
    let noise_after_present_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_noise_after_present_meta"),
        &meta_dir.join("noise_after_present.npy"),
        &[boundary_steps],
    );
    let caps_meta = load_i64_checked(
        chk,
        &format!("{stem}/reset_caps_meta"),
        &meta_dir.join("caps.npy"),
        &[KV_DEPTH],
    );
    let caps_actual: Vec<i64> = caps(preset).iter().map(|&value| value as i64).collect();
    let caps_report = chk.i64_slice(
        &format!("{stem}/reset_caps"),
        &caps_actual,
        &caps_meta,
        &[KV_DEPTH],
    );

    let mut ode = DitOde::load_cached_with_environment(
        &graph_path(cached_graph),
        preset,
        &reset_gtm.k,
        &reset_gtm.v,
        environment(),
    )
    .expect("load reset DitOde");

    let prefix_cond_shape = vec![frames, BN_DIM];
    for w in 0..prefix_windows {
        let cond = load_f32_checked(
            chk,
            &format!("{stem}/reset/prefix_cond_{w:04}"),
            &prefix_dir.join(format!("cond_{w:04}.npy")),
            &prefix_cond_shape,
        );
        let noise = load_f32_checked(
            chk,
            &format!("{stem}/reset/prefix_noise_{w:04}"),
            &prefix_dir.join(format!("noise_{w:04}.npy")),
            &[frames, 80],
        );
        let result = ode.step(&cond, &noise, &reset_spks);
        chk.require(
            &format!("{stem}/reset/prefix_step_{w}"),
            result.is_ok(),
            json!({"error": result.err().map(|err| format!("{err:?}"))}),
        );
    }

    let prefix_offset_meta_value = prefix_offset_meta.first().copied().unwrap_or(-1);
    let prefix_offset_report = chk.i64_scalar(
        &format!("{stem}/reset_prefix_offset"),
        ode.offset(),
        prefix_offset_meta_value,
    );
    let prefix_offset_file_report = chk.i64_path(
        &format!("{stem}/reset_prefix_offset_file"),
        &[ode.offset()],
        &prefix_ref.join("offset.npy"),
    );
    let prefix_frames_file = load_i64_checked(
        chk,
        &format!("{stem}/reset_prefix_frames_file"),
        &prefix_ref.join("frames.npy"),
        &[KV_DEPTH],
    );
    let (prefix_k, prefix_v, prefix_frames) = cache_state(ode.kv_cache());
    let prefix_frames_report = chk.i64_slice(
        &format!("{stem}/reset_prefix_frames"),
        &frames_vec_i64(&prefix_frames),
        &prefix_frames_file,
        &[KV_DEPTH],
    );
    let prefix_post_report = compare_kv_bundle(
        chk,
        &format!("{stem}/reset_prefix_post"),
        &prefix_ref,
        "post",
        &prefix_k,
        &prefix_v,
        &prefix_frames,
        CROSS_TOL,
    );
    let prefix_noise = ode.noise_cache.clone();
    let prefix_noise_present = chk.require(
        &format!("{stem}/reset_prefix_noise_present"),
        prefix_noise.is_some(),
        json!({"present": prefix_noise.is_some()}),
    );
    let prefix_noise_report = match prefix_noise.as_deref() {
        Some(values) => chk.tensor_path(
            &format!("{stem}/reset_prefix_noise_after"),
            values,
            &[block, 80],
            &prefix_ref.join("noise_after.npy"),
            EXACT_TOL,
        ),
        None => Value::Null,
    };

    let start_offset = start_offset_meta.first().copied().unwrap_or(-1);
    let chunk_i64 = chunk as i64;
    let prefix_offset_before_seed = ode.offset();
    let seed_divisible = prefix_offset_before_seed <= start_offset
        && (start_offset - prefix_offset_before_seed) % chunk_i64 == 0;
    let seed_plan_report = chk.require(
        &format!("{stem}/reset_seed_plan"),
        seed_divisible,
        json!({
            "prefix_offset": prefix_offset_before_seed,
            "start_offset": start_offset,
            "chunk_size": chunk_i64,
        }),
    );
    if seed_divisible {
        while ode.cache.offset() < start_offset {
            ode.cache.advance_offset();
        }
    }
    let seeded_offset_report = chk.i64_scalar(
        &format!("{stem}/reset_seeded_offset"),
        ode.offset(),
        start_offset,
    );
    let seeded_cache = ode.cache.clone();
    let seeded_noise = ode.noise_cache.clone();

    let mut manual_session =
        DitSession::load_cached_with_environment(&graph_path(cached_graph), environment())
            .expect("load reset manual session");
    let mut manual_cache = seeded_cache;
    let mut manual_noise = seeded_noise;
    let mut steps = Vec::with_capacity(boundary_steps);
    let mut actual_offsets_before = Vec::new();
    let mut actual_offsets_used = Vec::new();
    let mut actual_offsets_after = Vec::new();

    for j in 0..boundary_steps {
        let label = format!("{stem}/reset/step_{j}");
        let folder = reset_ref.join(format!("step_{j}"));
        let cond = load_f32_checked(
            chk,
            &format!("{label}/cond"),
            &reset_dir.join(format!("boundary_cond_{j:04}.npy")),
            &prefix_cond_shape,
        );
        let window_noise = load_f32_checked(
            chk,
            &format!("{label}/noise_input"),
            &reset_dir.join(format!("boundary_noise_{j:04}.npy")),
            &[frames, 80],
        );

        let (state_before_k, state_before_v, state_before_frames) = cache_state(&manual_cache);
        let manual_state_before = json!({
            "offset": manual_cache.offset(),
            "frames": frames_i64(&state_before_frames),
            "k": state_before_k.clone(),
            "v": state_before_v.clone(),
        });
        let manual_offset_before = manual_cache.offset();
        let manual_noise_before = manual_noise.clone();
        actual_offsets_before.push(manual_offset_before);
        let offset_before_report = chk.i64_scalar(
            &format!("{label}/offset_before"),
            manual_offset_before,
            offset_before_meta[j],
        );
        let state_before_frames_report = chk.i64_slice(
            &format!("{label}/state_before_frames"),
            &frames_i64(&state_before_frames),
            &state_before_frames_meta[j * KV_DEPTH..(j + 1) * KV_DEPTH],
            &[KV_DEPTH],
        );
        let state_before_report = compare_kv_bundle(
            chk,
            &format!("{label}/state_before"),
            &folder,
            "state_before",
            &state_before_k,
            &state_before_v,
            &state_before_frames,
            CROSS_TOL,
        );
        let noise_before_report = compare_noise_state(
            chk,
            &format!("{label}/noise_before"),
            manual_noise.as_deref(),
            &folder.join("noise_before.npy"),
            noise_before_present_meta[j],
            block,
        );

        let mut x = window_noise.clone();
        if let Some(cache) = &manual_noise {
            x[..block * 80].copy_from_slice(cache);
        }
        let next_noise = x[x.len() - block * 80..].to_vec();
        let noise_after_report = chk.tensor_path(
            &format!("{label}/noise_after"),
            &next_noise,
            &[block, 80],
            &folder.join("noise_after.npy"),
            EXACT_TOL,
        );
        manual_noise = Some(next_noise.clone());

        let step = manual_cache.begin_step();
        let snapshot = step.snapshot().clone();
        let (pre_k, pre_v, pre_frames) = snapshot_state(&snapshot);
        let snapshot_frames_report = chk.i64_slice(
            &format!("{label}/snapshot_frames"),
            &frames_i64(&pre_frames),
            &snapshot_frames_meta[j * KV_DEPTH..(j + 1) * KV_DEPTH],
            &[KV_DEPTH],
        );
        let offset_used_report = chk.i64_slice(
            &format!("{label}/offset_used"),
            &[snapshot.offset(), snapshot.offset()],
            &[offset_used_meta[j], offset_used_meta[j]],
            &[2],
        );
        actual_offsets_used.push(snapshot.offset());
        let pre_report = compare_kv_bundle(
            chk,
            &format!("{label}/pre"),
            &folder,
            "pre",
            &pre_k,
            &pre_v,
            &pre_frames,
            CROSS_TOL,
        );

        let eval0_x_report = chk.tensor_path(
            &format!("{label}/e0_x"),
            &x,
            &[1, frames, 80],
            &folder.join("e0_x.npy"),
            CROSS_TOL,
        );
        let eval0 = manual_session
            .infer_cached(
                preset.ms(),
                &x,
                1.0,
                0.5,
                &cond,
                &reset_spks,
                &reset_gtm.k,
                &reset_gtm.v,
                &snapshot,
            )
            .expect("reset first evaluation");
        let eval0_velocity_report = chk.tensor_path(
            &format!("{label}/e0_velocity"),
            &eval0.velocity,
            &[1, frames, 80],
            &folder.join("e0_velocity.npy"),
            CROSS_TOL,
        );
        let eval0_kv_report = compare_kv_bundle(
            chk,
            &format!("{label}/e0"),
            &folder,
            "e0",
            &eval0.cache.k,
            &eval0.cache.v,
            &eval0.cache.frames,
            CROSS_TOL,
        );
        for (value, delta) in x.iter_mut().zip(&eval0.velocity) {
            *value -= 0.5 * delta;
        }

        let eval1_x_report = chk.tensor_path(
            &format!("{label}/e1_x"),
            &x,
            &[1, frames, 80],
            &folder.join("e1_x.npy"),
            CROSS_TOL,
        );
        let eval1 = manual_session
            .infer_cached(
                preset.ms(),
                &x,
                0.5,
                0.0,
                &cond,
                &reset_spks,
                &reset_gtm.k,
                &reset_gtm.v,
                &snapshot,
            )
            .expect("reset second evaluation");
        let eval1_velocity_report = chk.tensor_path(
            &format!("{label}/e1_velocity"),
            &eval1.velocity,
            &[1, frames, 80],
            &folder.join("e1_velocity.npy"),
            CROSS_TOL,
        );
        let eval1_kv_report = compare_kv_bundle(
            chk,
            &format!("{label}/e1"),
            &folder,
            "e1",
            &eval1.cache.k,
            &eval1.cache.v,
            &eval1.cache.frames,
            CROSS_TOL,
        );
        for (value, delta) in x.iter_mut().zip(&eval1.velocity) {
            *value -= 0.5 * delta;
        }
        let final_x_report = chk.tensor_path(
            &format!("{label}/final_x"),
            &x,
            &[1, frames, 80],
            &folder.join("final_x.npy"),
            CROSS_TOL,
        );
        let mel = final_x_to_mel(&x, chunk);
        let mel_report = chk.tensor_path(
            &format!("{label}/mel"),
            &mel,
            &[1, 80, chunk],
            &folder.join("mel.npy"),
            CROSS_TOL,
        );

        let eval1_post = eval1.cache.clone();
        let commit_result = manual_cache.commit_ode_step(step, &[eval0.cache, eval1.cache]);
        let commit_report = chk.require(
            &format!("{label}/commit"),
            commit_result.is_ok(),
            json!({"error": commit_result.err().map(|err| format!("{err:?}"))}),
        );
        let (post_k, post_v, post_frames) = cache_state(&manual_cache);
        let post_frames_report = chk.i64_slice(
            &format!("{label}/post_frames"),
            &frames_i64(&post_frames),
            &post_frames_meta[j * KV_DEPTH..(j + 1) * KV_DEPTH],
            &[KV_DEPTH],
        );
        let post_report = compare_kv_bundle(
            chk,
            &format!("{label}/post"),
            &folder,
            "post",
            &post_k,
            &post_v,
            &post_frames,
            CROSS_TOL,
        );
        let post_exact_report = compare_post_against_eval_exact(
            chk,
            &format!("{label}/post_vs_eval1"),
            &post_k,
            &post_v,
            &eval1_post,
        );
        manual_cache.advance_offset();
        actual_offsets_after.push(manual_cache.offset());
        let offset_after_report = chk.i64_scalar(
            &format!("{label}/offset_after"),
            manual_cache.offset(),
            offset_after_meta[j],
        );

        // Actual DitOde orchestration at the same seeded boundary step.
        let (ode_pre_k, ode_pre_v, ode_pre_frames) = cache_state(ode.kv_cache());
        let ode_noise_before = ode.noise_cache.clone();
        let ode_pre_matches_manual = chk.require(
            &format!("{label}/ode_pre_matches_manual"),
            kv_layers_pair_equal(&ode_pre_k, &ode_pre_v, &state_before_k, &state_before_v)
                && ode_pre_frames == state_before_frames
                && ode.offset() == manual_offset_before
                && ode_noise_before == manual_noise_before,
            json!({
                "state_before_equal": kv_layers_pair_equal(
                    &ode_pre_k, &ode_pre_v, &state_before_k, &state_before_v
                ),
                "frames_equal": ode_pre_frames == state_before_frames,
                "offset": ode.offset(),
                "expected_offset": manual_offset_before,
                "noise_equal": ode_noise_before == manual_noise_before,
                "manual_state_before_frames": manual_state_before["frames"],
            }),
        );
        let ode_result = ode.step(&cond, &window_noise, &reset_spks);
        let ode_x = match ode_result {
            Ok(result) => result,
            Err(err) => {
                chk.fail(&format!("{label}/ode_step"), format!("{err:?}"));
                Vec::new()
            }
        };
        let ode_final_x_report = chk.tensor_path(
            &format!("{label}/ode_final_x"),
            &ode_x,
            &[1, frames, 80],
            &folder.join("final_x.npy"),
            CROSS_TOL,
        );
        let ode_mel = final_x_to_mel(&ode_x, chunk);
        let ode_mel_report = chk.tensor_path(
            &format!("{label}/ode_mel"),
            &ode_mel,
            &[1, 80, chunk],
            &folder.join("mel.npy"),
            CROSS_TOL,
        );
        let (ode_post_k, ode_post_v, ode_post_frames) = cache_state(ode.kv_cache());
        let ode_post_matches_manual = chk.require(
            &format!("{label}/ode_post_matches_manual"),
            kv_layers_pair_equal(&ode_post_k, &ode_post_v, &post_k, &post_v)
                && ode_post_frames == post_frames,
            json!({
                "cache_equal": kv_layers_pair_equal(
                    &ode_post_k, &ode_post_v, &post_k, &post_v
                ),
                "frames_equal": ode_post_frames == post_frames,
            }),
        );
        let ode_offset_after_report = chk.i64_scalar(
            &format!("{label}/ode_offset_after"),
            ode.offset(),
            offset_after_meta[j],
        );
        let ode_noise_after_report = compare_noise_state(
            chk,
            &format!("{label}/ode_noise_after"),
            ode.noise_cache.as_deref(),
            &folder.join("noise_after.npy"),
            noise_after_present_meta[j],
            block,
        );

        steps.push(json!({
            "step": j,
            "offsets": {
                "before": offset_before_report,
                "used": offset_used_report,
                "after": offset_after_report,
            },
            "state_before": state_before_report,
            "state_before_frames": state_before_frames_report,
            "snapshot_frames": snapshot_frames_report,
            "noise": {
                "before": noise_before_report,
                "after": noise_after_report,
            },
            "pre": pre_report,
            "eval0": {
                "x": eval0_x_report,
                "velocity": eval0_velocity_report,
                "cache": eval0_kv_report,
            },
            "eval1": {
                "x": eval1_x_report,
                "velocity": eval1_velocity_report,
                "cache": eval1_kv_report,
            },
            "final_x": final_x_report,
            "mel": mel_report,
            "post": post_report,
            "post_vs_eval1_exact": post_exact_report,
            "post_frames": post_frames_report,
            "commit": commit_report,
            "ode_direct": {
                "pre_matches_manual": ode_pre_matches_manual,
                "final_x": ode_final_x_report,
                "mel": ode_mel_report,
                "post_matches_manual": ode_post_matches_manual,
                "offset_after": ode_offset_after_report,
                "noise_after": ode_noise_after_report,
            },
        }));
    }

    let offsets_before_report = chk.i64_slice(
        &format!("{stem}/reset_actual_offsets_before"),
        &actual_offsets_before,
        &offset_before_meta,
        &[boundary_steps],
    );
    let offsets_used_report = chk.i64_slice(
        &format!("{stem}/reset_actual_offsets_used"),
        &actual_offsets_used,
        &offset_used_meta,
        &[boundary_steps],
    );
    let offsets_after_report = chk.i64_slice(
        &format!("{stem}/reset_actual_offsets_after"),
        &actual_offsets_after,
        &offset_after_meta,
        &[boundary_steps],
    );
    let reset_step_index = scenario["reset_step_index"].as_u64().unwrap_or(2) as usize;
    let reset_snapshot_frames = (0..KV_DEPTH)
        .map(|layer| {
            snapshot_frames_meta
                .get(reset_step_index * KV_DEPTH + layer)
                .copied()
                .unwrap_or(-1)
        })
        .collect::<Vec<_>>();
    let expected_zero = vec![0i64; KV_DEPTH];
    let reset_clears_snapshot = chk.i64_slice(
        &format!("{stem}/reset_clears_snapshot"),
        &reset_snapshot_frames,
        &expected_zero,
        &[KV_DEPTH],
    );
    let reset_step_post_frames = (0..KV_DEPTH)
        .map(|layer| {
            post_frames_meta
                .get(reset_step_index * KV_DEPTH + layer)
                .copied()
                .unwrap_or(-1)
        })
        .collect::<Vec<_>>();
    let expected_rebuild = vec![chunk as i64; KV_DEPTH];
    let reset_rebuild_report = chk.i64_slice(
        &format!("{stem}/reset_rebuild_frames"),
        &reset_step_post_frames,
        &expected_rebuild,
        &[KV_DEPTH],
    );
    let reset_state_before_frames = (0..KV_DEPTH)
        .map(|layer| {
            state_before_frames_meta
                .get(reset_step_index * KV_DEPTH + layer)
                .copied()
                .unwrap_or(-1)
        })
        .collect::<Vec<_>>();
    let reset_state_before_is_saturated = chk.i64_slice(
        &format!("{stem}/reset_state_before_saturated"),
        &reset_state_before_frames,
        &caps_meta,
        &[KV_DEPTH],
    );
    let noise_survives_reset = chk.require(
        &format!("{stem}/reset_noise_survives"),
        noise_before_present_meta
            .get(reset_step_index)
            .copied()
            .unwrap_or(0)
            == 1
            && noise_after_present_meta
                .get(reset_step_index)
                .copied()
                .unwrap_or(0)
                == 1,
        json!({
            "noise_before_present": noise_before_present_meta.get(reset_step_index),
            "noise_after_present": noise_after_present_meta.get(reset_step_index),
        }),
    );

    json!({
        "kind": scenario["kind"],
        "prefix_windows": prefix_windows,
        "prefix_offset": prefix_offset_report,
        "prefix_offset_file": prefix_offset_file_report,
        "prefix_frames": prefix_frames_report,
        "prefix_post": prefix_post_report,
        "prefix_noise_present": prefix_noise_present,
        "prefix_noise_after": prefix_noise_report,
        "seed_plan": seed_plan_report,
        "seeded_offset": seeded_offset_report,
        "gtm": reset_gtm_report,
        "caps": caps_report,
        "steps": steps,
        "actual_offsets_before": offsets_before_report,
        "actual_offsets_used": offsets_used_report,
        "actual_offsets_after": offsets_after_report,
        "reset_clears_snapshot": reset_clears_snapshot,
        "reset_rebuild_frames": reset_rebuild_report,
        "reset_state_before_saturated": reset_state_before_is_saturated,
        "noise_survives_reset": noise_survives_reset,
    })
}

fn read_bin_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{} is not f32", path.display());
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn load_bin_f32(chk: &mut Checker, label: &str, path: &Path, expected_len: usize) -> Vec<f32> {
    if !path.is_file() {
        chk.fail(label, format!("missing fixture {}", path.display()));
        return vec![0.0; expected_len];
    }
    let values = read_bin_f32(path);
    chk.require(
        &format!("{label}_len"),
        values.len() == expected_len,
        json!({
            "path": path.display().to_string(),
            "len": values.len(),
            "expected_len": expected_len,
        }),
    );
    values
}

fn float_slices_bitwise_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

struct OdeState {
    offset: i64,
    revision: u64,
    k: [Vec<f32>; KV_DEPTH],
    v: [Vec<f32>; KV_DEPTH],
    frames: [usize; KV_DEPTH],
    noise: Option<Vec<f32>>,
}

fn capture_ode_state(ode: &DitOde) -> OdeState {
    let (k, v, frames) = cache_state(ode.kv_cache());
    OdeState {
        offset: ode.offset(),
        revision: ode.kv_cache().revision(),
        k,
        v,
        frames,
        noise: ode.noise_cache.clone(),
    }
}

fn ode_states_bitwise_equal(a: &OdeState, b: &OdeState) -> bool {
    a.offset == b.offset
        && a.revision == b.revision
        && a.frames == b.frames
        && kv_layers_pair_equal(&a.k, &a.v, &b.k, &b.v)
        && match (&a.noise, &b.noise) {
            (Some(left), Some(right)) => float_slices_bitwise_equal(left, right),
            (None, None) => true,
            _ => false,
        }
}

fn ode_state_summary(state: &OdeState) -> Value {
    json!({
        "offset": state.offset,
        "revision": state.revision,
        "frames": frames_vec_i64(&state.frames),
        "noise_present": state.noise.is_some(),
    })
}

fn run_regressions(
    preset: DitPreset,
    preset_dir: &Path,
    chk: &mut Checker,
    gtm: &GtmKv,
    spks: &[f32],
    cached_graph: &str,
    no_cache_graph: &str,
) -> Value {
    let (stem, _, _) = preset_files(preset);
    let frames = preset.cond_frames();
    let chunk = preset.chunk_size();
    let block = preset.block_size();
    let x_shape = vec![1, frames, 80];
    let cond_shape = vec![frames, BN_DIM];
    let noise_shape = vec![frames, 80];

    let cond0 = load_f32_checked(
        chk,
        &format!("{stem}/reg/cond0"),
        &preset_dir.join("inputs/cond_0000.npy"),
        &cond_shape,
    );
    let noise0 = load_f32_checked(
        chk,
        &format!("{stem}/reg/noise0"),
        &preset_dir.join("inputs/noise_0000.npy"),
        &noise_shape,
    );
    let cond1 = load_f32_checked(
        chk,
        &format!("{stem}/reg/cond1"),
        &preset_dir.join("inputs/cond_0001.npy"),
        &cond_shape,
    );
    let noise1 = load_f32_checked(
        chk,
        &format!("{stem}/reg/noise1"),
        &preset_dir.join("inputs/noise_0001.npy"),
        &noise_shape,
    );

    // 1. Legacy no-cache path: direct DitSession velocity fixture.
    let x_bin_path = graph_path(&format!("dit_{stem}_x.bin"));
    let cond_bin_path = graph_path(&format!("dit_{stem}_cond.bin"));
    let spks_bin_path = graph_path(&format!("dit_{stem}_spks.bin"));
    let velocity_bin_path = graph_path(&format!("dit_{stem}_velocity.bin"));
    let x_bin = load_bin_f32(
        chk,
        &format!("{stem}/reg/nocache_x"),
        &x_bin_path,
        frames * 80,
    );
    let cond_bin = load_bin_f32(
        chk,
        &format!("{stem}/reg/nocache_cond"),
        &cond_bin_path,
        frames * BN_DIM,
    );
    let spks_bin = load_bin_f32(
        chk,
        &format!("{stem}/reg/nocache_spks"),
        &spks_bin_path,
        BN_DIM,
    );
    let velocity_bin = load_bin_f32(
        chk,
        &format!("{stem}/reg/nocache_velocity"),
        &velocity_bin_path,
        frames * 80,
    );
    let mut no_cache_session =
        DitSession::load_with_environment(&graph_path(no_cache_graph), environment())
            .expect("load no-cache DiT session");
    let no_cache_velocity = no_cache_session
        .infer(preset.ms(), &x_bin, 1.0, 0.0, &cond_bin, &spks_bin, 0)
        .expect("no-cache DiT velocity");
    let no_cache_velocity_report = chk.tensor_slices(
        &format!("{stem}/reg/no_cache_dit_fixture_velocity"),
        &no_cache_velocity,
        &x_shape,
        &velocity_bin,
        &x_shape,
        NO_CACHE_TOL,
    );

    // 2. Legacy no-cache ODE path: cache stays empty, offset/noise still advance.
    let mut no_cache_ode =
        DitOde::load_with_environment(&graph_path(no_cache_graph), preset, environment())
            .expect("load no-cache DitOde");
    let no_cache_initial = chk.require(
        &format!("{stem}/reg/no_cache_initial"),
        !no_cache_ode.uses_kv_cache()
            && no_cache_ode.offset() == 0
            && !no_cache_ode.has_noise_cache()
            && (0..KV_DEPTH).all(|layer| {
                let cache = no_cache_ode.kv_cache().layer(layer);
                cache.frames() == 0 && cache.k().is_empty() && cache.v().is_empty()
            }),
        json!({
            "uses_kv_cache": no_cache_ode.uses_kv_cache(),
            "offset": no_cache_ode.offset(),
            "noise_present": no_cache_ode.has_noise_cache(),
        }),
    );
    let no_cache_result = match no_cache_ode.step(&cond0, &noise0, spks) {
        Ok(result) => result,
        Err(error) => {
            chk.fail(&format!("{stem}/reg/no_cache_step"), format!("{error:?}"));
            Vec::new()
        }
    };
    let no_cache_finite = no_cache_result.len() == frames * 80
        && no_cache_result.iter().all(|value| value.is_finite());
    let no_cache_offset = chk.i64_scalar(
        &format!("{stem}/reg/no_cache_offset_after"),
        no_cache_ode.offset(),
        chunk as i64,
    );
    let no_cache_cache_empty = chk.require(
        &format!("{stem}/reg/no_cache_cache_stays_empty"),
        (0..KV_DEPTH).all(|layer| {
            let cache = no_cache_ode.kv_cache().layer(layer);
            cache.frames() == 0 && cache.k().is_empty() && cache.v().is_empty()
        }),
        json!({
            "frames": frames_vec_i64(&[0, 1, 2, 3].map(|l| no_cache_ode.kv_cache().layer(l).frames())),
        }),
    );
    let no_cache_noise_report = match no_cache_ode.noise_cache.as_deref() {
        Some(values) => chk.tensor_path(
            &format!("{stem}/reg/no_cache_noise_after"),
            values,
            &[block, 80],
            &preset_dir.join("reference/w0000/noise_after.npy"),
            EXACT_TOL,
        ),
        None => {
            chk.fail(
                &format!("{stem}/reg/no_cache_noise_after"),
                "noise cache was not populated".to_string(),
            );
            Value::Null
        }
    };

    // 3. Independent cached sessions and cached/no-cache isolation.
    let mut cached_a = DitOde::load_cached_with_environment(
        &graph_path(cached_graph),
        preset,
        &gtm.k,
        &gtm.v,
        environment(),
    )
    .expect("load cached ODE A");
    let mut cached_b = DitOde::load_cached_with_environment(
        &graph_path(cached_graph),
        preset,
        &gtm.k,
        &gtm.v,
        environment(),
    )
    .expect("load cached ODE B");
    let out_a = match cached_a.step(&cond0, &noise0, spks) {
        Ok(result) => result,
        Err(error) => {
            chk.fail(&format!("{stem}/reg/isolated_step_a"), format!("{error:?}"));
            Vec::new()
        }
    };
    let b_was_cold = cached_b.offset() == 0
        && cached_b.kv_cache().revision() == 0
        && !cached_b.has_noise_cache()
        && (0..KV_DEPTH).all(|layer| {
            let cache = cached_b.kv_cache().layer(layer);
            cache.frames() == 0 && cache.k().is_empty() && cache.v().is_empty()
        });
    let a_before_b = capture_ode_state(&cached_a);
    let out_b = match cached_b.step(&cond0, &noise0, spks) {
        Ok(result) => result,
        Err(error) => {
            chk.fail(&format!("{stem}/reg/isolated_step_b"), format!("{error:?}"));
            Vec::new()
        }
    };
    let a_after_b = capture_ode_state(&cached_a);
    let b_after_b = capture_ode_state(&cached_b);
    let independent_report = chk.require(
        &format!("{stem}/reg/independent_cached_sessions"),
        b_was_cold
            && float_slices_bitwise_equal(&out_a, &out_b)
            && ode_states_bitwise_equal(&a_before_b, &a_after_b)
            && ode_states_bitwise_equal(&a_before_b, &b_after_b),
        json!({
            "b_was_cold": b_was_cold,
            "outputs_bitwise_equal": float_slices_bitwise_equal(&out_a, &out_b),
            "a_unchanged_by_b": ode_states_bitwise_equal(&a_before_b, &a_after_b),
            "states_equal_after_one_step": ode_states_bitwise_equal(&a_before_b, &b_after_b),
            "state": ode_state_summary(&b_after_b),
        }),
    );

    let a_before_no_cache = capture_ode_state(&cached_a);
    let second_no_cache = no_cache_ode.step(&cond1, &noise1, spks);
    let mut a_unchanged =
        ode_states_bitwise_equal(&a_before_no_cache, &capture_ode_state(&cached_a));
    let mut no_cache_clean = second_no_cache.is_ok()
        && !no_cache_ode.uses_kv_cache()
        && (0..KV_DEPTH).all(|layer| {
            let cache = no_cache_ode.kv_cache().layer(layer);
            cache.frames() == 0 && cache.k().is_empty() && cache.v().is_empty()
        });
    if let Err(error) = &second_no_cache {
        chk.fail(
            &format!("{stem}/reg/no_cache_second_step"),
            format!("{error:?}"),
        );
    }
    let fixture_result =
        no_cache_session.infer(preset.ms(), &x_bin, 1.0, 0.0, &cond_bin, &spks_bin, 0);
    match fixture_result {
        Ok(velocity) => {
            a_unchanged &=
                ode_states_bitwise_equal(&a_before_no_cache, &capture_ode_state(&cached_a));
            let error = velocity
                .iter()
                .zip(&no_cache_velocity)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            no_cache_clean &= error == 0.0;
            if error != 0.0 {
                chk.fail(
                    &format!("{stem}/reg/no_cache_repeat_determinism"),
                    format!("repeat max_abs {error:.6e} != 0"),
                );
            }
        }
        Err(error) => chk.fail(
            &format!("{stem}/reg/no_cache_repeat_infer"),
            format!("{error:?}"),
        ),
    }
    let cross_mode_report = chk.require(
        &format!("{stem}/reg/cached_and_no_cache_isolated"),
        a_unchanged && no_cache_clean,
        json!({
            "cached_unchanged_by_no_cache": a_unchanged,
            "no_cache_path_clean": no_cache_clean,
            "cached_state_offset": cached_a.offset(),
            "no_cache_offset": no_cache_ode.offset(),
        }),
    );

    let b_before_reset = capture_ode_state(&cached_b);
    cached_a.reset();
    let reset_isolated = cached_a.offset() == 0
        && !cached_a.has_noise_cache()
        && (0..KV_DEPTH).all(|layer| {
            let cache = cached_a.kv_cache().layer(layer);
            cache.frames() == 0 && cache.k().is_empty() && cache.v().is_empty()
        })
        && ode_states_bitwise_equal(&b_before_reset, &capture_ode_state(&cached_b));
    let reset_isolation_report = chk.require(
        &format!("{stem}/reg/reset_does_not_touch_other_session"),
        reset_isolated,
        json!({
            "reset_isolated": reset_isolated,
            "other_state": ode_state_summary(&capture_ode_state(&cached_b)),
        }),
    );

    // 4. Stale snapshots are rejected (including a content-preserving reset),
    // while the valid control still commits.
    let cold_frames = chunk;
    let cold_layer_len = KV_HEADS * cold_frames * KV_DIM_HEAD;
    let cold_post = PostStepKv::from_layers(
        vec![vec![0.0_f32; cold_layer_len]; KV_DEPTH],
        vec![vec![0.0_f32; cold_layer_len]; KV_DEPTH],
    )
    .expect("valid cold post-step cache");

    let mut stale_cache = KvCache::new(preset);
    let stale_step = stale_cache.begin_step();
    stale_cache.reset();
    let stale_after_reset = matches!(
        stale_cache.commit_final_post_step(stale_step, &cold_post),
        Err(CacheError::StaleSnapshot)
    );

    let mut stale_cache = KvCache::new(preset);
    let stale_step = stale_cache.begin_step();
    stale_cache.advance_offset();
    let stale_after_advance = matches!(
        stale_cache.commit_final_post_step(stale_step, &cold_post),
        Err(CacheError::StaleSnapshot)
    );

    let mut valid_cache = KvCache::new(preset);
    let valid_step = valid_cache.begin_step();
    let valid_commit = valid_cache.commit_final_post_step(valid_step, &cold_post);
    let valid_commit_ok = valid_commit.is_ok();
    if let Err(error) = &valid_commit {
        chk.fail(&format!("{stem}/reg/valid_commit"), format!("{error:?}"));
    }
    let stale_report = chk.require(
        &format!("{stem}/reg/stale_snapshot_rejected"),
        stale_after_reset && stale_after_advance && valid_commit_ok,
        json!({
            "stale_after_content_preserving_reset": stale_after_reset,
            "stale_after_advance_offset": stale_after_advance,
            "valid_commit_ok": valid_commit_ok,
            "valid_offset": valid_cache.offset(),
            "valid_frames": frames_vec_i64(&[0, 1, 2, 3].map(|l| valid_cache.layer(l).frames())),
        }),
    );

    // 5. Failed inference is atomic: malformed input validation and a failure
    // after noise latch + begin_step leave cache, offset, revision, and noise
    // untouched.
    let mut warm = DitOde::load_cached_with_environment(
        &graph_path(cached_graph),
        preset,
        &gtm.k,
        &gtm.v,
        environment(),
    )
    .expect("load warm cached ODE");
    if let Err(error) = warm.step(&cond0, &noise0, spks) {
        chk.fail(&format!("{stem}/reg/warm_step"), format!("{error:?}"));
    }
    let warm_before = capture_ode_state(&warm);
    let malformed_cond = warm.step(&cond0[..cond0.len() - 1], &noise0, spks);
    let malformed_noise = warm.step(&cond0, &noise0[..noise0.len() - 1], spks);
    let malformed_spks = warm.step(&cond0, &noise0, &spks[..spks.len() - 1]);
    let warm_after_validation = capture_ode_state(&warm);
    let validation_atomic = malformed_cond.is_err()
        && malformed_noise.is_err()
        && malformed_spks.is_err()
        && ode_states_bitwise_equal(&warm_before, &warm_after_validation);

    // Deliberately pair a 40 ms preset with the 120 ms graph (or vice versa):
    // every shape check passes, then ONNX Runtime fails after begin_step.
    let mismatched_graph = match preset {
        DitPreset::Ms40 => "dit_120ms_cache_v2.onnx",
        DitPreset::Ms120 => "dit_40ms_cache_v2.onnx",
    };
    let mismatched_session =
        DitSession::load_with_environment(&graph_path(mismatched_graph), environment())
            .expect("load mismatched cached graph session");
    let mut failing = DitOde::new(
        mismatched_session,
        preset,
        DitKvMode::Cached {
            gtm_k: gtm.k.clone(),
            gtm_v: gtm.v.clone(),
        },
    );
    failing.cache = warm.kv_cache().clone();
    failing.noise_cache = warm.noise_cache.clone();
    let failing_before = capture_ode_state(&failing);
    let graph_failure = failing.step(&cond0, &noise0, spks);
    let failing_after = capture_ode_state(&failing);
    let graph_atomic =
        graph_failure.is_err() && ode_states_bitwise_equal(&failing_before, &failing_after);
    if let Ok(result) = &graph_failure {
        chk.fail(
            &format!("{stem}/reg/graph_failure_injected"),
            format!("expected failure, got {} finite values", result.len()),
        );
    }
    let atomic_report = chk.require(
        &format!("{stem}/reg/failed_inference_atomic"),
        validation_atomic && graph_atomic,
        json!({
            "validation_atomic": validation_atomic,
            "graph_failure_after_latch_atomic": graph_atomic,
            "state_before": ode_state_summary(&warm_before),
            "state_after_validation_failures": ode_state_summary(&warm_after_validation),
            "graph_failure_state_after": ode_state_summary(&failing_after),
            "malformed_cond_err": malformed_cond.err().map(|e| format!("{e:?}")),
            "malformed_noise_err": malformed_noise.err().map(|e| format!("{e:?}")),
            "malformed_spks_err": malformed_spks.err().map(|e| format!("{e:?}")),
            "graph_failure_err": graph_failure.err().map(|e| format!("{e:?}")),
        }),
    );

    json!({
        "no_cache_dit_fixture_velocity": no_cache_velocity_report,
        "no_cache_ode": {
            "initial": no_cache_initial,
            "result_finite": chk.require(
                &format!("{stem}/reg/no_cache_result_finite"),
                no_cache_finite,
                json!({"len": no_cache_result.len(), "expected_len": frames * 80}),
            ),
            "offset_after": no_cache_offset,
            "cache_stays_empty": no_cache_cache_empty,
            "noise_after": no_cache_noise_report,
        },
        "independent_cached_sessions": independent_report,
        "cached_and_no_cache_isolated": cross_mode_report,
        "reset_does_not_touch_other_session": reset_isolation_report,
        "stale_snapshot_rejected": stale_report,
        "failed_inference_atomic": atomic_report,
    })
}

#[test]
fn b4_rust_sequential_parity() {
    let reference = reference_dir();
    let manifest_path = reference.join("fixture_manifest.json");
    if !manifest_path.is_file() {
        eprintln!(
            "B4 Python reference not found at {}; skipping (run scripts/reference/b4_sequential_parity.py first)",
            reference.display()
        );
        return;
    }
    let manifest_text = std::fs::read_to_string(&manifest_path).expect("read B4 manifest");
    let manifest: Value = serde_json::from_str(&manifest_text).expect("parse B4 manifest");

    let mut chk = Checker::default();
    let upstream_unchanged = manifest["upstream"]["unchanged"].as_bool().unwrap_or(false);
    let assets_verified = manifest["assets_verified"]
        .as_array()
        .map(|items| {
            items.iter().all(|item| {
                item["status"] == "ok"
                    && item["actual_sha256"] == item["expected_sha256"]
                    && item["actual_size"] == item["expected_size"]
            })
        })
        .unwrap_or(false);
    chk.require(
        "reference/upstream_unchanged",
        upstream_unchanged,
        json!({"upstream": manifest["upstream"]}),
    );
    chk.require(
        "reference/assets_verified",
        assets_verified,
        json!({"assets": manifest["assets_verified"]}),
    );

    let mut presets = Map::new();
    for preset in [DitPreset::Ms40, DitPreset::Ms120] {
        let (stem, _, _) = preset_files(preset);
        let failures_before_preset = chk.failures.len();
        let mut report = run_preset(preset, &reference, &mut chk, &manifest);
        let preset_passed = chk.failures.len() == failures_before_preset;
        if let Value::Object(map) = &mut report {
            map.insert("passed".to_string(), json!(preset_passed));
        }
        presets.insert(stem.to_string(), report);
    }

    let mut report = Map::new();
    report.insert(
        "verdict".to_string(),
        json!(if chk.failures.is_empty() {
            "PASS"
        } else {
            "FAIL"
        }),
    );
    report.insert(
        "generated_by".to_string(),
        json!("crates/exvc1-decoder/src/b4_parity_tests.rs"),
    );
    report.insert(
        "reference_dir".to_string(),
        json!(reference.display().to_string()),
    );
    report.insert(
        "python_manifest".to_string(),
        json!({
            "generated_at_utc": manifest["generated_at_utc"],
            "profile": manifest["profile"],
            "profile_note": manifest["profile_note"],
            "settings": manifest["settings"],
            "environment": manifest["environment"],
            "upstream": manifest["upstream"],
            "assets_verified": manifest["assets_verified"],
            "presets": manifest["presets"].as_object().map(|map| {
                map.iter()
                    .map(|(key, value)| {
                        (
                            key.clone(),
                            json!({
                                "windows": value["windows"],
                                "chunk_size": value["chunk_size"],
                                "block_size": value["block_size"],
                                "cond_frames": value["cond_frames"],
                                "caps": value["caps"],
                                "reset_scenario": value["reset_scenario"],
                            }),
                        )
                    })
                    .collect::<Map<_, _>>()
            }),
        }),
    );
    report.insert(
        "rust_execution".to_string(),
        json!({
            "provider": "CPUExecutionProvider (ONNX Runtime default)",
            "tolerances": {
                "cached_graph_sequence_vs_python_runtime": CROSS_TOL,
                "gtm_projection_vs_python_runtime": GTM_TOL,
                "no_cache_dit_fixture_velocity": NO_CACHE_TOL,
                "structural_metadata_offsets_frames_noise_post_equals_eval1": EXACT_TOL,
            },
            "bitwise_required_for": ["structural_metadata", "offsets", "frames", "noise_cache", "post_vs_eval1", "reset_snapshot_zero"],
            "platform": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        }),
    );
    report.insert("tests".to_string(), json!(chk.comparisons));
    report.insert("comparisons".to_string(), json!(chk.comparisons));
    report.insert("failures".to_string(), json!(chk.failures));
    report.insert("presets".to_string(), Value::Object(presets));

    let report = Value::Object(report);
    let out_path = report_path();
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("create B4 report directory");
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&report).expect("serialize B4 report"),
    )
    .expect("write B4 report");
    println!(
        "B4 sequential parity report written to {} ({} comparisons, {} failures)",
        out_path.display(),
        chk.comparisons,
        chk.failures.len()
    );

    if !chk.failures.is_empty() {
        for failure in chk.failures.iter().take(50) {
            eprintln!("B4 FAIL: {failure}");
        }
        panic!(
            "B4 sequential parity failed with {} failures (see {})",
            chk.failures.len(),
            out_path.display()
        );
    }
}
