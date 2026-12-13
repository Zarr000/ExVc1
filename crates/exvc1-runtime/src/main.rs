use clap::{Parser, Subcommand};
use exvc1_asr::{AsrPreset, AsrSession, AsrState};
use exvc1_core::AssetManifest;
use exvc1_decoder::DitSession;
use exvc1_speaker::EcapaSession;
use exvc1_vocoder::Vocos;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "exvc1", version, about = "ExVc1 native engine")]
struct Cli {
    #[arg(long)]
    assets: Option<PathBuf>,
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Info,
    Verify,
    Benchmark {
        #[arg(long, default_value_t = 100)]
        seconds: u32,
    },
    Convert {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    AsrProbe {
        #[arg(long, value_parser = ["80", "160"])]
        preset: String,
    },
    VocosProbe,
    IstftProbe,
    DitProbe {
        #[arg(long, value_parser = ["40", "120"])]
        preset: String,
    },
    SpeakerProbe,
}

fn root() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|p| p.parent()).map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info => {
            println!("ExVc1 0.1.0");
            println!("Foundation: ASLP-lab MeanVC2");
            println!("Native ASR: ONNX Runtime 80 ms and 160 ms probes available");
            println!("Native ECAPA partition: ONNX Runtime 256-dim speaker embedding");
            println!("Native DiT: 40 ms/120 ms no-cache ONNX components and 40 ms cache graph");
            println!("Native Vocos: reconstructed ConvNeXt/ISTFT with fixture parity");
            println!("Full Rust offline/streaming voice conversion: not yet available");
            println!("Python reference: available");
        }
        Commands::Verify => {
            let project_root = std::env::current_dir()?;
            let manifest_path = cli
                .manifest
                .unwrap_or_else(|| project_root.join("assets/manifest.json"));
            let asset_dir = cli
                .assets
                .unwrap_or_else(|| project_root.join("assets/upstream-models"));
            let manifest = AssetManifest::load(&manifest_path)?;
            match manifest.verify(&asset_dir) {
                Ok(missing) if missing.is_empty() => println!("All verified assets are present."),
                Ok(missing) => {
                    println!("Missing assets:");
                    for path in missing {
                        println!("  {}", path.display());
                    }
                    std::process::exit(2);
                }
                Err(error) => return Err(error.into()),
            }
        }
        Commands::Benchmark { seconds } => {
            if seconds == 0 {
                return Err("benchmark duration must be positive".into());
            }
            let frames = seconds as usize * 16000;
            let start = Instant::now();
            let mut peak = 0.0_f32;
            for i in 0..frames {
                let sample = ((i as f32 / 160.0).sin()) * 0.25;
                peak = peak.max(sample.abs());
            }
            println!("Synthetic audio workload: {seconds}s");
            println!("Peak: {peak:.6}");
            println!("Elapsed: {:.3}s", start.elapsed().as_secs_f64());
        }
        Commands::Convert { .. } => {
            eprintln!("Native voice conversion is not implemented yet.");
            eprintln!("Use scripts/run_python_baseline.py as the verified Python reference.");
            std::process::exit(3);
        }
        Commands::AsrProbe { preset } => {
            // Diagnostic shape/finiteness check only. It is not a stateful parity
            // test: one all-zero window is run from a fresh state.
            let project_root = std::env::current_dir()?;
            let preset_ms = preset.parse::<u32>()?;
            let (asr_preset, window) = match preset_ms {
                80 => (AsrPreset::Ms80, AsrPreset::Ms80.window()),
                160 => (AsrPreset::Ms160, AsrPreset::Ms160.window()),
                other => return Err(format!("unsupported ASR preset {other}").into()),
            };
            let model = project_root
                .join("assets/onnx")
                .join(asr_preset.graph_file());
            let mut session = AsrSession::load(&model, asr_preset)?;
            let mut state = AsrState::new(asr_preset);
            let fbanks = vec![0.0_f32; window * 80];
            let mut bn = Vec::new();
            session.step(&mut state, &fbanks, &mut bn)?;
            let frames = bn.len() / 256;
            println!(
                "ASR ONNX probe: {preset_ms} ms, BN frames={frames}, elements={}, finite={}, offset_after={}",
                bn.len(),
                bn.iter().all(|v| v.is_finite()),
                state.offset()
            );
        }
        Commands::VocosProbe => {
            let project_root = std::env::current_dir()?;
            let mel_bytes = std::fs::read(project_root.join("benchmarks/vocos_mel.bin"))?;
            let mut mel = Vec::with_capacity(mel_bytes.len() / 4);
            for bytes in mel_bytes.chunks_exact(4) {
                mel.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            }
            let vocoder =
                Vocos::load(&project_root.join("assets/upstream-models/vocos.safetensors"))?;
            let rust = vocoder.infer(&mel, 192)?;
            let python_bytes = std::fs::read(project_root.join("benchmarks/vocos_python.bin"))?;
            let mut python = Vec::with_capacity(python_bytes.len() / 4);
            for bytes in python_bytes.chunks_exact(4) {
                python.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            }
            let mut max_error = 0.0_f32;
            let mut square_error = 0.0_f64;
            for (&a, &b) in rust.iter().zip(python.iter()) {
                let error = (a - b).abs();
                max_error = max_error.max(error);
                square_error += (error as f64) * (error as f64);
            }
            exvc1_audio::write_mono_16k(&project_root.join("benchmarks/vocos_rust.wav"), &rust)?;
            println!(
                "Vocos Rust probe: frames={}, python={}, rust={}, max_abs_error={:.6}, rmse={:.6}",
                rust.len(),
                python.len(),
                rust.len(),
                max_error,
                (square_error / rust.len().max(1) as f64).sqrt()
            );
        }
        Commands::IstftProbe => {
            let project_root = std::env::current_dir()?;
            let frames = 192usize;
            let mut real = vec![vec![0.0_f32; frames]; 321];
            let mut imag = vec![vec![0.0_f32; frames]; 321];
            let real_bytes = std::fs::read(project_root.join("benchmarks/vocos_real.bin"))?;
            let imag_bytes = std::fs::read(project_root.join("benchmarks/vocos_imag.bin"))?;
            for frame in 0..frames {
                for bin in 0..321 {
                    let offset = (bin * frames + frame) * 4;
                    real[bin][frame] =
                        f32::from_le_bytes(real_bytes[offset..offset + 4].try_into()?);
                    imag[bin][frame] =
                        f32::from_le_bytes(imag_bytes[offset..offset + 4].try_into()?);
                }
            }
            let vocoder =
                Vocos::load(&project_root.join("assets/upstream-models/vocos.safetensors"))?;
            let window = exvc1_vocoder::test_window(&vocoder)?;
            let rust = exvc1_vocoder::istft_center(&real, &imag, frames, &window)?;
            let python_bytes =
                std::fs::read(project_root.join("benchmarks/vocos_istft_center_python.bin"))?;
            let mut python = Vec::with_capacity(python_bytes.len() / 4);
            for bytes in python_bytes.chunks_exact(4) {
                python.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            }
            let mut max_error = 0.0_f32;
            let mut square_error = 0.0_f64;
            for (&a, &b) in rust.iter().zip(python.iter()) {
                let error = (a - b).abs();
                max_error = max_error.max(error);
                square_error += (error as f64) * (error as f64);
            }
            println!(
                "ISTFT Rust probe: python={}, rust={}, max_abs_error={:.9}, rmse={:.9}",
                python.len(),
                rust.len(),
                max_error,
                (square_error / rust.len().max(1) as f64).sqrt()
            );
        }
        Commands::DitProbe { preset } => {
            let preset = preset.parse::<u32>()?;
            let project_root = std::env::current_dir()?;
            let model = project_root.join(format!("assets/onnx/dit_{preset}ms_no_cache.onnx"));
            let frames = if preset == 40 { 8 } else { 16 };
            fn read_f32(path: &std::path::Path) -> std::io::Result<Vec<f32>> {
                let bytes = std::fs::read(path)?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                    .collect())
            }
            let fixture = project_root.join(format!("assets/onnx/dit_{preset}ms"));
            let x = read_f32(&std::path::PathBuf::from(format!(
                "{}_x.bin",
                fixture.display()
            )))?;
            let cond = read_f32(&std::path::PathBuf::from(format!(
                "{}_cond.bin",
                fixture.display()
            )))?;
            let spks = read_f32(&std::path::PathBuf::from(format!(
                "{}_spks.bin",
                fixture.display()
            )))?;
            let python = read_f32(&std::path::PathBuf::from(format!(
                "{}_velocity.bin",
                fixture.display()
            )))?;
            let mut session = DitSession::load(&model)?;
            let velocity = session.infer(preset, &x, 1.0, 0.0, &cond, &spks, 0)?;
            let mut max_error = 0.0_f32;
            let mut square_error = 0.0_f64;
            for (&a, &b) in velocity.iter().zip(python.iter()) {
                let error = (a - b).abs();
                max_error = max_error.max(error);
                square_error += (error as f64) * (error as f64);
            }
            println!(
                "DiT ONNX probe: {} ms, velocity elements={}, frames={}, max_abs_error={:.9}, rmse={:.9}",
                preset,
                velocity.len(),
                frames,
                max_error,
                (square_error / velocity.len().max(1) as f64).sqrt()
            );
        }
        Commands::SpeakerProbe => {
            let project_root = std::env::current_dir()?;
            let model = project_root.join("assets/onnx/ecapa_only.onnx");
            let mut session = EcapaSession::load(&model)?;
            let features = vec![0.0_f32; 1024 * 100];
            let embedding = session.infer(&features, 100)?;
            println!(
                "ECAPA ONNX probe: embedding elements={}, finite={}",
                embedding.len(),
                embedding.iter().all(|value| value.is_finite())
            );
        }
    }
    let _ = root();
    Ok(())
}
