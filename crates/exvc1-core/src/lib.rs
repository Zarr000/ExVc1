use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub filename: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetManifest {
    pub assets: HashMap<String, Asset>,
}

impl AssetManifest {
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let bytes = fs::read(path).map_err(|source| CoreError::ReadManifest {
            path: path.to_owned(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(CoreError::InvalidManifest)
    }

    pub fn verify(&self, asset_dir: &Path) -> Result<Vec<PathBuf>, CoreError> {
        let mut missing = Vec::new();
        for asset in self.assets.values() {
            let path = asset_dir.join(&asset.filename);
            if !path.is_file() {
                missing.push(path);
                continue;
            }
            let metadata = fs::metadata(&path).map_err(|source| CoreError::ReadAsset {
                path: path.clone(),
                source,
            })?;
            if metadata.len() != asset.size {
                return Err(CoreError::SizeMismatch {
                    path,
                    expected: asset.size,
                    actual: metadata.len(),
                });
            }
            let bytes = fs::read(&path).map_err(|source| CoreError::ReadAsset {
                path: path.clone(),
                source,
            })?;
            let actual = format!("{:X}", Sha256::digest(&bytes));
            if actual != asset.sha256 {
                return Err(CoreError::HashMismatch {
                    path,
                    expected: asset.sha256.clone(),
                    actual,
                });
            }
        }
        Ok(missing)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("failed to read manifest {path}: {source}")]
    ReadManifest {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid manifest: {0}")]
    InvalidManifest(#[from] serde_json::Error),
    #[error("failed to read asset {path}: {source}")]
    ReadAsset {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("size mismatch for {path}: expected {expected}, actual {actual}")]
    SizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error("SHA-256 mismatch for {path}: expected {expected}, actual {actual}")]
    HashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detects_missing_asset() {
        let dir = std::env::temp_dir().join("exvc1_manifest_missing");
        fs::create_dir_all(&dir).unwrap();
        let manifest = AssetManifest {
            assets: HashMap::from([(
                "test".to_owned(),
                Asset {
                    filename: "missing.bin".to_owned(),
                    size: 1,
                    sha256: "0".repeat(64),
                },
            )]),
        };
        let missing = manifest.verify(&dir).unwrap();
        assert_eq!(missing.len(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
