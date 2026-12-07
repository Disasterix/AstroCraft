//! The learned Noise Reduction's model: `filter.astro.installNoiseModel` checks a model file and
//! copies it into the user's Models folder (next to the other settings); the learned method loads
//! it from there the first time it runs ([`ensure_loaded`]). The model runs on the GPU when the
//! app registered one ([`photocraft_algo::astro::learned::set_network_factory`]), else on the CPU.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use photocraft_algo::astro::learned::{self, Denoiser, Loaded};
use serde_json::{Value, json};

/// The installed model's file name in [`user_dir`].
pub const FILE: &str = "denoise.safetensors";

/// The largest model file read (the network is about 20 MB).
const MAX_BYTES: u64 = 256 << 20;

/// An explicit folder from [`set_user_dir`], otherwise `PHOTOCRAFT_CONFIG_DIR/Models`.
static USER_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Keep the installed model in `path` (the desktop app passes its settings directory's `Models`
/// folder). `None` forgets that override.
pub fn set_user_dir(path: Option<PathBuf>) {
    *USER_DIR.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = path;
}

/// The folder the model is installed in, if the app chose one or `PHOTOCRAFT_CONFIG_DIR` is set.
pub fn user_dir() -> Option<PathBuf> {
    if let Some(dir) = USER_DIR.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
        return Some(dir);
    }
    std::env::var_os("PHOTOCRAFT_CONFIG_DIR").filter(|d| !d.is_empty()).map(|d| PathBuf::from(d).join("Models"))
}

/// The model in the file at `path`, and the file's bytes.
fn read_model(path: &Path) -> Result<(Denoiser, Vec<u8>), String> {
    let bytes = photocraft_format::read_file_limited(path, MAX_BYTES).map_err(|e| format!("{}: {e}", path.display()))?;
    let model = Denoiser::from_safetensors(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((model, bytes))
}

/// The model the learned method runs: the one loaded, else the installed one, loaded now.
pub fn ensure_loaded() -> Result<Arc<Loaded>, String> {
    if let Some(model) = learned::loaded() {
        return Ok(model);
    }
    let path = user_dir().map(|d| d.join(FILE)).filter(|p| p.is_file()).ok_or_else(|| {
        "no learned noise reduction model is installed: install one with Filter › Astro › Install Noise Model… (filter.astro.installNoiseModel)".to_owned()
    })?;
    Ok(learned::load(read_model(&path)?.0))
}

/// Checks the model file at `path`, copies it into [`user_dir`] and loads it. The reply names the
/// installed file and where the model runs.
pub fn install(path: &str) -> Result<Value, String> {
    let (model, bytes) = read_model(Path::new(path))?;
    let dir = user_dir().ok_or("there is no settings folder to install the model in")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dest = dir.join(FILE);
    let partial = dir.join(format!("{FILE}.partial"));
    std::fs::write(&partial, &bytes).and_then(|()| std::fs::rename(&partial, &dest)).map_err(|e| {
        let _ = std::fs::remove_file(&partial);
        format!("{}: {e}", dest.display())
    })?;
    let loaded = learned::load(model);
    Ok(json!({"installed": dest.to_string_lossy(), "runsOn": loaded.runs_on()}))
}

#[cfg(test)]
mod tests;
