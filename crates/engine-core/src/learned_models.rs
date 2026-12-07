//! The models of the learned methods of Noise Reduction and Deconvolution:
//! `filter.astro.installNoiseModel` and `filter.astro.installDeconvolutionModel` check a model
//! file and copy it into the user's Models folder (next to the other settings); the learned method
//! loads it from there the first time it runs ([`ensure_loaded`]). The models run on the GPU when
//! the app registered one ([`photocraft_algo::astro::learned::set_network_factory`]), else on the
//! CPU.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use photocraft_algo::astro::learned::{self, Denoiser, Loaded, ModelKind};
use serde_json::{Value, json};

/// The installed model's file name in [`user_dir`].
pub fn file(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::NoiseReduction => "denoise.safetensors",
        ModelKind::Deconvolution => "deconvolution.safetensors",
    }
}

/// The refusal when no model of `kind` is installed, naming the command that installs one.
fn not_installed(kind: ModelKind) -> String {
    match kind {
        ModelKind::NoiseReduction => {
            "no learned noise reduction model is installed: install one with Filter › Astro › Install Noise Model… (filter.astro.installNoiseModel)"
        }
        ModelKind::Deconvolution => {
            "no learned deconvolution model is installed: install one with Filter › Astro › Install Deconvolution Model… (filter.astro.installDeconvolutionModel)"
        }
    }
    .to_owned()
}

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

/// The model the learned method of `kind` runs: the one loaded, else the installed one, loaded now.
pub fn ensure_loaded(kind: ModelKind) -> Result<Arc<Loaded>, String> {
    if let Some(model) = learned::loaded(kind) {
        return Ok(model);
    }
    let path = user_dir().map(|d| d.join(file(kind))).filter(|p| p.is_file()).ok_or_else(|| not_installed(kind))?;
    Ok(learned::load(kind, read_model(&path)?.0))
}

/// Checks the model file at `path`, copies it into [`user_dir`] as the model of `kind` and loads
/// it. The reply names the installed file and where the model runs. Nothing in the file says
/// which kind it was trained as (both are the same network), so a noise model installed as a
/// deconvolution model runs, and only denoises.
pub fn install(kind: ModelKind, path: &str) -> Result<Value, String> {
    let (model, bytes) = read_model(Path::new(path))?;
    let dir = user_dir().ok_or("there is no settings folder to install the model in")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let name = file(kind);
    let dest = dir.join(name);
    let partial = dir.join(format!("{name}.partial"));
    std::fs::write(&partial, &bytes).and_then(|()| std::fs::rename(&partial, &dest)).map_err(|e| {
        let _ = std::fs::remove_file(&partial);
        format!("{}: {e}", dest.display())
    })?;
    let loaded = learned::load(kind, model);
    Ok(json!({"installed": dest.to_string_lossy(), "runsOn": loaded.runs_on()}))
}

#[cfg(test)]
mod tests;
