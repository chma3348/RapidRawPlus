use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Result, anyhow};
use serde_json::{Value, json};
use tauri::{Emitter, Manager};

use crate::app_state::AppState;

/// Local-only port for the managed engine; deliberately not the ComfyUI
/// default (8188) to avoid colliding with a user's own installation.
const ENGINE_PORT: u16 = 8399;

/// The engine's port: `ENGINE_PORT`, unless DARKROOM_ENGINE_PORT names
/// another (the fill test set runs a private engine there, beside the
/// app's own).
fn engine_port() -> u16 {
    std::env::var("DARKROOM_ENGINE_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(ENGINE_PORT)
}

fn base_url() -> String {
    format!("http://127.0.0.1:{}", engine_port())
}

pub fn engine_dir(app_handle: &tauri::AppHandle) -> Result<PathBuf> {
    // Test/dev override so installer changes can be validated in isolation.
    if let Ok(dir) = std::env::var("RAPIDRAW_ENGINE_DIR") {
        return Ok(PathBuf::from(dir));
    }
    Ok(app_handle.path().app_data_dir()?.join("comfy"))
}

// ---- managed engine installer ----
// Pinned to the exact versions validated on this machine so recipients get
// a known-good stack rather than whatever upstream shipped that day.
const COMFYUI_COMMIT: &str = "35c1470935044be5610a81d46e57922a8a598c6c";
const NODE_PACKS: &[(&str, &str, &str)] = &[
    (
        "ComfyUI-SeedVR2_VideoUpscaler",
        "numz/ComfyUI-SeedVR2_VideoUpscaler",
        "4490bd1f482e026674543386bb2a4d176da245b9",
    ),
    (
        "ComfyUI-GGUF",
        "city96/ComfyUI-GGUF",
        "6ea2651e7df66d7585f6ffee804b20e92fb38b8a",
    ),
    (
        "comfyui-inpaint-nodes",
        "Acly/comfyui-inpaint-nodes",
        "d4a318f00fffbd269418057f869e9bc912832229",
    ),
];
const UV_VERSION: &str = "0.11.26";

/// Finds a usable `uv` (PATH, ~/.local/bin) or downloads a pinned copy
/// into the app's data dir.
async fn ensure_uv(app_handle: &tauri::AppHandle) -> Result<PathBuf> {
    for candidate in [
        PathBuf::from("uv"),
        dirs_next_local_bin().join("uv"),
        app_handle.path().app_data_dir()?.join("bin/uv"),
    ] {
        if std::process::Command::new(&candidate)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Ok(candidate);
        }
    }
    let bin_dir = app_handle.path().app_data_dir()?.join("bin");
    fs::create_dir_all(&bin_dir)?;
    let arch = if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        "x86_64"
    };
    let url = format!(
        "https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-{arch}-apple-darwin.tar.gz"
    );
    let tarball = bin_dir.join("uv.tar.gz");
    download_to_file(&url, &tarball).await?;
    run_step(
        std::process::Command::new("tar")
            .args(["-xzf", "uv.tar.gz", "--strip-components=1"])
            .current_dir(&bin_dir),
        "extract uv",
    )?;
    let _ = fs::remove_file(&tarball);
    let uv = bin_dir.join("uv");
    if !uv.is_file() {
        return Err(anyhow!("uv download did not produce a binary"));
    }
    Ok(uv)
}

fn dirs_next_local_bin() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".local/bin"))
        .unwrap_or_else(|_| PathBuf::from("/usr/local/bin"))
}

async fn download_to_file(url: &str, dest: &Path) -> Result<()> {
    let resp = reqwest::get(url).await?;
    if !resp.status().is_success() {
        return Err(anyhow!("Download failed ({}): {}", resp.status(), url));
    }
    let bytes = resp.bytes().await?;
    fs::write(dest, &bytes)?;
    Ok(())
}

fn run_step(cmd: &mut std::process::Command, what: &str) -> Result<()> {
    let out = cmd
        .output()
        .map_err(|e| anyhow!("Failed to {}: {}", what, e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: String = stderr
            .lines()
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(anyhow!("Failed to {}: {}", what, tail));
    }
    Ok(())
}

/// Downloads a pinned GitHub commit tarball and extracts it as `dest`.
async fn fetch_repo_snapshot(repo: &str, commit: &str, dest: &Path) -> Result<()> {
    if dest.join(".").is_dir()
        && dest
            .read_dir()
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
    {
        return Ok(());
    }
    let parent = dest
        .parent()
        .ok_or_else(|| anyhow!("Invalid destination {:?}", dest))?;
    fs::create_dir_all(parent)?;
    let url = format!("https://codeload.github.com/{repo}/tar.gz/{commit}");
    let tarball = parent.join("snapshot.tar.gz");
    download_to_file(&url, &tarball).await?;
    fs::create_dir_all(dest)?;
    run_step(
        std::process::Command::new("tar")
            .arg("-xzf")
            .arg(&tarball)
            .arg("--strip-components=1")
            .arg("-C")
            .arg(dest),
        &format!("extract {}", repo),
    )?;
    let _ = fs::remove_file(&tarball);
    Ok(())
}

/// One-click engine install: pinned ComfyUI + node packs + a uv-managed
/// Python 3.12 environment. Idempotent — a partial install resumes.
pub async fn install_engine(
    app_handle: &tauri::AppHandle,
    mut on_progress: impl FnMut(String),
) -> Result<()> {
    let dir = engine_dir(app_handle)?;
    fs::create_dir_all(&dir)?;

    on_progress("Downloading ComfyUI...".to_string());
    fetch_repo_snapshot(
        "comfyanonymous/ComfyUI",
        COMFYUI_COMMIT,
        &dir.join("ComfyUI"),
    )
    .await?;

    for (name, repo, commit) in NODE_PACKS {
        on_progress(format!("Downloading extension: {name}..."));
        fetch_repo_snapshot(repo, commit, &dir.join("ComfyUI/custom_nodes").join(name)).await?;
    }

    on_progress("Preparing Python environment (first time only)...".to_string());
    let uv = ensure_uv(app_handle).await?;
    let venv = dir.join("venv");
    if !venv.join("bin/python").is_file() {
        run_step(
            std::process::Command::new(&uv)
                .args(["venv", "--python", "3.12"])
                .arg(&venv),
            "create Python environment",
        )?;
    }

    on_progress("Installing engine dependencies (~2 GB, one time)...".to_string());
    let python = venv.join("bin/python");
    run_step(
        std::process::Command::new(&uv)
            .args(["pip", "install", "--python"])
            .arg(&python)
            .arg("-r")
            .arg(dir.join("ComfyUI/requirements.txt"))
            .arg("-r")
            .arg(dir.join("ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler/requirements.txt"))
            .args(["gguf", "sentencepiece", "protobuf"]),
        "install engine dependencies",
    )?;
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        add_package(app_handle, crate::ai_replace::MLX).await?;
    }

    // Model folders so downloads have somewhere to land.
    for sub in ["SEEDVR2", "checkpoints", "unet", "clip", "vae", "inpaint"] {
        fs::create_dir_all(dir.join("ComfyUI/models").join(sub))?;
    }

    on_progress("Engine installed.".to_string());
    Ok(())
}

/// Adds one package to the engine's Python environment.
pub(crate) async fn add_package(app_handle: &tauri::AppHandle, package: &str) -> Result<()> {
    let uv = ensure_uv(app_handle).await?;
    let python = engine_dir(app_handle)?.join("venv/bin/python");
    let package = package.to_string();
    tokio::task::spawn_blocking(move || {
        run_step(
            std::process::Command::new(&uv)
                .args(["pip", "install", "--python"])
                .arg(&python)
                .arg(&package),
            &format!("install {package}"),
        )
    })
    .await?
}

pub fn is_installed(app_handle: &tauri::AppHandle) -> bool {
    engine_dir(app_handle)
        .map(|d| d.join("ComfyUI/main.py").is_file() && d.join("venv/bin/python").is_file())
        .unwrap_or(false)
}

fn engine_needs_cpu_flag(dir: &Path) -> bool {
    let probe = r#"import torch
has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
has_cuda = torch.cuda.is_available()
print("cpu" if not (has_mps or has_cuda) else "accelerated")
"#;
    std::process::Command::new(dir.join("venv/bin/python"))
        .arg("-c")
        .arg(probe)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .is_some_and(|stdout| stdout.trim() == "cpu")
}

pub fn seedvr2_model_present(app_handle: &tauri::AppHandle, model_file: &str) -> bool {
    engine_dir(app_handle)
        .map(|d| {
            d.join("ComfyUI/models/SEEDVR2").join(model_file).is_file()
                && d.join("ComfyUI/models/SEEDVR2/ema_vae_fp16.safetensors")
                    .is_file()
        })
        .unwrap_or(false)
}

async fn is_running() -> bool {
    reqwest::Client::new()
        .get(format!("{}/system_stats", base_url()))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

/// The engine log's size at which it is set aside (as `engine.log.1`,
/// replacing the last one) when the engine next starts.
const ENGINE_LOG_LIMIT: u64 = 8 << 20;

/// Where the engine's stdout and stderr go: `engine.log` in the app's log
/// folder, appended to; set aside first once it has grown past the limit.
pub(crate) fn engine_log(app_handle: &tauri::AppHandle) -> Option<(Stdio, Stdio)> {
    let dir = app_handle.path().app_log_dir().ok()?;
    fs::create_dir_all(&dir).ok()?;
    let path = dir.join("engine.log");
    if fs::metadata(&path).is_ok_and(|m| m.len() > ENGINE_LOG_LIMIT) {
        let _ = fs::rename(&path, dir.join("engine.log.1"));
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok()?;
    let err = file.try_clone().ok()?;
    use std::io::Write;
    let _ = writeln!(
        &file,
        "\n---- engine starting {:?} ----",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    Some((Stdio::from(file), Stdio::from(err)))
}

/// How old a file the app left in the engine's input or output folder must
/// be before it is removed: well past any job still using it.
const ENGINE_FILE_AGE: Duration = Duration::from_secs(60 * 60);

/// Files this app hands the engine (inputs) and, before results went to the
/// engine's temp folder, the results it saved: by name, under this app's
/// current and former names. Nothing else in the engine's folders is ours.
fn is_our_engine_file(folder: &str, name: &str) -> bool {
    const PREFIXES: [&str; 2] = ["darkroom_index_", "rapidraw_"];
    let Some(rest) = PREFIXES.iter().find_map(|p| name.strip_prefix(p)) else {
        return false;
    };
    match folder {
        "input" => matches!(
            rest,
            "fill_image.png"
                | "fill_mask.png"
                | "gen_canvas.png"
                | "gen_openmask.png"
                | "seedvr2_input.png"
        ),
        "output" => ["fill_", "gen_", "seedvr2_"].iter().any(|kind| {
            rest.strip_prefix(kind)
                .and_then(|n| n.strip_suffix("_.png"))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        }),
        _ => false,
    }
}

/// Remove this app's own files older than `age` from the engine's input and
/// output folders. Results are fetched as soon as a job ends, and a job's
/// inputs are only read while it runs, so nothing older is still in use.
fn tidy_engine_files(comfy: &Path, age: Duration) {
    let now = std::time::SystemTime::now();
    let (mut removed, mut bytes) = (0usize, 0u64);
    for folder in ["input", "output"] {
        let Ok(entries) = fs::read_dir(comfy.join(folder)) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if !is_our_engine_file(folder, name) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let old = meta
                .modified()
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .is_some_and(|d| d >= age);
            if meta.is_file() && old && fs::remove_file(entry.path()).is_ok() {
                removed += 1;
                bytes += meta.len();
            }
        }
    }
    if removed > 0 {
        log::info!(
            "[engine] tidied {removed} old file(s) of ours from the engine folders ({} MB)",
            bytes >> 20
        );
    }
}

/// Starts the engine if it isn't already running; waits until the API
/// responds. The child handle lives in AppState so the engine dies with
/// the app (or via `stop_engine`).
pub async fn ensure_running(
    app_handle: &tauri::AppHandle,
    engine_process: &Mutex<Option<std::process::Child>>,
) -> Result<()> {
    if let Ok(dir) = engine_dir(app_handle) {
        tidy_engine_files(&dir.join("ComfyUI"), ENGINE_FILE_AGE);
    }
    if is_running().await {
        return Ok(());
    }
    if !is_installed(app_handle) {
        return Err(anyhow!(
            "The generative engine is not installed. Install it from Settings → Model Library."
        ));
    }
    let dir = engine_dir(app_handle)?;
    let _ = app_handle.emit("comfy-progress", "Starting generative engine...");
    let force_cpu = engine_needs_cpu_flag(&dir);
    if force_cpu {
        log::info!("[engine] no MPS/CUDA accelerator reported by Torch; starting Comfy with --cpu");
    }
    let mut cmd = std::process::Command::new(dir.join("venv/bin/python"));
    cmd.arg("main.py")
        .arg("--listen")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(engine_port().to_string())
        .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        .current_dir(dir.join("ComfyUI"));
    // The engine's own account (per-step speed, a silent fall back to the
    // CPU, its errors) goes to a log beside the app's.
    match engine_log(app_handle) {
        Some((out, err)) => {
            cmd.stdout(out).stderr(err);
        }
        None => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    if force_cpu {
        cmd.arg("--cpu");
    }
    let child = cmd
        .spawn()
        .map_err(|e| anyhow!("Could not start the engine: {}", e))?;
    *engine_process.lock().unwrap() = Some(child);

    for _ in 0..60 {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if is_running().await {
            return Ok(());
        }
    }
    Err(anyhow!(
        "The generative engine did not become ready in time."
    ))
}

pub fn stop(engine_process: &Mutex<Option<std::process::Child>>) {
    if let Some(mut child) = engine_process.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Uploads an image (PNG bytes) to the engine's input store.
async fn upload_image(client: &reqwest::Client, name: &str, png_bytes: Vec<u8>) -> Result<()> {
    let part = reqwest::multipart::Part::bytes(png_bytes)
        .file_name(name.to_string())
        .mime_str("image/png")?;
    let form = reqwest::multipart::Form::new()
        .part("image", part)
        .text("overwrite", "true");
    let resp = client
        .post(format!("{}/upload/image", base_url()))
        .multipart(form)
        .send()
        .await?;
    if !resp.status().is_success() {
        return Err(anyhow!("Engine upload failed: {}", resp.status()));
    }
    Ok(())
}

/// Longest a job may run before it is given up on (and stopped in the
/// engine). A Flux fill takes a few minutes; this is far beyond any that
/// works, short of forever.
const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Stops a job in the engine if the wait for it ends early — timed out, or
/// the fill that asked for it was dropped — so it does not go on using the
/// GPU and memory for a result nobody will read.
struct StopJobUnlessDone {
    prompt_id: String,
    done: bool,
}

impl Drop for StopJobUnlessDone {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let prompt_id = std::mem::take(&mut self.prompt_id);
        tauri::async_runtime::spawn(async move { stop_job(&prompt_id).await });
    }
}

/// Take a job out of the engine's queue, and interrupt it if it is running.
async fn stop_job(prompt_id: &str) {
    let client = reqwest::Client::new();
    let _ = client
        .post(format!("{}/queue", base_url()))
        .json(&json!({ "delete": [prompt_id] }))
        .timeout(Duration::from_secs(5))
        .send()
        .await;
    let _ = client
        .post(format!("{}/interrupt", base_url()))
        .json(&json!({ "prompt_id": prompt_id }))
        .timeout(Duration::from_secs(5))
        .send()
        .await;
    log::warn!("[engine] stopped job {prompt_id}");
}

/// Submits a workflow and returns the first output image's PNG bytes.
/// `on_progress` receives coarse status strings.
pub async fn run_workflow(prompt: Value, mut on_progress: impl FnMut(String)) -> Result<Vec<u8>> {
    let started = std::time::Instant::now();
    let result = run_workflow_inner(prompt, &mut on_progress).await;
    match &result {
        Ok(bytes) => log::info!(
            "[engine] job finished in {:.1}s ({} KB)",
            started.elapsed().as_secs_f32(),
            bytes.len() >> 10
        ),
        Err(e) => log::warn!(
            "[engine] job failed after {:.1}s: {e}",
            started.elapsed().as_secs_f32()
        ),
    }
    result
}

async fn run_workflow_inner(prompt: Value, mut on_progress: impl FnMut(String)) -> Result<Vec<u8>> {
    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("{}/prompt", base_url()))
        .json(&json!({ "prompt": prompt }))
        .send()
        .await?
        .json()
        .await?;
    if let Some(node_errors) = resp
        .get("node_errors")
        .filter(|e| e.as_object().map(|o| !o.is_empty()).unwrap_or(false))
    {
        return Err(anyhow!("Engine rejected the workflow: {}", node_errors));
    }
    let prompt_id = resp
        .get("prompt_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("Engine did not accept the job: {}", resp))?
        .to_string();

    let mut guard = StopJobUnlessDone {
        prompt_id: prompt_id.clone(),
        done: false,
    };
    let started = std::time::Instant::now();
    loop {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if started.elapsed() > JOB_TIMEOUT {
            // The guard stops the job in the engine as it drops.
            return Err(anyhow!(
                "The generative engine took longer than {} minutes and was stopped.",
                JOB_TIMEOUT.as_secs() / 60
            ));
        }
        on_progress(format!(
            "Generating... ({}s elapsed)",
            started.elapsed().as_secs()
        ));
        let history: Value = client
            .get(format!("{}/history/{}", base_url(), prompt_id))
            .send()
            .await?
            .json()
            .await?;
        let Some(entry) = history.get(&prompt_id) else {
            continue;
        };
        let status = entry.pointer("/status/status_str").and_then(|v| v.as_str());
        if status == Some("error") {
            guard.done = true;
            // Surface just the exception message, not the whole traceback.
            let detail = entry
                .pointer("/status/messages")
                .and_then(|m| m.as_array())
                .and_then(|msgs| {
                    msgs.iter().find_map(|m| {
                        m.get(1)
                            .and_then(|d| d.get("exception_message"))
                            .and_then(|v| v.as_str())
                            .map(|s| s.lines().next().unwrap_or(s).to_string())
                    })
                })
                .unwrap_or_else(|| "unknown engine error".to_string());
            return Err(anyhow!("Generative engine failed: {}", detail));
        }
        let completed = entry
            .pointer("/status/completed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !completed {
            continue;
        }
        guard.done = true;
        // Find the first output image.
        if let Some(outputs) = entry.get("outputs").and_then(|v| v.as_object()) {
            for node_out in outputs.values() {
                if let Some(img) = node_out
                    .get("images")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                {
                    let filename = img.get("filename").and_then(|v| v.as_str()).unwrap_or("");
                    let subfolder = img.get("subfolder").and_then(|v| v.as_str()).unwrap_or("");
                    // A preview image lands in the engine's temp folder,
                    // which the engine empties itself; the graphs used to
                    // save into its output folder, which nothing emptied.
                    let kind = img.get("type").and_then(|v| v.as_str()).unwrap_or("output");
                    let url = reqwest::Url::parse_with_params(
                        &format!("{}/view", base_url()),
                        &[
                            ("filename", filename),
                            ("subfolder", subfolder),
                            ("type", kind),
                        ],
                    )?;
                    let bytes = client
                        .get(url)
                        .send()
                        .await?
                        .error_for_status()?
                        .bytes()
                        .await?;
                    return Ok(bytes.to_vec());
                }
            }
        }
        return Err(anyhow!("Engine finished but produced no image."));
    }
}

pub fn sdxl_model_present(app_handle: &tauri::AppHandle) -> bool {
    engine_dir(app_handle)
        .map(|d| {
            d.join("ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors")
                .is_file()
        })
        .unwrap_or(false)
}

/// Which generative fill pipeline a manifest requests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillKind {
    /// SDXL base with the latent-noise-mask recipe (fast, baseline).
    SdxlBase,
    /// SDXL + Fooocus inpaint patch (fast, much better blending).
    SdxlFooocus,
    /// Flux Fill dev (GGUF) — purpose-trained fill, best quality, slow.
    Flux,
}

impl FillKind {
    pub fn from_params(params: &Value) -> Self {
        match params.get("fill_workflow").and_then(|v| v.as_str()) {
            Some("fooocus") => FillKind::SdxlFooocus,
            Some("flux") => FillKind::Flux,
            _ => FillKind::SdxlBase,
        }
    }
}

/// One LoRA to apply, as chosen in the panel.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct LoraSpec {
    pub name: String,
    pub strength: f32,
}

/// Cheap sanity check before a file is offered as a LoRA.
///
/// A gated Civitai download returns a 106-byte JSON error with the
/// filename you asked for, which would otherwise sit in the folder looking
/// like a LoRA and fail at generation time — long after the mistake. Real
/// adapters are tens to hundreds of megabytes, and a safetensors file
/// starts with a little-endian u64 header length that must fit inside it.
fn looks_like_a_model(path: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    const MIN_PLAUSIBLE_BYTES: u64 = 1_048_576;
    if meta.len() < MIN_PLAUSIBLE_BYTES {
        return false;
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        != Some("safetensors".to_string())
    {
        // Only safetensors has a header we can cheaply verify.
        return true;
    }
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut len = [0u8; 8];
    if f.read_exact(&mut len).is_err() {
        return false;
    }
    let header_len = u64::from_le_bytes(len);
    header_len > 0 && header_len < meta.len()
}

/// Where LoRAs live, and what is currently in there.
///
/// The folder path comes back too so the panel can tell the user where to
/// put files — an empty list is otherwise indistinguishable from a missing
/// feature.
#[derive(serde::Serialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct LoraLibrary {
    pub folder: String,
    pub files: Vec<String>,
}

/// LoRA files sitting in the engine's `models/loras` folder.
#[tauri::command]
pub fn list_engine_loras(app_handle: tauri::AppHandle) -> LoraLibrary {
    let Ok(dir) = engine_dir(&app_handle) else {
        return LoraLibrary::default();
    };
    let folder = dir.join("ComfyUI/models/loras");
    let folder_str = folder.to_string_lossy().to_string();
    let Ok(entries) = std::fs::read_dir(&folder) else {
        return LoraLibrary {
            folder: folder_str,
            files: Vec::new(),
        };
    };
    let mut out: Vec<String> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let path = e.path();
            let ext = path.extension()?.to_str()?.to_ascii_lowercase();
            if !matches!(ext.as_str(), "safetensors" | "ckpt" | "pt") {
                return None;
            }
            if !looks_like_a_model(&path) {
                log::info!(
                    "[engine] ignoring {:?} — not a usable model file",
                    path.file_name()
                );
                return None;
            }
            Some(path.file_name()?.to_str()?.to_string())
        })
        .collect();
    out.sort();
    LoraLibrary {
        folder: folder_str,
        files: out,
    }
}

/// Chains LoRA loaders onto a model node, returning the id of the node that
/// now carries the patched model.
///
/// Flux only. These are UNet-side loaders, which is what the GGUF path
/// needs; SDXL is a different architecture entirely and a Flux LoRA will
/// not load onto it, so callers must not apply these to the SDXL graphs.
fn chain_loras(
    workflow: &mut serde_json::Map<String, Value>,
    from_node: &str,
    loras: &[LoraSpec],
) -> String {
    let mut current = from_node.to_string();
    for (i, lora) in loras.iter().enumerate() {
        if lora.strength.abs() < 0.001 || lora.name.trim().is_empty() {
            continue;
        }
        let id = format!("lora{i}");
        workflow.insert(
            id.clone(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [current, 0],
                    "lora_name": lora.name,
                    "strength_model": lora.strength,
                }
            }),
        );
        current = id;
    }
    current
}

/// Rewires `consumer`'s model input through any LoRAs. No-op when the list
/// is empty or every entry is at zero strength.
fn apply_loras(workflow: &mut Value, loras: &[LoraSpec], from_node: &str, consumer: &str) {
    if loras.is_empty() {
        return;
    }
    let Some(obj) = workflow.as_object_mut() else {
        return;
    };
    let last = chain_loras(obj, from_node, loras);
    if last == from_node {
        return;
    }
    if let Some(inputs) = obj
        .get_mut(consumer)
        .and_then(|n| n.get_mut("inputs"))
        .and_then(|i| i.as_object_mut())
    {
        inputs.insert("model".to_string(), json!([last, 0]));
    }
    log::info!(
        "[engine] applied {} LoRA(s): {}",
        loras.len(),
        loras
            .iter()
            .map(|l| format!("{}@{:.2}", l.name, l.strength))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

pub(crate) fn fill_files_present(app_handle: &tauri::AppHandle, kind: FillKind) -> bool {
    let Ok(dir) = engine_dir(app_handle) else {
        return false;
    };
    let m = dir.join("ComfyUI/models");
    match kind {
        FillKind::SdxlBase => m.join("checkpoints/sd_xl_base_1.0.safetensors").is_file(),
        FillKind::SdxlFooocus => {
            m.join("checkpoints/sd_xl_base_1.0.safetensors").is_file()
                && m.join("inpaint/inpaint_v26.fooocus.patch").is_file()
                && m.join("inpaint/fooocus_inpaint_head.pth").is_file()
        }
        FillKind::Flux => {
            m.join("unet/flux1-fill-dev-Q8_0.gguf").is_file()
                && m.join("clip/t5-v1_1-xxl-encoder-Q8_0.gguf").is_file()
                && m.join("clip/clip_l.safetensors").is_file()
                && m.join("vae/ae.safetensors").is_file()
        }
    }
}

/// Generative fill: inpaints the masked region of `image_png` guided by
/// `prompt` (empty prompt = fill from context). Different seeds give
/// genuinely different results — the source of real variants.
#[allow(clippy::too_many_arguments)]
pub async fn run_generative_fill(
    app_handle: &tauri::AppHandle,
    state: &AppState,
    kind: FillKind,
    image_png: Vec<u8>,
    mask_png: Vec<u8>,
    prompt: &str,
    seed: u64,
    loras: &[LoraSpec],
    replace_content: bool,
    mut on_progress: impl FnMut(String),
) -> Result<Vec<u8>> {
    if !fill_files_present(app_handle, kind) {
        return Err(anyhow!(
            "The selected fill model isn't downloaded. Download it in Settings → Model Library → Generative fill and upscaling models."
        ));
    }
    ensure_running(app_handle, &state.comfy_process).await?;
    on_progress("Uploading image to engine...".to_string());
    let client = reqwest::Client::new();
    upload_image(&client, "darkroom_index_fill_image.png", image_png).await?;
    upload_image(&client, "darkroom_index_fill_mask.png", mask_png).await?;

    // A/B-tested (2026-08-17): on featureless context, caption fallback,
    // empty@g30 and empty@g10 all produce identical context-continuation.
    // Truly empty matches stock ComfyUI semantics — the model extends the
    // scene; prompts are how structure gets injected.
    let positive = prompt.trim().to_string();
    let negative = if replace_content {
        "blurry, low quality, artifacts, watermark"
    } else {
        "blurry, low quality, artifacts, watermark, text"
    };

    let workflow = match kind {
        // Refine-the-prefill recipe: encode the whole canvas (whose masked
        // area holds an edge-replicated hint), then rework only the masked
        // latents at high-but-not-full denoise.
        FillKind::SdxlBase => json!({
            "1": {"class_type": "LoadImage", "inputs": {"image": "darkroom_index_fill_image.png"}},
            "2": {"class_type": "LoadImageMask",
                  "inputs": {"image": "darkroom_index_fill_mask.png", "channel": "red"}},
            "3": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["3", 1]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["3", 1]}},
            "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["3", 2]}},
            "6b": {"class_type": "SetLatentNoiseMask",
                   "inputs": {"samples": ["6", 0], "mask": ["2", 0]}},
            "7": {"class_type": "KSampler",
                  "inputs": {"model": ["3", 0], "positive": ["4", 0], "negative": ["5", 0],
                              "latent_image": ["6b", 0], "seed": seed, "steps": 28, "cfg": 6.0,
                              "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 0.85}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 2]}},
            "9": {"class_type": "PreviewImage",
                  "inputs": {"images": ["8", 0]}}
        }),
        // Fooocus patch turns base SDXL into a proper inpainting model.
        FillKind::SdxlFooocus => json!({
            "1": {"class_type": "LoadImage", "inputs": {"image": "darkroom_index_fill_image.png"}},
            "2": {"class_type": "LoadImageMask",
                  "inputs": {"image": "darkroom_index_fill_mask.png", "channel": "red"}},
            "3": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["3", 1]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["3", 1]}},
            "6": {"class_type": "INPAINT_LoadFooocusInpaint",
                  "inputs": {"head": "fooocus_inpaint_head.pth",
                              "patch": "inpaint_v26.fooocus.patch"}},
            // Canonical graph (same as the Krita plugin): the patch node
            // gets the concat-latent, the sampler starts from the original
            // image latents. Feeding it VAEEncodeForInpaint's zeroed encode
            // instead produces banded garbage.
            "7": {"class_type": "INPAINT_VAEEncodeInpaintConditioning",
                  "inputs": {"positive": ["4", 0], "negative": ["5", 0], "vae": ["3", 2],
                              "pixels": ["1", 0], "mask": ["2", 0]}},
            "8": {"class_type": "INPAINT_ApplyFooocusInpaint",
                  "inputs": {"model": ["3", 0], "patch": ["6", 0], "latent": ["7", 2]}},
            "9": {"class_type": "KSampler",
                  "inputs": {"model": ["8", 0], "positive": ["7", 0], "negative": ["7", 1],
                              "latent_image": ["7", 3], "seed": seed, "steps": 28, "cfg": 6.0,
                              "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 2]}},
            "11": {"class_type": "PreviewImage",
                   "inputs": {"images": ["10", 0]}}
        }),
        // Flux Fill: purpose-trained inpainting DiT (quantized), cfg 1 +
        // FluxGuidance, InpaintModelConditioning supplies image+mask.
        FillKind::Flux => json!({
            "1": {"class_type": "LoadImage", "inputs": {"image": "darkroom_index_fill_image.png"}},
            "2": {"class_type": "LoadImageMask",
                  "inputs": {"image": "darkroom_index_fill_mask.png", "channel": "red"}},
            "3": {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": "flux1-fill-dev-Q8_0.gguf"}},
            // A/B-proven (2026-08-16): without DifferentialDiffusion the
            // fill comes out as flat mush; the canonical Flux Fill graph
            // applies it to the model before sampling.
            "3d": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["3", 0]}},
            "3c": {"class_type": "DualCLIPLoaderGGUF",
                   "inputs": {"clip_name1": "t5-v1_1-xxl-encoder-Q8_0.gguf",
                               "clip_name2": "clip_l.safetensors", "type": "flux"}},
            "3v": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["3c", 0]}},
            "4g": {"class_type": "FluxGuidance",
                   "inputs": {"conditioning": ["4", 0], "guidance": 30.0}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3c", 0]}},
            "6": {"class_type": "InpaintModelConditioning",
                  "inputs": {"positive": ["4g", 0], "negative": ["5", 0], "vae": ["3v", 0],
                              "pixels": ["1", 0], "mask": ["2", 0], "noise_mask": true}},
            "7": {"class_type": "KSampler",
                  "inputs": {"model": ["3d", 0], "positive": ["6", 0], "negative": ["6", 1],
                              "latent_image": ["6", 2], "seed": seed, "steps": 28, "cfg": 1.0,
                              "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3v", 0]}},
            "9": {"class_type": "PreviewImage",
                  "inputs": {"images": ["8", 0]}}
        }),
    };

    // Flux only: these are Flux LoRAs on a Flux UNet. The SDXL graphs are a
    // different architecture and must not be patched with them.
    let mut workflow = workflow;
    if replace_content && kind == FillKind::SdxlBase {
        // Replacement must not retain the damaged region's original latent
        // imprint. Repair keeps its prefill and partial denoise recipe above.
        workflow["6"] = json!({
            "class_type": "VAEEncodeForInpaint",
            "inputs": {"pixels": ["1", 0], "vae": ["3", 2],
                       "mask": ["2", 0], "grow_mask_by": 0}
        });
        workflow["7"]["inputs"]["denoise"] = json!(1.0);
    }
    if kind == FillKind::Flux {
        apply_loras(&mut workflow, loras, "3", "3d");
    }

    run_workflow(workflow, &mut on_progress).await
}

/// Free generation: builds an image from `prompt` alone at `width`x`height`,
/// with no photograph to continue.
///
/// This is the regime where these models actually produce content. Measured
/// 2026-09-01: the same flux1-fill-dev Q8 weights, guidance and cfg that
/// return grey mush when 96% of their canvas is blown-white context paint
/// photorealistic backlit cumulus once the mask is opened. An inpainting
/// model's objective is consistency with its surroundings, so the fix for a
/// featureless surround is to remove it, not to argue with it via the prompt.
///
/// Flux runs its normal Fill graph with the mask wide open. SDXL runs a plain
/// text-to-image graph at real CFG, which is roughly five times faster.
#[allow(clippy::too_many_arguments)]
pub async fn run_free_generation(
    app_handle: &tauri::AppHandle,
    state: &AppState,
    kind: FillKind,
    prompt: &str,
    width: u32,
    height: u32,
    seed: u64,
    loras: &[LoraSpec],
    mut on_progress: impl FnMut(String),
) -> Result<Vec<u8>> {
    if !fill_files_present(app_handle, kind) {
        return Err(anyhow!(
            "The selected fill model isn't downloaded. Download it in Settings → Model Library → Generative fill and upscaling models."
        ));
    }
    ensure_running(app_handle, &state.comfy_process).await?;

    // Latent geometry wants multiples of 8.
    let w = (width.max(256) / 8) * 8;
    let h = (height.max(256) / 8) * 8;
    let positive = prompt.trim().to_string();
    let negative = "blurry, low quality, artifacts, watermark, text, flat grey haze";

    let workflow = match kind {
        FillKind::Flux => {
            // Flux Fill needs an image and a mask; give it a neutral canvas
            // and a fully open mask so there is nothing to continue.
            on_progress("Preparing canvas...".to_string());
            let client = reqwest::Client::new();
            let grey = image::RgbImage::from_pixel(w, h, image::Rgb([128, 128, 128]));
            let mut grey_png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(grey)
                .write_to(&mut grey_png, image::ImageFormat::Png)?;
            let open = image::GrayImage::from_pixel(w, h, image::Luma([255]));
            let mut open_png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageLuma8(open)
                .write_to(&mut open_png, image::ImageFormat::Png)?;
            upload_image(
                &client,
                "darkroom_index_gen_canvas.png",
                grey_png.into_inner(),
            )
            .await?;
            upload_image(
                &client,
                "darkroom_index_gen_openmask.png",
                open_png.into_inner(),
            )
            .await?;
            json!({
                "1": {"class_type": "LoadImage", "inputs": {"image": "darkroom_index_gen_canvas.png"}},
                "2": {"class_type": "LoadImageMask",
                      "inputs": {"image": "darkroom_index_gen_openmask.png", "channel": "red"}},
                "3": {"class_type": "UnetLoaderGGUF",
                      "inputs": {"unet_name": "flux1-fill-dev-Q8_0.gguf"}},
                "3d": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["3", 0]}},
                "3c": {"class_type": "DualCLIPLoaderGGUF",
                       "inputs": {"clip_name1": "t5-v1_1-xxl-encoder-Q8_0.gguf",
                                   "clip_name2": "clip_l.safetensors", "type": "flux"}},
                "3v": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
                "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["3c", 0]}},
                "4g": {"class_type": "FluxGuidance",
                       "inputs": {"conditioning": ["4", 0], "guidance": 30.0}},
                "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3c", 0]}},
                "6": {"class_type": "InpaintModelConditioning",
                      "inputs": {"positive": ["4g", 0], "negative": ["5", 0], "vae": ["3v", 0],
                                  "pixels": ["1", 0], "mask": ["2", 0], "noise_mask": true}},
                "7": {"class_type": "KSampler",
                      "inputs": {"model": ["3d", 0], "positive": ["6", 0], "negative": ["6", 1],
                                  "latent_image": ["6", 2], "seed": seed, "steps": 28, "cfg": 1.0,
                                  "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3v", 0]}},
                "9": {"class_type": "PreviewImage",
                      "inputs": {"images": ["8", 0]}}
            })
        }
        // Both SDXL tiers generate the same way; the Fooocus patch is an
        // inpainting aid and has nothing to contribute without a hole.
        FillKind::SdxlBase | FillKind::SdxlFooocus => json!({
            "3": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["3", 1]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["3", 1]}},
            "6": {"class_type": "EmptyLatentImage",
                  "inputs": {"width": w, "height": h, "batch_size": 1}},
            "7": {"class_type": "KSampler",
                  "inputs": {"model": ["3", 0], "positive": ["4", 0], "negative": ["5", 0],
                              "latent_image": ["6", 0], "seed": seed, "steps": 28, "cfg": 7.0,
                              "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 2]}},
            "9": {"class_type": "PreviewImage",
                  "inputs": {"images": ["8", 0]}}
        }),
    };

    let mut workflow = workflow;
    if kind == FillKind::Flux {
        apply_loras(&mut workflow, loras, "3", "3d");
    }

    on_progress("Generating...".to_string());
    run_workflow(workflow, &mut on_progress).await
}

/// SeedVR2 restoration: upscales/restores the whole image to
/// `target_short_edge` using the 3B fp16 model.
#[allow(clippy::too_many_arguments)]
pub async fn run_seedvr2(
    app_handle: &tauri::AppHandle,
    state: &AppState,
    model_file: &str,
    input_png: Vec<u8>,
    target_short_edge: u32,
    seed: u64,
    mut on_progress: impl FnMut(String),
) -> Result<Vec<u8>> {
    if !seedvr2_model_present(app_handle, model_file) {
        return Err(anyhow!(
            "The SeedVR2 upscaling model isn't downloaded. Download it in Settings → Model Library → Generative fill and upscaling models."
        ));
    }
    ensure_running(app_handle, &state.comfy_process).await?;
    on_progress("Uploading image to engine...".to_string());
    let client = reqwest::Client::new();
    let input_name = "darkroom_index_seedvr2_input.png";
    upload_image(&client, input_name, input_png).await?;

    let prompt = json!({
        "1": {"class_type": "LoadImage", "inputs": {"image": input_name}},
        "2": {"class_type": "SeedVR2LoadDiTModel",
              "inputs": {"model": model_file, "device": "mps"}},
        // Tiled VAE keeps memory bounded at high resolutions — a full-frame
        // encode of a large photo crashes on MPS.
        "3": {"class_type": "SeedVR2LoadVAEModel",
              "inputs": {"model": "ema_vae_fp16.safetensors", "device": "mps",
                          "encode_tiled": true, "encode_tile_size": 1024,
                          "encode_tile_overlap": 128, "decode_tiled": true,
                          "decode_tile_size": 1024, "decode_tile_overlap": 128}},
        "4": {"class_type": "SeedVR2VideoUpscaler",
              "inputs": {"image": ["1", 0], "dit": ["2", 0], "vae": ["3", 0],
                          "seed": seed, "resolution": target_short_edge,
                          "max_resolution": 0, "batch_size": 1,
                          "uniform_batch_size": false, "color_correction": "lab"}},
        "5": {"class_type": "PreviewImage",
              "inputs": {"images": ["4", 0]}}
    });
    run_workflow(prompt, &mut on_progress).await
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub installed: bool,
}

#[tauri::command]
pub fn get_engine_status(app_handle: tauri::AppHandle) -> EngineStatus {
    EngineStatus {
        installed: is_installed(&app_handle),
    }
}

#[tauri::command]
pub async fn install_ai_engine(app_handle: tauri::AppHandle) -> Result<(), String> {
    let progress_handle = app_handle.clone();
    install_engine(&app_handle, move |msg| {
        let _ = progress_handle.emit("engine-install-progress", msg);
    })
    .await
    .map_err(|e| e.to_string())?;
    let _ = app_handle.emit("engine-install-complete", ());
    Ok(())
}

#[cfg(test)]
mod lora_file_tests {
    use super::looks_like_a_model;
    use std::io::Write;

    fn write(dir: &std::path::Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = dir.join(name);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(bytes).unwrap();
        p
    }

    /// A gated Civitai download writes a small JSON error under the name you
    /// asked for. It must never be offered as a LoRA — it would look fine in
    /// the picker and fail much later, during generation.
    #[test]
    fn an_error_page_is_not_a_model() {
        let dir = std::env::temp_dir().join("rr_lora_test_err");
        let _ = std::fs::create_dir_all(&dir);
        let p = write(
            &dir,
            "gated.safetensors",
            br#"{"error":"Unauthorized","message":"requires you to be logged in"}"#,
        );
        assert!(!looks_like_a_model(&p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_plausible_safetensors_is_accepted() {
        let dir = std::env::temp_dir().join("rr_lora_test_ok");
        let _ = std::fs::create_dir_all(&dir);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&64u64.to_le_bytes());
        bytes.extend_from_slice(&[b'{'; 64]);
        bytes.resize(2_000_000, 0);
        let p = write(&dir, "real.safetensors", &bytes);
        assert!(looks_like_a_model(&p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Big enough, but the declared header runs past the end of the file.
    #[test]
    fn a_corrupt_header_is_rejected() {
        let dir = std::env::temp_dir().join("rr_lora_test_bad");
        let _ = std::fs::create_dir_all(&dir);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.resize(2_000_000, 0);
        let p = write(&dir, "truncated.safetensors", &bytes);
        assert!(!looks_like_a_model(&p));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod lora_tests {
    use super::{LoraSpec, apply_loras};
    use serde_json::json;

    fn graph() -> serde_json::Value {
        json!({
            "3": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux1-fill-dev-Q8_0.gguf"}},
            "3d": {"class_type": "DifferentialDiffusion", "inputs": {"model": ["3", 0]}},
        })
    }

    #[test]
    fn no_loras_leaves_the_graph_alone() {
        let mut g = graph();
        apply_loras(&mut g, &[], "3", "3d");
        assert_eq!(g, graph());
    }

    /// The consumer must be rewired to the LoRA, not left on the raw model —
    /// otherwise the node loads and is silently ignored.
    #[test]
    fn one_lora_is_inserted_and_consumed() {
        let mut g = graph();
        apply_loras(
            &mut g,
            &[LoraSpec {
                name: "ultrareal.safetensors".into(),
                strength: 0.8,
            }],
            "3",
            "3d",
        );
        assert_eq!(g["lora0"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(g["lora0"]["inputs"]["model"], json!(["3", 0]));
        assert_eq!(g["lora0"]["inputs"]["lora_name"], "ultrareal.safetensors");
        assert_eq!(g["3d"]["inputs"]["model"], json!(["lora0", 0]));
    }

    #[test]
    fn several_chain_in_order() {
        let mut g = graph();
        apply_loras(
            &mut g,
            &[
                LoraSpec {
                    name: "a.safetensors".into(),
                    strength: 0.6,
                },
                LoraSpec {
                    name: "b.safetensors".into(),
                    strength: 0.4,
                },
            ],
            "3",
            "3d",
        );
        assert_eq!(g["lora0"]["inputs"]["model"], json!(["3", 0]));
        assert_eq!(g["lora1"]["inputs"]["model"], json!(["lora0", 0]));
        assert_eq!(g["3d"]["inputs"]["model"], json!(["lora1", 0]));
    }

    /// A LoRA toggled on but dialled to zero should cost nothing at all.
    #[test]
    fn zero_strength_is_skipped_entirely() {
        let mut g = graph();
        apply_loras(
            &mut g,
            &[LoraSpec {
                name: "a.safetensors".into(),
                strength: 0.0,
            }],
            "3",
            "3d",
        );
        assert!(
            g.get("lora0").is_none(),
            "a zero-strength LoRA should not be loaded"
        );
        assert_eq!(g["3d"]["inputs"]["model"], json!(["3", 0]));
    }
}

#[cfg(test)]
mod engine_file_tests {
    use super::*;

    #[test]
    fn only_our_own_engine_files_are_ours() {
        for name in [
            "darkroom_index_fill_00012_.png",
            "darkroom_index_gen_00001_.png",
            "darkroom_index_seedvr2_00003_.png",
            "rapidraw_fill_00244_.png",
            "rapidraw_seedvr2_00106_.png",
        ] {
            assert!(is_our_engine_file("output", name), "{name}");
        }
        for name in [
            "rapidraw_ab_00001_.png",
            "rapidraw_testbase_00001_.png",
            "ab_normal_00001_.png",
            "tile_out_0_00001_.png",
            "darkroom_index_fill_.png",
            "darkroom_index_fill_00012_.png.bak",
            "_output_images_will_be_put_here",
        ] {
            assert!(!is_our_engine_file("output", name), "{name}");
        }
        assert!(is_our_engine_file("input", "darkroom_index_fill_image.png"));
        assert!(is_our_engine_file("input", "rapidraw_gen_openmask.png"));
        assert!(!is_our_engine_file(
            "input",
            "rapidraw_ab_20260825-214332_image.png"
        ));
        assert!(!is_our_engine_file("input", "fill_img.png"));
        assert!(!is_our_engine_file(
            "models",
            "darkroom_index_fill_image.png"
        ));
    }

    #[test]
    fn tidying_removes_only_our_old_files() {
        let comfy = std::env::temp_dir().join(format!("di_engine_tidy_{}", std::process::id()));
        let _ = fs::remove_dir_all(&comfy);
        for folder in ["input", "output", "temp"] {
            fs::create_dir_all(comfy.join(folder)).unwrap();
        }
        let ours = comfy.join("output/darkroom_index_fill_00001_.png");
        let theirs = comfy.join("output/ab_normal_00001_.png");
        let input = comfy.join("input/darkroom_index_fill_mask.png");
        let elsewhere = comfy.join("temp/darkroom_index_fill_00001_.png");
        for p in [&ours, &theirs, &input, &elsewhere] {
            fs::write(p, b"png").unwrap();
        }
        // Too new: nothing goes.
        tidy_engine_files(&comfy, Duration::from_secs(3600));
        assert!(ours.exists() && input.exists());
        // Old enough: ours go, nothing else does.
        tidy_engine_files(&comfy, Duration::ZERO);
        assert!(!ours.exists() && !input.exists());
        assert!(theirs.exists() && elsewhere.exists());
        let _ = fs::remove_dir_all(&comfy);
    }
}
