//! Cross-platform update system (Phase 1).
//!
//! Source: **GitHub Releases only**. Stable SemVer releases only; drafts and
//! prereleases are rejected. No automatic installation or restart without
//! explicit user action. Network work runs on background threads; the UI is
//! never blocked. SHA-256 verifies *integrity*, not publisher authenticity
//! (future release-signature verification can layer on top). Safe update:
//! never execute downloaded content before verification; never delete/overwrite
//! user documents; preserve the old installation until the new one is staged.
#![allow(clippy::result_large_err)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------- identity

/// GitHub repository owner. `origin = git@github.com:MohammedNaser28/drawer.git`;
/// **`gh repo view` confirms `origin` redirects to canonical
/// `MohammedNaser28/draft-studio`.** Override at build time with
/// `DRAFT_STUDIO_GITHUB_OWNER`. Never hardcoded to an app *version*.
pub const GITHUB_OWNER: &str = match option_env!("DRAFT_STUDIO_GITHUB_OWNER") {
    Some(v) => v,
    None => "MohammedNaser28",
};
/// GitHub repository name (see `GITHUB_OWNER`; override `DRAFT_STUDIO_GITHUB_REPO`).
pub const GITHUB_REPO: &str = match option_env!("DRAFT_STUDIO_GITHUB_REPO") {
    Some(v) => v,
    None => "draft-studio",
};
/// GitHub official latest-release endpoint.
pub fn latest_release_url() -> String {
    format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest")
}
/// Application current version, from Cargo at compile time (not hardcoded here).
pub fn current_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

const USER_AGENT: &str = concat!("DraftStudio-Updater/", env!("CARGO_PKG_VERSION"));
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const CHECK_TIMEOUT: Duration = Duration::from_secs(20);

// ---------------------------------------------------------------- release model

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    /// HTTPS GitHub release-asset download URL.
    pub download_url: String,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateInfo {
    /// Stable semantic version (no prerelease/build).
    pub version: String,
    pub tag_name: String,
    pub title: String,
    pub notes: String,
    pub html_url: String,
    pub published_at: String,
    pub assets: Vec<ReleaseAsset>,
}

// ---------------------------------------------------------------- platform

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    LinuxX86_64,
    MacOSUniversal,
    WindowsX86_64,
    Unsupported,
}

pub fn current_platform() -> Platform {
    let arch_x64 = std::env::consts::ARCH == "x86_64";
    if cfg!(target_os = "linux") && arch_x64 {
        Platform::LinuxX86_64
    } else if cfg!(target_os = "macos") {
        // release ships universal (aarch64 + x86_64)
        Platform::MacOSUniversal
    } else if cfg!(target_os = "windows") && arch_x64 {
        Platform::WindowsX86_64
    } else {
        Platform::Unsupported
    }
}

/// Asset name suffix (matched via `str::ends_with`; release tag version may vary).
pub fn asset_suffix(platform: Platform) -> Option<&'static str> {
    match platform {
        Platform::LinuxX86_64 => Some("-linux-x86_64.AppImage"),
        Platform::MacOSUniversal => Some("-macos-universal.dmg"),
        Platform::WindowsX86_64 => Some("-windows-x86_64.zip"),
        Platform::Unsupported => None,
    }
}

// ---------------------------------------------------------------- errors

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateError {
    Unsupported(String),
    Network(String),
    RateLimited(String),
    Malformed(String),
    NoStableRelease(String),
    MissingAsset(String),
    MissingChecksum(String),
    ChecksumMismatch { expected: String, actual: String },
    Cancelled,
    Download(String),
    Install(String),
    UnsafeUrl(String),
    NonWritable(String),
    Io(String),
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UpdateError::Unsupported(m) => write!(f, "unsupported: {m}"),
            UpdateError::Network(m) => write!(f, "network error: {m}"),
            UpdateError::RateLimited(m) => write!(f, "GitHub rate limited: {m}"),
            UpdateError::Malformed(m) => write!(f, "malformed release response: {m}"),
            UpdateError::NoStableRelease(m) => write!(f, "no stable release found: {m}"),
            UpdateError::MissingAsset(m) => write!(f, "update asset missing: {m}"),
            UpdateError::MissingChecksum(m) => write!(f, "checksum file missing: {m}"),
            UpdateError::ChecksumMismatch { expected, actual } => {
                write!(f, "SHA-256 mismatch: expected {expected}, got {actual}")
            }
            UpdateError::Cancelled => write!(f, "cancelled"),
            UpdateError::Download(m) => write!(f, "download failed: {m}"),
            UpdateError::Install(m) => write!(f, "install failed: {m}"),
            UpdateError::UnsafeUrl(m) => write!(f, "unsafe URL rejected: {m}"),
            UpdateError::NonWritable(m) => write!(f, "install location not writable: {m}"),
            UpdateError::Io(m) => write!(f, "io error: {m}"),
        }
    }
}

impl std::error::Error for UpdateError {}

// ---------------------------------------------------------------- state machine

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate,
    UpdateAvailable,
    Downloading {
        received: u64,
        total: Option<u64>,
    },
    Verifying,
    ReadyToInstall,
    // ---- Phase 2 ----
    /// staging + validation succeeded; separate helper spawned; app is exiting
    WaitingForApplicationExit,
    Installing,
    /// replacement staged/performed; explicit restart to use it
    RestartRequired,
    /// installation completed successfully (restart to run new version)
    InstallationSucceeded,
    /// rolling back a failed replacement to the previous installation
    RollingBack,
    /// restore previous installation after failure
    Failed(String),
    Unsupported(String),
}

// ---------------------------------------------------------------- SemVer

/// Strictly parse a **stable** SemVer version. Accepts a leading `v`. Rejects
/// any prerelease identifier (`-beta`, `-alpha`, `-rc`, `-preview`, `-dev`, …).
pub fn parse_stable_version(tag: &str) -> Result<semver::Version, UpdateError> {
    let raw = tag.trim().strip_prefix('v').unwrap_or(tag.trim());
    let raw = raw.trim();
    // Defensive explicit rejection before semver parsing.
    if raw.contains('-') {
        // could be prerelease or build; reject prerelease forms; build metadata `+` ok below
        let base = raw.split('+').next().unwrap_or(raw);
        if base.contains('-') {
            return Err(UpdateError::NoStableRelease(format!(
                "prerelease rejected: {tag}"
            )));
        }
    }
    let v = semver::Version::parse(raw)
        .map_err(|e| UpdateError::Malformed(format!("invalid semver '{tag}': {e}")))?;
    if !v.pre.is_empty() {
        return Err(UpdateError::NoStableRelease(format!(
            "prerelease rejected: {tag}"
        )));
    }
    Ok(v)
}

pub fn is_newer_stable(latest_tag: &str, current_version: &str) -> Result<bool, UpdateError> {
    let latest = parse_stable_version(latest_tag)?;
    let current = semver::Version::parse(
        current_version
            .trim()
            .strip_prefix('v')
            .unwrap_or(current_version),
    )
    .map_err(|e| {
        UpdateError::Malformed(format!("invalid current version '{current_version}': {e}"))
    })?;
    Ok(latest > current)
}

// ---------------------------------------------------------------- release parsing

/// Parse GitHub `GET /releases/latest` response. Rejects drafts, prereleases,
/// and non-stable-SemVer tags. Source archives are never returned as assets.
pub fn parse_latest_release(json: &str) -> Result<UpdateInfo, UpdateError> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| UpdateError::Malformed(e.to_string()))?;

    if !v.is_object() {
        return Err(UpdateError::Malformed("expected JSON object".into()));
    }
    if v.get("draft").and_then(|d| d.as_bool()).unwrap_or(false) {
        return Err(UpdateError::NoStableRelease(
            "draft release rejected".into(),
        ));
    }
    if v.get("prerelease")
        .and_then(|d| d.as_bool())
        .unwrap_or(false)
    {
        return Err(UpdateError::NoStableRelease("prerelease rejected".into()));
    }

    let tag_name = v
        .get("tag_name")
        .and_then(|t| t.as_str())
        .ok_or_else(|| UpdateError::Malformed("missing tag_name".into()))?
        .to_string();
    let version = parse_stable_version(&tag_name)?; // rejects prerelease tags

    let str_field = |key: &str| {
        v.get(key)
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string()
    };

    let mut assets = Vec::new();
    if let Some(arr) = v.get("assets").and_then(|a| a.as_array()) {
        for a in arr {
            let name = a
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let download_url = a
                .get("browser_download_url")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let size = a.get("size").and_then(|x| x.as_u64()).unwrap_or(0);
            if name.is_empty() || download_url.is_empty() {
                continue; // skip malformed asset entries
            }
            // never treat source archives as application binaries
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".zip") && (lower.contains("source") || lower.starts_with("source"))
            {
                continue;
            }
            if is_source_archive_name(&lower) {
                continue;
            }
            assets.push(ReleaseAsset {
                name,
                download_url,
                size,
            });
        }
    }

    Ok(UpdateInfo {
        version: version.to_string(),
        tag_name,
        title: str_field("name"),
        notes: str_field("body"),
        html_url: str_field("html_url"),
        published_at: str_field("published_at"),
        assets,
    })
}

fn is_source_archive_name(lower_name: &str) -> bool {
    // GitHub auto-generates `Source code (zip)` / `Source code (tar.gz)`; also
    // reject explicit source packages. App binaries keep their real names.
    lower_name == "source code (zip)"
        || lower_name == "source code (tar.gz)"
        || lower_name.ends_with(".tar.gz")
        || lower_name.ends_with(".tgz")
        || (lower_name.contains("source") && !lower_name.contains("draft"))
}

// ---------------------------------------------------------------- asset selection

/// Find `{asset}` + matching `{asset}.sha256` sidecar for `platform`. Errors
/// clearly if either is missing; never falls back to another file.
pub fn select_platform_asset(
    info: &UpdateInfo,
    platform: Platform,
) -> Result<(ReleaseAsset, ReleaseAsset), UpdateError> {
    let suffix = asset_suffix(platform).ok_or_else(|| {
        UpdateError::Unsupported(format!("platform {platform:?} has no update artifact"))
    })?;

    let artifact = info
        .assets
        .iter()
        .find(|a| a.name.ends_with(suffix) && !a.name.ends_with(".sha256"))
        .cloned()
        .ok_or_else(|| {
            UpdateError::MissingAsset(format!(
                "no asset matching '*{suffix}' in release {}",
                info.tag_name
            ))
        })?;

    let checksum_name = format!("{}.sha256", artifact.name);
    let checksum = info
        .assets
        .iter()
        .find(|a| a.name == checksum_name)
        .cloned()
        .ok_or_else(|| {
            UpdateError::MissingChecksum(format!("no checksum sidecar '{checksum_name}'"))
        })?;

    validate_github_https_url(&artifact.download_url)?;
    validate_github_https_url(&checksum.download_url)?;

    Ok((artifact, checksum))
}

/// Only allow HTTPS GitHub release-asset URLs. No shell, no untrusted hosts.
pub fn validate_github_https_url(url: &str) -> Result<(), UpdateError> {
    let url = url.trim();
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| UpdateError::UnsafeUrl(format!("non-HTTPS url rejected: {url}")))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_ok = host == "github.com"
        || host.ends_with(".github.com")
        || host == "objects.githubusercontent.com"
        || host.ends_with(".githubusercontent.com");
    if !host_ok {
        return Err(UpdateError::UnsafeUrl(format!(
            "non-GitHub host rejected: {url}"
        )));
    }
    // no whitespace/control chars
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(UpdateError::UnsafeUrl(format!(
            "illegal characters in url: {url}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------- HTTP

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .timeout_global(Some(timeout))
            .timeout_connect(Some(timeout))
            .build(),
    )
}

fn map_http_err(e: ureq::Error) -> UpdateError {
    match e {
        ureq::Error::StatusCode(429) => UpdateError::RateLimited("HTTP 429".into()),
        ureq::Error::StatusCode(403) => {
            UpdateError::RateLimited("HTTP 403 (forbidden/rate limit)".into())
        }
        ureq::Error::StatusCode(404) => {
            UpdateError::NoStableRelease("HTTP 404 no latest release".into())
        }
        ureq::Error::StatusCode(code) => UpdateError::Network(format!("HTTP {code}")),
        ureq::Error::Timeout(t) => UpdateError::Network(format!("timeout: {t}")),
        ureq::Error::Io(e) => UpdateError::Network(format!("io: {e}")),
        ureq::Error::BadUri(m) => UpdateError::UnsafeUrl(m),
        other => UpdateError::Network(other.to_string()),
    }
}

/// Fetch + parse the latest stable release. **Async at call site; never call on
/// the UI thread.** Uses timeouts + a reasonable User-Agent.
pub fn fetch_latest_release() -> Result<UpdateInfo, UpdateError> {
    let url = latest_release_url();
    validate_github_https_url(&url)?;
    let resp = agent(CHECK_TIMEOUT)
        .get(&url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .call()
        .map_err(map_http_err)?;
    let mut body = resp.into_body();
    let text = body
        .read_to_string()
        .map_err(|e| UpdateError::Network(e.to_string()))?;
    parse_latest_release(&text)
}

// ---------------------------------------------------------------- SHA-256

pub fn sha256_hex_of_file(path: &Path) -> Result<String, UpdateError> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).map_err(|e| UpdateError::Io(e.to_string()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| UpdateError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn sha256_hex_of_bytes(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(data);
    hex_encode(&h.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Parse a `.sha256` sidecar: `<hex>  <filename>`. Returns lowercase hex.
pub fn parse_sha256_sidecar(contents: &str) -> Result<String, UpdateError> {
    let token = contents
        .split_whitespace()
        .next()
        .ok_or_else(|| UpdateError::MissingChecksum("empty checksum file".into()))?;
    let token = token.trim();
    if token.len() != 64 || !token.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(UpdateError::Malformed(format!(
            "invalid sha256 digest '{token}'"
        )));
    }
    Ok(token.to_ascii_lowercase())
}

// ---------------------------------------------------------------- download

/// Stream `url` to `dest` (temporary file). Progress via `progress(received, total)`.
/// Honors `cancel`. On cancel/error the partial file is removed. Never loads
/// the whole artifact in memory.
pub fn download_to_file(
    url: &str,
    dest: &Path,
    cancel: &Arc<AtomicBool>,
    progress: impl FnMut(u64, Option<u64>),
) -> Result<(), UpdateError> {
    validate_github_https_url(url)?;
    let resp = agent(HTTP_TIMEOUT)
        .get(url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "application/octet-stream")
        .call()
        .map_err(map_http_err)?;

    let total = resp.body().content_length();
    let reader = resp.into_body().into_reader();
    download_stream(reader, total, dest, cancel, progress)
}

/// Pure streaming core (mockable; no network). On cancel/error the partial
/// file at `dest` is removed.
pub fn download_stream(
    mut reader: impl Read,
    total: Option<u64>,
    dest: &Path,
    cancel: &Arc<AtomicBool>,
    mut progress: impl FnMut(u64, Option<u64>),
) -> Result<(), UpdateError> {
    let cleanup = |dest: &Path| {
        let _ = std::fs::remove_file(dest);
    };

    let mut file = std::fs::File::create(dest).map_err(|e| {
        let _ = std::fs::remove_file(dest);
        UpdateError::Io(e.to_string())
    })?;

    let mut received: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    progress(0, total);
    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            cleanup(dest);
            return Err(UpdateError::Cancelled);
        }
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                drop(file);
                cleanup(dest);
                return Err(UpdateError::Download(format!("stream interrupted: {e}")));
            }
        };
        if let Err(e) = file.write_all(&buf[..n]) {
            drop(file);
            cleanup(dest);
            return Err(UpdateError::Download(format!("write failed: {e}")));
        }
        received += n as u64;
        progress(received, total);
    }
    file.flush().map_err(|e| {
        cleanup(dest);
        UpdateError::Download(e.to_string())
    })?;
    drop(file);
    Ok(())
}

// ---------------------------------------------------------------- verification

pub fn verify_checksum(artifact: &Path, checksum_url: &str) -> Result<(), UpdateError> {
    validate_github_https_url(checksum_url)?;
    let resp = agent(HTTP_TIMEOUT)
        .get(checksum_url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "text/plain, application/octet-stream, */*")
        .call()
        .map_err(map_http_err)?;
    let mut body = resp.into_body();
    let text = body
        .read_to_string()
        .map_err(|e| UpdateError::Network(e.to_string()))?;
    verify_checksum_text(artifact, &text)
}

/// Verify `artifact` against raw sidecar text (mockable; no network). On
/// mismatch, reject + remove invalid temporary artifact.
pub fn verify_checksum_text(artifact: &Path, sidecar: &str) -> Result<(), UpdateError> {
    let expected = parse_sha256_sidecar(sidecar)?;
    verify_artifact_checksum(artifact, &expected)
}

/// Verify `artifact` against an already-known lowercase hex digest.
pub fn verify_artifact_checksum(artifact: &Path, expected_hex: &str) -> Result<(), UpdateError> {
    let actual = sha256_hex_of_file(artifact)?;
    if expected_hex.trim().eq_ignore_ascii_case(&actual) {
        Ok(())
    } else {
        let _ = std::fs::remove_file(artifact);
        Err(UpdateError::ChecksumMismatch {
            expected: expected_hex.trim().to_ascii_lowercase(),
            actual,
        })
    }
}

// ---------------------------------------------------------------- install

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallOutcome {
    /// Replacement staged; restart to run the new version.
    RestartRequired,
    /// separate helper spawned; app will exit; helper replaces + relaunches
    ScheduledForInstall,
    /// In-app replacement not safe/reliable here; user must install manually.
    ManualHandoff(String),
    /// Platform/location unsupported; artifact remains downloaded + verified.
    Unsupported(String),
}

pub fn temp_artifact_path(asset_name: &str) -> PathBuf {
    let safe = asset_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    let dir = std::env::temp_dir().join("draft-studio-update");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(safe)
}

/// Install a verified artifact. Safe defaults per platform.
pub fn install_update(artifact: &Path, platform: Platform) -> Result<InstallOutcome, UpdateError> {
    match platform {
        Platform::LinuxX86_64 => install_linux_appimage(artifact),
        Platform::WindowsX86_64 => crate::update_install::schedule_windows(artifact),
        Platform::MacOSUniversal => crate::update_install::schedule_macos(artifact),
        Platform::Unsupported => Ok(InstallOutcome::Unsupported(
            "This platform has no packaged update artifact; downloaded file is verified but \
             must be installed manually."
                .into(),
        )),
    }
}

/// Linux AppImage self-update: stage in the same directory, atomic rename,
/// backup + restore-on-failure, never overwrite running inode. Running app
/// keeps working; new version applies on restart. Detects non-writable /
/// unsupported install locations.
fn install_linux_appimage(artifact: &Path) -> Result<InstallOutcome, UpdateError> {
    let appimage = match std::env::var("APPIMAGE") {
        Ok(p) if !p.is_empty() => PathBuf::from(p),
        _ => {
            return Ok(InstallOutcome::Unsupported(
                "not running as a packaged AppImage (APPIMAGE unset); verified update staged, \
                 install manually"
                    .into(),
            ));
        }
    };
    let target = appimage.clone();
    if !target.is_file() {
        return Ok(InstallOutcome::Unsupported(format!(
            "AppImage not found at {}; install manually",
            target.display()
        )));
    }
    if artifact == target {
        return Err(UpdateError::Install("artifact is the target".into()));
    }
    let parent = target
        .parent()
        .ok_or_else(|| UpdateError::NonWritable("no parent dir".into()))?;
    if !dir_is_writable(parent) {
        return Ok(InstallOutcome::Unsupported(format!(
            "install location {} is not writable; reinstall with write access or install manually",
            parent.display()
        )));
    }

    // Stage verified artifact in the SAME directory (rename across fs would fail).
    let staged = parent.join(format!(
        ".{}.staged-{}",
        target
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "update".into()),
        std::process::id()
    ));
    std::fs::copy(artifact, &staged)
        .map_err(|e| UpdateError::Install(format!("stage copy: {e}")))?;
    set_executable(&staged);

    // Backup current; recoverable.
    let backup = target.with_extension(format!(
        "{}.bak",
        target
            .extension()
            .map(|e| e.to_string_lossy().into_owned())
            .unwrap_or_else(|| "AppImage".into())
    ));
    let _ = std::fs::remove_file(&backup); // clear stale backup; never rename-over

    // Safe two-step replacement; never rename *over* the running executable and
    // never execute anything before verification:
    //   1) move old aside (it's preserved in `backup`)  2) move staged in.
    // Running process keeps its original inode; new version applies on restart.
    if let Err(e) = std::fs::rename(&target, &backup) {
        let _ = std::fs::remove_file(&staged);
        return Err(UpdateError::Install(format!(
            "could not move current aside: {e}"
        )));
    }
    match std::fs::rename(&staged, &target) {
        Ok(()) => Ok(InstallOutcome::RestartRequired),
        Err(e) => {
            // recover: restore previous installation
            let _ = std::fs::rename(&backup, &target);
            let _ = std::fs::remove_file(&staged);
            Err(UpdateError::Install(format!("install rename failed: {e}")))
        }
    }
}

fn dir_is_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".draft-studio-write-probe-{}", std::process::id()));
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[cfg(unix)]
fn set_executable(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(meta) = std::fs::metadata(p) {
        let mut perms = meta.permissions();
        perms.set_mode(0o755);
        let _ = std::fs::set_permissions(p, perms);
    }
}
#[cfg(not(unix))]
fn set_executable(_p: &Path) {}

// ---------------------------------------------------------------- persistence (last successful check)

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UpdateCheckCache {
    /// RFC3339-ish last successful check time (string to stay format-agnostic).
    pub last_successful_check: Option<String>,
    /// Last cached release info, if any.
    pub cached_release: Option<UpdateInfo>,
    /// Whether an update was last known available.
    pub last_known_update_available: bool,
}

fn update_cache_path() -> PathBuf {
    crate::export::data_dir().join("update-check.json")
}

pub fn load_update_cache() -> UpdateCheckCache {
    match std::fs::read_to_string(update_cache_path()) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
        Err(_) => UpdateCheckCache::default(),
    }
}

pub fn save_update_cache(cache: &UpdateCheckCache) {
    let dir = crate::export::data_dir();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(s) = serde_json::to_string_pretty(cache) {
        let _ = std::fs::write(update_cache_path(), s);
    }
}

// ---------------------------------------------------------------- background worker

/// Messages from background workers to the UI thread.
pub enum UpdateMsg {
    Checked(Result<UpdateInfo, UpdateError>),
    Progress { received: u64, total: Option<u64> },
    Downloaded { artifact: PathBuf },
    Verified { artifact: PathBuf },
    Installed(InstallOutcome),
    Failed(UpdateError),
}

/// Spawn a background latest-release check. Repaints on completion. Never
/// blocks UI. No async runtime; `std::thread` + `mpsc`.
pub fn spawn_check(ctx: egui::Context) -> mpsc::Receiver<UpdateMsg> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("draft-studio-update-check".into())
        .spawn(move || {
            let res = fetch_latest_release();
            let _ = tx.send(UpdateMsg::Checked(res));
            ctx.request_repaint();
        })
        .expect("spawn update check thread");
    rx
}

pub struct DownloadHandle {
    pub rx: mpsc::Receiver<UpdateMsg>,
    pub cancel: Arc<AtomicBool>,
    pub thread: Option<std::thread::JoinHandle<()>>,
}

/// Spawn a background download + SHA-256 verify (+ optional install). Streams to
/// a temp file; cancellable; removes invalid temporaries; repaints.
pub fn spawn_download_verify(
    ctx: egui::Context,
    artifact: ReleaseAsset,
    checksum: ReleaseAsset,
    platform: Platform,
    auto_install: bool,
) -> DownloadHandle {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel.clone();
    let dest = temp_artifact_path(&artifact.name);
    let thread = std::thread::Builder::new()
        .name("draft-studio-update-download".into())
        .spawn(move || {
            let send = |m: UpdateMsg| {
                let _ = tx.send(m);
                ctx.request_repaint();
            };
            // download stream
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let cancel_progress = cancel_worker.clone();
            let res = download_to_file(
                &artifact.download_url,
                &dest,
                &cancel_worker,
                move |received, total| {
                    let _ = progress_tx.send(UpdateMsg::Progress { received, total });
                    progress_ctx.request_repaint();
                    let _ = &cancel_progress;
                },
            );
            match res {
                Ok(()) => {}
                Err(UpdateError::Cancelled) => {
                    let _ = std::fs::remove_file(&dest);
                    send(UpdateMsg::Failed(UpdateError::Cancelled));
                    return;
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&dest);
                    send(UpdateMsg::Failed(e));
                    return;
                }
            }
            send(UpdateMsg::Downloaded {
                artifact: dest.clone(),
            });
            // verify integrity before anything can be installed
            if let Err(e) = verify_checksum(&dest, &checksum.download_url) {
                let _ = std::fs::remove_file(&dest);
                send(UpdateMsg::Failed(e));
                return;
            }
            send(UpdateMsg::Verified {
                artifact: dest.clone(),
            });
            if auto_install {
                match install_update(&dest, platform) {
                    Ok(outcome) => send(UpdateMsg::Installed(outcome)),
                    Err(e) => send(UpdateMsg::Failed(e)),
                }
            }
        })
        .expect("spawn update download thread");
    DownloadHandle {
        rx,
        cancel,
        thread: Some(thread),
    }
}

// ---------------------------------------------------------------- manager

pub struct UpdateManager {
    pub state: UpdateState,
    pub available: Option<UpdateInfo>,
    pub artifact: Option<ReleaseAsset>,
    pub checksum: Option<ReleaseAsset>,
    pub downloaded_artifact: Option<PathBuf>,
    pub last_successful_check: Option<String>,
    pub progress_received: u64,
    pub progress_total: Option<u64>,
    pub notice: Option<String>,
    pub platform: Platform,
    pub cache: UpdateCheckCache,
    check_rx: Option<mpsc::Receiver<UpdateMsg>>,
    download: Option<DownloadHandle>,
    /// Result of a manual-handoff install message.
    pub install_notice: Option<String>,
}

impl UpdateManager {
    pub fn new() -> Self {
        let cache = load_update_cache();
        let mut m = Self {
            state: UpdateState::Idle,
            available: cache.cached_release.clone(),
            artifact: None,
            checksum: None,
            downloaded_artifact: None,
            last_successful_check: cache.last_successful_check.clone(),
            progress_received: 0,
            progress_total: None,
            notice: None,
            platform: current_platform(),
            cache,
            check_rx: None,
            download: None,
            install_notice: None,
        };
        if !matches!(m.platform, Platform::Unsupported) {
            // ready
        } else {
            m.state = UpdateState::Unsupported("no packaged artifact for this platform".into());
        }
        m
    }

    pub fn current_version(&self) -> &'static str {
        current_version()
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self.state,
            UpdateState::Checking
                | UpdateState::Downloading { .. }
                | UpdateState::Verifying
                | UpdateState::Installing
        )
    }

    pub fn can_download(&self) -> bool {
        self.state == UpdateState::UpdateAvailable
            && self.artifact.is_some()
            && self.checksum.is_some()
    }

    pub fn can_install(&self) -> bool {
        self.state == UpdateState::ReadyToInstall && self.downloaded_artifact.is_some()
    }

    /// Explicit user action. Never blocks UI; nothing is installed automatically.
    pub fn start_check(&mut self, ctx: &egui::Context) {
        if self.is_busy() {
            return;
        }
        if matches!(self.platform, Platform::Unsupported) {
            // still allow checking latest release info; install will be Unsupported
        }
        self.state = UpdateState::Checking;
        self.notice = None;
        self.check_rx = Some(spawn_check(ctx.clone()));
    }

    /// Explicit user action. Never blocks UI.
    pub fn start_download(&mut self, ctx: &egui::Context) {
        if self.state != UpdateState::UpdateAvailable {
            return;
        }
        let (artifact, checksum) = match (self.artifact.clone(), self.checksum.clone()) {
            (Some(a), Some(c)) => (a, c),
            _ => {
                self.state = UpdateState::Failed("update artifact or checksum missing".into());
                return;
            }
        };
        self.progress_received = 0;
        self.progress_total = Some(artifact.size);
        self.state = UpdateState::Downloading {
            received: 0,
            total: self.progress_total,
        };
        self.download = Some(spawn_download_verify(
            ctx.clone(),
            artifact,
            checksum,
            self.platform,
            false, // install is a separate explicit step
        ));
    }

    pub fn cancel_download(&mut self) {
        if let Some(d) = &self.download {
            d.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Explicit user action. Separate from download; nothing auto-installed.
    pub fn start_install(&mut self, ctx: &egui::Context) {
        let Some(artifact) = self.downloaded_artifact.clone() else {
            self.state = UpdateState::Failed("nothing staged to install".into());
            return;
        };
        self.state = UpdateState::Installing;
        match install_update(&artifact, self.platform) {
            Ok(outcome) => self.apply_install_outcome(outcome),
            Err(e) => self.state = UpdateState::Failed(e.to_string()),
        }
        // Request app shutdown ONLY after staging + validation succeeded; helper
        // then replaces files after we exit. App isn't interrupted beforehand.
        if self.state == UpdateState::WaitingForApplicationExit {
            crate::update_install::request_app_shutdown(ctx);
        }
    }

    fn apply_install_outcome(&mut self, outcome: InstallOutcome) {
        match outcome {
            InstallOutcome::RestartRequired => {
                self.state = UpdateState::RestartRequired;
                self.install_notice = None;
            }
            InstallOutcome::ScheduledForInstall => {
                // separate helper spawned; app will exit; helper replaces + relaunches
                self.state = UpdateState::WaitingForApplicationExit;
            }
            InstallOutcome::ManualHandoff(msg) | InstallOutcome::Unsupported(msg) => {
                // downloaded + verified; not installed; honest handoff
                self.state = UpdateState::ReadyToInstall;
                self.install_notice = Some(msg.clone());
                self.notice = Some(msg);
            }
        }
    }

    /// Drain background messages; cheap; no UI thread blocking. Call each frame.
    pub fn poll(&mut self, _ctx: &egui::Context) {
        // drain check channel first (borrow ends before mutating self)
        let mut checked: Option<Result<UpdateInfo, UpdateError>> = None;
        if let Some(rx) = &self.check_rx {
            while let Ok(msg) = rx.try_recv() {
                if let UpdateMsg::Checked(res) = msg {
                    checked = Some(res);
                }
            }
        }
        if let Some(res) = checked {
            match res {
                Ok(info) => self.on_check_ok(info),
                Err(e) => self.state = UpdateState::Failed(e.to_string()),
            }
            self.check_rx = None;
        }

        // collect then handle to satisfy borrow checker
        let mut drained: Vec<UpdateMsg> = Vec::new();
        let mut clear_download = false;
        if let Some(d) = &self.download {
            while let Ok(m) = d.rx.try_recv() {
                drained.push(m);
            }
        }
        for m in drained {
            match m {
                UpdateMsg::Progress { received, total } => {
                    self.progress_received = received;
                    if total.is_some() {
                        self.progress_total = total;
                    }
                    self.state = UpdateState::Downloading {
                        received,
                        total: self.progress_total,
                    };
                }
                UpdateMsg::Downloaded { .. } => {
                    self.state = UpdateState::Verifying;
                }
                UpdateMsg::Verified { artifact } => {
                    self.downloaded_artifact = Some(artifact);
                    self.state = UpdateState::ReadyToInstall;
                }
                UpdateMsg::Installed(outcome) => {
                    self.apply_install_outcome(outcome);
                    clear_download = true;
                }
                UpdateMsg::Failed(e) => {
                    if e == UpdateError::Cancelled {
                        self.state = UpdateState::UpdateAvailable;
                    } else {
                        self.state = UpdateState::Failed(e.to_string());
                    }
                    clear_download = true;
                }
                UpdateMsg::Checked(_) => {}
            }
        }
        if clear_download {
            self.download = None;
        }
    }

    fn on_check_ok(&mut self, info: UpdateInfo) {
        // stable-only already enforced; compare versions
        let newer = match is_newer_stable(&info.tag_name, current_version()) {
            Ok(n) => n,
            Err(e) => {
                self.state = UpdateState::Failed(e.to_string());
                return;
            }
        };
        // persist last successful check
        let now = now_epoch_ms_string();
        self.last_successful_check = Some(now.clone());
        self.cache.last_successful_check = Some(now);
        self.cache.cached_release = Some(info.clone());
        self.cache.last_known_update_available = newer;
        save_update_cache(&self.cache);

        if newer {
            // select platform asset; report clearly if missing
            match select_platform_asset(&info, self.platform) {
                Ok((artifact, checksum)) => {
                    self.artifact = Some(artifact);
                    self.checksum = Some(checksum);
                    self.available = Some(info);
                    self.state = UpdateState::UpdateAvailable;
                }
                Err(e) => {
                    self.available = Some(info);
                    self.artifact = None;
                    self.checksum = None;
                    // update exists but no usable artifact for this platform
                    self.state = UpdateState::Unsupported(e.to_string());
                }
            }
        } else {
            self.available = None;
            self.artifact = None;
            self.checksum = None;
            self.state = UpdateState::UpToDate;
        }
    }

    pub fn clear_finished_download(&mut self) {
        self.download = None;
    }
}

impl Default for UpdateManager {
    fn default() -> Self {
        Self::new()
    }
}

pub fn now_epoch_ms_string() -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    ms.to_string()
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    // ---- helpers ----
    fn asset(name: &str) -> ReleaseAsset {
        ReleaseAsset {
            name: name.into(),
            download_url: format!(
                "https://github.com/MohammedNaser28/drawer/releases/download/v9.9.9/{name}"
            ),
            size: 100,
        }
    }

    fn release_with_assets(tag: &str, names: &[&str]) -> UpdateInfo {
        UpdateInfo {
            version: parse_stable_version(tag)
                .map(|v| v.to_string())
                .unwrap_or_default(),
            tag_name: tag.into(),
            title: "t".into(),
            notes: "n".into(),
            html_url: "https://github.com/MohammedNaser28/drawer/releases/tag/x".into(),
            published_at: "".into(),
            assets: names.iter().map(|n| asset(n)).collect(),
        }
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    // ---- stable SemVer parsing + comparison ----
    #[test]
    fn stable_version_parsing() {
        assert_eq!(
            parse_stable_version("v0.2.0").unwrap(),
            semver::Version::new(0, 2, 0)
        );
        assert_eq!(
            parse_stable_version("0.2.0").unwrap(),
            semver::Version::new(0, 2, 0)
        );
        assert_eq!(
            parse_stable_version("  v1.2.3 ").unwrap(),
            semver::Version::new(1, 2, 3)
        );
        assert!(parse_stable_version("0.2").is_err());
        assert!(parse_stable_version("0.2.0.0").is_err());
        assert!(parse_stable_version("foo").is_err());
        assert!(parse_stable_version("").is_err());
        assert!(parse_stable_version("v").is_err());
        assert!(parse_stable_version("1.0").is_err());
    }

    #[test]
    fn prerelease_rejected() {
        for tag in [
            "0.3.0-beta",
            "0.3.0-beta.1",
            "v0.3.0-alpha",
            "0.3.0-rc",
            "0.3.0-rc.1",
            "0.3.0-preview",
            "0.3.0-dev",
            "0.3.0-nightly",
            "1.0.0-rc.2",
            "v2.0.0-alpha.1",
        ] {
            assert!(
                parse_stable_version(tag).is_err(),
                "should reject prerelease {tag}"
            );
            assert!(matches!(
                parse_stable_version(tag),
                Err(UpdateError::NoStableRelease(_)) | Err(UpdateError::Malformed(_))
            ));
        }
    }

    #[test]
    fn version_comparison() {
        assert!(is_newer_stable("0.3.0", "0.2.0").unwrap());
        assert!(is_newer_stable("v0.3.0", "0.2.0").unwrap());
        assert!(is_newer_stable("0.2.1", "0.2.0").unwrap());
        assert!(is_newer_stable("1.0.0", "0.9.9").unwrap());
        assert!(!is_newer_stable("0.2.0", "0.2.0").unwrap());
        assert!(!is_newer_stable("v0.2.0", "0.2.0").unwrap());
        assert!(!is_newer_stable("0.1.9", "0.2.0").unwrap());
        // prerelease latest must not be considered stable/newer
        assert!(is_newer_stable("0.3.0-rc.1", "0.2.0").is_err());
        assert_eq!(current_version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn current_version_not_hardcoded() {
        assert_eq!(current_version(), env!("CARGO_PKG_VERSION"));
        assert_ne!(current_version(), "");
    }

    // ---- release parsing (mocked responses; no live GitHub) ----
    #[test]
    fn parse_stable_release() {
        let json = r#"{
            "tag_name":"v0.3.0","name":"Draft Studio 0.3.0","body":"notes here",
            "draft":false,"prerelease":false,"html_url":"https://github.com/o/r/releases/tag/v0.3.0",
            "published_at":"2026-01-01T00:00:00Z",
            "assets":[
                {"name":"Draft-Studio-0.3.0-linux-x86_64.AppImage","browser_download_url":"https://github.com/o/r/releases/download/v0.3.0/Draft-Studio-0.3.0-linux-x86_64.AppImage","size":1000},
                {"name":"Draft-Studio-0.3.0-linux-x86_64.AppImage.sha256","browser_download_url":"https://github.com/o/r/releases/download/v0.3.0/Draft-Studio-0.3.0-linux-x86_64.AppImage.sha256","size":64},
                {"name":"Source code (zip)","browser_download_url":"https://github.com/o/r/archive/refs/tags/v0.3.0.zip","size":5}
            ]
        }"#;
        let info = parse_latest_release(json).unwrap();
        assert_eq!(info.version, "0.3.0");
        assert_eq!(info.tag_name, "v0.3.0");
        assert_eq!(info.title, "Draft Studio 0.3.0");
        assert_eq!(info.notes, "notes here");
        // source archives not mistaken for binaries
        assert!(info
            .assets
            .iter()
            .all(|a| !a.name.to_lowercase().contains("source")));
        assert!(!info.assets.iter().any(|a| a.name.ends_with(".tar.gz")));
        assert_eq!(info.assets.len(), 2);
    }

    #[test]
    fn parse_rejects_draft_and_prerelease_flags() {
        let base = |extra: &str| {
            format!(
                r#"{{"tag_name":"v1.0.0","draft":false,"prerelease":false{extra},"assets":[]}}"#
            )
        };
        assert!(
            parse_latest_release(&base("").replace("\"draft\":false", "\"draft\":true")).is_err()
        );
        assert!(parse_latest_release(
            &base("").replace("\"prerelease\":false", "\"prerelease\":true")
        )
        .is_err());
        assert!(parse_latest_release(&base("")).is_ok());
    }

    #[test]
    fn parse_rejects_prerelease_tag() {
        let json = r#"{"tag_name":"v1.0.0-rc.1","draft":false,"prerelease":false,"assets":[]}"#;
        assert!(parse_latest_release(json).is_err());
    }

    #[test]
    fn parse_malformed_responses() {
        assert!(parse_latest_release("not json").is_err());
        assert!(parse_latest_release("[]").is_err());
        assert!(parse_latest_release("{}").is_err()); // missing tag_name
        assert!(parse_latest_release(r#"{"tag_name":"v0.3.0","assets":null}"#).is_ok()); // no assets ok
        assert!(parse_latest_release(r#"{"tag_name":"v0.3.0","assets":[{"name":"x"}]}"#).is_ok()); // skips malformed asset
        assert!(
            parse_latest_release(r#"{"tag_name":"nope","draft":false,"prerelease":false}"#)
                .is_err()
        );
    }

    // ---- platform asset selection ----
    #[test]
    fn correct_platform_asset_selection() {
        let names = [
            "Draft-Studio-0.3.0-linux-x86_64.AppImage",
            "Draft-Studio-0.3.0-linux-x86_64.AppImage.sha256",
            "Draft-Studio-0.3.0-macos-universal.dmg",
            "Draft-Studio-0.3.0-macos-universal.dmg.sha256",
            "Draft-Studio-0.3.0-windows-x86_64.zip",
            "Draft-Studio-0.3.0-windows-x86_64.zip.sha256",
        ];
        let info = release_with_assets("v0.3.0", &names);

        let (a, c) = select_platform_asset(&info, Platform::LinuxX86_64).unwrap();
        assert_eq!(a.name, "Draft-Studio-0.3.0-linux-x86_64.AppImage");
        assert_eq!(c.name, "Draft-Studio-0.3.0-linux-x86_64.AppImage.sha256");

        let (a, c) = select_platform_asset(&info, Platform::MacOSUniversal).unwrap();
        assert_eq!(a.name, "Draft-Studio-0.3.0-macos-universal.dmg");
        assert_eq!(c.name, "Draft-Studio-0.3.0-macos-universal.dmg.sha256");

        let (a, c) = select_platform_asset(&info, Platform::WindowsX86_64).unwrap();
        assert_eq!(a.name, "Draft-Studio-0.3.0-windows-x86_64.zip");
        assert_eq!(c.name, "Draft-Studio-0.3.0-windows-x86_64.zip.sha256");

        assert_eq!(
            asset_suffix(Platform::LinuxX86_64),
            Some("-linux-x86_64.AppImage")
        );
        assert_eq!(
            asset_suffix(Platform::MacOSUniversal),
            Some("-macos-universal.dmg")
        );
        assert_eq!(
            asset_suffix(Platform::WindowsX86_64),
            Some("-windows-x86_64.zip")
        );
        assert_eq!(asset_suffix(Platform::Unsupported), None);
    }

    #[test]
    fn missing_asset_and_checksum_reported() {
        let info = release_with_assets("v0.3.0", &["Draft-Studio-0.3.0-macos-universal.dmg"]);
        // missing checksum
        assert!(matches!(
            select_platform_asset(&info, Platform::MacOSUniversal),
            Err(UpdateError::MissingChecksum(_))
        ));
        // missing artifact entirely
        assert!(matches!(
            select_platform_asset(&info, Platform::LinuxX86_64),
            Err(UpdateError::MissingAsset(_))
        ));
        assert!(matches!(
            select_platform_asset(&info, Platform::WindowsX86_64),
            Err(UpdateError::MissingAsset(_))
        ));
        // unsupported platform
        let full = release_with_assets(
            "v0.3.0",
            &[
                "Draft-Studio-0.3.0-linux-x86_64.AppImage",
                "Draft-Studio-0.3.0-linux-x86_64.AppImage.sha256",
            ],
        );
        assert!(matches!(
            select_platform_asset(&full, Platform::Unsupported),
            Err(UpdateError::Unsupported(_))
        ));
    }

    #[test]
    fn source_archives_not_selected_as_binaries() {
        let info = release_with_assets(
            "v0.3.0",
            &[
                "Source code (zip)",
                "Source code (tar.gz)",
                "Draft-Studio-0.3.0-linux-x86_64.tar.gz",
                "draft-studio-source.tar.gz",
            ],
        );
        assert!(matches!(
            select_platform_asset(&info, Platform::LinuxX86_64),
            Err(UpdateError::MissingAsset(_))
        ));
    }

    // ---- URL validation ----
    #[test]
    fn only_https_github_urls() {
        assert!(validate_github_https_url("https://github.com/o/r/releases/download/v1/x").is_ok());
        assert!(validate_github_https_url("https://objects.githubusercontent.com/o/r/x").is_ok());
        assert!(validate_github_https_url("http://github.com/o/r").is_err());
        assert!(validate_github_https_url("https://evil.com/x").is_err());
        assert!(validate_github_https_url("https://github.com.evil.com/x").is_err());
        assert!(validate_github_https_url("ftp://github.com/x").is_err());
        assert!(validate_github_https_url("https://github.com/x y").is_err());
        assert!(validate_github_https_url("file:///etc/passwd").is_err());
    }

    // ---- checksum ----
    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex_of_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex_of_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn checksum_success_and_failure() {
        let dir = std::env::temp_dir().join(format!("draft-studio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let artifact = dir.join("artifact.bin");
        std::fs::write(&artifact, b"artifact-bytes").unwrap();
        let digest = sha256_hex_of_file(&artifact).unwrap();

        // success
        verify_artifact_checksum(&artifact, &digest).unwrap();
        let sidecar = format!("{digest}  artifact.bin\n");
        verify_checksum_text(&artifact, &sidecar).unwrap();
        // case-insensitive hex
        verify_artifact_checksum(&artifact, &digest.to_uppercase()).unwrap();

        // failure removes invalid temp artifact
        let bad = dir.join("bad.bin");
        std::fs::write(&bad, b"tampered").unwrap();
        let res = verify_artifact_checksum(&bad, &digest);
        assert!(matches!(res, Err(UpdateError::ChecksumMismatch { .. })));
        assert!(!bad.exists(), "invalid temp artifact removed");

        // malformed sidecar
        assert!(parse_sha256_sidecar("").is_err());
        assert!(parse_sha256_sidecar("nothex").is_err());
        assert!(parse_sha256_sidecar("abc").is_err());
        assert_eq!(
            parse_sha256_sidecar(&format!("{digest}  name")).unwrap(),
            digest
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- download streaming / interruption (mock readers; no network) ----
    struct FailReader {
        first: Vec<u8>,
        served: bool,
    }
    impl io::Read for FailReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if !self.served {
                self.served = true;
                let n = self.first.len().min(buf.len());
                buf[..n].copy_from_slice(&self.first[..n]);
                Ok(n)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::ConnectionReset,
                    "interrupted",
                ))
            }
        }
    }

    #[test]
    fn download_streams_progress_and_removes_partial_on_interruption() {
        let dir = std::env::temp_dir().join(format!("draft-studio-dl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("out.bin");
        let cancel = Arc::new(AtomicBool::new(false));

        // success + progress
        let data = vec![7u8; 150_000];
        let mut events = 0usize;
        download_stream(
            io::Cursor::new(data.clone()),
            Some(150_000),
            &dest,
            &cancel,
            |rec, tot| {
                events += 1;
                assert!(rec <= tot.unwrap());
            },
        )
        .unwrap();
        assert!(events >= 2);
        assert_eq!(std::fs::read(&dest).unwrap().len(), 150_000);

        // interruption removes partial + errors
        let dest2 = dir.join("partial.bin");
        let res = download_stream(
            FailReader {
                first: vec![1, 2, 3],
                served: false,
            },
            None,
            &dest2,
            &cancel,
            |_, _| {},
        );
        assert!(matches!(res, Err(UpdateError::Download(_))));
        assert!(!dest2.exists(), "partial removed on interruption");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn download_cancellation_removes_partial() {
        let dir = std::env::temp_dir().join(format!("draft-studio-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("c.bin");
        let cancel = Arc::new(AtomicBool::new(true)); // already cancelled
        let res = download_stream(
            io::Cursor::new(vec![1u8; 100]),
            None,
            &dest,
            &cancel,
            |_, _| {},
        );
        assert!(matches!(res, Err(UpdateError::Cancelled)));
        assert!(!dest.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- state machine ----
    #[test]
    fn update_state_transitions() {
        // install outcomes
        let mut m = UpdateManager::new();
        m.state = UpdateState::Installing;
        m.apply_install_outcome(InstallOutcome::RestartRequired);
        assert_eq!(m.state, UpdateState::RestartRequired);

        let mut m = UpdateManager::new();
        m.state = UpdateState::Installing;
        m.apply_install_outcome(InstallOutcome::ManualHandoff("manual".into()));
        assert_eq!(m.state, UpdateState::ReadyToInstall);
        assert!(m.install_notice.is_some());

        let mut m = UpdateManager::new();
        m.state = UpdateState::Installing;
        m.apply_install_outcome(InstallOutcome::Unsupported("nope".into()));
        assert_eq!(m.state, UpdateState::ReadyToInstall); // downloaded+verified, not installed

        // can_download / can_install gating
        let mut m = UpdateManager::new();
        assert!(!m.can_download());
        m.state = UpdateState::UpdateAvailable;
        assert!(!m.can_download()); // no artifact selected
        m.artifact = Some(asset("a"));
        m.checksum = Some(asset("a.sha256"));
        assert!(m.can_download());
        assert!(!m.can_install());
        m.state = UpdateState::ReadyToInstall;
        assert!(!m.can_install()); // nothing downloaded
        m.downloaded_artifact = Some(PathBuf::from("/tmp/x"));
        assert!(m.can_install());

        // busy states
        let mut m = UpdateManager::new();
        m.state = UpdateState::Checking;
        assert!(m.is_busy());
        m.state = UpdateState::Downloading {
            received: 1,
            total: Some(2),
        };
        assert!(m.is_busy());
        m.state = UpdateState::UpToDate;
        assert!(!m.is_busy());
    }

    #[test]
    fn unsupported_platform_reported_not_faked() {
        let outcome = install_update(Path::new("/nonexistent"), Platform::Unsupported).unwrap();
        assert!(matches!(outcome, InstallOutcome::Unsupported(_)));
        // never claims installed
    }

    // ---- unsupported install location ----
    #[test]
    fn unsupported_install_location_detected() {
        let _guard = ENV_LOCK.lock().unwrap();
        // not running as AppImage -> unsupported, not a fake success
        std::env::remove_var("APPIMAGE");
        let tmp = temp_artifact_path("x.AppImage");
        std::fs::write(&tmp, b"x").unwrap();
        let outcome = install_update(&tmp, Platform::LinuxX86_64).unwrap();
        match outcome {
            InstallOutcome::Unsupported(_) | InstallOutcome::ManualHandoff(_) => {}
            other => panic!("should not claim install: {other:?}"),
        }
        let _ = std::fs::remove_file(&tmp);
        assert!(!matches!(outcome, InstallOutcome::RestartRequired));
    }

    #[test]
    fn linux_appimage_install_replaces_via_rename_swap() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "draft-studio-appimage-install-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("Draft-Studio-0.2.0-linux-x86_64.AppImage");
        let artifact = dir.join("Draft-Studio-0.2.1-linux-x86_64.AppImage");
        std::fs::write(&target, b"old-binary").unwrap();
        std::fs::write(&artifact, b"new-binary").unwrap();

        let prev = std::env::var_os("APPIMAGE");
        std::env::set_var("APPIMAGE", &target);
        let outcome = install_linux_appimage(&artifact).unwrap();
        match prev {
            Some(v) => std::env::set_var("APPIMAGE", v),
            None => std::env::remove_var("APPIMAGE"),
        }

        assert!(matches!(outcome, InstallOutcome::RestartRequired));
        assert_eq!(std::fs::read(&target).unwrap(), b"new-binary");
        let backup = target.with_extension("AppImage.bak");
        assert_eq!(std::fs::read(&backup).unwrap(), b"old-binary");
        assert!(!dir
            .join(format!(
                ".{}.staged-{}",
                target.file_name().unwrap().to_string_lossy(),
                std::process::id()
            ))
            .exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writable_detection() {
        let tmp = std::env::temp_dir();
        assert!(dir_is_writable(&tmp));
        assert!(!dir_is_writable(Path::new("/nonexistent-draft-studio-xyz")));
    }

    // ---- repo identity + endpoint ----
    #[test]
    fn github_endpoint_and_identity() {
        assert_eq!(GITHUB_OWNER, "MohammedNaser28");
        assert_eq!(GITHUB_REPO, "draft-studio");
        assert_eq!(
            latest_release_url(),
            "https://api.github.com/repos/MohammedNaser28/draft-studio/releases/latest"
        );
        assert!(latest_release_url().starts_with("https://"));
    }
}
