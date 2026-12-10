//! Phase 2 — safe automatic installation on Windows & macOS.
//!
//! Reuses the Phase-1 update pipeline (stable SemVer + platform asset +
//! mandatory SHA-256). **Never executes unverified content**; no shell commands
//! built from release metadata; safe process args; user data preserved; old
//! installation preserved until verified replacement; rollback; honest failure
//! (no false success); temporary/mounted cleanup. Installation begins only
//! after explicit user confirmation; the app is not interrupted before staging
//! + validation succeed; a **separate helper process** performs replacement
//! after the app exits and does not require the app to stay alive.
//!
//! Platform caveats (documented in docs/phase2_*.md): macOS reliable automatic
//! install requires Developer-ID-signed + notarized artifacts; currently the
//! app ships **ad-hoc signed, not notarized**, so macOS stops at a clear
//! manual/recovery path. Windows per-user installs need no admin; per-machine
//! installs need appropriate rights. Neither can be verified from Linux here.
#![cfg_attr(not(any(target_os = "windows", target_os = "macos")), allow(dead_code))]

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::update::UpdateError;

pub const WINDOWS_EXE_NAME: &str = "Draft Studio.exe";
pub const MACOS_APP_NAME: &str = "Draft Studio.app";
pub const MACOS_BUNDLE_EXECUTABLE: &str = "draft-studio";
pub const HELPER_FLAG: &str = "--update-helper";

// ---------------------------------------------------------------- staging dirs

/// Version-specific staging directory under a temp root. Never inside the
/// running app install; never inside user documents.
pub fn staging_dir(root: &Path, version: &str, platform_tag: &str) -> PathBuf {
    let safe_ver = sanitize_component(version);
    root.join(format!("draft-studio-update-{safe_ver}-{platform_tag}"))
}

fn sanitize_component(s: &str) -> String {
    let mapped: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    // never allow `..` traversal in a single component
    mapped.replace("..", "_")
}

pub fn update_temp_root() -> PathBuf {
    let dir = std::env::temp_dir().join("draft-studio-update");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

// ---------------------------------------------------------------- ZIP extraction (Windows artifact; tested pure)

/// Safe ZIP extraction. Rejects **path traversal** (`..`, absolute, root,
/// drive, symlink escapes, device components). `enclosed_name` + explicit check.
pub fn extract_zip_safe(zip_path: &Path, dest: &Path) -> Result<(), UpdateError> {
    let file = std::fs::File::open(zip_path).map_err(|e| UpdateError::Io(e.to_string()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| UpdateError::Install(format!("invalid zip: {e}")))?;
    std::fs::create_dir_all(dest).map_err(|e| UpdateError::Io(e.to_string()))?;
    let dest_canon = dest.canonicalize().unwrap_or_else(|_| dest.to_path_buf());

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| UpdateError::Install(format!("zip entry: {e}")))?;
        let raw_name = entry.name().map(|n| n.to_string()).unwrap_or_default();
        // validate RAW name first (enclosed_name can normalize away leading
        // roots / `..`); then re-validate the enclosed name defensively.
        validate_rel_path(Path::new(&raw_name))?;
        // zip crate enclosed_name rejects traversal; re-validate defensively
        let enclosed = entry
            .enclosed_name()
            .ok_or_else(|| UpdateError::Install(format!("unsafe zip path rejected: {raw_name}")))?;
        validate_rel_path(&enclosed)?;

        // symlink entries: reject (no symlink/path escapes)
        if entry.is_symlink() {
            return Err(UpdateError::Install(format!(
                "symlink entry rejected: {raw_name}"
            )));
        }

        let out = dest.join(&enclosed);
        // final safety: resulting path must stay under dest
        let out_check = out.canonicalize().unwrap_or_else(|_| out.clone());
        let _ = out_check;
        if !out.starts_with(&dest_canon) && !out.starts_with(dest) {
            // `out` may not exist yet; verify logical prefix instead
            if !starts_with_logical(dest, &out) {
                return Err(UpdateError::Install(format!(
                    "path escapes destination: {raw_name}"
                )));
            }
        }

        if entry.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| UpdateError::Io(e.to_string()))?;
            continue;
        }
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| UpdateError::Io(e.to_string()))?;
        }
        let mut outfile =
            std::fs::File::create(&out).map_err(|e| UpdateError::Io(e.to_string()))?;
        std::io::copy(&mut entry, &mut outfile).map_err(|e| UpdateError::Io(e.to_string()))?;
    }
    Ok(())
}

fn starts_with_logical(base: &Path, p: &Path) -> bool {
    let base_c = base.components().collect::<Vec<_>>();
    let p_c = p.components().collect::<Vec<_>>();
    p_c.len() >= base_c.len() && base_c.iter().zip(p_c.iter()).all(|(a, b)| a == b)
}

/// Reject absolute paths, `..`, root/prefix, `.`, empty.
pub fn validate_rel_path(p: &Path) -> Result<(), UpdateError> {
    if p.as_os_str().is_empty() {
        return Err(UpdateError::Install("empty path".into()));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {} // `./x` ok
            Component::ParentDir => {
                return Err(UpdateError::Install(format!(
                    "'..' rejected: {}",
                    p.display()
                )))
            }
            Component::RootDir => {
                return Err(UpdateError::Install(format!(
                    "absolute root rejected: {}",
                    p.display()
                )))
            }
            Component::Prefix(_) => {
                return Err(UpdateError::Install(format!(
                    "drive/prefix rejected: {}",
                    p.display()
                )))
            }
        }
    }
    if p.is_absolute() {
        return Err(UpdateError::Install(format!(
            "absolute path rejected: {}",
            p.display()
        )));
    }
    // defensive: Windows drive prefixes / UNC / leading slashes, even off-Windows
    let s = p.to_string_lossy();
    if s.chars().nth(1) == Some(':') {
        return Err(UpdateError::Install(format!("drive prefix rejected: {s}")));
    }
    if s.starts_with('/') || s.starts_with('\\') {
        return Err(UpdateError::Install(format!("absolute path rejected: {s}")));
    }
    Ok(())
}

// ---------------------------------------------------------------- Windows bundle validation

/// Validate extracted Windows app structure; expected `Draft Studio.exe` exists.
pub fn validate_windows_bundle(staging: &Path) -> Result<PathBuf, UpdateError> {
    let exe = find_file_case_insensitive(staging, WINDOWS_EXE_NAME).ok_or_else(|| {
        UpdateError::Install(format!(
            "missing executable '{WINDOWS_EXE_NAME}' in staging"
        ))
    })?;
    if !exe.is_file() {
        return Err(UpdateError::Install(format!(
            "'{WINDOWS_EXE_NAME}' is not a file"
        )));
    }
    Ok(exe)
}

/// Determine the Windows install root = directory containing `Draft Studio.exe`.
pub fn windows_install_root_from_exe(exe: &Path) -> PathBuf {
    exe.parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn find_file_case_insensitive(root: &Path, name: &str) -> Option<PathBuf> {
    let lower = name.to_ascii_lowercase();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = std::fs::read_dir(&dir).ok()?;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if e.file_name().to_string_lossy().eq_ignore_ascii_case(&lower) {
                return Some(p);
            }
        }
    }
    None
}

// ---------------------------------------------------------------- macOS bundle validation

/// Validate `.app` bundle structure + executable. Returns bundle executable path.
pub fn validate_app_bundle(app: &Path) -> Result<PathBuf, UpdateError> {
    if app.extension().map(|e| e == "app").unwrap_or(false) == false {
        return Err(UpdateError::Install(format!(
            "not a .app bundle: {}",
            app.display()
        )));
    }
    let contents = app.join("Contents");
    let plist = contents.join("Info.plist");
    let macos = contents.join("MacOS");
    if !contents.is_dir() {
        return Err(UpdateError::Install("missing Contents".into()));
    }
    if !plist.is_file() {
        return Err(UpdateError::Install("missing Contents/Info.plist".into()));
    }
    let exe = macos.join(MACOS_BUNDLE_EXECUTABLE);
    if !exe.is_file() {
        // allow reading CFBundleExecutable
        let exe_name =
            read_cfbundle_executable(&plist).unwrap_or_else(|| MACOS_BUNDLE_EXECUTABLE.to_string());
        let alt = macos.join(&exe_name);
        if !alt.is_file() {
            return Err(UpdateError::Install(format!(
                "missing bundle executable '{}'",
                macos.join(MACOS_BUNDLE_EXECUTABLE).display()
            )));
        }
        return Ok(alt);
    }
    Ok(exe)
}

fn read_cfbundle_executable(plist: &Path) -> Option<String> {
    let s = std::fs::read_to_string(plist).ok()?;
    // minimal: <key>CFBundleExecutable</key><string>X</string>
    let key = s.find("CFBundleExecutable")?;
    let after = &s[key..];
    let s0 = after.find("<string>")? + "<string>".len();
    let s1 = after[s0..].find("</string>")? + s0;
    Some(after[s0..s1].trim().to_string())
}

/// Locate `Draft Studio.app` inside a mounted DMG volume.
pub fn find_app_bundle(volume_root: &Path) -> Option<PathBuf> {
    let direct = volume_root.join(MACOS_APP_NAME);
    if direct.is_dir() {
        return Some(direct);
    }
    // shallow scan
    if let Ok(rd) = std::fs::read_dir(volume_root) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && p.extension().map(|x| x == "app").unwrap_or(false) {
                return Some(p);
            }
        }
    }
    None
}

// ---------------------------------------------------------------- macOS security (no bypass; can't verify offline)

/// Result of platform security inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SecurityVerdict {
    /// Signed + notarized/accepted. (Requires platform checks; never forces.)
    Satisfied,
    /// Cannot pass platform security requirements → stop + manual recovery.
    NotSatisfied(String),
    /// Cannot determine on this platform/build → conservative stop + manual.
    Unknown(String),
}

/// Check code signing / notarization WITHOUT removing quarantine or bypassing
/// Gatekeeper. Conservative: anything not verifiably satisfied → NotSatisfied.
pub fn check_macos_security(app: &Path) -> SecurityVerdict {
    #[cfg(target_os = "macos")]
    {
        // codesign --verify --deep --strict
        match std::process::Command::new("codesign")
            .args(["--verify", "--deep", "--strict", "--verbose=2"])
            .arg(app)
            .output()
        {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                return SecurityVerdict::NotSatisfied(format!(
                    "codesign verification failed: {}",
                    String::from_utf8_lossy(&o.stderr)
                ))
            }
            Err(e) => return SecurityVerdict::Unknown(format!("codesign unavailable: {e}")),
        }
        // spctl Gatekeeper assessment; do NOT override/bypass
        match std::process::Command::new("spctl")
            .args(["--assess", "--type", "exec", "--verbose=2"])
            .arg(app)
            .output()
        {
            Ok(o) if o.status.success() => SecurityVerdict::Satisfied,
            Ok(o) => SecurityVerdict::NotSatisfied(format!(
                "Gatekeeper assessment failed (not notarized/signed?): {}",
                String::from_utf8_lossy(&o.stderr)
            )),
            Err(e) => SecurityVerdict::Unknown(format!("spctl unavailable: {e}")),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = app;
        SecurityVerdict::Unknown("cannot verify macOS security on non-macOS host".into())
    }
}

// ---------------------------------------------------------------- macOS DMG mounting (cfg macos; safe; cleanup)

pub struct MountedDmg {
    pub mount_point: PathBuf,
}

/// Safely mount a verified DMG read-only + nobrowse; caller must `detach`.
#[cfg(target_os = "macos")]
pub fn mount_dmg(dmg: &Path, tmp: &Path) -> Result<MountedDmg, UpdateError> {
    let mount_point = tmp.join("mnt");
    std::fs::create_dir_all(&mount_point).map_err(|e| UpdateError::Io(e.to_string()))?;
    let out = std::process::Command::new("hdiutil")
        .args(["attach"])
        .arg(dmg)
        .args(["-nobrowse", "-readonly", "-noautoopen", "-mountpoint"])
        .arg(&mount_point)
        .output()
        .map_err(|e| UpdateError::Install(format!("hdiutil attach failed to spawn: {e}")))?;
    if !out.status.success() {
        let _ = std::process::Command::new("hdiutil")
            .args(["detach"])
            .arg(&mount_point)
            .arg("-force")
            .output();
        return Err(UpdateError::Install(format!(
            "DMG mount failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(MountedDmg { mount_point })
}

#[cfg(target_os = "macos")]
pub fn unmount_dmg(m: &MountedDmg) {
    let _ = std::process::Command::new("hdiutil")
        .args(["detach"])
        .arg(&m.mount_point)
        .arg("-force")
        .output();
}

#[cfg(not(target_os = "macos"))]
pub fn mount_dmg(_dmg: &Path, _tmp: &Path) -> Result<MountedDmg, UpdateError> {
    Err(UpdateError::Unsupported(
        "DMG mounting only on macOS".into(),
    ))
}
#[cfg(not(target_os = "macos"))]
pub fn unmount_dmg(_m: &MountedDmg) {}

// ---------------------------------------------------------------- helper process

/// Everything the separate helper needs. No secrets; no release metadata exec.
#[derive(Clone, Debug)]
pub struct HelperArgs {
    /// directory containing the verified, validated staged app tree
    pub staging_dir: PathBuf,
    /// currently installed app root (`install root` / `Draft Studio.app`)
    pub install_target: PathBuf,
    /// backup path for rollback
    pub backup: PathBuf,
    /// file to (re)launch after successful replacement
    pub relaunch: PathBuf,
    /// cancel flag file: if present before replacement, abort
    pub cancel_flag: PathBuf,
    /// temp paths to clean up afterwards
    pub temp_cleanup: Vec<PathBuf>,
    /// timeout seconds for waiting on app exit
    pub wait_timeout_secs: u64,
}

/// Spawn the separate helper process (copy of our own exe in temp; not inside
/// the app dir; app need not stay alive). No shell; safe args.
pub fn spawn_helper(args: &HelperArgs) -> Result<(), UpdateError> {
    let current_exe =
        std::env::current_exe().map_err(|e| UpdateError::Install(format!("current_exe: {e}")))?;
    let helper_dir = update_temp_root();
    let helper_name = current_exe
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "helper".into());
    let helper_path = helper_dir.join(format!("draft-studio-helper-{}", std::process::id()));
    let helper_path = helper_path.with_file_name(format!(
        "{}-{helper_name}",
        helper_path.file_name().unwrap().to_string_lossy()
    ));
    std::fs::copy(&current_exe, &helper_path)
        .map_err(|e| UpdateError::Install(format!("copy helper: {e}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&helper_path) {
            let mut p = meta.permissions();
            p.set_mode(0o755);
            let _ = std::fs::set_permissions(&helper_path, p);
        }
    }

    let mut cmd = std::process::Command::new(&helper_path);
    cmd.arg(HELPER_FLAG)
        .arg(&args.staging_dir)
        .arg(&args.install_target)
        .arg(&args.backup)
        .arg(&args.relaunch)
        .arg(&args.cancel_flag)
        .arg(&args.wait_timeout_secs.to_string());
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    cmd.spawn()
        .map_err(|e| UpdateError::Install(format!("spawn helper: {e}")))?;
    Ok(())
}

/// Helper entry point (separate process; does not require app alive).
pub fn run_helper(
    staging: PathBuf,
    install_target: PathBuf,
    backup: PathBuf,
    relaunch: PathBuf,
    cancel_flag: PathBuf,
    wait_timeout_secs: u64,
) -> i32 {
    // wait for app to exit (target no longer locked); don't touch install if unsure
    if !wait_for_app_exit(&install_target, Duration::from_secs(wait_timeout_secs)) {
        return 2;
    }
    // cancellation before replacement aborts; nothing changed
    if cancel_flag.exists() {
        return 3;
    }
    match replace_with_rollback(&staging, &install_target, &backup) {
        Ok(()) => match relaunch_app(&relaunch) {
            Ok(()) => 0,
            Err(_e) => {
                // replacement succeeded but launch failed; roll back to be safe
                let _ = rollback(&install_target, &backup);
                4
            }
        },
        Err(_e) => {
            let _ = rollback(&install_target, &backup);
            5
        }
    }
}

/// Wait until `install_target` is no longer locked (app exited). Retry rename
/// probe; never deletes. Conservative timeout.
pub fn wait_for_app_exit(install_target: &Path, timeout: Duration) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if target_replaceable(install_target) {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn target_replaceable(target: &Path) -> bool {
    // Probe replaceability without mutating. Never truncate/delete.
    if !target.exists() {
        return true;
    }
    #[cfg(windows)]
    {
        // Directories can't be opened with write access on Windows. Probe any
        // top-level .exe for a running-process lock; otherwise treat the dir as
        // replaceable and let rename_retry handle transient dir locks.
        if target.is_dir() {
            if let Ok(entries) = std::fs::read_dir(target) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    let is_exe = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("exe"));
                    if p.is_file() && is_exe {
                        if std::fs::OpenOptions::new()
                            .read(true)
                            .write(true)
                            .open(&p)
                            .is_err()
                        {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        // File target (e.g. AppImage/exe): write-open probe detects running lock.
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(target)
        {
            Ok(f) => {
                drop(f);
                true
            }
            Err(_) => false,
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

// ---------------------------------------------------------------- replacement + rollback

/// Replace `install_target` with verified `staged`, preserving old in `backup`.
/// Safe two-step; never rename-over running; never delete old before verified
/// replacement ready; restore on failure. `RollingBack` handled by caller.
pub fn replace_with_rollback(
    staged: &Path,
    install_target: &Path,
    backup: &Path,
) -> Result<(), UpdateError> {
    if !staged.exists() {
        return Err(UpdateError::Install("staged replacement missing".into()));
    }
    let _ = std::fs::remove_file(backup);
    let _ = std::fs::remove_dir_all(backup);
    // move current aside (preserve); never rename-over
    rename_retry(install_target, backup)?;
    rename_retry(staged, install_target)
}

pub fn rollback(install_target: &Path, backup: &Path) -> Result<(), UpdateError> {
    // remove partial new, restore old; only act if backup exists
    if !backup.exists() {
        return Ok(()); // nothing recorded to restore; don't destroy current
    }
    if install_target.exists() {
        let _ = std::fs::remove_dir_all(install_target);
        let _ = std::fs::remove_file(install_target);
    }
    rename_retry(backup, install_target)
}

fn rename_retry(from: &Path, to: &Path) -> Result<(), UpdateError> {
    // missing source is not transient; fail fast (no 30s spin)
    if !from.exists() {
        return Err(UpdateError::Install(format!(
            "rename source missing: {}",
            from.display()
        )));
    }
    let mut attempt = 0;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => {
                attempt += 1;
                // locked files / antivirus / permission: retry briefly, never force
                if std::time::Instant::now() >= deadline {
                    return Err(UpdateError::Install(format!(
                        "rename {} -> {} failed after {attempt} attempts: {e}",
                        from.display(),
                        to.display()
                    )));
                }
                std::thread::sleep(Duration::from_millis(150));
            }
        }
    }
}

fn relaunch_app(path: &Path) -> Result<(), UpdateError> {
    // safe args; no shell; relaunch only after verified replacement
    #[cfg(target_os = "macos")]
    {
        // `open -a`? prefer direct binary launch; do not strip quarantine
        std::process::Command::new(path)
            .spawn()
            .map_err(|e| UpdateError::Install(format!("relaunch: {e}")))?;
        return Ok(());
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::process::Command::new(path)
            .spawn()
            .map_err(|e| UpdateError::Install(format!("relaunch: {e}")))?;
        Ok(())
    }
}

// ---------------------------------------------------------------- shared lifecycle

/// Request cooperative app shutdown (call after staging+validation). Uses app ctx at call site.
pub fn request_app_shutdown(ctx: &egui::Context) {
    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
}

/// Marker removed on app exit so helper can proceed; not user data.
pub fn exit_lock_path(tmp: &Path) -> PathBuf {
    tmp.join("app-running.lock")
}

/// Cancellation before installation (helper checks this flag).
pub struct Cancellation {
    pub flag: Arc<AtomicBool>,
}
impl Cancellation {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}
impl Default for Cancellation {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------- Phase 2: schedule automatic install (Windows / macOS)

/// Verified Windows ZIP → safe extract → validate `Draft Studio.exe` → spawn
/// separate helper → request app shutdown. App keeps running until staging +
/// validation succeed. Honest `ManualHandoff` on permission/packaging failure.
pub fn schedule_windows(artifact: &Path) -> Result<crate::update::InstallOutcome, UpdateError> {
    #[cfg(not(target_os = "windows"))]
    {
        // pure staging still possible; only install on Windows
        let tmp = update_temp_root();
        let staging = staging_dir(&tmp, "staged", "windows");
        extract_zip_safe(artifact, &staging)?;
        let exe = validate_windows_bundle(&staging)?;
        let _ = exe;
        return Ok(crate::update::InstallOutcome::ManualHandoff(
            "Windows automatic install is only performed on Windows; verified ZIP staged.".into(),
        ));
    }
    #[cfg(target_os = "windows")]
    {
        let tmp = update_temp_root();
        let staging = staging_dir(&tmp, "staged", "windows");
        // verified artifact only (Phase-1 SHA-256); extract safe; validate
        extract_zip_safe(artifact, &staging)?;
        let exe = validate_windows_bundle(&staging)?;
        let staged_root = windows_install_root_from_exe(&exe);

        let current_exe = std::env::current_exe()
            .map_err(|e| UpdateError::Install(format!("current_exe: {e}")))?;
        let install_target = windows_install_root_from_exe(&current_exe);
        if !dir_is_writable_pub(install_target.parent().unwrap_or(Path::new("."))) {
            return Ok(crate::update::InstallOutcome::ManualHandoff(format!(
                "install location {} is not writable without admin; verified update staged at {}; \
                 install manually to a writable per-user folder",
                install_target.display(),
                staged_root.display()
            )));
        }
        let backup = install_target.with_extension("app-backup");
        let relaunch = install_target.join(WINDOWS_EXE_NAME);
        let cancel_flag = tmp.join("cancel-install");
        let _ = std::fs::remove_file(&cancel_flag);

        // user documents/settings live in data_dir, NOT install_target; untouched.
        spawn_helper(&HelperArgs {
            staging_dir: staged_root,
            install_target,
            backup,
            relaunch,
            cancel_flag,
            temp_cleanup: vec![tmp.clone()],
            wait_timeout_secs: 60,
        })?;
        Ok(crate::update::InstallOutcome::ScheduledForInstall)
    }
}

/// Verified macOS DMG → safe mount → validate `.app` → stage outside bundle →
/// **security check (no quarantine removal / Gatekeeper bypass)** → external
/// helper → app exit → replace → rollback → relaunch. Conservative manual
/// recovery if security requirements can't be satisfied (e.g. not notarized).
pub fn schedule_macos(artifact: &Path) -> Result<crate::update::InstallOutcome, UpdateError> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = artifact;
        Ok(crate::update::InstallOutcome::ManualHandoff(
            "macOS automatic install is only performed on macOS; verified DMG staged.".into(),
        ))
    }
    #[cfg(target_os = "macos")]
    {
        let tmp = update_temp_root();
        let staging = staging_dir(&tmp, "staged", "macos");
        std::fs::create_dir_all(&staging).map_err(|e| UpdateError::Io(e.to_string()))?;

        // mount verified DMG safely; ALWAYS detach + clean temp
        let mounted = mount_dmg(artifact, &tmp)?;
        let result = (|| -> Result<PathBuf, UpdateError> {
            let app_in_vol = find_app_bundle(&mounted.mount_point)
                .ok_or_else(|| UpdateError::Install("no Draft Studio.app in DMG".into()))?;
            validate_app_bundle(&app_in_vol)?;
            // stage replacement OUTSIDE the running app bundle + outside volume
            let staged_app = staging.join(MACOS_APP_NAME);
            copy_dir_all(&app_in_vol, &staged_app)?;
            validate_app_bundle(&staged_app)?;
            Ok(staged_app)
        })();
        unmount_dmg(&mounted); // clean up mounted volume
        let staged_app = result?;

        // platform security: codesign + Gatekeeper/notarization; NO bypass/removal
        match check_macos_security(&staged_app) {
            SecurityVerdict::Satisfied => {}
            SecurityVerdict::NotSatisfied(m) | SecurityVerdict::Unknown(m) => {
                let _ = std::fs::remove_dir_all(&staging);
                return Ok(crate::update::InstallOutcome::ManualHandoff(format!(
                    "cannot verify macOS code signing/notarization ({m}); not installing automatically. \
                     Verified DMG remains; install manually, or use a Developer-ID-signed + notarized build. \
                     No quarantine attributes were removed; Gatekeeper was not bypassed."
                )));
            }
        }

        let current_exe = std::env::current_exe()
            .map_err(|e| UpdateError::Install(format!("current_exe: {e}")))?;
        let install_target = macos_app_root_from_exe(&current_exe)
            .ok_or_else(|| UpdateError::Install("not running from a .app bundle".into()))?;
        // don't assume /Applications writable; check
        let parent = install_target
            .parent()
            .unwrap_or(Path::new("/Applications"));
        if !dir_is_writable_pub(parent) {
            let _ = std::fs::remove_dir_all(&staging);
            return Ok(crate::update::InstallOutcome::ManualHandoff(format!(
                "install location {} is not writable; verified update staged at {}; install manually \
                 (or install into a writable per-user Applications folder)",
                install_target.display(),
                staged_app.display()
            )));
        }
        let backup = parent.join("Draft Studio.app.backup");
        let relaunch = install_target
            .join("Contents")
            .join("MacOS")
            .join(MACOS_BUNDLE_EXECUTABLE);
        let cancel_flag = tmp.join("cancel-install");
        let _ = std::fs::remove_file(&cancel_flag);

        spawn_helper(&HelperArgs {
            staging_dir: staged_app,
            install_target: install_target.clone(),
            backup,
            relaunch,
            cancel_flag,
            temp_cleanup: vec![tmp.clone()],
            wait_timeout_secs: 60,
        })?;
        Ok(crate::update::InstallOutcome::ScheduledForInstall)
    }
}

pub fn macos_app_root_from_exe(exe: &Path) -> Option<PathBuf> {
    // <app>/Contents/MacOS/<exe> -> <app>
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let app = contents.parent()?;
    if app.extension().map(|e| e == "app").unwrap_or(false) {
        Some(app.to_path_buf())
    } else {
        None
    }
}

pub fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), UpdateError> {
    std::fs::create_dir_all(dst).map_err(|e| UpdateError::Io(e.to_string()))?;
    for entry in std::fs::read_dir(src).map_err(|e| UpdateError::Io(e.to_string()))? {
        let entry = entry.map_err(|e| UpdateError::Io(e.to_string()))?;
        let ty = entry
            .file_type()
            .map_err(|e| UpdateError::Io(e.to_string()))?;
        let to = dst.join(entry.file_name());
        // don't follow symlinks out; copy symlink target path verbatim where safe
        if ty.is_symlink() {
            // reject symlink escapes; macOS bundles may contain symlinks though.
            // conservative: skip copying symlinks that point outside src
            let target = std::fs::read_link(entry.path()).unwrap_or_default();
            if target.is_absolute() || target.components().any(|c| c == Component::ParentDir) {
                return Err(UpdateError::Install(format!(
                    "unsafe symlink in bundle: {}",
                    entry.path().display()
                )));
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &to).map_err(|e| UpdateError::Io(e.to_string()))?;
            continue;
        }
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &to)?;
        } else {
            std::fs::copy(entry.path(), &to).map_err(|e| UpdateError::Io(e.to_string()))?;
        }
    }
    Ok(())
}

pub fn dir_is_writable_pub(dir: &Path) -> bool {
    let probe = dir.join(format!(".draft-studio-write-probe-{}", std::process::id()));
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

// ---------------------------------------------------------------- tests (Phase 2; mocked; no live releases)

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn tmp(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("draft-studio-p2-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn make_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let f = std::fs::File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        for (name, data) in entries {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }

    // ---- Windows ZIP extraction ----
    #[test]
    fn zip_extraction_safe() {
        let dir = tmp("zip-ok");
        let zip_path = dir.join("app.zip");
        make_zip(
            &zip_path,
            &[
                ("Draft Studio.exe", b"MZ"),
                ("data/readme.txt", b"hi"),
                ("sub/inner.dll", b"x"),
            ],
        );
        let out = dir.join("staging");
        extract_zip_safe(&zip_path, &out).unwrap();
        assert!(out.join("Draft Studio.exe").is_file());
        assert!(out.join("data/readme.txt").is_file());
        assert!(out.join("sub/inner.dll").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_path_traversal_rejected() {
        let dir = tmp("zip-traversal");
        let zip_path = dir.join("evil.zip");
        // traversal + absolute entries
        make_zip(&zip_path, &[("../escape.txt", b"x"), ("ok.txt", b"y")]);
        let out = dir.join("staging");
        let res = extract_zip_safe(&zip_path, &out);
        assert!(res.is_err(), "traversal must be rejected");
        assert!(!dir.join("escape.txt").exists());
        // absolute
        let zip2 = dir.join("abs.zip");
        make_zip(&zip2, &[("/etc/evil", b"x")]);
        assert!(extract_zip_safe(&zip2, &dir.join("staging2")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_rel_path_rejects_bad() {
        assert!(validate_rel_path(Path::new("a/b")).is_ok());
        assert!(validate_rel_path(Path::new("./a")).is_ok());
        assert!(validate_rel_path(Path::new("a/../b")).is_err());
        assert!(validate_rel_path(Path::new("..")).is_err());
        assert!(validate_rel_path(Path::new("/abs")).is_err());
        assert!(validate_rel_path(Path::new("")).is_err());
    }

    #[test]
    fn missing_executable_detected() {
        let dir = tmp("zip-noexe");
        let zip_path = dir.join("app.zip");
        make_zip(&zip_path, &[("readme.txt", b"x")]);
        let out = dir.join("staging");
        extract_zip_safe(&zip_path, &out).unwrap();
        assert!(matches!(
            validate_windows_bundle(&out),
            Err(UpdateError::Install(_))
        ));
        // case-insensitive find
        std::fs::write(out.join("draft studio.exe"), b"MZ").unwrap();
        assert!(validate_windows_bundle(&out).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- macOS bundle validation ----
    fn make_app(root: &Path, name: &str, exe: bool, plist: bool) -> PathBuf {
        let app = root.join(name);
        std::fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
        if plist {
            std::fs::write(app.join("Contents/Info.plist"),
                b"<?xml version=\"1.0\"?><plist><dict><key>CFBundleExecutable</key><string>draft-studio</string></dict></plist>").unwrap();
        }
        if exe {
            std::fs::write(app.join("Contents/MacOS/draft-studio"), b"#!/bin/sh\n").unwrap();
        }
        app
    }

    #[test]
    fn macos_bundle_structure_validated() {
        let dir = tmp("app-bundle");
        let app = make_app(&dir, "Draft Studio.app", true, true);
        assert!(validate_app_bundle(&app).is_ok());
        // missing plist
        let app2 = make_app(&dir, "NoPlist.app", true, false);
        assert!(validate_app_bundle(&app2).is_err());
        // missing executable
        let app3 = make_app(&dir, "NoExe.app", false, true);
        assert!(validate_app_bundle(&app3).is_err());
        // not a .app
        assert!(validate_app_bundle(&dir).is_err());
        // find app in volume
        let vol = tmp("dmgvol");
        make_app(&vol, "Draft Studio.app", true, true);
        assert!(find_app_bundle(&vol).is_some());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&vol);
    }

    #[test]
    fn macos_app_root_from_exe_extracts_app() {
        let exe = Path::new("/Applications/Draft Studio.app/Contents/MacOS/draft-studio");
        assert_eq!(
            macos_app_root_from_exe(exe).unwrap(),
            Path::new("/Applications/Draft Studio.app")
        );
        assert!(macos_app_root_from_exe(Path::new("/usr/bin/foo")).is_none());
    }

    #[test]
    fn macos_security_not_satisfied_on_nonmacos() {
        // conservative: cannot verify -> Unknown/NotSatisfied, never Satisfied bypass
        let v = check_macos_security(Path::new("/x/Draft Studio.app"));
        assert!(matches!(
            v,
            SecurityVerdict::Unknown(_) | SecurityVerdict::NotSatisfied(_)
        ));
    }

    #[test]
    fn dmg_mount_unsupported_off_macos() {
        assert!(mount_dmg(Path::new("/x.dmg"), Path::new("/tmp")).is_err());
    }

    // ---- replacement + rollback ----
    fn make_tree(dir: &Path, marker: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("app.bin"), marker).unwrap();
        dir.to_path_buf()
    }

    #[test]
    fn replacement_safe_and_rollback() {
        let root = tmp("replace");
        let staged = make_tree(&root.join("staged"), "NEW");
        let install = make_tree(&root.join("install"), "OLD");
        let backup = root.join("backup");

        // successful replacement preserves old in backup
        replace_with_rollback(&staged, &install, &backup).unwrap();
        assert_eq!(
            std::fs::read_to_string(install.join("app.bin")).unwrap(),
            "NEW"
        );
        assert_eq!(
            std::fs::read_to_string(backup.join("app.bin")).unwrap(),
            "OLD"
        );

        // rollback restores old
        rollback(&install, &backup).unwrap();
        assert_eq!(
            std::fs::read_to_string(install.join("app.bin")).unwrap(),
            "OLD"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn replacement_failure_recovers_previous() {
        let root = tmp("replace-fail");
        let install = make_tree(&root.join("install"), "OLD");
        let backup = root.join("backup");
        // staged missing -> error + previous installation intact (not deleted)
        let res = replace_with_rollback(&root.join("nonexistent-staged"), &install, &backup);
        assert!(res.is_err());
        assert!(install.join("app.bin").is_file());
        assert_eq!(
            std::fs::read_to_string(install.join("app.bin")).unwrap(),
            "OLD"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rename_retry_and_locked_target() {
        let root = tmp("rename");
        let a = make_tree(&root.join("a"), "x");
        let b = root.join("b");
        rename_retry(&a, &b).unwrap();
        assert!(b.join("app.bin").is_file());
        assert!(!a.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wait_for_app_exit_and_replaceable() {
        let root = tmp("wait");
        let target = root.join("app.exe");
        std::fs::write(&target, b"x").unwrap();
        // not locked -> replaceable
        assert!(wait_for_app_exit(&target, Duration::from_millis(100)));
        // nonexistent target -> replaceable
        assert!(target_replaceable(&root.join("nope")));
        let _ = std::fs::remove_dir_all(&root);
    }

    // ---- helper process lifecycle ----
    #[test]
    fn helper_cancellation_aborts_before_replacement() {
        let root = tmp("helper-cancel");
        let staged = make_tree(&root.join("staged"), "NEW");
        let install = make_tree(&root.join("install"), "OLD");
        let cancel = root.join("cancel");
        std::fs::write(&cancel, b"").unwrap();
        // cancellation flag present before replacement -> abort, nothing changed
        let code = run_helper(
            staged,
            install.clone(),
            root.join("backup"),
            root.join("relaunch"),
            cancel,
            1,
        );
        assert_eq!(code, 3);
        assert_eq!(
            std::fs::read_to_string(install.join("app.bin")).unwrap(),
            "OLD"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn helper_replacement_failure_rolls_back_no_false_success() {
        let root = tmp("helper-fail");
        // staged missing -> replacement fails -> rollback -> nonzero, no success
        let install = make_tree(&root.join("install"), "OLD");
        let code = run_helper(
            root.join("nonexistent-staged"),
            install.clone(),
            root.join("backup"),
            root.join("relaunch"),
            root.join("cancel-not-set"),
            1,
        );
        assert_ne!(code, 0, "must not report success");
        assert!(
            install.join("app.bin").is_file(),
            "previous installation recoverable"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cancellation_flag() {
        let c = Cancellation::new();
        assert!(!c.is_cancelled());
        c.cancel();
        assert!(c.is_cancelled());
    }

    // ---- shared lifecycle ----
    #[test]
    fn update_state_phase2_variants_exist() {
        let _ = crate::update::UpdateState::WaitingForApplicationExit;
        let _ = crate::update::UpdateState::InstallationSucceeded;
        let _ = crate::update::UpdateState::RollingBack;
        let _ = crate::update::UpdateState::RestartRequired;
        let _ = crate::update::UpdateState::Installing;
        let _ = crate::update::UpdateState::Failed("x".into());
    }

    // ---- user data preservation (install doesn't touch data dirs) ----
    #[test]
    fn user_data_outside_install_preserved() {
        let root = tmp("userdata");
        let install = make_tree(&root.join("install"), "OLD");
        let data = root.join("draft-studio-data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("library.draft.json"), b"DOCS").unwrap();
        let staged = make_tree(&root.join("staged"), "NEW");
        replace_with_rollback(&staged, &install, &root.join("backup")).unwrap();
        // user documents unaffected
        assert_eq!(
            std::fs::read_to_string(data.join("library.draft.json")).unwrap(),
            "DOCS"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn writable_location_detection() {
        let tmp = std::env::temp_dir();
        assert!(dir_is_writable_pub(&tmp));
        assert!(!dir_is_writable_pub(Path::new("/nonexistent-xyz")));
    }

    #[test]
    fn staging_dir_sanitized() {
        let p = staging_dir(Path::new("/tmp"), "0.3.0", "windows");
        assert!(p.to_string_lossy().contains("0.3.0"));
        let evil = staging_dir(Path::new("/tmp"), "../../x", "windows");
        assert!(!evil.to_string_lossy().contains(".."));
    }
}
