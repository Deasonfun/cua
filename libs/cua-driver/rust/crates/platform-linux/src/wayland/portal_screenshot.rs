// Copyright (c) 2026 Cua AI, Inc.
// SPDX-License-Identifier: MIT
//! Portal Screenshot capture for the GNOME 50 display route.
//!
//! GNOME 50 has no `org.gnome.Shell.Screenshot` D-Bus method (verified in
//! the Mutter source), so the screenshot path is the standard
//! `org.freedesktop.impl.portal.Screenshot` interface, issued through
//! `xdg-desktop-portal` (1.21.1, ashpd).
//!
//! Consent and app identity (upstream `screenshot.c` / `xdp-app-info-host.c`
//! / `xdp-permissions.c`):
//!
//! - xdg-desktop-portal derives the requesting application's ID from the
//!   systemd user unit of the calling process: `app[-<launcher>]-<ID>-<RANDOM>.scope|.slice`
//!   yields the non-empty `<ID>` (and only if `<ID>.desktop` is installed);
//!   every other unit yields the empty host ID.
//! - A non-interactive request with a stored `yes` is captured silently; a
//!   stored `no` is refused (portal code 2); with no stored decision the
//!   portal shows the GNOME consent dialog. The decision is cached in the
//!   portal's PermissionStore (table `screenshot`, key `screenshot`).
//!   Unsandboxed host apps have **no** per-app "Settings -> Privacy ->
//!   Screenshots" toggle — that row only exists for sandboxed Flatpak/Snap
//!   apps — so the PermissionStore is the only place a decision lives.
//! - GNOME 50's consent dialog only raises for the **focused** application
//!   (Mutter answers AccessDenied for background requests), so a background
//!   driver running inside an `app-*.scope` can never answer the dialog for
//!   its own derived app ID.
//!
//! Because of that last point, a request issued from an `app-*.scope` user
//! unit (a desktop-app-embedded driver) is routed through a short-lived
//! helper re-spawned in a non-app transient scope (`run-cua-portal-*`),
//! where the portal sees the empty host ID and the focus restriction does
//! not apply. Consent is never bypassed: the portal still shows its dialog
//! for a first use, and this driver only ever *reads* the PermissionStore —
//! it never writes it and never grants anything.
//!
//! The request is issued with `interactive(false)` and `modal(false)`: the
//! portal must not pop an interactive consent dialog for an automation
//! caller, and the dialog it shows for a first use (if any) must not
//! steal focus from the user. First-use requests get a longer deadline so
//! the person actually has time to answer; a deadline that expires is
//! reported as "consent may still be pending" (fallback-eligible), never
//! as a user denial.
//!
//! Every phase of the route is bounded: the session-bus connect and the
//! PermissionStore lookup each get the probe-sized deadline (a wedged
//! `DBUS_SESSION_BUS_ADDRESS` socket must not block capture forever), and
//! the request itself gets the consent-aware deadline above.
//!
//! The portal writes a file URI, which is read then deleted so the temp
//! directory does not accumulate one PNG per call.

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::time::Duration;

use ashpd::desktop::screenshot::Screenshot;
use ashpd::desktop::ResponseError;
use ashpd::PortalError;

/// Deadline for the whole portal Screenshot request, connection included,
/// when no consent dialog is expected (a stored `yes`/`no`, or an app ID
/// the portal already decided on).
pub(super) const SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(30);

/// The consent deadline in seconds, so the helper's backstop can derive its
/// own bound at compile time.
const CONSENT_TIMEOUT_SECS: u64 = 120;

/// Deadline for a request that may still be waiting on the GNOME consent
/// dialog: the first use (no stored decision) or an unreadable PermissionStore.
/// Deliberately much longer than [`SCREENSHOT_TIMEOUT`] — the dialog waits
/// on a person, not on a machine — but still finite, so a hung prompt can
/// never block capture forever.
pub(super) const CONSENT_TIMEOUT: Duration = Duration::from_secs(CONSENT_TIMEOUT_SECS);

/// Backstop for the whole helper child process (consent deadline plus
/// margin for the helper's own startup and file handling). The helper
/// bounds itself; this only fires if the wrapper or the process itself is
/// wedged.
const HELPER_TIMEOUT: Duration = Duration::from_secs(CONSENT_TIMEOUT_SECS + 30);

/// Internal argv flag the parent uses to re-enter this executable as the
/// portal Screenshot helper. Not a CLI subcommand, not a public tool, not
/// advertised anywhere — a private protocol between the driver and its own
/// helper process.
const HELPER_ARG: &str = "--cua-portal-screenshot-helper";

/// Transient scope unit prefix for the helper. Must not start with `app-`
/// (xdg-desktop-portal would classify it as an app) and must not collide
/// with a still-existing unit: pid + nanoseconds make it unique.
const HELPER_UNIT_PREFIX: &str = "run-cua-portal-";

const PERMISSION_STORE_DESTINATION: &str = "org.freedesktop.impl.portal.PermissionStore";
const PERMISSION_STORE_PATH: &str = "/org/freedesktop/impl/portal/PermissionStore";
const PERMISSION_STORE_INTERFACE: &str = "org.freedesktop.impl.portal.PermissionStore";

/// Table/key pair the Screenshot backend stores its decision under
/// (`SCREENSHOT_PERMISSION_TABLE` / `SCREENSHOT_PERMISSION_ID` in
/// xdg-desktop-portal's `screenshot.c`).
const SCREENSHOT_PERMISSION_TABLE: &str = "screenshot";
const SCREENSHOT_PERMISSION_KEY: &str = "screenshot";

#[derive(Debug)]
pub(super) enum RequestError {
    /// ashpd/portal failed while talking to the portal. Kept verbatim so the
    /// caller can classify refusals (cancelled/not-allowed are a denied
    /// screenshot; anything else means the portal is unreachable/flaky).
    Portal(ashpd::Error),
}

impl From<ashpd::Error> for RequestError {
    fn from(e: ashpd::Error) -> Self {
        Self::Portal(e)
    }
}

/// What the portal's PermissionStore holds for table `screenshot`, key
/// `screenshot` — the decision the GNOME 50 backend acts on before showing
/// (or skipping) the consent dialog.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PermissionState {
    /// A stored `yes`: the portal captures without asking.
    Granted,
    /// A stored `no`: the portal refuses without asking.
    Denied,
    /// No stored decision (or `ask`): the portal shows the consent dialog.
    /// The default — an unreadable store must never look pre-approved.
    #[default]
    Unset,
    /// The PermissionStore could not be read.
    Unknown,
}

/// The facts a refusal is explained with: which app ID the portal saw and
/// what its PermissionStore holds for that ID.
#[derive(Clone, Debug, Default)]
pub(super) struct RefusalDiagnostics {
    /// The portal app ID for the requesting process (`""` = host session).
    pub(super) app_id: String,
    /// The stored PermissionStore decision for that app ID.
    pub(super) permission: PermissionState,
}

/// The three answers one portal Screenshot request can produce, before the
/// captured file is read: a file URI to read, a fallback-eligible
/// "unavailable" reason, or a terminal refusal error.
pub(super) enum PortalOutcome {
    Captured { uri: String },
    Unavailable(String),
    Refused(anyhow::Error),
}

/// The helper's classified result, serialized as one JSON line on stdout
/// for the parent to read. Internal protocol between the two halves of the
/// app-scope workaround — not a public tool surface.
#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(super) enum HelperOutcome {
    Captured { uri: String },
    Unavailable { reason: String },
    Refused { message: String },
}

// ── App-scope detection and portal app-ID derivation ────────────────────────
//
// Ports of `xdp-app-info-host.c` so the driver can predict exactly what
// app ID the portal will see for this process. Kept pure and injectable so
// they are unit-testable without a live systemd session.

/// The systemd user unit this process belongs to, parsed from
/// `/proc/self/cgroup`. Returns the last path segment of the systemd
/// hierarchy: cgroup v2's single `0::/…` line, or the `name=systemd`
/// controller line on v1. `None` outside a systemd user session (or when
/// the cgroup is masked, e.g. inside a container).
fn current_user_unit() -> Option<String> {
    unit_from_cgroup_content(&std::fs::read_to_string("/proc/self/cgroup").ok()?)
}

/// Parse the unit name out of `/proc/self/cgroup` content. The cgroup v2
/// unified line (`0::/path`) wins over any v1 `name=systemd` line.
fn unit_from_cgroup_content(content: &str) -> Option<String> {
    let mut unified = None;
    let mut legacy = None;
    for line in content.lines() {
        // Format: hierarchy-id:controller-list:mount-point-relative-path.
        let mut fields = line.splitn(3, ':');
        let (Some(_hierarchy), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let Some(unit) = path.rsplit('/').next().filter(|unit| !unit.is_empty()) else {
            continue;
        };
        if controllers.is_empty() {
            // cgroup v2: the one and only systemd-relevant hierarchy.
            unified.get_or_insert(unit);
        } else if controllers.contains("systemd") {
            // cgroup v1: the named-systemd controller line.
            legacy.get_or_insert(unit);
        }
    }
    unified.or(legacy).map(str::to_owned)
}

/// Whether xdg-desktop-portal classifies this systemd user unit as a
/// desktop application: the `app-` prefix with a `.scope`/`.slice` suffix
/// (`xdp-app-info-host.c`'s unit-name check).
fn in_app_scope(unit: &str) -> bool {
    unit.starts_with("app-") && (unit.ends_with(".scope") || unit.ends_with(".slice"))
}

/// Port of `xdp-app-info-host.c`'s app-ID regex for `.scope`/`.slice` unit
/// names: `^app-(?:[[:alnum:]]+\-)?(.+?)(?:\-[[:alnum:]]*)(?:\.scope|\.slice)$`
/// plus GLib's `cunescape(UNESCAPE_RELAX)` of the captured ID. The
/// autostart `.service` form died with systemd v248 and is not matched.
fn parse_app_id_from_unit_name(unit: &str) -> Option<String> {
    let rest = unit.strip_prefix("app-")?;
    // Optional all-alphanumeric launcher segment (`gnome` in
    // `app-gnome-org.gnome.Calculator-123.scope`); a non-alphanumeric
    // character ends the launcher attempt, matching `[[:alnum:]]+\-`.
    let rest = strip_alnum_launcher(rest);
    let stem = rest
        .strip_suffix(".scope")
        .or_else(|| rest.strip_suffix(".slice"))?;
    // `(.+?)(?:\-[[:alnum:]]*)$`: everything up to the last dash, whose
    // tail is purely alphanumeric. `rsplit_once` is equivalent because any
    // earlier dash would put a non-alphanumeric character in the tail.
    let (app_id, tail) = stem.rsplit_once('-')?;
    if app_id.is_empty() || !tail.chars().all(|c| c.is_alphanumeric()) {
        return None;
    }
    Some(unescape_unit_id(app_id))
}

/// The `app[-<launcher>]-…` launcher segment: one or more alphanumeric
/// characters followed by a dash (GLib's `[[:alnum:]]+\-`). Returns the
/// input unchanged when there is no launcher.
fn strip_alnum_launcher(rest: &str) -> &str {
    let end = rest
        .char_indices()
        .find(|(_, c)| !c.is_alphanumeric())
        .map(|(i, _)| i)
        .unwrap_or(rest.len());
    // The launcher exists only when an alphanumeric run is followed
    // directly by a dash; anything else (including a leading non-
    // alphanumeric) means the optional group matched empty upstream.
    if end > 0 && rest[end..].starts_with('-') {
        &rest[end + 1..]
    } else {
        rest
    }
}

/// GLib `cunescape(UNESCAPE_RELAX)` for the `\xHH` escapes systemd puts in
/// unit names (e.g. `org.gnome.Evolution\x2dalarm\x2dnotify`). Anything
/// that is not a well-formed `\xHH` passes through unchanged, and invalid
/// UTF-8 falls back to the escaped form — the `.desktop` lookup below
/// fails either way, exactly as upstream does.
fn unescape_unit_id(escaped: &str) -> String {
    let bytes = escaped.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && bytes[i + 1] == b'x'
            && bytes[i + 2].is_ascii_hexdigit()
            && bytes[i + 3].is_ascii_hexdigit()
        {
            let high = (bytes[i + 2] as char).to_digit(16).unwrap_or(0) as u8;
            let low = (bytes[i + 3] as char).to_digit(16).unwrap_or(0) as u8;
            out.push(high * 16 + low);
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| escaped.to_owned())
}

/// The `.desktop` search path `g_desktop_app_info_new` uses: `$XDG_DATA_HOME`
/// (default `~/.local/share`) followed by each `$XDG_DATA_DIRS` entry
/// (default `/usr/local/share:/usr/share`).
fn xdg_data_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")))
        .filter(|path| !path.as_os_str().is_empty())
    {
        dirs.push(home);
    }
    let data_dirs = std::env::var_os("XDG_DATA_DIRS")
        .map(|value| std::env::split_paths(&value).collect::<Vec<_>>())
        .unwrap_or_else(|| std::env::split_paths("/usr/local/share:/usr/share").collect());
    dirs.extend(data_dirs);
    dirs
}

/// Whether the portal's app-ID derivation keeps this ID: xdg-desktop-portal
/// only accepts a derived ID when `<ID>.desktop` is installed
/// (`g_desktop_app_info_new`), otherwise the process stays the empty host
/// ID.
fn desktop_file_installed_in(app_id: &str, data_dirs: &[PathBuf]) -> bool {
    let desktop = format!("{app_id}.desktop");
    data_dirs
        .iter()
        .any(|dir| dir.join("applications").join(&desktop).is_file())
}

/// The portal app ID derived from `unit`, mirroring upstream: the regex
/// capture plus the installed-`.desktop` check, `""` when either fails.
fn portal_app_id_for_unit(unit: &str) -> String {
    portal_app_id_for_unit_in(unit, &xdg_data_dirs())
}

fn portal_app_id_for_unit_in(unit: &str, data_dirs: &[PathBuf]) -> String {
    parse_app_id_from_unit_name(unit)
        .filter(|app_id| desktop_file_installed_in(app_id, data_dirs))
        .unwrap_or_default()
}

/// The portal app ID this process would present, `""` when xdg-desktop-portal
/// classifies it as an unsandboxed host process.
fn current_portal_app_id() -> String {
    portal_app_id_for_unit(&current_user_unit().unwrap_or_default())
}

// ── PermissionStore diagnostics (read-only) ─────────────────────────────────

/// Read-only `Lookup` of the Screenshot permission decision for `app_id`.
///
/// Strictly diagnostic: the driver never calls `SetPermission` and never
/// grants anything. Bounded by [`super::portal::PROBE_TIMEOUT`]; any
/// failure is [`PermissionState::Unknown`], which keeps the longer consent
/// deadline and the neutral refusal wording.
async fn lookup_screenshot_permission(
    connection: &zbus::Connection,
    app_id: &str,
) -> PermissionState {
    let lookup = async {
        // `Lookup(table, id) -> (permissions: a{sas}, data: v)`; the
        // returned map is keyed by app ID ("" for the host session).
        let reply = connection
            .call_method(
                Some(PERMISSION_STORE_DESTINATION),
                PERMISSION_STORE_PATH,
                Some(PERMISSION_STORE_INTERFACE),
                "Lookup",
                &(SCREENSHOT_PERMISSION_TABLE, SCREENSHOT_PERMISSION_KEY),
            )
            .await?;
        let (permissions, _data): (HashMap<String, Vec<String>>, zbus::zvariant::OwnedValue) =
            reply.body().deserialize()?;
        Ok::<_, zbus::Error>(permissions)
    };
    classify_lookup_result(lookup, app_id).await
}

/// Bound the PermissionStore `Lookup` by [`super::portal::PROBE_TIMEOUT`]
/// and classify its answer. The lookup future is a parameter so the error
/// and timeout arms are unit-testable without a bus (the review found them
/// untested): a failed or timed-out lookup is [`PermissionState::Unknown`]
/// — never Granted (which would skip the consent deadline) and never a
/// refusal.
async fn classify_lookup_result(
    lookup: impl Future<Output = Result<HashMap<String, Vec<String>>, zbus::Error>>,
    app_id: &str,
) -> PermissionState {
    match tokio::time::timeout(super::portal::PROBE_TIMEOUT, lookup).await {
        Err(_) => {
            tracing::debug!(
                "PermissionStore Lookup timed out after {:?}; treating the decision as unknown",
                super::portal::PROBE_TIMEOUT
            );
            PermissionState::Unknown
        }
        Ok(Err(e)) => {
            tracing::debug!(
                "PermissionStore Lookup failed ({e}); treating the decision as unknown"
            );
            PermissionState::Unknown
        }
        Ok(Ok(permissions)) => permission_from_stored(permissions.get(app_id)),
    }
}

/// Map the stored permission list exactly like xdg-desktop-portal's
/// `xdp_permissions_to_tristate`: a one-element list of `yes`/`no`/`ask`;
/// anything else (missing entry, malformed list) behaves as UNSET — the
/// portal shows the consent dialog. `ask` behaves as UNSET for the consent
/// window; the portal decides whether to persist a new answer.
fn permission_from_stored(stored: Option<&Vec<String>>) -> PermissionState {
    match stored {
        None => PermissionState::Unset,
        Some(values) if values.len() == 1 && values[0] == "yes" => PermissionState::Granted,
        Some(values) if values.len() == 1 && values[0] == "no" => PermissionState::Denied,
        _ => PermissionState::Unset,
    }
}

/// The consent window a request gets, chosen from the stored decision:
/// first use (or an unreadable store) may still open the GNOME dialog, so
/// it gets [`CONSENT_TIMEOUT`]; anything else answers quickly.
pub(super) fn request_deadline(permission: PermissionState) -> Duration {
    match permission {
        PermissionState::Unset | PermissionState::Unknown => CONSENT_TIMEOUT,
        PermissionState::Granted | PermissionState::Denied => SCREENSHOT_TIMEOUT,
    }
}

// ── Public API ──────────────────────────────────────────────────────────────

/// Issue a Screenshot request through the portal, returning the captured
/// PNG bytes, or `Ok(None)` when the portal is unavailable (the caller's
/// cascade may then try another route). An `Err` means the portal was
/// reachable and refused — a terminal failure for the tier.
///
/// Runs the request on a fresh worker thread with its own current-thread
/// Tokio runtime so it is safe to call from either a sync or async context
/// (ashpd needs a Tokio reactor for its session-bus connection).
pub fn screenshot_via_portal() -> anyhow::Result<Option<Vec<u8>>> {
    // If a Tokio runtime is already current (the common case: the capture
    // task runs inside the driver's multi-thread runtime), blocking inside
    // it risks starving the reactor ashpd needs. Hop to a plain thread with
    // its own current-thread runtime so the request always has a reactor
    // and never blocks the caller's runtime.
    if tokio::runtime::Handle::try_current().is_ok() {
        return std::thread::spawn(screenshot_via_portal_blocking)
            .join()
            .map_err(|_| anyhow::anyhow!("xdg-desktop-portal Screenshot worker panicked"))?;
    }
    screenshot_via_portal_blocking()
}

/// Entry point used by `cua-driver`'s platform `early_exit` hook: run the
/// portal Screenshot helper when the executable was re-spawned with
/// [`HELPER_ARG`], otherwise `None` so normal startup continues. Internal
/// only — see the constant's docs.
pub fn run_portal_screenshot_helper_if_requested() -> Option<i32> {
    if !std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == std::ffi::OsStr::new(HELPER_ARG))
    {
        return None;
    }
    Some(run_portal_screenshot_helper())
}

// ── Capture routing ─────────────────────────────────────────────────────────

/// Capture the display through the portal, routing around the GNOME 50
/// app-scope consent restriction:
///
/// - Outside an `app-*` user unit: request directly (the portal sees the
///   empty host app ID and the focus restriction does not apply).
/// - Inside an `app-*.scope`/`app-*.slice`: xdg-desktop-portal classifies
///   this process as a desktop application, and GNOME 50's consent dialog
///   only raises for the focused application — a background driver can
///   never satisfy that (Mutter answers AccessDenied, portal code 2). Run
///   the request from a short-lived helper re-spawned in a non-app
///   transient scope instead, falling back to the direct request (with
///   diagnostics) when the helper cannot run.
async fn portal_capture() -> anyhow::Result<Option<Vec<u8>>> {
    let unit = current_user_unit();
    let app_scoped = unit.as_deref().is_some_and(in_app_scope);
    if app_scoped {
        if let Some(outcome) = portal_capture_via_helper().await {
            return outcome;
        }
        tracing::warn!(
            "portal Screenshot helper unavailable; requesting directly from app \
             scope {:?} (the GNOME focused-app consent restriction applies)",
            unit.as_deref().unwrap_or("")
        );
    }
    // The app ID the portal would see for the direct request: empty unless
    // this process is (still) inside an app scope.
    let app_id = unit
        .as_deref()
        .filter(|unit| in_app_scope(unit))
        .map(portal_app_id_for_unit)
        .unwrap_or_default();
    portal_capture_direct(&app_id).await
}

/// The pre-routing request path: connect with a fresh session bus
/// connection, read the stored decision, and issue the portal request
/// directly from this process.
async fn portal_capture_direct(app_id: &str) -> anyhow::Result<Option<Vec<u8>>> {
    portal_capture_direct_with(super::portal::fresh_session_connection(), app_id).await
}

/// [`portal_capture_direct`] with an injectable connect future, so the
/// paused-time tests can drive a stalled or failing session bus through the
/// real function. The connect phase is bounded (see
/// [`prepare_portal_request_with`]); a connect failure or timeout is
/// "portal unavailable" (`Ok(None)`) so the cascade falls through, never a
/// hang and never a terminal refusal.
async fn portal_capture_direct_with(
    connect: impl Future<Output = anyhow::Result<zbus::Connection>>,
    app_id: &str,
) -> anyhow::Result<Option<Vec<u8>>> {
    let prepared = match prepare_portal_request_with(connect, app_id).await {
        Ok(prepared) => prepared,
        Err(e) => return Ok(unavailable(e)),
    };
    let (connection, permission) = prepared;
    let deadline = request_deadline(permission);
    let diagnostics = RefusalDiagnostics {
        app_id: app_id.to_owned(),
        permission,
    };
    let request = async {
        let response = Screenshot::request()
            .interactive(false)
            .modal(false)
            .connection(Some(connection))
            .send()
            .await?
            .response()?;
        Ok(response.uri().to_string())
    };
    request_outcome(request, deadline, &diagnostics).await
}

/// Run the portal request through the short-lived helper re-spawned in a
/// non-app transient scope, returning the helper's classified outcome.
/// `None` means the helper could not run at all (no `systemd-run`, no temp
/// dir, no protocol answer): the caller falls back to the direct request so
/// an unusual desktop still behaves like before this routing existed.
async fn portal_capture_via_helper() -> Option<anyhow::Result<Option<Vec<u8>>>> {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            tracing::warn!("portal Screenshot helper: cannot resolve current executable ({e})");
            return None;
        }
    };
    let unit = helper_unit_name();
    tracing::debug!("portal Screenshot helper: requesting the portal from transient unit {unit}");
    // Unpredictable, owner-only capture files: a random suffix keeps the
    // names unguessable on a shared host, `create_new` refuses a pre-existing
    // path or symlink instead of following or truncating it, and 0600 keeps
    // the captures owner-only regardless of the process umask.
    let suffix = random_suffix();
    let dir = std::env::temp_dir();
    let (stdout_path, stdout_file) =
        match create_helper_temp_file(&dir, &format!("cua-portal-helper-{unit}-{suffix}.out")) {
            Ok(pair) => pair,
            Err(e) => {
                tracing::warn!(
                    "portal Screenshot helper: cannot create {} ({e})",
                    dir.join(format!("cua-portal-helper-{unit}-{suffix}.out"))
                        .display()
                );
                return None;
            }
        };
    let (stderr_path, stderr_file) =
        match create_helper_temp_file(&dir, &format!("cua-portal-helper-{unit}-{suffix}.err")) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = std::fs::remove_file(&stdout_path);
                tracing::warn!(
                    "portal Screenshot helper: cannot create {} ({e})",
                    dir.join(format!("cua-portal-helper-{unit}-{suffix}.err"))
                        .display()
                );
                return None;
            }
        };
    // `systemd-run --user --scope` places the helper in a fresh transient
    // user scope (`run-cua-portal-<pid>-<nanos>.scope`) that xdg-desktop-portal
    // does not classify as an app, and passes the session-bus/runtime
    // environment through untouched (verified live on GNOME 50). The unit
    // name must be unique: reusing a name collides with the unit's GC window.
    let mut child = match tokio::process::Command::new("systemd-run")
        .args(["--user", "--scope", "--quiet", &format!("--unit={unit}")])
        .arg("--")
        .arg(exe)
        .arg(HELPER_ARG)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(stdout_file))
        .stderr(std::process::Stdio::from(stderr_file))
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => child,
        Err(e) => {
            let _ = std::fs::remove_file(&stdout_path);
            let _ = std::fs::remove_file(&stderr_path);
            tracing::warn!(
                "portal Screenshot helper could not start ({e}); requesting directly from the app scope"
            );
            return None;
        }
    };
    let status = match tokio::time::timeout(HELPER_TIMEOUT, child.wait()).await {
        Err(_) => {
            // Backstop only: the helper bounds itself by its own consent
            // deadline. Dropping the child kills `systemd-run`
            // (`kill_on_drop`); a wedged helper itself exits at its internal
            // bound even if it outlives its wrapper.
            tracing::warn!("portal Screenshot helper exceeded {HELPER_TIMEOUT:?}; killing it");
            drop(child);
            let _ = std::fs::remove_file(&stdout_path);
            let _ = std::fs::remove_file(&stderr_path);
            return Some(Ok(unavailable(format!(
                "portal Screenshot helper timed out after {HELPER_TIMEOUT:?}"
            ))));
        }
        Ok(Err(e)) => {
            let _ = std::fs::remove_file(&stdout_path);
            let _ = std::fs::remove_file(&stderr_path);
            tracing::warn!("portal Screenshot helper wait failed ({e})");
            return None;
        }
        Ok(Ok(status)) => status,
    };
    let stdout_text = std::fs::read_to_string(&stdout_path).unwrap_or_default();
    let stderr_text = std::fs::read_to_string(&stderr_path).unwrap_or_default();
    let _ = std::fs::remove_file(&stdout_path);
    let _ = std::fs::remove_file(&stderr_path);
    if !stderr_text.trim().is_empty() {
        tracing::debug!("portal Screenshot helper stderr: {}", stderr_text.trim());
    }
    if !status.success() {
        tracing::warn!(
            "portal Screenshot helper exited with {status}; stderr: {}",
            stderr_text.trim()
        );
        return None;
    }
    match parse_helper_outcome(&stdout_text) {
        Some(HelperOutcome::Captured { uri }) => Some(Ok(read_portal_file(&uri))),
        Some(HelperOutcome::Unavailable { reason }) => Some(Ok(unavailable(reason))),
        Some(HelperOutcome::Refused { message }) => Some(Err(anyhow::anyhow!(message))),
        None => {
            tracing::warn!(
                "portal Screenshot helper produced no parsable outcome; stderr: {}",
                stderr_text.trim()
            );
            None
        }
    }
}

/// The helper's transient scope unit name: unique per invocation (pid +
/// nanoseconds) so it never collides with a unit still inside systemd's GC
/// window, and never prefixed with `app-` so the portal keeps the empty
/// host app ID for the helper.
fn helper_unit_name() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("{HELPER_UNIT_PREFIX}{}-{nanos}.scope", std::process::id())
}

/// A random hex suffix for the helper's capture files so their names are not
/// guessable from the pid alone. Read from `/dev/urandom`; falls back to a
/// nanosecond timestamp if that is unavailable. Either way the files are
/// still created exclusively, so a guessable name only costs a safe direct
/// fallback, never a symlink redirect.
fn random_suffix() -> String {
    use std::io::Read;
    let mut bytes = [0u8; 8];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        if file.read_exact(&mut bytes).is_ok() {
            return bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{nanos:016x}")
}

/// Create one of the helper's capture files exclusively: `create_new` (with
/// `O_EXCL`) refuses a pre-existing path or symlink instead of following or
/// truncating it, and `mode(0o600)` keeps the capture owner-only regardless
/// of the process umask. Returns the path and the open file.
fn create_helper_temp_file(
    dir: &std::path::Path,
    name: &str,
) -> std::io::Result<(std::path::PathBuf, std::fs::File)> {
    use std::os::unix::fs::OpenOptionsExt;
    let path = dir.join(name);
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    Ok((path, file))
}

/// The last parsable JSON line of the helper's stdout. The helper prints
/// exactly one line; scanning backwards keeps a stray extra line from
/// breaking the protocol.
fn parse_helper_outcome(stdout: &str) -> Option<HelperOutcome> {
    stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<HelperOutcome>(line.trim()).ok())
}

/// The helper body: capture via the portal from inside this (non-app) scope
/// and print the classified result as one JSON line. The recursion guard is
/// structural: this path never routes through the helper again.
fn run_portal_screenshot_helper() -> i32 {
    // Evidence for the caller's logs: this process really runs in the
    // non-app transient scope that `systemd-run --scope` created, not in
    // the app scope that started it. Goes to stderr, which the parent
    // captures and logs — never onto the stdout JSON protocol.
    if let Ok(cgroup) = std::fs::read_to_string("/proc/self/cgroup") {
        eprintln!("portal Screenshot helper cgroup: {}", cgroup.trim());
    }
    let outcome = helper_capture();
    let line = match serde_json::to_string(&outcome) {
        Ok(line) => line,
        Err(e) => {
            eprintln!("portal Screenshot helper failed to serialize its outcome: {e}");
            return 1;
        }
    };
    println!("{line}");
    use std::io::Write as _;
    if std::io::stdout().flush().is_err() {
        return 1;
    }
    0
}

fn helper_capture() -> HelperOutcome {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            return HelperOutcome::Unavailable {
                reason: format!("failed to build tokio runtime for the portal helper: {e}"),
            }
        }
    };
    rt.block_on(helper_capture_async())
}

async fn helper_capture_async() -> HelperOutcome {
    // This process runs in a `run-cua-portal-*` transient scope, so the
    // portal derives the empty (host) app ID — the same identity the
    // non-app direct path presents, minus the app-scope focus restriction.
    let app_id = current_portal_app_id();
    let prepared = match prepare_portal_request(&app_id).await {
        Ok(prepared) => prepared,
        Err(unavailable) => {
            return HelperOutcome::Unavailable {
                reason: unavailable.to_string(),
            }
        }
    };
    let (connection, permission) = prepared;
    let deadline = request_deadline(permission);
    let diagnostics = RefusalDiagnostics { app_id, permission };
    let request = async {
        let response = Screenshot::request()
            .interactive(false)
            .modal(false)
            .connection(Some(connection))
            .send()
            .await?
            .response()?;
        Ok(response.uri().to_string())
    };
    match classify_portal_answer(request, deadline, &diagnostics).await {
        PortalOutcome::Captured { uri } => HelperOutcome::Captured { uri },
        PortalOutcome::Unavailable(reason) => HelperOutcome::Unavailable { reason },
        PortalOutcome::Refused(error) => HelperOutcome::Refused {
            message: error.to_string(),
        },
    }
}

/// A fresh session connection plus the read-only PermissionStore decision
/// for `app_id`. Both bounded; a connection failure is "portal unavailable"
/// exactly as before this routing existed.
async fn prepare_portal_request(
    app_id: &str,
) -> Result<(zbus::Connection, PermissionState), anyhow::Error> {
    prepare_portal_request_with(super::portal::fresh_session_connection(), app_id).await
}

/// [`prepare_portal_request`] with an injectable connect future, so the
/// paused-time tests can drive a stalled or failing session bus without a
/// real socket. The connect phase is bounded by
/// [`super::portal::PROBE_TIMEOUT`]: zbus has no connect timeout of its own
/// (the auth handshake carries no timer), so a stale
/// `DBUS_SESSION_BUS_ADDRESS` socket that accepts but never speaks must not
/// block capture indefinitely — it fails as "portal unavailable" and the
/// cascade falls through.
async fn prepare_portal_request_with(
    connect: impl Future<Output = anyhow::Result<zbus::Connection>>,
    app_id: &str,
) -> Result<(zbus::Connection, PermissionState), anyhow::Error> {
    let connection = match tokio::time::timeout(super::portal::PROBE_TIMEOUT, connect).await {
        Err(_) => {
            return Err(anyhow::anyhow!(
                "xdg-desktop-portal session bus connect timed out after {:?} \
                 (stale or wedged DBUS_SESSION_BUS_ADDRESS?)",
                super::portal::PROBE_TIMEOUT
            ));
        }
        Ok(result) => result?,
    };
    let permission = lookup_screenshot_permission(&connection, app_id).await;
    Ok((connection, permission))
}

/// Bound one Screenshot request by `deadline` and classify the answer,
/// without reading the captured file. The shared core of the direct request
/// and the helper, and the seam the paused-time tests drive.
pub(super) async fn classify_portal_answer(
    request: impl Future<Output = Result<String, RequestError>>,
    deadline: Duration,
    diagnostics: &RefusalDiagnostics,
) -> PortalOutcome {
    match tokio::time::timeout(deadline, request).await {
        Err(_) => {
            // The consent deadline expiring is not a user denial: GNOME may
            // still have the dialog open. Fall through (fallback-eligible)
            // with an actionable reason instead.
            tracing::warn!(
                "portal Screenshot request unanswered after {deadline:?}: \
                 the GNOME consent prompt may still be open"
            );
            PortalOutcome::Unavailable(format!(
                "portal Screenshot request timed out after {deadline:?}: the GNOME \
                 consent prompt may still be open waiting for an answer — answer or \
                 close it, then retry"
            ))
        }
        Ok(Err(RequestError::Portal(e))) => match refusal(&e, diagnostics) {
            Some(refused) => PortalOutcome::Refused(refused),
            None => PortalOutcome::Unavailable(describe_unavailable(&e)),
        },
        Ok(Ok(uri)) => PortalOutcome::Captured { uri },
    }
}

/// Apply the portal tier's policy to one Screenshot request: bound it by
/// `deadline`, turn a refusal into a terminal error, and read the captured
/// file. Everything else is "unavailable" (`Ok(None)`).
pub(super) async fn request_outcome(
    request: impl Future<Output = Result<String, RequestError>>,
    deadline: Duration,
    diagnostics: &RefusalDiagnostics,
) -> anyhow::Result<Option<Vec<u8>>> {
    match classify_portal_answer(request, deadline, diagnostics).await {
        PortalOutcome::Captured { uri } => Ok(read_portal_file(&uri)),
        PortalOutcome::Unavailable(reason) => Ok(unavailable(reason)),
        PortalOutcome::Refused(error) => Err(error),
    }
}

/// Read the PNG the portal wrote and remove it. `None` (with a logged
/// reason) when the URI is not a local file or the file cannot be read.
fn read_portal_file(uri: &str) -> Option<Vec<u8>> {
    let Some(path) = uri_to_path(uri) else {
        return unavailable(format!("portal returned a non-file URI: {uri}"));
    };
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => {
            return unavailable(format!(
                "portal screenshot at {} unreadable: {e}",
                path.display()
            ))
        }
    };
    // Best-effort cleanup: the portal places the file in a process-readable
    // location that can outlive our process. Removing avoids the disk
    // accumulating one PNG per call. If removal fails (permissions, file
    // already gone) we silently drop the error — the bytes are already
    // captured.
    let _ = std::fs::remove_file(&path);
    Some(bytes)
}

/// Turn an ashpd/portal error into a terminal "portal refused" error, or
/// `None` when the error means the portal is unavailable.
///
/// The policy is deliberately narrow: only errors that unambiguously mean
/// "the user did not approve the screenshot" are refusals. Everything else
/// (the portal is gone, the bus dropped, the session ended, …) means the
/// portal is unavailable and the caller may fall through to another route.
///
/// `diagnostics` carries the PermissionStore facts so the `Other` refusal
/// (portal code 2, AccessDenied) can say *why* it usually happens — the
/// GNOME 50 focused-app restriction for app-scoped processes — instead of
/// a generic "check the backend logs".
fn refusal(e: &ashpd::Error, diagnostics: &RefusalDiagnostics) -> Option<anyhow::Error> {
    match e {
        ashpd::Error::Response(ResponseError::Cancelled)
        | ashpd::Error::Portal(PortalError::Cancelled(_) | PortalError::NotAllowed(_)) => {
            Some(anyhow::anyhow!(
                "xdg-desktop-portal Screenshot denied: {e}. The portal ended the request \
                 before a screenshot existed. First-time refusals are usually the GNOME \
                 consent dialog being closed or answered with Deny; retry and answer it. \
                 The decision is stored in the portal's PermissionStore (table \
                 screenshot, key screenshot); unsandboxed host apps have no per-app \
                 GNOME Settings toggle."
            ))
        }
        // ashpd: the interaction ended for an unspecified reason. Not
        // reported as a denial, but still no screenshot from a reachable
        // portal, so an X11 root image would not be the requested desktop.
        // The PermissionStore facts say *why* this usually happens, so the
        // message never sends the reader to a Settings page that does not
        // exist for host apps.
        ashpd::Error::Response(ResponseError::Other) => {
            Some(anyhow::anyhow!("{}", other_refusal_message(diagnostics)))
        }
        _ => None,
    }
}

/// The portal code-2 (AccessDenied) explanation, chosen from the
/// PermissionStore facts. GNOME 50's dialog only raises for the focused
/// application, so a background process in an app scope is refused before
/// any user ever sees a prompt — the message must say that, name the app
/// ID, and never point at a Settings toggle that only exists for
/// sandboxed (Flatpak/Snap) apps.
fn other_refusal_message(diagnostics: &RefusalDiagnostics) -> String {
    let app = if diagnostics.app_id.is_empty() {
        "this unsandboxed host process (empty portal app ID)".to_string()
    } else {
        format!("app \"{}\"", diagnostics.app_id)
    };
    match diagnostics.permission {
        PermissionState::Granted => format!(
            "xdg-desktop-portal Screenshot not granted for {app}: the portal's \
             PermissionStore holds a \"yes\" decision, yet the portal ended the \
             request without a screenshot. Check the portal backend's logs \
             (journalctl --user -u xdg-desktop-portal-gnome)."
        ),
        PermissionState::Denied => format!(
            "xdg-desktop-portal Screenshot not granted for {app}: the portal's \
             PermissionStore holds a \"no\" decision for this app ID, so the portal \
             refused without showing a dialog. The stored decision can be reset with \
             org.freedesktop.impl.portal.PermissionStore's SetPermission to be asked \
             again."
        ),
        PermissionState::Unset if !diagnostics.app_id.is_empty() => format!(
            "xdg-desktop-portal Screenshot not granted for app \"{}\": the portal's \
             PermissionStore has no stored decision, and GNOME 50 only lets the \
             focused application raise the screenshot consent dialog, so a background \
             process can never answer it (Mutter refuses with AccessDenied). The \
             driver normally runs such requests from a helper in a non-app systemd \
             scope; this refusal means the request ran directly inside the app scope. \
             Check journalctl --user -u xdg-desktop-portal-gnome for the focus error.",
            diagnostics.app_id
        ),
        PermissionState::Unset => format!(
            "xdg-desktop-portal Screenshot not granted for {app}: no decision is \
             stored and the portal ended the request. GNOME normally shows a one-time \
             consent dialog on the first request; if it did not appear or was \
             refused, check journalctl --user -u xdg-desktop-portal-gnome."
        ),
        PermissionState::Unknown => format!(
            "xdg-desktop-portal Screenshot not granted for {app}: the portal's \
             PermissionStore could not be read, so the stored decision is unknown, \
             and the portal ended the request without a screenshot. Check the portal \
             backend's logs (journalctl --user -u xdg-desktop-portal-gnome)."
        ),
    }
}

/// A log line + `None` for "the portal is unavailable". Kept in one place so
/// every fall-through path is both visible in the logs and reported to the
/// caller as the same tri-state.
fn unavailable(reason: impl std::fmt::Display) -> Option<Vec<u8>> {
    tracing::debug!("portal screenshot unavailable: {reason}");
    None
}

/// A one-line, human-readable summary of an ashpd/portal error, for the
/// `Ok(None)` fall-through path.
fn describe_unavailable(e: &ashpd::Error) -> String {
    let msg = e.to_string();
    if matches!(e, ashpd::Error::PortalNotFound(_))
        || msg.contains("ServiceUnknown")
        || msg.contains("NotFound")
    {
        format!(
            "xdg-desktop-portal is not running on this session ({msg}). Install \
             xdg-desktop-portal-gnome / xdg-desktop-portal-kde / xdg-desktop-portal-wlr \
             for your compositor."
        )
    } else {
        msg
    }
}

/// Build a current-thread runtime and run the capture. Split out so the
/// worker-thread hop is a single function.
fn screenshot_via_portal_blocking() -> anyhow::Result<Option<Vec<u8>>> {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            // ashpd needs a reactor; without one it cannot connect at all.
            // This is an unavailability (no portal seen), not a refusal —
            // fall through rather than terminal-error the tier.
            return Ok(unavailable(format!(
                "failed to build tokio runtime for ashpd: {e}"
            )));
        }
    };
    rt.block_on(portal_capture())
}

/// Convert a `file://` URI (what the portal returns) into a local path.
/// Returns `None` for non-file URIs or ones that don't decode.
fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let url = url::Url::parse(uri).ok()?;
    if url.scheme() != "file" {
        return None;
    }
    // `to_file_path` handles percent-decoding and rejects UNC-like shapes.
    url.to_file_path().ok()
}

/// Probe whether the portal *service* is reachable on the session bus.
/// Returns Ok(true) when the `org.freedesktop.portal.Desktop` name has an
/// owner, Ok(false) otherwise, and Err(...) for transport failures the
/// caller (health reporting) should surface.
///
/// Deliberately read-only: it never instantiates a portal interface or
/// issues a request. In particular it does not call
/// `Screenshot::request()` — even with `interactive=false` that would
/// open the real Screenshot portal UI (region select, post-shot editor,
/// or the GNOME consent dialog) and, worse, a successful call would
/// cache a consent grant the user never clicked. Name-ownership is the
/// correct reachability signal.
pub fn probe_portal() -> anyhow::Result<bool> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| anyhow::anyhow!("failed to build tokio runtime for ashpd probe: {e}"))?;
    rt.block_on(async {
        tokio::time::timeout(super::portal::PROBE_TIMEOUT, async {
            // Cheapest possible probe: open a session bus and check that the
            // portal name has an owner. We avoid Screenshot::request() because
            // that would cache a (potentially undesired) consent grant.
            let conn = super::portal::fresh_session_connection().await?;
            let proxy = zbus::fdo::DBusProxy::new(&conn)
                .await
                .map_err(|e| anyhow::anyhow!("dbus proxy creation failed: {e}"))?;
            let has_owner = proxy
                .name_has_owner(
                    "org.freedesktop.portal.Desktop"
                        .try_into()
                        .map_err(|e| anyhow::anyhow!("bus name parse failed: {e}"))?,
                )
                .await
                .map_err(|e| anyhow::anyhow!("name_has_owner failed: {e}"))?;
            Ok(has_owner)
        })
        .await
        .map_err(|_| anyhow::anyhow!("xdg-desktop-portal availability probe timed out"))?
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The consent deadline must actually be longer than the normal request
    /// deadline — a hung first-use prompt is the case it exists for.
    #[test]
    fn consent_deadline_is_longer_than_request_deadline() {
        assert!(CONSENT_TIMEOUT > SCREENSHOT_TIMEOUT);
        assert_eq!(CONSENT_TIMEOUT, Duration::from_secs(120));
    }

    #[test]
    fn deadline_follows_the_stored_decision() {
        assert_eq!(
            request_deadline(PermissionState::Granted),
            SCREENSHOT_TIMEOUT
        );
        assert_eq!(
            request_deadline(PermissionState::Denied),
            SCREENSHOT_TIMEOUT
        );
        assert_eq!(request_deadline(PermissionState::Unset), CONSENT_TIMEOUT);
        assert_eq!(request_deadline(PermissionState::Unknown), CONSENT_TIMEOUT);
    }

    #[test]
    fn stored_permission_tristate_maps_like_upstream() {
        let yes = || vec!["yes".to_string()];
        let no = || vec!["no".to_string()];
        assert_eq!(
            permission_from_stored(Some(&yes())),
            PermissionState::Granted
        );
        assert_eq!(permission_from_stored(Some(&no())), PermissionState::Denied);
        // Missing entry, `ask`, and malformed lists all mean "show the dialog".
        assert_eq!(permission_from_stored(None), PermissionState::Unset);
        assert_eq!(
            permission_from_stored(Some(&vec!["ask".to_string()])),
            PermissionState::Unset
        );
        assert_eq!(
            permission_from_stored(Some(&vec![])),
            PermissionState::Unset
        );
        assert_eq!(
            permission_from_stored(Some(&vec!["yes".to_string(), "no".to_string()])),
            PermissionState::Unset
        );
    }

    #[test]
    fn cgroup_v2_unified_line_yields_the_scope_unit() {
        let content = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-org.gnome.Calculator-3091446.scope\n";
        assert_eq!(
            unit_from_cgroup_content(content).as_deref(),
            Some("app-org.gnome.Calculator-3091446.scope")
        );
    }

    #[test]
    fn cgroup_v1_prefers_the_systemd_controller_line() {
        let content = concat!(
            "12:pids:/user.slice/user-1000.slice/user@1000.service/app.scope\n",
            "1:name=systemd:/user.slice/user-1000.slice/user@1000.service/app.slice/app-hermes-desktop-42.scope\n",
            "11:memory:/user.slice/user-1000.slice/user@1000.service/app.scope\n",
        );
        assert_eq!(
            unit_from_cgroup_content(content).as_deref(),
            Some("app-hermes-desktop-42.scope")
        );
    }

    #[test]
    fn cgroup_outside_a_systemd_user_session_has_no_unit() {
        // A container-masked or non-systemd cgroup: no usable unit, so the
        // driver must stay on the direct path.
        assert_eq!(unit_from_cgroup_content("0::/\n"), None);
        assert_eq!(unit_from_cgroup_content("12:pids:/docker/abc123\n"), None);
        assert_eq!(unit_from_cgroup_content(""), None);
        assert_eq!(unit_from_cgroup_content("not a cgroup line"), None);
    }

    #[test]
    fn app_scope_check_accepts_only_app_prefixed_units() {
        assert!(in_app_scope("app-org.gnome.Calculator-123.scope"));
        assert!(in_app_scope("app-gnome-org.gnome.Calculator-123.scope"));
        assert!(in_app_scope(
            "app-org.gnome.Evolution\x2dalarm\x2dnotify-1.scope"
        ));
        assert!(in_app_scope("app-something-1.slice"));
        // Non-app units, including the ones this driver itself creates.
        assert!(!in_app_scope("run-cua-portal-123-456.scope"));
        assert!(!in_app_scope("hermes-fg-4841-bbc97f8b.scope"));
        assert!(!in_app_scope("user@1000.service"));
        assert!(!in_app_scope("app.slice"));
        assert!(!in_app_scope("background-1.scope"));
    }

    #[test]
    fn app_id_extraction_matches_the_upstream_mapping() {
        // `app[-<launcher>]-<ApplicationID>-<RANDOM>.scope` -> `<ApplicationID>`.
        assert_eq!(
            parse_app_id_from_unit_name("app-org.gnome.Calculator-3091446.scope").as_deref(),
            Some("org.gnome.Calculator")
        );
        // The optional all-alphanumeric launcher segment is stripped.
        assert_eq!(
            parse_app_id_from_unit_name("app-gnome-org.gnome.Calculator-123.scope").as_deref(),
            Some("org.gnome.Calculator")
        );
        // GLib `\xHH` unescaping (systemd escapes `-` in unit names).
        assert_eq!(
            parse_app_id_from_unit_name("app-org.gnome.Evolution\\x2dalarm\\x2dnotify-1.scope")
                .as_deref(),
            Some("org.gnome.Evolution-alarm-notify")
        );
        // The random tail must be alphanumeric; a non-alphanumeric tail is
        // not an app unit. (An empty tail still matches upstream's
        // `[[:alnum:]]*`; the `.desktop` check is what rejects unknown IDs.)
        assert_eq!(
            parse_app_id_from_unit_name("app-org.example.App-1_2.scope"),
            None
        );
        assert_eq!(
            parse_app_id_from_unit_name("app-org.example.App-.scope").as_deref(),
            Some("org.example.App")
        );
        // No dash, no scope suffix, or no `app-` prefix: not an app unit.
        assert_eq!(parse_app_id_from_unit_name("app-org.example.App"), None);
        assert_eq!(
            parse_app_id_from_unit_name("org.example.App-1.service"),
            None
        );
        assert_eq!(
            parse_app_id_from_unit_name("run-cua-portal-123-456.scope"),
            None
        );
        assert_eq!(parse_app_id_from_unit_name("user@1000.service"), None);
        // A `.slice` app unit parses like a scope.
        assert_eq!(
            parse_app_id_from_unit_name("app-org.gnome.Calculator-1.slice").as_deref(),
            Some("org.gnome.Calculator")
        );
    }

    #[test]
    fn derived_app_id_requires_an_installed_desktop_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let applications = dir.path().join("applications");
        std::fs::create_dir_all(&applications).expect("create applications dir");
        std::fs::write(
            applications.join("org.gnome.Calculator.desktop"),
            b"[Desktop Entry]\n",
        )
        .expect("write desktop file");
        let dirs = [dir.path().to_path_buf()];

        // The installed ID survives the `.desktop` check; an unknown ID does
        // not (the portal would keep the empty host ID for it).
        assert_eq!(
            portal_app_id_for_unit_in("app-org.gnome.Calculator-123.scope", &dirs),
            "org.gnome.Calculator"
        );
        assert_eq!(
            portal_app_id_for_unit_in("app-org.example.Missing-123.scope", &dirs),
            ""
        );
        // A non-app unit derives nothing regardless of desktop files.
        assert_eq!(
            portal_app_id_for_unit_in("run-cua-portal-123-456.scope", &dirs),
            ""
        );
    }

    #[test]
    fn helper_unit_names_are_unique_and_never_app_prefixed() {
        let a = helper_unit_name();
        let b = helper_unit_name();
        assert!(a.starts_with(HELPER_UNIT_PREFIX));
        assert!(a.ends_with(".scope"));
        assert!(!in_app_scope(&a));
        // pid + nanosecond timestamps make consecutive names unique.
        assert_ne!(a, b);
    }

    #[test]
    fn helper_outcome_protocol_round_trips() {
        let captured = r#"{"outcome":"captured","uri":"file:///tmp/x.png"}"#;
        let parsed = parse_helper_outcome(captured).expect("parses");
        assert!(matches!(parsed, HelperOutcome::Captured { .. }));
        // Extra lines around the JSON line must not break the protocol.
        let noisy = format!("stray line\n{captured}\n");
        assert!(matches!(
            parse_helper_outcome(&noisy),
            Some(HelperOutcome::Captured { .. })
        ));
        assert_eq!(parse_helper_outcome("no json here"), None);
    }

    #[tokio::test(start_paused = true)]
    async fn pending_request_times_out_at_deadline() {
        let start = tokio::time::Instant::now();
        let outcome = request_outcome(
            std::future::pending::<Result<String, RequestError>>(),
            SCREENSHOT_TIMEOUT,
            &RefusalDiagnostics::default(),
        )
        .await;
        // A pending portal request is an unavailability (Ok(None)), not a
        // refusal — the cascade may fall through to another route.
        assert!(outcome.unwrap().is_none());
        assert!(start.elapsed() >= SCREENSHOT_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn first_use_consent_deadline_is_the_consent_timeout() {
        // P1: a pending first-use consent prompt gets the longer consent
        // window, and the deadline expiry is never a denial — it stays
        // `Ok(None)` (fallback-eligible) with a "prompt may still be open"
        // reason instead.
        let deadline = request_deadline(PermissionState::Unset);
        let start = tokio::time::Instant::now();
        let outcome = request_outcome(
            std::future::pending::<Result<String, RequestError>>(),
            deadline,
            &RefusalDiagnostics::default(),
        )
        .await;
        assert!(outcome.unwrap().is_none());
        assert!(start.elapsed() >= CONSENT_TIMEOUT);
        assert!(deadline > SCREENSHOT_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn request_resolving_before_deadline_returns_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("portal-shot.png");
        std::fs::write(&path, b"png-bytes").expect("write png");
        let uri = url::Url::from_file_path(&path)
            .expect("file uri")
            .to_string();

        let outcome = request_outcome(
            async move { Ok::<String, RequestError>(uri) },
            SCREENSHOT_TIMEOUT,
            &RefusalDiagnostics::default(),
        )
        .await
        .expect("ok");
        let bytes = outcome.expect("bytes");
        assert_eq!(bytes, b"png-bytes");
        // The portal's temp file is cleaned up after reading.
        assert!(!path.exists());
    }

    #[test]
    fn file_uri_conversion() {
        assert_eq!(
            uri_to_path("file:///tmp/a%20b.png"),
            Some(PathBuf::from("/tmp/a b.png"))
        );
        assert_eq!(uri_to_path("http://x/y.png"), None);
        assert_eq!(uri_to_path("not a uri"), None);
    }

    #[test]
    fn refusal_classification() {
        let diagnostics = RefusalDiagnostics::default();
        // A reachable portal that the user did not approve is terminal.
        assert!(refusal(
            &ashpd::Error::Response(ResponseError::Cancelled),
            &diagnostics
        )
        .is_some());
        assert!(refusal(
            &ashpd::Error::Portal(PortalError::NotAllowed("x".into())),
            &diagnostics
        )
        .is_some());
        // Unspecified interaction end (portal code 2) is terminal too — the
        // desktop was not captured — but the message must not call it a
        // denial and must not point at a host-app Settings toggle.
        let other = refusal(&ashpd::Error::Response(ResponseError::Other), &diagnostics)
            .expect("Other is terminal")
            .to_string();
        assert!(other.starts_with("xdg-desktop-portal Screenshot not granted"));
        assert!(!other.contains("denied"));
        // An unreachable portal is not a refusal.
        assert!(refusal(&ashpd::Error::NoResponse, &diagnostics).is_none());
        assert!(refusal(
            &ashpd::Error::ParseError("bus connect failed"),
            &diagnostics
        )
        .is_none());
    }

    #[test]
    fn other_refusal_message_distinguishes_the_causes() {
        // Unset + non-empty app ID: the GNOME focused-app refusal, naming
        // the app ID (the app-scope case this ticket fixes).
        let app_scoped = RefusalDiagnostics {
            app_id: "org.gnome.Calculator".to_owned(),
            permission: PermissionState::Unset,
        };
        let message = other_refusal_message(&app_scoped);
        assert!(message.starts_with("xdg-desktop-portal Screenshot not granted"));
        assert!(message.contains("org.gnome.Calculator"));
        assert!(message.contains("focused application"));
        assert!(!message.contains("denied"));
        assert!(!message.contains("Settings -> Privacy"));

        // Unset + empty app ID: neutral, no focus claim.
        let host = other_refusal_message(&RefusalDiagnostics::default());
        assert!(!host.contains("focused application"));

        // Denied and Granted get their own wording; Unknown stays neutral.
        let denied = other_refusal_message(&RefusalDiagnostics {
            app_id: String::new(),
            permission: PermissionState::Denied,
        });
        assert!(denied.contains("\"no\" decision"));
        assert!(!denied.contains("Settings -> Privacy"));
        let granted = other_refusal_message(&RefusalDiagnostics {
            app_id: String::new(),
            permission: PermissionState::Granted,
        });
        assert!(granted.contains("\"yes\" decision"));
        let unknown = other_refusal_message(&RefusalDiagnostics {
            app_id: String::new(),
            permission: PermissionState::Unknown,
        });
        assert!(unknown.contains("could not be read"));
    }

    #[test]
    fn denied_message_does_not_claim_a_host_app_settings_toggle() {
        let diagnostics = RefusalDiagnostics::default();
        let message = refusal(
            &ashpd::Error::Response(ResponseError::Cancelled),
            &diagnostics,
        )
        .expect("cancelled is a refusal")
        .to_string();
        assert!(message.starts_with("xdg-desktop-portal Screenshot denied"));
        assert!(!message.contains("Settings -> Privacy -> Screenshots"));
    }

    #[tokio::test(start_paused = true)]
    async fn direct_capture_pending_connect_is_unavailable_not_a_hang() {
        // Review finding 1: a session-bus connect that never completes (a
        // stale `DBUS_SESSION_BUS_ADDRESS` socket that accepts but never
        // speaks) must not block capture. The connect phase is bounded by
        // PROBE_TIMEOUT, and the failure is a "portal unavailable" (Ok(None))
        // the cascade falls through on — never a hang, never a terminal
        // refusal.
        let start = tokio::time::Instant::now();
        let outcome = portal_capture_direct_with(
            std::future::pending::<anyhow::Result<zbus::Connection>>(),
            "org.gnome.Calculator",
        )
        .await
        .expect("unavailable is Ok(None), not Err");
        assert!(outcome.is_none(), "a wedged bus is fallback-eligible");
        assert!(start.elapsed() >= crate::wayland::portal::PROBE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn prepare_pending_connect_times_out_with_a_clear_reason() {
        // The bounded connect failure must be actionable: it names the
        // timeout and the environment variable that usually causes it.
        let result = prepare_portal_request_with(
            std::future::pending::<anyhow::Result<zbus::Connection>>(),
            "",
        )
        .await;
        let message = result
            .expect_err("a pending connect must fail, not hang")
            .to_string();
        assert!(
            message.contains("timed out"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("DBUS_SESSION_BUS_ADDRESS"),
            "unexpected message: {message}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn permission_store_lookup_timeout_is_unknown() {
        // Review finding 2: a wedged PermissionStore must not hold the
        // capture. The Lookup is bounded, and a timeout classifies as
        // Unknown — never Granted (which would skip the consent deadline)
        // and never a refusal.
        let start = tokio::time::Instant::now();
        let state = classify_lookup_result(
            std::future::pending::<Result<HashMap<String, Vec<String>>, zbus::Error>>(),
            "",
        )
        .await;
        assert_eq!(state, PermissionState::Unknown);
        assert!(start.elapsed() >= crate::wayland::portal::PROBE_TIMEOUT);
    }

    #[tokio::test]
    async fn permission_store_lookup_error_is_unknown() {
        // A transport failure (the store vanished mid-session) is Unknown
        // too: the request still goes out and the portal decides, with the
        // neutral refusal wording.
        let state = classify_lookup_result(
            async { Err(zbus::Error::Failure("PermissionStore vanished".into())) },
            "",
        )
        .await;
        assert_eq!(state, PermissionState::Unknown);
    }

    #[tokio::test]
    async fn permission_store_lookup_success_maps_the_stored_decision() {
        // The extracted classifier's happy path: a stored `yes` for the
        // requesting app ID is Granted; an ID with no entry is Unset.
        let mut stored = HashMap::new();
        stored.insert("org.gnome.Calculator".to_owned(), vec!["yes".to_owned()]);
        let granted =
            classify_lookup_result(async move { Ok(stored) }, "org.gnome.Calculator").await;
        assert_eq!(granted, PermissionState::Granted);

        let missing =
            classify_lookup_result(async { Ok(HashMap::new()) }, "org.gnome.Calculator").await;
        assert_eq!(missing, PermissionState::Unset);
    }

    #[test]
    fn helper_temp_files_are_exclusive_and_owner_only() {
        // Review finding 3: helper capture files must not be predictable
        // names with default permissions. create_new refuses a pre-existing
        // path or symlink, and the file is owner-only (0600).
        let dir = tempfile::tempdir().expect("tempdir");
        let name = "cua-portal-helper-test.out";
        let (path, _file) = create_helper_temp_file(dir.path(), name).expect("first create");
        assert_eq!(path, dir.path().join(name));

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mode = std::fs::metadata(&path).expect("metadata").mode() & 0o777;
            assert_eq!(mode & 0o077, 0, "helper capture must be owner-only");
        }

        // A second create at the same path is refused (never truncates).
        let error = create_helper_temp_file(dir.path(), name)
            .expect_err("create_new refuses an existing path");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);

        // A pre-created symlink is refused, and its target is left untouched.
        let target = dir.path().join("victim");
        std::fs::write(&target, b"untouched").expect("write victim");
        let link_name = "cua-portal-helper-link.out";
        std::os::unix::fs::symlink(&target, dir.path().join(link_name)).expect("symlink");
        let error = create_helper_temp_file(dir.path(), link_name)
            .expect_err("create_new refuses a symlink");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&target).expect("read victim"), b"untouched");
    }

    #[test]
    fn helper_temp_name_suffix_is_random() {
        // Consecutive suffixes differ, so the capture file names are not
        // guessable from the pid alone.
        let first = random_suffix();
        let second = random_suffix();
        assert_ne!(first, second, "consecutive random suffixes must differ");
        assert!(
            first.len() >= 8,
            "suffix should carry real entropy: {first}"
        );
    }
}
