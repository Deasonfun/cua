// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Opt-in per-action stage diagnostics for the driver's work paths.
//!
//! H-094: the element-click path once spent a fixed ~6 s proving window
//! membership before dispatching input. Diagnosing *where* time goes inside
//! one action needs per-stage numbers without changing what normal callers
//! receive, so stage diagnostics are two things and nothing more:
//!
//! - [`ActionTimings`], attached to an action's structured result as a
//!   `timing` object **only when diagnostics are enabled**; and
//! - [`log_stage`], one-off stderr lines for stages that live outside an
//!   action's own bookkeeping (for example the window-proof climb inside
//!   the AT-SPI backend).
//!
//! Both are inert unless `CUA_DRIVER_TIMING` is set to a value other than
//! `0` or empty. Stage recording itself is unconditional — one `Instant`
//! per stage, which never changes what an action measures for itself — but
//! with the variable unset, the default, no stage is serialized into
//! structured output or logged, so normal output is byte-identical to
//! before this module existed.

use std::time::{Duration, Instant};

/// Environment variable that turns stage diagnostics on. Any value other
/// than `0` or empty enables them.
pub const TIMING_ENV: &str = "CUA_DRIVER_TIMING";

/// Whether stage diagnostics are enabled right now.
pub fn diagnostics_enabled() -> bool {
    std::env::var_os(TIMING_ENV).is_some_and(|value| env_enables(&value))
}

/// Pure gate parsing, so the default-off contract is testable without
/// touching the process environment: any value other than `0` or empty
/// enables diagnostics; unset — the default — keeps them off.
fn env_enables(value: &std::ffi::OsStr) -> bool {
    value != "0" && !value.is_empty()
}

/// Per-action stage bookkeeping.
///
/// Stages are recorded unconditionally (the cost is one `Instant` per
/// stage); only the *reporting* — [`ActionTimings::json`] and the stage
/// lines in structured output — is gated on [`diagnostics_enabled`], so
/// enabling the diagnostics never changes the numbers an action measures
/// for itself.
#[derive(Debug)]
pub struct ActionTimings {
    action: &'static str,
    started: Instant,
    closed_at: Instant,
    stages: Vec<(&'static str, Duration)>,
}

impl ActionTimings {
    /// Start timing an action. `action` names it in the diagnostic output
    /// (for example `click.element` or `set_value.element`).
    pub fn start(action: &'static str) -> Self {
        let started = Instant::now();
        Self {
            action,
            started,
            closed_at: started,
            stages: Vec::new(),
        }
    }

    /// Close the stage that has been running since the previous call (or
    /// since [`ActionTimings::start`] for the first one) and start the next.
    ///
    /// When diagnostics are enabled (`CUA_DRIVER_TIMING`), each closed stage
    /// also emits one gated stderr line via [`log_stage`], so an operator
    /// debugging latency sees the per-stage breakdown in the daemon log even
    /// though the canonical public result is a closed contract. With the
    /// gate unset (the default) this records the stage and nothing else.
    pub fn stage(&mut self, name: &'static str) {
        let now = Instant::now();
        let duration = now - self.closed_at;
        log_stage(name, duration);
        self.stages.push((name, duration));
        self.closed_at = now;
    }

    /// Wall time for the whole action so far.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// [`ActionTimings::elapsed`] in milliseconds, for the structured
    /// result's `elapsed_ms`.
    pub fn elapsed_ms(&self) -> u128 {
        self.elapsed().as_millis()
    }

    /// The diagnostic object for the action's structured output, or `None`
    /// when diagnostics are disabled — the default. `None` means callers
    /// must omit the `timing` key entirely, keeping normal output
    /// byte-identical.
    pub fn json(&self) -> Option<serde_json::Value> {
        if !diagnostics_enabled() {
            return None;
        }
        Some(timings_json(self.action, self.elapsed_ms(), &self.stages))
    }
}

/// Pure builder for the diagnostic object, so its shape is testable without
/// touching the process environment.
fn timings_json(
    action: &str,
    elapsed_ms: u128,
    stages: &[(&'static str, Duration)],
) -> serde_json::Value {
    serde_json::json!({
        "action": action,
        "elapsed_ms": elapsed_ms,
        "stages": stages
            .iter()
            .map(|(name, duration)| serde_json::json!({
                "stage": name,
                "ms": duration.as_millis(),
            }))
            .collect::<Vec<_>>(),
    })
}

/// One-off stage line for stages outside an action's bookkeeping (the AT-SPI
/// window proof, for example). Inert unless diagnostics are enabled; goes to
/// stderr so it never enters the agent's structured context.
pub fn log_stage(name: &str, elapsed: Duration) {
    if diagnostics_enabled() {
        eprintln!("[cua-driver] stage {name}: {} ms", elapsed.as_millis());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timings_json_shape_is_stable() {
        let stages = [
            ("resolve", Duration::from_millis(1)),
            ("window_proof", Duration::from_millis(45)),
        ];
        let json = timings_json("click.element", 412, &stages);
        assert_eq!(json["action"], serde_json::json!("click.element"));
        assert_eq!(json["elapsed_ms"], serde_json::json!(412));
        assert_eq!(json["stages"].as_array().map(Vec::len), Some(2));
        assert_eq!(json["stages"][0]["stage"], serde_json::json!("resolve"));
        assert_eq!(json["stages"][0]["ms"], serde_json::json!(1));
        assert_eq!(
            json["stages"][1]["stage"],
            serde_json::json!("window_proof")
        );
    }

    #[test]
    fn empty_stage_list_serializes_as_empty_array() {
        let json = timings_json("click.element", 7, &[]);
        assert_eq!(json["stages"], serde_json::json!([]));
    }

    #[test]
    fn gate_value_parsing_keeps_diagnostics_off_by_default() {
        // Unset is the default: no variable means disabled. When set, only
        // `0` and empty keep diagnostics off; anything else turns them on.
        assert!(!env_enables(std::ffi::OsStr::new("0")));
        assert!(!env_enables(std::ffi::OsStr::new("")));
        assert!(env_enables(std::ffi::OsStr::new("1")));
        assert!(env_enables(std::ffi::OsStr::new("true")));
    }

    #[test]
    fn action_timings_records_stages_in_order() {
        let mut timings = ActionTimings::start("click.element");
        timings.stage("resolve");
        timings.stage("window_proof");
        assert_eq!(timings.stages.len(), 2);
        assert_eq!(timings.stages[0].0, "resolve");
        assert_eq!(timings.stages[1].0, "window_proof");
        // Each recorded stage covers time since the previous record, so
        // neither can exceed the action's total.
        assert!(timings.stages[0].1 <= timings.elapsed());
        assert!(timings.stages[1].1 <= timings.elapsed());
        assert!(timings.elapsed_ms() < 1_000);
    }

    #[test]
    fn timing_gate_reads_the_environment_end_to_end() {
        // H-094 review-002: the pure parser above cannot prove the gate is
        // actually wired to the process environment. Drive the real gate:
        // with `CUA_DRIVER_TIMING` unset the report is absent; any other
        // non-`0` value turns it on; `0` turns it back off. Restore
        // whatever the process started with, even on panic.
        let previous = std::env::var_os(TIMING_ENV);
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(value) => std::env::set_var(TIMING_ENV, value),
                    None => std::env::remove_var(TIMING_ENV),
                }
            }
        }
        let _restore = Restore(previous);

        std::env::remove_var(TIMING_ENV);
        assert!(!diagnostics_enabled());
        let mut timings = ActionTimings::start("click.element");
        timings.stage("resolve");
        assert!(timings.json().is_none());

        std::env::set_var(TIMING_ENV, "1");
        assert!(diagnostics_enabled());
        let mut timings = ActionTimings::start("click.element");
        timings.stage("resolve");
        let json = timings.json().expect("enabled diagnostics must report");
        assert_eq!(json["action"], serde_json::json!("click.element"));
        assert_eq!(json["stages"].as_array().map(Vec::len), Some(1));

        std::env::set_var(TIMING_ENV, "0");
        assert!(!diagnostics_enabled());
        assert!(ActionTimings::start("click.element").json().is_none());
    }
}
