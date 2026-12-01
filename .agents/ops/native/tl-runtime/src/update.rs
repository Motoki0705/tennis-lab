use crate::{
    activation::{Activation, Operation},
    gc, manage, source, verify,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::fs::TryLockError;
use tl_core::contract::{
    Config, Manifest, PREPARATION, SCHEMA, Verification, VerificationStatus, git_id, read_pointer,
};
use tl_core::files::{Layout, write_json};
use tl_core::process::now;
use tl_core::state::{ACTIVE, GenerationRecord, GenerationState, Index, PIN, STATUS, disabled};

const RECHECK_SECONDS: u64 = 600;

#[derive(Serialize)]
struct Cycle {
    schema_version: u32,
    at: u64,
    detected_sha: Option<String>,
    local_main_sha: Option<String>,
    candidate_id: Option<String>,
    candidate_state: Option<GenerationState>,
    outcome: &'static str,
    pending: Option<Pending>,
    removed: Vec<String>,
    maintenance_errors: Vec<String>,
}

#[derive(Serialize)]
struct Pending {
    reason: String,
    detail: String,
}

impl Cycle {
    fn new() -> Self {
        Self {
            schema_version: SCHEMA,
            at: now(),
            detected_sha: None,
            local_main_sha: None,
            candidate_id: None,
            candidate_state: None,
            outcome: "failed",
            pending: None,
            removed: Vec::new(),
            maintenance_errors: Vec::new(),
        }
    }

    fn pending(&mut self, outcome: &'static str, reason: &str, detail: impl Into<String>) {
        self.outcome = outcome;
        self.pending = Some(Pending {
            reason: reason.to_owned(),
            detail: detail.into(),
        });
    }

    fn candidate(&mut self, id: &str, state: GenerationState) {
        self.candidate_id = Some(id.to_owned());
        self.candidate_state = Some(state);
    }

    fn activation_result(&mut self, id: &str, verification: &Verification) {
        match verification.status {
            VerificationStatus::Passed => {
                self.candidate(id, GenerationState::Active);
                self.outcome = "activated";
            }
            status => {
                let (state, outcome) = if status == VerificationStatus::Held {
                    (GenerationState::Held, "held")
                } else {
                    (GenerationState::Rejected, "rejected")
                };
                self.candidate(id, state);
                self.pending(
                    outcome,
                    verification
                        .reason
                        .as_deref()
                        .unwrap_or("verification_failed"),
                    verification
                        .detail
                        .clone()
                        .unwrap_or_else(|| format!("runtime.verify for {id}")),
                );
            }
        }
    }
}

pub fn run(layout: &Layout, recheck: bool) -> Result<bool> {
    let guard = layout.update_lock()?;
    match guard.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(true),
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    let mut cycle = Cycle::new();
    if let Err(error) = run_cycle(layout, recheck, &mut cycle) {
        cycle.pending("failed", "update_failed", format!("{error:#}"));
    }
    let stored = write_json(&layout.home.join(STATUS), &cycle);
    println!("{}", serde_json::to_string(&cycle)?);
    stored?;
    Ok(!matches!(cycle.outcome, "failed" | "rejected") && cycle.maintenance_errors.is_empty())
}

fn run_cycle(layout: &Layout, recheck: bool, cycle: &mut Cycle) -> Result<()> {
    let activation = Activation::read(layout)?;
    if activation.is_none() && disabled(layout)? {
        cycle.pending(
            "disabled",
            "disabled",
            "run tl-runtime enable to resume updates",
        );
        return Ok(());
    }
    let config = Config::read(layout)?;
    let mut index = Index::read(&manage::index_path(layout)?)?;
    let result = if let Some(activation) = activation {
        resume(layout, &config, cycle, &mut index, activation)
    } else {
        select_and_update(layout, &config, recheck, cycle, &mut index)
    };
    match gc::collect(layout, &mut index) {
        Ok(removed) => cycle.removed = removed,
        Err(error) => cycle.maintenance_errors.push(format!("gc: {error:#}")),
    }
    if let Err(error) = manage::index_path(layout).and_then(|path| index.write(&path)) {
        cycle.maintenance_errors.push(format!("index: {error:#}"));
    }
    result
}

fn resume(
    layout: &Layout,
    config: &Config,
    cycle: &mut Cycle,
    index: &mut Index,
    activation: Activation,
) -> Result<()> {
    let mut candidate = activation.candidate(layout)?;
    cycle.candidate(
        &candidate.id,
        GenerationRecord::for_manifest(&candidate).state,
    );
    let verification = activation.attempt(layout, config, index, &mut candidate, true)?;
    cycle.activation_result(&candidate.id, &verification);
    Ok(())
}

fn select_and_update(
    layout: &Layout,
    config: &Config,
    recheck: bool,
    cycle: &mut Cycle,
    index: &mut Index,
) -> Result<()> {
    let sha = source::detect(config)?;
    cycle.detected_sha = Some(sha.clone());
    cycle.local_main_sha = source::git_text(
        source::git(config).args([
            "rev-parse",
            "--quiet",
            "--verify",
            &format!("refs/heads/{}", config.branch),
        ]),
        "read local branch",
    )
    .ok()
    .map(|text| text.trim().to_owned())
    .filter(|sha| git_id(sha));
    source::fetch(config, &sha)?;

    let active = manage::pointer_manifest(layout, ACTIVE)?;
    index.reconcile_active(active.as_ref());
    ensure!(
        !manage::remember_activation(layout, index)? || active.is_some(),
        "active is missing; inspect the runtime and pin a verified generation"
    );
    if let Some(pinned) = read_pointer(layout, PIN)? {
        ensure!(
            active
                .as_ref()
                .is_some_and(|manifest| manifest.id == pinned),
            "pin differs from active; rerun pin or clear it"
        );
        cycle.pending("pinned", "pinned", pinned);
        return Ok(());
    }
    // An older Supervisor prepared the active tree with fewer steps; prepare
    // the same source again instead of keeping it (see PREPARATION).
    let prepared = active
        .as_ref()
        .is_some_and(|manifest| manifest.preparation >= PREPARATION);
    if let Some(active) = &active
        && active.source_sha == sha
        && prepared
    {
        cycle.candidate(&active.id, GenerationState::Active);
        cycle.outcome = "unchanged";
        return Ok(());
    }

    let known = index
        .generations
        .iter()
        .rev()
        .find(|(_, record)| record.source_sha == sha);
    if let Some((id, record)) = known
        && record.state == GenerationState::Rejected
    {
        cycle.candidate(id, record.state);
        cycle.pending(
            "rejected",
            record.reason.as_deref().unwrap_or("verification_failed"),
            record
                .detail
                .as_deref()
                .unwrap_or("candidate previously rejected"),
        );
        return Ok(());
    }

    let spec = source::GenerationSpec::read(config, &sha);
    let evaluated =
        spec.and_then(|spec| spec.tree_ids(config, &sha).map(|tree_ids| (spec, tree_ids)));
    let (spec, tree_ids) = match evaluated {
        Ok(value) => value,
        Err(error) => {
            let id = index.allocate(&sha)?;
            reject(
                cycle,
                index,
                &id,
                &sha,
                "invalid_generation",
                format!("{error:#}"),
            );
            return Ok(());
        }
    };
    let spec_sha256 = spec.sha256()?;
    if let Some(active) = &active
        && prepared
        && active.tree_ids == tree_ids
        && active.spec_sha256.as_ref() == Some(&spec_sha256)
    {
        cycle.outcome = "equivalent";
        return Ok(());
    }

    let mut candidate = if let Some((id, record)) = known
        && record.state == GenerationState::Held
    {
        let reason = record
            .reason
            .as_deref()
            .context("held candidate reason is missing; run tl-runtime repair")?;
        cycle.candidate(id, record.state);
        let checked_at = record
            .checked_at
            .context("held candidate check time is missing; run tl-runtime repair")?;
        if !recheck
            && reason != verify::REGISTRY_LOCK_BUSY
            && now().saturating_sub(checked_at) < RECHECK_SECONDS
        {
            cycle.pending(
                "held",
                reason,
                record
                    .detail
                    .as_deref()
                    .unwrap_or("waiting for the next verification"),
            );
            return Ok(());
        }
        let mut manifest = Manifest::read(&layout.generations().join(id), id)?;
        ensure!(
            manifest.source_sha == sha
                && manifest.tree_ids == tree_ids
                && manifest
                    .spec_sha256
                    .as_ref()
                    .is_none_or(|sha| sha == &spec_sha256)
                && manifest.verification.status == VerificationStatus::Held,
            "held manifest differs from index; run tl-runtime repair"
        );
        manifest.spec_sha256 = Some(spec_sha256);
        manifest
    } else {
        let id = index.allocate(&sha)?;
        let manifest = source::new_manifest(id.clone(), sha.clone(), tree_ids, spec_sha256);
        index.insert(&manifest);
        index.write(&layout.home.join(tl_core::state::INDEX))?;
        cycle.candidate(&id, GenerationState::Building);
        match spec.prepare(layout, config, manifest) {
            Ok(manifest) => manifest,
            Err(error) => {
                reject(
                    cycle,
                    index,
                    &id,
                    &sha,
                    "prepare_failed",
                    format!("{error:#}"),
                );
                return Ok(());
            }
        }
    };

    let verification = Activation::new(&candidate, Operation::Update).attempt(
        layout,
        config,
        index,
        &mut candidate,
        false,
    )?;
    cycle.activation_result(&candidate.id, &verification);
    Ok(())
}

fn reject(cycle: &mut Cycle, index: &mut Index, id: &str, sha: &str, reason: &str, detail: String) {
    index.generations.insert(
        id.to_owned(),
        GenerationRecord {
            source_sha: sha.to_owned(),
            state: GenerationState::Rejected,
            checked_at: Some(now()),
            reason: Some(reason.to_owned()),
            detail: Some(detail.clone()),
        },
    );
    cycle.candidate(id, GenerationState::Rejected);
    cycle.pending("rejected", reason, detail);
}
