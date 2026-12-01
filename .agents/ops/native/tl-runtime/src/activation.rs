use crate::{manage, source, verify};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use tl_core::contract::{
    Config, Manifest, SCHEMA, Verification, VerificationStatus, generation_seq, switch_pointer,
};
use tl_core::files::{Layout, exists, open_generation, read_optional_json, unlink, write_json};
use tl_core::state::{DISABLED_INDEX, INDEX, Index, PARKED, PIN};

const RECORD: &str = "activation.json";

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Update,
    Pin,
    Enable { clear_pin: bool },
}

#[derive(Deserialize, Serialize)]
pub struct Activation {
    schema_version: u32,
    pub generation: String,
    operation: Operation,
}

impl Activation {
    pub fn new(candidate: &Manifest, operation: Operation) -> Self {
        Self {
            schema_version: SCHEMA,
            generation: candidate.id.clone(),
            operation,
        }
    }

    pub fn read(layout: &Layout) -> Result<Option<Self>> {
        let record: Option<Self> = read_optional_json(&layout.home.join(RECORD))?;
        if let Some(record) = &record {
            ensure!(
                record.schema_version == SCHEMA && generation_seq(&record.generation).is_some(),
                "invalid activation record"
            );
        }
        Ok(record)
    }

    pub fn ensure_idle(layout: &Layout) -> Result<()> {
        ensure!(
            Self::read(layout)?.is_none(),
            "activation pending; run tl-runtime update --recheck"
        );
        Ok(())
    }

    pub fn candidate(&self, layout: &Layout) -> Result<Manifest> {
        if self.operation != Operation::Update {
            return manage::passed_generation(layout, &self.generation);
        }
        source::restore_verification(layout, &self.generation)?;
        let root = layout.generations().join(&self.generation);
        open_generation(&root)?;
        Manifest::read(&root, &self.generation)
    }

    pub fn attempt(
        &self,
        layout: &Layout,
        config: &Config,
        index: &mut Index,
        candidate: &mut Manifest,
        resuming: bool,
    ) -> Result<Verification> {
        let mut verification = verify::check(layout, config, candidate)?;
        let eligible = verification.status == VerificationStatus::Passed;
        if eligible {
            if !resuming {
                // Persist selection before the DB commit or any pointer change.
                File::open(layout.generations())?.sync_all()?;
                write_json(&layout.home.join(RECORD), self)?;
                File::open(&layout.home)?.sync_all()?;
            }
            verify::migrate_board(layout, config, candidate, &mut verification)?;
        }
        if self.operation == Operation::Update
            && candidate.verification.status != VerificationStatus::Passed
        {
            candidate.verification = verification.clone();
            source::finish_verification(layout, candidate)?;
            index.insert(candidate);
        }
        if verification.status == VerificationStatus::Passed {
            File::open(layout.generations())?.sync_all()?;
            self.publish(layout, index, candidate)?;
            // Make publication durable before removing its recovery record.
            File::open(&layout.home)?.sync_all()?;
            self.clear(layout)?;
        } else if eligible && !resuming {
            // A reported compatibility failure on the first attempt rolled back.
            // An interrupted attempt retains the record until publication succeeds.
            self.clear(layout)?;
        }
        Ok(verification)
    }

    fn clear(&self, layout: &Layout) -> Result<()> {
        unlink(&layout.home.join(RECORD))?;
        File::open(&layout.home)?.sync_all()?;
        Ok(())
    }

    fn publish(&self, layout: &Layout, index: &mut Index, candidate: &Manifest) -> Result<()> {
        let _gc_guard = match self.operation {
            Operation::Pin => {
                switch_pointer(layout, PIN, &self.generation)?;
                None
            }
            Operation::Enable { clear_pin } => {
                let guard = layout.gc_lock()?;
                guard.lock()?;
                restore_index(layout)?;
                if clear_pin {
                    unlink(&layout.home.join(PIN))?;
                }
                unlink(&layout.home.join(PARKED))?;
                Some(guard)
            }
            Operation::Update => None,
        };
        manage::activate(layout, &self.generation)?;
        index.reconcile_active(Some(candidate));
        index.write(&layout.home.join(INDEX))
    }
}

pub fn restore_index(layout: &Layout) -> Result<()> {
    let saved = layout.home.join(DISABLED_INDEX);
    if exists(&saved)? {
        let index = layout.home.join(INDEX);
        ensure!(
            !exists(&index)?,
            "both current and disabled index files exist"
        );
        fs::rename(saved, index)?;
    }
    Ok(())
}
