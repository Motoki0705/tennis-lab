mod activation;
mod command;
mod gc;
mod manage;
mod source;
mod update;
mod verify;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use tl_core::contract::{Config, SCHEMA};
use tl_core::files::{Layout, user_home};

#[derive(Parser)]
#[command(version, about = "Manage tennis-lab runtime generations")]
struct Cli {
    #[command(subcommand)]
    command: Operation,
}

#[derive(Subcommand)]
enum Operation {
    /// Initialize config.json and the runtime directory.
    Init {
        #[arg(long)]
        repo_root: PathBuf,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        cargo: Option<PathBuf>,
        #[arg(long, default_value = "origin")]
        remote: String,
        #[arg(long, default_value = "main")]
        branch: String,
    },
    /// Report active, index and last update as JSON.
    Status,
    /// Detect, verify and activate the configured remote branch.
    Update {
        #[arg(long)]
        recheck: bool,
    },
    /// Reverify and hold a generation, or resume automatic selection with --clear.
    Pin {
        #[arg(required_unless_present = "clear")]
        id: Option<String>,
        #[arg(long, conflicts_with = "id")]
        clear: bool,
    },
    /// Park active and suspend automatic update.
    Disable,
    /// Restore the parked or an explicitly selected generation and resume updates.
    Enable {
        #[arg(long, value_name = "ID")]
        generation: Option<String>,
    },
    /// Rebuild the index from the generation directories and active.
    Repair,
    /// Remove generations that have no references and are outside retention.
    Gc,
    /// Install versioned release binaries, or link the user units without enabling them.
    Install {
        #[arg(long, conflicts_with = "units", required_unless_present = "units")]
        from: Option<PathBuf>,
        #[arg(long, requires = "from")]
        version: Option<String>,
        #[arg(long, requires = "from")]
        link_dir: Option<PathBuf>,
        #[arg(long)]
        units: bool,
    },
    /// Diagnose configuration, tools and the selected execution generation.
    Doctor,
}

fn run(command: Operation) -> Result<bool> {
    let layout = Layout::from_env()?;
    match command {
        Operation::Init {
            repo_root,
            python,
            cargo,
            remote,
            branch,
        } => {
            ensure!(repo_root.is_absolute(), "--repo-root must be absolute");
            let repo_root = repo_root.canonicalize()?;
            let python = python.unwrap_or_else(|| repo_root.join(".venv/bin/python"));
            let cargo = match cargo {
                Some(path) => path,
                None => user_home()?.join(".cargo/bin/cargo"),
            };
            manage::init(
                &layout,
                &Config {
                    schema_version: SCHEMA,
                    repo_root,
                    python,
                    cargo,
                    remote,
                    branch,
                },
            )?;
        }
        Operation::Status => println!("{}", manage::status(&layout, false)),
        Operation::Update { recheck } => return update::run(&layout, recheck),
        Operation::Pin { id: Some(id), .. } => manage::pin(&layout, &id)?,
        Operation::Pin { id: None, .. } => manage::clear_pin(&layout)?,
        Operation::Disable => manage::disable(&layout)?,
        Operation::Enable { generation } => manage::enable(&layout, generation.as_deref())?,
        Operation::Repair => {
            let errors = manage::repair(&layout)?;
            println!("{}", json!({"index_rebuilt": true, "errors": errors}));
            return Ok(errors.is_empty());
        }
        Operation::Gc => println!("{}", json!({"removed": manage::collect(&layout)?})),
        Operation::Install { units: true, .. } => manage::install_units(&layout)?,
        Operation::Install {
            from,
            version,
            link_dir,
            ..
        } => {
            let version = manage::install(
                &layout,
                &from.expect("required install --from"),
                version.as_deref(),
                link_dir.as_deref(),
            )?;
            println!("{}", json!({"version": version}));
        }
        Operation::Doctor => {
            let status = manage::status(&layout, true);
            println!("{status}");
            return Ok(status["healthy"] == true);
        }
    }
    Ok(true)
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!(
                "{}",
                json!({"error": "tl_runtime_failed", "detail": format!("{error:#}")})
            );
            ExitCode::FAILURE
        }
    }
}
