use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use lfo_dist::{Hardware, Manifest};

#[derive(Parser)]
#[command(about = "Manage the Lightforest development environment")]
struct Cli {
    /// Installation root, including the archive cache.
    #[arg(long, global = true, default_value = ".dist")]
    path: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show distribution IDs in preference order.
    List,
    /// Explain which distribution would be installed on this host.
    Detect,
    /// Install for this host or request an exact distribution for packaging.
    Install { id: Option<String> },
    /// Check the active environment against the pinned archives.
    Verify,
}

fn detect(manifest: &Manifest) -> Result<&str> {
    let (hardware, warning) = Hardware::detect();
    println!("Target: {}", hardware.target);
    if let Some(message) = warning {
        eprintln!("Warning: {message}");
    }
    for gpu in &hardware.cuda_devices {
        println!("{gpu}");
    }
    for id in manifest.ids() {
        match manifest.compatible(id, &hardware) {
            Ok(()) => println!("{id}: compatible"),
            Err(reason) => println!("{id}: {reason}"),
        }
    }
    let id = manifest.select(&hardware)?;
    println!("Selected {id}");
    Ok(id)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let manifest = Manifest::parse(include_str!("../manifest.toml"))?;
    match cli.command {
        Command::List => {
            for id in manifest.ids() {
                println!("{id}");
            }
        }
        Command::Detect => {
            detect(&manifest)?;
        }
        Command::Install { id } => {
            let id = match id.as_deref() {
                Some(id) => id,
                None => detect(&manifest)?,
            };
            println!("Installing {id}...");
            let env = manifest.install(id, &cli.path)?;
            println!("Installed {id} at {}", env.display());
        }
        Command::Verify => println!("Verified {}", manifest.verify(&cli.path)?),
    }
    Ok(())
}
