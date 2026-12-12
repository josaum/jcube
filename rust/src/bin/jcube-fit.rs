use arrow_ipc::writer::FileWriter;
use jcube_arrow_ipc::fit_graph_ipc;
use std::fs::{self, OpenOptions};
use std::path::Path;

const USAGE: &str = "jcube-fit EDGES.arrow EMBEDDINGS.arrow [DIM [EPOCHS [SEED]]]";

fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args == ["--help"] {
        println!("{USAGE}\nDefaults are 64 dimensions, 3 epochs, seed 42.");
        return Ok(());
    }
    if !(2..=5).contains(&args.len()) {
        return Err(USAGE.into());
    }
    let output = Path::new(&args[1]);
    if !matches!(
        output.extension().and_then(|s| s.to_str()),
        Some("arrow" | "ipc" | "feather")
    ) {
        return Err("output must be an Arrow IPC file".into());
    }
    let dim = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(64);
    let epochs = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(3);
    let seed = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(42);
    let batch = fit_graph_ipc(&fs::read(&args[0])?, dim, epochs, seed)?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    let schema = batch.schema();
    {
        let mut writer = FileWriter::try_new(&mut file, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
    }
    file.sync_all()?;
    println!("{}", schema.metadata()["jcube.training"]);
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("jcube-fit: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
