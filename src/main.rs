mod frontend;
mod backend;

use std::{env, fs, process::{self, Command}};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err("Usage: venomc INPUT.vm OUTPUT.dylib | venomc --describe INPUT.vm".into());
    }
    let describe = args[1] == "--describe";
    let input = if describe { &args[2] } else { &args[1] };
    let source = fs::read_to_string(input).map_err(|e| e.to_string())?;
    let kernel = frontend::parse(&source)?;
    if describe {
        println!("{}", kernel.description());
        return Ok(());
    }
    let object = backend::compile(&kernel)?;
    let tmp = env::temp_dir().join(format!("venom-{}-{}.o", process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?.as_nanos()));
    fs::write(&tmp, object).map_err(|e| e.to_string())?;
    let status = Command::new("cc")
        .arg(if cfg!(target_os = "macos") { "-dynamiclib" } else { "-shared" })
        .arg(&tmp).arg("-o").arg(&args[2]).status();
    let _ = fs::remove_file(&tmp);
    let status = status.map_err(|e| format!("Could not start linker: {e}"))?;
    if !status.success() { return Err(format!("Linker exited with {status}")); }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("venomc: {e}"); process::exit(1); }
}
