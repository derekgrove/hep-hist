//! Files for `tests/vectors/uhi_vectors.py check`, and the check of what it writes back.
//!
//!     cargo run --example uhi_vectors -- write <dir>   # the catalogue as rust.json, rust.zip and rust_single.json,
//!                                                      # Python's files read and rewritten (copy.json, copy.zip,
//!                                                      # copy_filled.json, copy_filled.zip), and histograms of
//!                                                      # Axis::integer (rust_integer.json, rust_integer.zip)
//!     python tests/vectors/uhi_vectors.py check <dir>  # checks them, writes back.json and back.zip
//!     cargo run --example uhi_vectors -- check <dir>   # reads those against the catalogue
//!
//! The catalogue is `tests/common/catalogue.rs`.

#[path = "../tests/common/catalogue.rs"]
mod catalogue;

use std::path::Path;

use hep_hist::{json, zip, Axis, Histogram, Storage};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, command, dir] = args.as_slice() else {
        return Err("usage: uhi_vectors write|check <dir>".into());
    };
    let dir = Path::new(dir);
    let python = if Path::new("tests/vectors/python").exists() {
        std::path::PathBuf::from("tests/vectors/python")
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/python")
    };
    let histograms = catalogue::catalogue();
    match command.as_str() {
        "write" => {
            std::fs::create_dir(dir)?;
            std::fs::write(
                dir.join("rust.json"),
                json::to_string_named(histograms.iter().map(|(n, h)| (n, h)))?,
            )?;
            zip::write_file(dir.join("rust.zip"), histograms.iter().map(|(n, h)| (n, h)))?;
            let single = histograms
                .iter()
                .find(|(n, _)| n == "weighted/reg_uo__var_uo__int_flow")
                .ok_or("no such histogram")?;
            std::fs::write(dir.join("rust_single.json"), json::to_string(&single.1)?)?;
            let copied =
                json::from_str_named(&std::fs::read_to_string(python.join("python.json"))?)?;
            std::fs::write(dir.join("copy.json"), json::to_string_named(&copied)?)?;
            zip::write_file(
                dir.join("copy.zip"),
                &zip::read_file(python.join("python.zip"))?,
            )?;
            let filled =
                json::from_str_named(&std::fs::read_to_string(python.join("filled.json"))?)?;
            std::fs::write(
                dir.join("copy_filled.json"),
                json::to_string_named(&filled)?,
            )?;
            zip::write_file(
                dir.join("copy_filled.zip"),
                &zip::read_file(python.join("filled.zip"))?,
            )?;
            // Python checks that these come out as hist.axis.Integer, values 0, 1, 2, ... over all cells.
            let integer = |axes: Vec<Axis>| -> hep_hist::Result<Histogram> {
                let cells: usize = axes.iter().map(Axis::extent).product();
                Histogram::new(
                    axes,
                    Storage::Int {
                        values: (0..cells as i64).collect(),
                    },
                )
            };
            let integers = [
                (
                    "integer",
                    integer(vec![Axis::integer(-2, 3).with_metadata("name", "n")])?,
                ),
                (
                    "integer_2d",
                    integer(vec![
                        Axis::integer(0, 4).with_metadata("name", "i"),
                        Axis::integer(-5, -2).with_metadata("name", "j"),
                    ])?,
                ),
            ];
            std::fs::write(
                dir.join("rust_integer.json"),
                json::to_string_named(integers.iter().map(|(n, h)| (n, h)))?,
            )?;
            zip::write_file(
                dir.join("rust_integer.zip"),
                integers.iter().map(|(n, h)| (n, h)),
            )?;
            println!(
                "{} histograms written to rust.json and rust.zip, {} copied",
                histograms.len(),
                copied.len()
            );
        }
        "check" => {
            let from_json = json::from_str_named(&std::fs::read_to_string(dir.join("back.json"))?)?;
            let from_zip = zip::read_file(dir.join("back.zip"))?;
            let mut failures = 0;
            for (source, read) in [("back.json", &from_json), ("back.zip", &from_zip)] {
                if read.len() != histograms.len() {
                    println!(
                        "ERROR {source}: {} histograms, expected {}",
                        read.len(),
                        histograms.len()
                    );
                    failures += 1;
                }
                let mut numbers = 0;
                for (name, h) in &histograms {
                    match read.get(name).map(|got| catalogue::same_content(got, h)) {
                        Some(Ok(())) => {
                            numbers += h
                                .storage
                                .arrays()
                                .iter()
                                .map(|(_, a)| a.len())
                                .sum::<usize>()
                        }
                        Some(Err(e)) => {
                            println!("ERROR {source} {name}: {e}");
                            failures += 1;
                        }
                        None => {
                            println!("ERROR {source}: no {name}");
                            failures += 1;
                        }
                    }
                }
                println!(
                    "{source}: {} histograms, {numbers} numbers equal to the catalogue",
                    read.len()
                );
            }
            if failures > 0 {
                return Err(format!("{failures} differences").into());
            }
        }
        other => return Err(format!("unknown command {other}").into()),
    }
    Ok(())
}
