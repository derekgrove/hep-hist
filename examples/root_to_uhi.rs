//! Every histogram and profile of a ROOT file, read by hep-root, converted and written as UHI JSON, one file per
//! object (`<dir>/<path>.json`, with `/` in a path as `__`); each is also written back to `<dir>/back.root` through
//! `hep_hist::root::to_root`, under the same name, when it converts. An object
//! hep-root does not read, or hep-hist does not convert, is named with the reason and skipped.
//!
//!     cargo run --features root --example root_to_uhi -- <path to file.root> <dir>
//!
//! `tests/vectors/compare_with_uproot.py` compares the result with uproot's `to_hist()`.

use hep_hist::{json, Histogram};
use hep_root::{classify, LocalFile, ObjectKind, RootFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, input, dir] = args.as_slice() else {
        return Err("usage: root_to_uhi <file.root> <dir>".into());
    };
    let dir = std::path::Path::new(dir);
    std::fs::create_dir(dir)?;
    let file = RootFile::open(LocalFile::open(input)?)?;
    let mut back = hep_root::write::Directory::new();
    let (mut written, mut written_back) = (0, 0);
    let mut pending = vec![String::new()];
    while let Some(path) = pending.pop() {
        let keys = if path.is_empty() {
            file.keys().to_vec()
        } else {
            file.directory_keys_at(&path)?
        };
        for key in hep_root::file::latest_cycles(&keys) {
            let full = if path.is_empty() {
                key.name.clone()
            } else {
                format!("{path}/{}", key.name)
            };
            let converted: Result<Histogram, Box<dyn std::error::Error>> =
                match classify(&key.class_name) {
                    ObjectKind::Directory => {
                        pending.push(full);
                        continue;
                    }
                    ObjectKind::Histogram { .. } => file
                        .any_histogram_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    ObjectKind::Profile { dimension: 1 } => file
                        .profile_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    ObjectKind::Profile { dimension: 2 } => file
                        .profile2d_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    ObjectKind::Profile { dimension: 3 } => file
                        .profile3d_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    ObjectKind::NdHistogram => file
                        .nd_histogram_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    ObjectKind::SparseHistogram => file
                        .sparse_histogram_at(&full)
                        .map_err(Into::into)
                        .and_then(|h| Ok((&h).try_into()?)),
                    _ => continue,
                };
            let h = match converted {
                Ok(h) => h,
                Err(e) => {
                    println!("not converted: {full} ({}): {e}", key.class_name);
                    continue;
                }
            };
            let name = full.replace('/', "__");
            std::fs::write(dir.join(format!("{name}.json")), json::to_string(&h)?)?;
            written += 1;
            match hep_hist::root::add(&mut back, &name, &h) {
                Ok(()) => written_back += 1,
                Err(e) => println!("not written back: {full}: {e}"),
            }
        }
    }
    back.write_file(dir.join("back.root"), &hep_root::write::Options::default())?;
    println!("{written} histograms written as UHI JSON, {written_back} written back to back.root");
    Ok(())
}
