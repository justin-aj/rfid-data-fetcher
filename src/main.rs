use anyhow::{Context, Result};
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

// RFID datasets to download.
// URLs are pinned to specific commit SHAs so the sha256 checksums remain stable.
// To update: fetch the new commit SHA, download the archive, run `shasum -a 256`
// on it, then update both fields here together.
struct Dataset {
    name: &'static str,
    url: &'static str,
    description: &'static str,
    sha256: &'static str,
}

const DATASETS: &[Dataset] = &[
    Dataset {
        name: "rfid_reading_dataset",
        // commit 8b8ba425 on main (2025-06-03)
        url: "https://github.com/ganjar87/RFID_reading_dataset/archive/8b8ba425aa89035bbe6ec52313dea0df45684cae.zip",
        description: "Warehouse gate RFID movement dataset (Alien ALR-9900+ reader)",
        sha256: "01bf960357b44368487133380da4c7fdce5dd7a2ac5a06de017243478f8888f9",
    },
    Dataset {
        name: "rfid_tags_detection",
        // commit 77976f80 on main (2025-06-03)
        url: "https://github.com/corentinbouton/RFID-tags-detection/archive/77976f80707028c511703f63e87b304b641b52f9.zip",
        description: "200 RFID tags movement classification dataset (stationary vs moving)",
        sha256: "e7bec3b3c2624b816c8ce04dd4e6369ec686215550179a899857d90978fa4e7e",
    },
    Dataset {
        name: "rfid_customer_behavior",
        // commit 2b9a6cab on main (2025-06-03)
        url: "https://github.com/ganjar87/RFID_customer_behavior/archive/2b9a6cab53325faba778e1b8a2e323582fc720d8.zip",
        description: "RFID customer behavior tracking dataset",
        sha256: "3f690000e316b502b8063e2356ba88653c1de31beff2602c5be5251da447bc91",
    },
];

#[tokio::main]
async fn main() -> Result<()> {
    let list_only = std::env::args().any(|a| a == "--list");
    let stats_only = std::env::args().any(|a| a == "--stats");
    let output_dir = PathBuf::from("rfid_datasets");

    println!("\n RFID Dataset Downloader");
    println!("========================\n");

    if list_only {
        for dataset in DATASETS {
            let status = if output_dir.join(dataset.name).exists() {
                "downloaded"
            } else {
                "missing"
            };
            println!("[{status}] {}", dataset.name);
            println!("           {}", dataset.description);
            println!();
        }
        return Ok(());
    }

    if stats_only {
        println!(" Dataset Statistics");
        println!("===================\n");
        for dataset in DATASETS {
            let dir = output_dir.join(dataset.name);
            println!("{}", dataset.name);
            if dir.exists() {
                print_dataset_stats(&dir)?;
            } else {
                println!("  not downloaded");
            }
            println!();
        }
        return Ok(());
    }

    fs::create_dir_all(&output_dir).context("Failed to create output directory")?;
    println!("Saving datasets to: {}\n", output_dir.display());

    let client = reqwest::Client::builder()
        .user_agent("rfid-data-fetcher/0.1")
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .context("Failed to build HTTP client")?;

    for dataset in DATASETS {
        println!("Dataset: {}", dataset.name);
        println!("Description: {}", dataset.description);

        let zip_path = output_dir.join(format!("{}.zip", dataset.name));
        let extract_path = output_dir.join(dataset.name);

        if extract_path.exists() {
            println!("Already downloaded — skipping\n");
            continue;
        }

        // Download the zip, verify its checksum, then extract.
        match download_file(&client, dataset.url, &zip_path).await {
            Ok(_) => {
                print!("Verifying checksum... ");
                match verify_sha256(&zip_path, dataset.sha256) {
                    Ok(_) => {
                        println!("OK");
                        println!("Extracting...");
                        match extract_zip(&zip_path, &extract_path) {
                            Ok(_) => {
                                fs::remove_file(&zip_path).ok();
                                println!("Saved to: {}\n", extract_path.display());
                            }
                            Err(e) => {
                                fs::remove_file(&zip_path).ok();
                                println!("Failed to extract: {}\n", e);
                            }
                        }
                    }
                    Err(e) => {
                        fs::remove_file(&zip_path).ok();
                        println!("FAILED\n{}\n", e);
                    }
                }
            }
            Err(e) => {
                println!("Failed to download: {}\n", e);
            }
        }
    }

    println!("Done! Listing downloaded datasets:\n");
    list_datasets(&output_dir)?;

    Ok(())
}

async fn download_file(client: &reqwest::Client, url: &str, path: &Path) -> Result<()> {
    let response = client
        .get(url)
        .send()
        .await
        .context("Failed to send request")?;

    if !response.status().is_success() {
        anyhow::bail!("HTTP error: {}", response.status());
    }

    let total_size = response.content_length();

    let pb = ProgressBar::new(total_size.unwrap_or(0));
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})",
        )
        .unwrap()
        .progress_chars("=>-"),
    );

    let mut file = File::create(path).context("Failed to create file")?;
    let mut stream = response.bytes_stream();
    let mut downloaded = 0u64;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("Failed to read chunk")?;
        file.write_all(&chunk).context("Failed to write chunk")?;
        downloaded += chunk.len() as u64;
        pb.set_position(downloaded);
    }

    pb.finish_with_message("Downloaded");
    Ok(())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    use sha2::{Digest, Sha256};
    let file = File::open(path).context("Failed to open file for checksum")?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf).context("Failed to read file for checksum")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if actual != expected {
        anyhow::bail!(
            "SHA-256 mismatch for {}:\n  expected: {}\n  actual:   {}",
            path.display(),
            expected,
            actual
        );
    }
    Ok(())
}

fn extract_zip(zip_path: &Path, extract_to: &Path) -> Result<()> {
    let file = File::open(zip_path).context("Failed to open zip")?;
    let mut archive = zip::ZipArchive::new(file).context("Failed to read zip")?;

    // Extract into a temporary sibling directory and only rename it into the
    // final location once extraction fully succeeds. This way a failed or
    // partial extraction never leaves behind a directory that later looks
    // "already downloaded".
    let tmp_dir = match extract_to.file_name() {
        Some(name) => extract_to.with_file_name(format!("{}.partial", name.to_string_lossy())),
        None => anyhow::bail!("Invalid extract path: {}", extract_to.display()),
    };
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir).context("Failed to clear stale partial directory")?;
    }
    fs::create_dir_all(&tmp_dir).context("Failed to create extract directory")?;

    let pb = ProgressBar::new(archive.len() as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} Extracting [{bar:40.cyan/blue}] {pos}/{len} files",
        )
        .unwrap()
        .progress_chars("=>-"),
    );

    for i in 0..archive.len() {
        let mut file = archive.by_index(i).context("Failed to read zip entry")?;
        let raw_path = file.name().to_string();

        // Strip the top level directory GitHub adds (repo-name-main/)
        let stripped = raw_path.split_once('/').map(|x| x.1).unwrap_or(&raw_path);

        if stripped.is_empty() {
            pb.inc(1);
            continue;
        }

        // Guard against zip-slip: reject entries that would escape the
        // extraction directory (absolute paths or `..` components).
        if !is_safe_zip_path(stripped) {
            anyhow::bail!("Unsafe path in zip entry: {}", raw_path);
        }

        let out_path = tmp_dir.join(Path::new(stripped));

        if file.is_dir() {
            fs::create_dir_all(&out_path).context("Failed to create directory")?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).context("Failed to create parent directory")?;
            }
            let mut out_file =
                File::create(&out_path).context("Failed to create extracted file")?;
            std::io::copy(&mut file, &mut out_file).context("Failed to extract file")?;
        }

        pb.inc(1);
    }

    // Atomic-ish promotion: rename the fully-extracted temp dir into place.
    fs::rename(&tmp_dir, extract_to).context("Failed to finalize extracted directory")?;

    pb.finish_with_message("Extracted");
    Ok(())
}

fn is_safe_zip_path(stripped: &str) -> bool {
    if stripped.is_empty() {
        return true;
    }
    let rel = Path::new(stripped);
    !rel.is_absolute()
        && !rel.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::Prefix(_)
            )
        })
}

fn collect_csvs(dir: &Path) -> Vec<PathBuf> {
    let mut csvs = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                csvs.extend(collect_csvs(&path));
            } else if path.extension().is_some_and(|e| e == "csv") {
                csvs.push(path);
            }
        }
    }
    csvs.sort();
    csvs
}

// Read the first line of a CSV and split on commas. Good enough for these
// datasets — none of them use quoted fields with embedded commas.
fn first_row_fields(path: &Path) -> Vec<String> {
    let Ok(file) = File::open(path) else {
        return vec![];
    };
    let mut line = String::new();
    if BufReader::new(file).read_line(&mut line).is_err() {
        return vec![];
    }
    let trimmed = line.trim_end_matches(['\n', '\r']);
    if trimmed.is_empty() {
        return vec![];
    }
    trimmed.split(',').map(str::to_string).collect()
}

// A row is a header if any field is non-empty, can't be parsed as f64, and
// doesn't start with a digit (rules out timestamps like "2019/05/16..." and
// hex tag IDs like "30740000001D88...").
fn is_header_row(fields: &[String]) -> bool {
    fields.iter().any(|f| {
        !f.is_empty() && f.parse::<f64>().is_err() && !f.starts_with(|c: char| c.is_ascii_digit())
    })
}

fn count_lines(path: &Path) -> usize {
    let Ok(file) = File::open(path) else { return 0 };
    BufReader::new(file).lines().count()
}

fn fmt_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn print_dataset_stats(dir: &Path) -> Result<()> {
    let csvs = collect_csvs(dir);
    if csvs.is_empty() {
        println!("  No CSV files found");
        return Ok(());
    }

    let first_fields = first_row_fields(&csvs[0]);
    let has_header = is_header_row(&first_fields);
    let n_cols = first_fields.len();

    let total_rows: usize = csvs
        .iter()
        .map(|p| {
            let lines = count_lines(p);
            if has_header && lines > 0 {
                lines - 1
            } else {
                lines
            }
        })
        .sum();

    println!("  CSV files : {}", fmt_count(csvs.len()));
    println!("  Total rows: {}", fmt_count(total_rows));

    if has_header {
        const MAX_SHOW: usize = 6;
        let shown = first_fields
            .iter()
            .take(MAX_SHOW)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        let rest = n_cols.saturating_sub(MAX_SHOW);
        if rest > 0 {
            println!("  Columns   : {} — {}, ... +{} more", n_cols, shown, rest);
        } else {
            println!("  Columns   : {} — {}", n_cols, shown);
        }
    } else {
        println!("  Columns   : {} (no header)", n_cols);
    }

    Ok(())
}

fn list_datasets(dir: &Path) -> Result<()> {
    for entry in fs::read_dir(dir).context("Failed to read output directory")? {
        let entry = entry?;
        let path = entry.path();

        if path.is_dir() {
            let contents: Vec<_> = fs::read_dir(&path)
                .map(|entries| entries.flatten().collect())
                .unwrap_or_default();

            println!("  {} ({} files/folders)", path.display(), contents.len());
            for item in &contents {
                println!("    └── {}", item.file_name().to_string_lossy());
            }
            println!();
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- is_header_row ---

    #[test]
    fn header_row_detected_for_named_columns() {
        let fields = strings(&["run", "crossing_id", "EPC", "actual", "xstat"]);
        assert!(is_header_row(&fields));
    }

    #[test]
    fn header_row_rejected_for_numeric_data_row() {
        // Dataset 1/3 first row: empty tag_id, timestamp starting with digit, numbers
        let fields = strings(&["", "2019/05/16 14:10:06.021", "0", "7", "0.0", "3"]);
        assert!(!is_header_row(&fields));
    }

    #[test]
    fn header_row_rejected_for_hex_tag_id() {
        // Tag IDs like "30740000001D88..." start with a digit — not a header
        let fields = strings(&[
            "30740000001D884000000014",
            "2019/05/16 14:10:06.021",
            "0",
            "1",
            "1711.8",
            "3",
        ]);
        assert!(!is_header_row(&fields));
    }

    #[test]
    fn header_row_rejected_for_empty_slice() {
        assert!(!is_header_row(&[]));
    }

    #[test]
    fn header_row_rejected_when_all_fields_empty() {
        assert!(!is_header_row(&strings(&["", "", ""])));
    }

    // --- fmt_count ---

    #[test]
    fn fmt_count_zero() {
        assert_eq!(fmt_count(0), "0");
    }

    #[test]
    fn fmt_count_below_thousand() {
        assert_eq!(fmt_count(1), "1");
        assert_eq!(fmt_count(999), "999");
    }

    #[test]
    fn fmt_count_exact_thousands() {
        assert_eq!(fmt_count(1_000), "1,000");
        assert_eq!(fmt_count(1_000_000), "1,000,000");
    }

    #[test]
    fn fmt_count_realistic_row_counts() {
        assert_eq!(fmt_count(53_067), "53,067");
        assert_eq!(fmt_count(19_252), "19,252");
    }

    // --- is_safe_zip_path ---

    #[test]
    fn safe_zip_path_accepts_normal_paths() {
        assert!(is_safe_zip_path("foo/bar.csv"));
        assert!(is_safe_zip_path("data/train.csv"));
        assert!(is_safe_zip_path("file.txt"));
        assert!(is_safe_zip_path("a/b/c/d.csv"));
    }

    #[test]
    fn safe_zip_path_accepts_empty() {
        assert!(is_safe_zip_path(""));
    }

    #[test]
    fn safe_zip_path_rejects_parent_dir_traversal() {
        assert!(!is_safe_zip_path("../escape.txt"));
        assert!(!is_safe_zip_path("foo/../../etc/passwd"));
        assert!(!is_safe_zip_path("foo/../bar"));
    }

    #[test]
    fn safe_zip_path_rejects_absolute_paths() {
        assert!(!is_safe_zip_path("/etc/passwd"));
        assert!(!is_safe_zip_path("/absolute/path/file.csv"));
    }

    fn strings(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    // --- first_row_fields ---

    #[test]
    fn first_row_fields_parses_header_row() {
        let f = temp_file("run,crossing_id,EPC,actual\ndata,row,here,yes\n");
        assert_eq!(
            first_row_fields(f.path()),
            strings(&["run", "crossing_id", "EPC", "actual"])
        );
    }

    #[test]
    fn first_row_fields_parses_data_row_with_empty_first_field() {
        let f = temp_file(",2019/05/16 14:10:06.021,0,7,0.0,3\n");
        assert_eq!(
            first_row_fields(f.path()),
            strings(&["", "2019/05/16 14:10:06.021", "0", "7", "0.0", "3"])
        );
    }

    #[test]
    fn first_row_fields_returns_empty_for_empty_file() {
        let f = temp_file("");
        assert!(first_row_fields(f.path()).is_empty());
    }

    #[test]
    fn first_row_fields_reads_only_first_line() {
        let f = temp_file("a,b,c\nd,e,f\ng,h,i\n");
        assert_eq!(first_row_fields(f.path()), strings(&["a", "b", "c"]));
    }

    // --- count_lines ---

    #[test]
    fn count_lines_empty_file_is_zero() {
        let f = temp_file("");
        assert_eq!(count_lines(f.path()), 0);
    }

    #[test]
    fn count_lines_single_line_with_newline() {
        let f = temp_file("hello\n");
        assert_eq!(count_lines(f.path()), 1);
    }

    #[test]
    fn count_lines_single_line_without_newline() {
        let f = temp_file("hello");
        assert_eq!(count_lines(f.path()), 1);
    }

    #[test]
    fn count_lines_multiple_lines() {
        let f = temp_file("a\nb\nc\n");
        assert_eq!(count_lines(f.path()), 3);
    }

    #[test]
    fn count_lines_matches_csv_row_count() {
        // Header + 3 data rows = 4 lines
        let f = temp_file("col1,col2\n1,2\n3,4\n5,6\n");
        assert_eq!(count_lines(f.path()), 4);
    }

    // --- collect_csvs ---

    #[test]
    fn collect_csvs_finds_only_csv_files() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path().join("a.csv"));
        touch(dir.path().join("b.txt"));
        touch(dir.path().join("c.json"));
        let csvs = collect_csvs(dir.path());
        assert_eq!(csvs.len(), 1);
        assert_eq!(csvs[0].file_name().unwrap(), "a.csv");
    }

    #[test]
    fn collect_csvs_searches_subdirectories() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        fs::create_dir(&sub).unwrap();
        touch(dir.path().join("top.csv"));
        touch(sub.join("nested.csv"));
        assert_eq!(collect_csvs(dir.path()).len(), 2);
    }

    #[test]
    fn collect_csvs_returns_sorted_paths() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path().join("z.csv"));
        touch(dir.path().join("a.csv"));
        touch(dir.path().join("m.csv"));
        let names: Vec<_> = collect_csvs(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
            .collect();
        assert_eq!(names, vec!["a.csv", "m.csv", "z.csv"]);
    }

    #[test]
    fn collect_csvs_empty_dir_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert!(collect_csvs(dir.path()).is_empty());
    }

    fn temp_file(content: &str) -> tempfile::NamedTempFile {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f
    }

    fn touch(path: PathBuf) {
        File::create(path).unwrap();
    }
}
