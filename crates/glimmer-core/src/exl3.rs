use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// One entry in `<model>.exl3/dense_exl3.txt` + its parsed 16-byte record header in `dense.exl3`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Exl3Record {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub groups: u32,
    /// `k2 = 2 * bits_per_weight` (e.g., 8 => 4.0 bpw, 9 => 4.5 bpw).
    pub k2: u16,
    /// Codebook ID: 0 = 3INST, 1 = MCG, 2 = mul1.
    pub cb: u16,
    pub k: u32,
    pub n: u32,
}

impl Exl3Record {
    pub fn bpw(&self) -> f64 {
        f64::from(self.k2) * 0.5
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Exl3Inventory {
    pub records: Vec<Exl3Record>,
    pub total_bytes: u64,
    pub shape_bitrate_counts: BTreeMap<String, usize>,
}

/// Parse `<dir>/dense_exl3.txt` and verify every 16-byte `EXL3` record header inside `<dir>/dense.exl3`.
pub fn inspect_exl3_dir(dir: &Path) -> Result<Exl3Inventory> {
    let idx_path = dir.join("dense_exl3.txt");
    let blob_path = dir.join("dense.exl3");

    let idx_file = File::open(&idx_path)
        .with_context(|| format!("failed to open EXL3 index {}", idx_path.display()))?;
    let mut blob_file = File::open(&blob_path)
        .with_context(|| format!("failed to open EXL3 blob {}", blob_path.display()))?;

    let mut records = Vec::new();
    let mut total_bytes = 0u64;
    let mut shape_bitrate_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (line_no, line) in BufReader::new(idx_file).lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 4 {
            bail!("dense_exl3.txt:{}: expected 4 columns, got {:?}", line_no + 1, parts);
        }
        let name = parts[0].to_string();
        let offset: u64 = parts[1].parse()?;
        let bytes: u64 = parts[2].parse()?;
        let groups: u32 = parts[3].parse()?;

        blob_file.seek(SeekFrom::Start(offset))?;
        let mut hdr = [0u8; 16];
        blob_file
            .read_exact(&mut hdr)
            .with_context(|| format!("record {name} at offset {offset} is past the end of dense.exl3"))?;
        if &hdr[0..4] != b"EXL3" {
            bail!(
                "record {name} at offset {offset} has invalid magic {:?}",
                &hdr[0..4]
            );
        }
        let k2 = u16::from_le_bytes([hdr[4], hdr[5]]);
        let cb = u16::from_le_bytes([hdr[6], hdr[7]]);
        let k = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let n = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);

        let key = format!("{k}x{n} @ {:.1}bpw (cb={cb})", f64::from(k2) * 0.5);
        *shape_bitrate_counts.entry(key).or_insert(0) += 1;

        total_bytes += bytes;
        records.push(Exl3Record {
            name,
            offset,
            bytes,
            groups,
            k2,
            cb,
            k,
            n,
        });
    }

    Ok(Exl3Inventory {
        records,
        total_bytes,
        shape_bitrate_counts,
    })
}

/// Zero-copy mmap reader over `<dir>/dense.exl3` for fast GPU loading in `glimmer-runtime`.
pub struct Exl3Blob {
    mmap: Mmap,
    pub records: HashMap<String, Exl3Record>,
}

pub struct Exl3TensorSlices<'a> {
    pub k2: u16,
    pub cb: u16,
    pub k: usize,
    pub n: usize,
    pub suh_f16: &'a [u8],
    pub svh_f16: &'a [u8],
    pub trellis: &'a [u8],
}

impl Exl3Blob {
    pub fn open(dir: &Path) -> Result<Self> {
        let inv = inspect_exl3_dir(dir)?;
        let blob_path = dir.join("dense.exl3");
        let file = File::open(&blob_path)
            .with_context(|| format!("failed to open EXL3 blob {}", blob_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut records = HashMap::with_capacity(inv.records.len());
        for rec in inv.records {
            if let Some(twice) = records.insert(rec.name.clone(), rec) {
                bail!("dense_exl3.txt lists {} twice", twice.name);
            }
        }
        Ok(Self { mmap, records })
    }

    pub fn get(&self, name: &str) -> Result<Option<Exl3TensorSlices<'_>>> {
        let Some(rec) = self.records.get(name) else {
            return Ok(None);
        };
        let k = rec.k as usize;
        let n = rec.n as usize;
        ensure!(k % 16 == 0 && n % 16 == 0 && k > 0 && n > 0 && rec.k2 > 0, "EXL3 tensor {name} has an invalid shape: {k} x {n}, k2 {}", rec.k2);
        // Sizes come from the file, so compute in u128: it can't overflow.
        let suh_start = u128::from(rec.offset) + 16;
        let suh_end = suh_start + 2 * k as u128;
        let svh_end = suh_end + 2 * n as u128;
        let tile_words = u128::from(rec.k2) * 4;
        let tr_end = svh_end + (k as u128 / 16) * (n as u128 / 16) * tile_words * 4;
        let listed = u128::from(rec.offset) + u128::from(rec.bytes);
        ensure!(tr_end <= listed, "EXL3 tensor {name} needs more bytes than the {} that dense_exl3.txt lists", rec.bytes);
        ensure!(
            tr_end <= self.mmap.len() as u128,
            "EXL3 tensor {name} out of bounds ({tr_end} > {})",
            self.mmap.len()
        );
        let [suh_start, suh_end, svh_end, tr_end] = [suh_start, suh_end, svh_end, tr_end].map(|v| v as usize);
        Ok(Some(Exl3TensorSlices {
            k2: rec.k2,
            cb: rec.cb,
            k,
            n,
            suh_f16: &self.mmap[suh_start..suh_end],
            svh_f16: &self.mmap[suh_end..svh_end],
            trellis: &self.mmap[svh_end..tr_end],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_shapes_are_refused() {
        let path = std::env::temp_dir().join(format!("glimmer-exl3-{}", std::process::id()));
        std::fs::write(&path, [0u8; 4096]).unwrap();
        let get_listed = |k: u32, n: u32, k2: u16, bytes: u64| {
            let rec = Exl3Record { name: "w".into(), offset: 0, bytes, groups: 0, k2, cb: 2, k, n };
            let mmap = unsafe { Mmap::map(&File::open(&path).unwrap()).unwrap() };
            let blob = Exl3Blob { mmap, records: HashMap::from([("w".to_string(), rec)]) };
            blob.get("w").map(|t| t.unwrap().trellis.len()).map_err(|e| e.to_string())
        };
        let get = |k, n, k2| get_listed(k, n, k2, u64::from(u32::MAX) * 16);
        let size = 2 * 4 * 8 * 16;
        assert_eq!(get(32, 64, 8), Ok(size));
        // Exactly as long as listed, and one byte longer.
        let all = (16 + 2 * 32 + 2 * 64 + size) as u64;
        assert_eq!(get_listed(32, 64, 8, all), Ok(size));
        assert!(get_listed(32, 64, 8, all - 1).unwrap_err().contains("dense_exl3.txt lists"));
        for (k, n, k2) in [(40, 64, 8), (32, 65, 8), (32, 64, 0), (0, 64, 8), (32, 0, 8)] {
            assert!(get(k, n, k2).unwrap_err().contains("invalid shape"), "{k} x {n}, {k2}");
        }
        assert!(get(1 << 16, 1 << 16, 8).unwrap_err().contains("out of bounds"));
        std::fs::remove_file(path).unwrap();
    }
}
