//! Model files for tests: real names, shapes and sizes, but nothing in them. They are sparse and take no space.

use glimmer_core::gguf::GgmlType;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    Int(u32),
    Float(f32),
    Text(&'static str),
    Bools(Vec<bool>),
    Ints(Vec<i32>),
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: u32,
}

pub const F32: u32 = 0;
pub const F16: u32 = 1;

/// A GGUF file before it is written, so that tests can change one thing.
#[derive(Clone, Default)]
pub struct Gguf {
    pub meta: Vec<(String, Meta)>,
    pub tensors: Vec<Tensor>,
    /// Bytes missing at the end.
    pub cut: u64,
    /// Added to the offset of the last tensor.
    pub shift: u64,
}

impl Gguf {
    pub fn tensor(&mut self, name: &str) -> &mut Tensor {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    pub fn set(&mut self, key: &str, value: Meta) {
        self.meta.retain(|(k, _)| k != key);
        self.meta.push((key.to_string(), value));
    }

    pub fn write(&self, path: &Path) {
        let mut b = b"GGUF".to_vec();
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend((self.tensors.len() as u64).to_le_bytes());
        b.extend((self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            text(&mut b, key);
            match value {
                Meta::Int(v) => { b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
                Meta::Float(v) => { b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
                Meta::Text(v) => { b.extend(8u32.to_le_bytes()); text(&mut b, v); }
                Meta::Bools(v) => {
                    b.extend([9u32, 7].iter().flat_map(|x| x.to_le_bytes()));
                    b.extend((v.len() as u64).to_le_bytes());
                    b.extend(v.iter().map(|&x| u8::from(x)));
                }
                Meta::Ints(v) => {
                    b.extend([9u32, 5].iter().flat_map(|x| x.to_le_bytes()));
                    b.extend((v.len() as u64).to_le_bytes());
                    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
            }
        }
        let mut offset = 0u64;
        for (i, t) in self.tensors.iter().enumerate() {
            text(&mut b, &t.name);
            b.extend((t.dims.len() as u32).to_le_bytes());
            b.extend(t.dims.iter().flat_map(|&d| (d as u64).to_le_bytes()));
            b.extend(t.dtype.to_le_bytes());
            let last = i + 1 == self.tensors.len();
            b.extend((offset + if last { self.shift } else { 0 }).to_le_bytes());
            let (block, bytes) = GgmlType::from_u32(t.dtype).block_size_and_bytes().unwrap_or((1, 4));
            offset += (t.dims.iter().product::<usize>() / block * bytes) as u64;
            if !last { offset = offset.next_multiple_of(32); }
        }
        let size = (b.len() as u64).next_multiple_of(32) + offset - self.cut;
        let mut f = File::create(path).unwrap();
        f.write_all(&b).unwrap();
        f.set_len(size).unwrap();
    }
}

/// An EXL3 record: name, inputs, outputs, twice the bits per weight, codebook.
pub type Exl3 = (String, usize, usize, u16, u16);

pub fn write_exl3(dir: &Path, records: &[Exl3], cut: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let mut blob = File::create(dir.join("dense.exl3")).unwrap();
    let (mut index, mut offset) = (String::from("# made for a test\n"), 0u64);
    for (name, k, n, k2, cb) in records {
        let bytes = (16 + 2 * k + 2 * n + (k / 16) * (n / 16) * *k2 as usize * 16) as u64;
        blob.seek(SeekFrom::Start(offset)).unwrap();
        let head = [b"EXL3".to_vec(), k2.to_le_bytes().to_vec(), cb.to_le_bytes().to_vec(), (*k as u32).to_le_bytes().to_vec(), (*n as u32).to_le_bytes().to_vec()];
        blob.write_all(&head.concat()).unwrap();
        index += &format!("{name} {offset} {bytes} 1\n");
        offset += bytes;
    }
    blob.set_len(offset - cut).unwrap();
    std::fs::write(dir.join("dense_exl3.txt"), index).unwrap();
}

/// A new folder that is deleted at the end of the test.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("glimmer-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
