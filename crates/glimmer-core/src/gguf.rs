use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const QK_K: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Xs = 23,
    Bf16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            23 => Self::Iq4Xs,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    pub fn block_size_and_bytes(self) -> Result<(usize, usize)> {
        match self {
            Self::F32 => Ok((1, 4)),
            Self::F16 | Self::Bf16 => Ok((1, 2)),
            Self::Q4_0 => Ok((32, 18)),
            Self::Q8_0 => Ok((32, 34)),
            Self::Q2K => Ok((256, 84)),    // 16 + 64 + 4
            Self::Q3K => Ok((256, 110)),   // 32 + 64 + 12 + 2
            Self::Q4K => Ok((256, 144)),   // 2 + 2 + 12 + 128
            Self::Q5K => Ok((256, 176)),   // 2 + 2 + 12 + 32 + 128
            Self::Q6K => Ok((256, 210)),   // 128 + 64 + 16 + 2
            Self::Iq4Xs => Ok((256, 136)), // 2 + 2 + 4 + 128
            Self::Unknown(t) => bail!("unsupported GGML type {t}"),
        }
    }

    /// Whether [`dequantize_slice`] can read it.
    pub fn is_readable(self) -> bool {
        !matches!(self, Self::Q4_0 | Self::Q8_0 | Self::Unknown(_))
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    BoolArray(Vec<bool>),
    I32Array(Vec<i32>),
    SkippedArray(usize),
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn byte_size(&self) -> Result<usize> {
        let (bs, bb) = self.dtype.block_size_and_bytes()?;
        let n = self.n_elements();
        ensure!(n % bs == 0, "tensor {} len {n} not divisible by block size {bs}", self.name);
        Ok((n / bs) * bb)
    }
}

pub struct GgufFile {
    mmap: Mmap,
    pub data_offset: usize,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

/// [`GgufFile::expect_dims`] on a list of tensors. A vector may also be stored with leading or trailing 1s.
pub fn expect_dims(tensors: &HashMap<String, GgufTensorInfo>, name: &str, dims: &[usize]) -> Result<()> {
    let info = tensors.get(name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let same = info.dims.iter().map(|&d| d as usize).eq(dims.iter().copied());
    let same_vector = dims.len() == 1 && {
        let mut long = info.dims.iter().filter(|&&d| d != 1);
        long.next() == Some(&(dims[0] as u64)) && long.next().is_none()
    };
    ensure!(same || same_vector, "GGUF tensor {name} has shape {:?}, expected {dims:?}", info.dims);
    Ok(())
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.buf.len() - self.pos, "GGUF unexpected EOF at {}", self.pos);
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> Result<i8> { Ok(self.read_bytes(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn skip_val(&mut self, vt: u32, depth: u32) -> Result<()> {
        ensure!(depth < 8, "GGUF arrays are nested too deeply");
        match vt {
            0 | 1 | 7 => { self.read_bytes(1)?; }
            2 | 3 => { self.read_bytes(2)?; }
            4 | 5 | 6 => { self.read_bytes(4)?; }
            10 | 11 | 12 => { self.read_bytes(8)?; }
            8 => { let len = self.u64()? as usize; self.read_bytes(len)?; }
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()? as usize;
                for _ in 0..cnt { self.skip_val(et, depth + 1)?; }
            }
            other => bail!("unknown GGUF value type {other}"),
        }
        Ok(())
    }
    fn read_val(&mut self, vt: u32) -> Result<GgufValue> {
        Ok(match vt {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.i8()?),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.i16()?),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.string()?),
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()? as usize;
                if et == 7 && cnt <= 256 {
                    let mut out = Vec::with_capacity(cnt);
                    for _ in 0..cnt { out.push(self.u8()? != 0); }
                    GgufValue::BoolArray(out)
                } else if (et == 4 || et == 5) && cnt <= 256 {
                    let mut out = Vec::with_capacity(cnt);
                    for _ in 0..cnt { out.push(self.i32()?); }
                    GgufValue::I32Array(out)
                } else {
                    for _ in 0..cnt { self.skip_val(et, 0)?; }
                    GgufValue::SkippedArray(cnt)
                }
            }
            other => bail!("unknown GGUF value type {other}"),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("failed to open GGUF {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("failed to map GGUF {}", path.display()))?;
        Self::parse(mmap).with_context(|| format!("invalid GGUF file {}", path.display()))
    }

    fn parse(mmap: Mmap) -> Result<Self> {
        let mut cur = Cursor::new(&mmap);

        let magic = cur.read_bytes(4)?;
        ensure!(magic == b"GGUF", "invalid GGUF magic {:?}", magic);
        let ver = cur.u32()?;
        ensure!(ver >= 2 && ver <= 3, "unsupported GGUF version {ver}");
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        // A corrupt count runs into the end of the file; don't allocate for it up front.
        let mut kv = HashMap::with_capacity(n_kv.min(4096));
        let mut alignment = 32usize;
        for _ in 0..n_kv {
            let k = cur.string()?;
            let vt = cur.u32()?;
            let v = cur.read_val(vt)?;
            if k == "general.alignment" {
                if let GgufValue::U32(a) = v {
                    alignment = a as usize;
                }
            }
            kv.insert(k, v);
        }

        ensure!(alignment.is_power_of_two(), "invalid GGUF alignment {alignment}");

        let mut tensors = HashMap::with_capacity(n_tensors.min(65_536));
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let ndim = cur.u32()? as usize;
            ensure!((1..=8).contains(&ndim), "GGUF tensor {name} has {ndim} dimensions");
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(cur.u64()?);
            }
            let elements = dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d));
            // An empty tensor is of no use either, and its other dimensions could be anything.
            ensure!(elements.is_some_and(|n| (1..1 << 48).contains(&n)), "GGUF tensor {name} has impossible dimensions {dims:?}");
            let dtype = GgmlType::from_u32(cur.u32()?);
            let offset = cur.u64()?;
            ensure!(offset % alignment as u64 == 0, "GGUF tensor {name} is at {offset}, not a multiple of {alignment}");
            let info = GgufTensorInfo { name: name.clone(), dims, dtype, offset };
            ensure!(tensors.insert(name, info).is_none(), "GGUF file has two tensors of the same name");
        }

        let data_offset = (cur.pos + alignment - 1) / alignment * alignment;
        Ok(Self { mmap, data_offset, kv, tensors })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8])> {
        let info = self.tensors.get(name).with_context(|| format!("missing GGUF tensor {name}"))?;
        let span = self.span(info, info.byte_size()?)?;
        Ok((info, &self.mmap[span]))
    }

    fn span(&self, info: &GgufTensorInfo, nbytes: usize) -> Result<std::ops::Range<usize>> {
        let start = self.data_offset.checked_add(info.offset as usize);
        let end = start.and_then(|s| s.checked_add(nbytes)).filter(|&e| e <= self.mmap.len());
        match (start, end) {
            (Some(start), Some(end)) => Ok(start..end),
            _ => bail!(
                "tensor {} is out of bounds (offset {}, {nbytes} bytes, file {} bytes)",
                info.name,
                info.offset,
                self.mmap.len()
            ),
        }
    }

    /// Check that `name` exists with exactly these dimensions, before anything is computed from it.
    pub fn expect_dims(&self, name: &str, dims: &[usize]) -> Result<()> {
        expect_dims(&self.tensors, name, dims)
    }

    /// Check that all of `name` can be read: its type is supported, its rows are whole blocks, and the file
    /// is long enough. Reads nothing yet.
    pub fn check_data(&self, name: &str) -> Result<&GgufTensorInfo> {
        let info = self.tensors.get(name).with_context(|| format!("missing GGUF tensor {name}"))?;
        ensure!(info.dtype.is_readable(), "GGUF tensor {name} has the unsupported type {:?}", info.dtype);
        let (block, _) = info.dtype.block_size_and_bytes()?;
        ensure!(
            info.dims.first().is_some_and(|&row| row > 0 && row % block as u64 == 0),
            "GGUF tensor {name} has shape {:?}, but {:?} stores {block} values at a time",
            info.dims,
            info.dtype
        );
        self.span(info, info.byte_size()?)?;
        Ok(info)
    }

    /// [`Self::expect_dims`] and [`Self::check_data`].
    pub fn check_tensor(&self, name: &str, dims: &[usize]) -> Result<&GgufTensorInfo> {
        self.expect_dims(name, dims)?;
        self.check_data(name)
    }

    #[inline]
    pub fn mmap_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn tensor_data_span(&self, name: &str) -> Result<(GgmlType, usize, usize, usize, usize)> {
        let info = self.tensors.get(name).with_context(|| format!("missing GGUF tensor {name}"))?;
        ensure!(info.dims.len() == 2, "expected 2D tensor for {name}");
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let (bs, bb) = info.dtype.block_size_and_bytes()?;
        ensure!(cols % bs == 0, "tensor {name} has rows of {cols} values, but its blocks hold {bs}");
        let row_bytes = (cols / bs) * bb;
        let nbytes = rows.checked_mul(row_bytes).with_context(|| format!("tensor {name} is too large"))?;
        let start = self.span(info, nbytes)?.start;
        Ok((info.dtype, start, row_bytes, rows, cols))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (info, raw) = self.tensor_bytes(name)?;
        let n = info.n_elements();
        let mut out = vec![0.0f32; n];
        dequantize_slice(info.dtype, raw, &mut out)?;
        Ok(out)
    }

    pub fn read_f16_bits_vec(&self, name: &str) -> Result<Vec<u16>> {
        let f32s = self.read_f32_vec(name)?;
        Ok(f32s.into_iter().map(f32_to_f16_bits).collect())
    }

    /// Dequantize a single row `row_idx` (length `cols`) from a 2D GGUF tensor `[cols, rows]`
    /// (e.g. `token_embd.weight` with dims `[6656, 202048]`) directly on CPU in microseconds.
    pub fn dequant_row(&self, name: &str, row_idx: usize, out: &mut [f32]) -> Result<()> {
        let (info, raw) = self.tensor_bytes(name)?;
        ensure!(info.dims.len() == 2, "expected 2D tensor for {name}");
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        ensure!(row_idx < rows, "row_idx {row_idx} >= rows {rows} for {name}");
        ensure!(out.len() == cols, "out len {} != cols {cols}", out.len());
        let (bs, bb) = info.dtype.block_size_and_bytes()?;
        ensure!(cols % bs == 0, "a row of {name} has {cols} values, which is not a multiple of {bs}");
        let row_bytes = (cols / bs) * bb;
        let start = row_idx * row_bytes;
        dequantize_slice(info.dtype, &raw[start..start + row_bytes], out)
    }
}

// -----------------------------------------------------------------------------
// IEEE 754 binary16 <-> binary32 conversion (zero external dependencies)
// -----------------------------------------------------------------------------
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF; // clamp to finite FP16 max
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = mant + 0x1000;
    if rounded >= 0x80_0000 {
        if e + 1 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
}

// -----------------------------------------------------------------------------
// Bit-exact GGML K-quant & IQ4_XS CPU dequantizers (matching ggml-quants.c)
// -----------------------------------------------------------------------------
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn dequantize_slice(dtype: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    let (block, bytes) = dtype.block_size_and_bytes()?;
    ensure!(
        out.len() % block == 0 && raw.len() == out.len() / block * bytes,
        "{} bytes do not hold {} values of type {dtype:?}", raw.len(), out.len()
    );
    match dtype {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into()?);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_bits_to_f32(u16::from_le_bytes(chunk.try_into()?));
            }
        }
        GgmlType::Bf16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let b = u16::from_le_bytes(chunk.try_into()?);
                *dst = f32::from_bits((b as u32) << 16);
            }
        }
        GgmlType::Q2K => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(84).zip(out.chunks_exact_mut(QK_K)) {
                let scales = &blk_raw[0..16];
                let qs = &blk_raw[16..80];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk_raw[80], blk_raw[81]]));
                let min = f16_bits_to_f32(u16::from_le_bytes([blk_raw[82], blk_raw[83]]));
                let mut is = 0usize;
                let mut y_off = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..half * 32 + 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc1 = scales[is]; is += 1;
                        let dl1 = d * (sc1 & 0x0F) as f32;
                        let ml1 = min * (sc1 >> 4) as f32;
                        for l in 0..16 {
                            dst[y_off] = dl1 * ((q[l] >> shift) & 3) as f32 - ml1;
                            y_off += 1;
                        }
                        let sc2 = scales[is]; is += 1;
                        let dl2 = d * (sc2 & 0x0F) as f32;
                        let ml2 = min * (sc2 >> 4) as f32;
                        for l in 0..16 {
                            dst[y_off] = dl2 * ((q[l + 16] >> shift) & 3) as f32 - ml2;
                            y_off += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(110).zip(out.chunks_exact_mut(QK_K)) {
                let hm = &blk_raw[0..32];
                let qs = &blk_raw[32..96];
                let sc_raw = &blk_raw[96..108];
                let d_all = f16_bits_to_f32(u16::from_le_bytes([blk_raw[108], blk_raw[109]]));

                let kmask1: u32 = 0x0303_0303;
                let kmask2: u32 = 0x0F0F_0F0F;
                let a0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
                let a1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
                let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
                let aux = [
                    (a0 & kmask2) | ((tmp & kmask1) << 4),
                    (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
                    ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
                    ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
                ];
                let mut scales = [0i8; 16];
                for i in 0..4 {
                    let b = aux[i].to_le_bytes();
                    for j in 0..4 {
                        scales[i * 4 + j] = b[j] as i8;
                    }
                }

                let mut is = 0usize;
                let mut m: u8 = 1;
                let mut y_off = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..half * 32 + 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl1 = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                            dst[y_off] = dl1 * qv as f32;
                            y_off += 1;
                        }
                        let dl2 = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                        for l in 0..16 {
                            let qv = ((q[l + 16] >> shift) & 3) as i32 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                            dst[y_off] = dl2 * qv as f32;
                            y_off += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(144).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk_raw[0], blk_raw[1]]));
                let min = f16_bits_to_f32(u16::from_le_bytes([blk_raw[2], blk_raw[3]]));
                let scales = &blk_raw[4..16];
                let qs = &blk_raw[16..144];
                let mut is = 0usize;
                let mut q_off = 0usize;
                for j in (0..QK_K).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let dm1 = min * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let dm2 = min * m2 as f32;
                    for l in 0..32 {
                        dst[j + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - dm1;
                        dst[j + 32 + l] = d2 * (qs[q_off + l] >> 4) as f32 - dm2;
                    }
                    q_off += 32;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(176).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk_raw[0], blk_raw[1]]));
                let min = f16_bits_to_f32(u16::from_le_bytes([blk_raw[2], blk_raw[3]]));
                let scales = &blk_raw[4..16];
                let qh = &blk_raw[16..48];
                let ql = &blk_raw[48..176];
                let mut is = 0usize;
                let mut q_off = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in (0..QK_K).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let dm1 = min * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let dm2 = min * m2 as f32;
                    for l in 0..32 {
                        let lo = (ql[q_off + l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi = (ql[q_off + l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[j + l] = d1 * lo as f32 - dm1;
                        dst[j + 32 + l] = d2 * hi as f32 - dm2;
                    }
                    q_off += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(210).zip(out.chunks_exact_mut(QK_K)) {
                let ql_all = &blk_raw[0..128];
                let qh_all = &blk_raw[128..192];
                let sc_all = &blk_raw[192..208];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk_raw[208], blk_raw[209]]));
                for half in 0..2 {
                    let ql = &ql_all[half * 64..];
                    let qh = &qh_all[half * 32..];
                    let sc = &sc_all[half * 8..];
                    let y = &mut dst[half * 128..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                        y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                        y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                        y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::Iq4Xs => {
            ensure!(out.len() % QK_K == 0);
            for (blk_raw, dst) in raw.chunks_exact(136).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk_raw[0], blk_raw[1]]));
                let scales_h = u16::from_le_bytes([blk_raw[2], blk_raw[3]]);
                let scales_l = &blk_raw[4..8];
                let qs_all = &blk_raw[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qs = &qs_all[ib * 16..ib * 16 + 16];
                    let y = &mut dst[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        y[j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
                        y[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        other => bail!("unsupported dequantize dtype {other:?}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_of_the_wrong_size_is_refused() {
        let run = |dtype, bytes: usize, values: usize| dequantize_slice(dtype, &vec![0; bytes], &mut vec![0.0; values]).is_ok();
        for (dtype, block, bytes) in [(GgmlType::F32, 1, 4), (GgmlType::F16, 1, 2), (GgmlType::Q2K, 256, 84), (GgmlType::Q6K, 256, 210)] {
            assert!(run(dtype, 2 * bytes, 2 * block), "{dtype:?}");
            assert!(!run(dtype, 2 * bytes - 1, 2 * block) && !run(dtype, bytes, 2 * block) && !run(dtype, 3 * bytes, 2 * block), "{dtype:?}");
        }
        assert!(!run(GgmlType::Q6K, 210, 255));
    }

    #[test]
    fn a_type_counts_as_readable_only_if_it_can_be_read() {
        for id in 0..64 {
            let dtype = GgmlType::from_u32(id);
            let read = dtype.block_size_and_bytes().and_then(|(n, bytes)| dequantize_slice(dtype, &vec![0; bytes], &mut vec![0.0; n]));
            assert_eq!(read.is_ok(), dtype.is_readable(), "{dtype:?}");
        }
    }

    #[test]
    fn f16_roundtrip_normal_and_zero() {
        for &v in &[0.0f32, -0.0, 1.0, -1.5, 0.00390625, 123.5, -4096.0] {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6, "v={v} back={back}");
        }
    }

    /// A small valid file: two metadata entries and one F32 tensor.
    fn sample() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // metadata
        text(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(32u32.to_le_bytes());
        text(&mut b, "names");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        text(&mut b, "x");
        text(&mut b, "yz");
        text(&mut b, "t");
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend([1.5f32; 8].iter().flat_map(|v| v.to_le_bytes()));
        b
    }

    fn open(bytes: &[u8]) -> Result<Vec<f32>> {
        let mut map = memmap2::MmapMut::map_anon(bytes.len().max(1))?;
        map[..bytes.len()].copy_from_slice(bytes);
        let g = GgufFile::parse(map.make_read_only()?)?;
        g.tensor_data_span("t")?;
        g.read_f32_vec("t")
    }

    #[test]
    fn damaged_files_are_errors_not_crashes() {
        let good = sample();
        assert_eq!(open(&good).unwrap(), vec![1.5; 8]);
        for len in 0..good.len() {
            assert!(open(&good[..len]).is_err(), "truncated to {len} bytes");
        }
        // Dimensions whose product is 0 or too large, or none at all.
        let shape = |dims: &[u64]| [&(dims.len() as u32).to_le_bytes()[..], &dims.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<u8>>()].concat();
        let at = good.windows(20).position(|w| w == shape(&[4, 2])).unwrap();
        for dims in [&[0, 2][..], &[4, 0], &[0, u64::MAX], &[u64::MAX, 0], &[u64::MAX, 2], &[1 << 24, 1 << 24], &[]] {
            let bad = [&good[..at], &shape(dims), &good[at + 20..]].concat();
            let err = open(&bad).unwrap_err().to_string();
            assert!(err.contains("impossible dimensions") || err.contains("has 0 dimensions"), "{dims:?}: {err}");
        }
        // Any single damaged byte may or may not matter, but it must never panic.
        for i in 0..good.len() {
            for v in [0x00, 0x01, 0x7F, 0x80, 0xFF] {
                let mut bad = good.clone();
                bad[i] = v;
                let _ = open(&bad);
            }
        }
    }
}
