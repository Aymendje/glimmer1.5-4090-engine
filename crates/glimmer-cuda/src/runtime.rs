use crate::ffi;
pub use crate::ffi::VocabOrder;
use anyhow::{bail, Result};
use std::os::raw::c_void;
use std::ptr;

#[inline]
fn check(rc: i32, op: &str) -> Result<()> {
    if rc != 0 {
        bail!("CUDA op `{op}` failed with code {rc}");
    }
    Ok(())
}

/// GPU memory that is not allocated by anyone, in bytes.
pub fn free_gpu_memory() -> Result<usize> {
    let mut bytes = 0;
    check(unsafe { ffi::glimmer_cuda_mem_free(&mut bytes) }, "cudaMemGetInfo")?;
    Ok(bytes)
}

/// Owned GPU device buffer (`cudaMalloc` / `cudaFree`).
pub struct GpuBuf {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

impl GpuBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cuda_malloc(&mut ptr, bytes.max(16)) }, "cudaMalloc")?;
        Ok(Self { ptr, bytes })
    }

    pub fn from_bytes(data: &[u8], stream: &CudaStream) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(data, stream)?;
        Ok(buf)
    }

    pub fn from_f32(data: &[f32], stream: &CudaStream) -> Result<Self> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::from_bytes(bytes, stream)
    }

    pub fn from_u16(data: &[u16], stream: &CudaStream) -> Result<Self> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        Self::from_bytes(bytes, stream)
    }

    pub fn as_ptr(&self) -> *const c_void { self.ptr }
    pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
    pub fn as_f32_ptr(&self) -> *const f32 { self.ptr as *const f32 }
    pub fn as_f32_mut_ptr(&self) -> *mut f32 { self.ptr as *mut f32 }
    pub fn len_bytes(&self) -> usize { self.bytes }

    pub fn zero(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::glimmer_cuda_memset_zero(self.ptr, self.bytes, stream.ptr) }, "cudaMemsetAsync")
    }

    pub fn zero_range(&self, dst_byte_off: usize, bytes: usize, stream: &CudaStream) -> Result<()> {
        let end = dst_byte_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::zero_range offset overflow"))?;
        if end > self.bytes {
            bail!(
                "GpuBuf::zero_range OOB: off={} + len={} = {} > capacity={}",
                dst_byte_off,
                bytes,
                end,
                self.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memset_zero(
                    (self.ptr as *mut u8).add(dst_byte_off) as *mut c_void,
                    bytes,
                    stream.ptr,
                )
            },
            "cudaMemsetAsync_range",
        )
    }

    pub fn copy_from_host(&self, data: &[u8], stream: &CudaStream) -> Result<()> {
        if data.len() > self.bytes {
            bail!(
                "GpuBuf::copy_from_host OOB: len={} > capacity={}",
                data.len(),
                self.bytes
            );
        }
        check(
            unsafe { ffi::glimmer_cuda_memcpy_h2d(self.ptr, data.as_ptr() as *const c_void, data.len(), stream.ptr) },
            "cudaMemcpyH2D",
        )
    }

    pub fn copy_from_host_at(&self, dst_byte_off: usize, data: &[u8], stream: &CudaStream) -> Result<()> {
        let end = dst_byte_off
            .checked_add(data.len())
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::copy_from_host_at offset overflow"))?;
        if end > self.bytes {
            bail!(
                "GpuBuf::copy_from_host_at OOB: off={} + len={} = {} > capacity={}",
                dst_byte_off,
                data.len(),
                end,
                self.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memcpy_h2d(
                    (self.ptr as *mut u8).add(dst_byte_off) as *mut c_void,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    stream.ptr,
                )
            },
            "cudaMemcpyH2D_at",
        )
    }

    pub fn copy_from_pinned_at(
        &self,
        dst_byte_off: usize,
        src: &PinnedHostBuf,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.copy_from_pinned_part(dst_byte_off, src, 0, bytes, stream)
    }

    /// Copy `bytes` from offset `src_byte_off` of `src` to offset `dst_byte_off` here.
    pub fn copy_from_pinned_part(
        &self,
        dst_byte_off: usize,
        src: &PinnedHostBuf,
        src_byte_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let fits = |off: usize, len: usize| off.checked_add(bytes).is_some_and(|end| end <= len);
        if !fits(dst_byte_off, self.bytes) || !fits(src_byte_off, src.len_bytes()) {
            bail!(
                "GpuBuf::copy_from_pinned_part OOB: {bytes} bytes from {src_byte_off} (cap={}) to {dst_byte_off} (cap={})",
                src.len_bytes(),
                self.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memcpy_h2d(
                    (self.ptr as *mut u8).add(dst_byte_off) as *mut c_void,
                    (src.as_ptr() as *const u8).add(src_byte_off) as *const c_void,
                    bytes,
                    stream.ptr,
                )
            },
            "cudaMemcpyH2D_pinned",
        )
    }

    pub fn copy_from_f32(&self, data: &[f32], stream: &CudaStream) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.copy_from_host(bytes, stream)
    }

    pub fn copy_to_host(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.bytes {
            bail!(
                "GpuBuf::copy_to_host OOB: len={} > capacity={}",
                dst.len(),
                self.bytes
            );
        }
        check(
            unsafe { ffi::glimmer_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len(), stream.ptr) },
            "cudaMemcpyD2H",
        )
    }

    pub fn copy_to_f32(&self, dst: &mut [f32], stream: &CudaStream) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
        self.copy_to_host(bytes, stream)
    }

    pub fn copy_from_device(&self, src: &GpuBuf, bytes: usize, stream: &CudaStream) -> Result<()> {
        if bytes > self.bytes || bytes > src.bytes {
            bail!(
                "GpuBuf::copy_from_device OOB: bytes={} (dst={}, src={})",
                bytes,
                self.bytes,
                src.bytes
            );
        }
        check(
            unsafe { ffi::glimmer_cuda_memcpy_d2d(self.ptr, src.ptr, bytes, stream.ptr) },
            "cudaMemcpyD2D",
        )
    }

    pub fn copy_from_device_offset(&self, src: &GpuBuf, src_byte_off: usize, bytes: usize, stream: &CudaStream) -> Result<()> {
        let src_end = src_byte_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::copy_from_device_offset overflow"))?;
        if bytes > self.bytes || src_end > src.bytes {
            bail!(
                "GpuBuf::copy_from_device_offset OOB: dst_bytes={} (cap={}), src_end={} (cap={})",
                bytes,
                self.bytes,
                src_end,
                src.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memcpy_d2d(
                    self.ptr,
                    (src.ptr as *const u8).add(src_byte_off) as *const c_void,
                    bytes,
                    stream.ptr,
                )
            },
            "cudaMemcpyD2D_off",
        )
    }

    pub fn copy_d2d_offsets(
        &self,
        dst_byte_off: usize,
        src: &GpuBuf,
        src_byte_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dst_end = dst_byte_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::copy_d2d_offsets dst overflow"))?;
        let src_end = src_byte_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::copy_d2d_offsets src overflow"))?;
        if dst_end > self.bytes || src_end > src.bytes {
            bail!(
                "GpuBuf::copy_d2d_offsets OOB: dst_end={} (cap={}), src_end={} (cap={})",
                dst_end,
                self.bytes,
                src_end,
                src.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memcpy_d2d(
                    (self.ptr as *mut u8).add(dst_byte_off) as *mut c_void,
                    (src.ptr as *const u8).add(src_byte_off) as *const c_void,
                    bytes,
                    stream.ptr,
                )
            },
            "cudaMemcpyD2D_offsets",
        )
    }

    pub fn copy_to_host_from_offset(&self, src_byte_off: usize, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        let src_end = src_byte_off
            .checked_add(dst.len())
            .ok_or_else(|| anyhow::anyhow!("GpuBuf::copy_to_host_from_offset overflow"))?;
        if src_end > self.bytes {
            bail!(
                "GpuBuf::copy_to_host_from_offset OOB: src_end={} > cap={}",
                src_end,
                self.bytes
            );
        }
        check(
            unsafe {
                ffi::glimmer_cuda_memcpy_d2h(
                    dst.as_mut_ptr() as *mut c_void,
                    (self.ptr as *const u8).add(src_byte_off) as *const c_void,
                    dst.len(),
                    stream.ptr,
                )
            },
            "cudaMemcpyD2H_off",
        )
    }
}

impl GpuBuf {
    /// Address `byte_off` bytes into the buffer. An offset past its end is an error here rather than a
    /// write into someone else's memory on the GPU. The end itself is allowed, for empty ranges.
    pub fn at(&self, byte_off: usize) -> Result<*mut u8> {
        offset_ptr(self.ptr, self.bytes, byte_off)
    }
}

fn offset_ptr(base: *mut c_void, len: usize, byte_off: usize) -> Result<*mut u8> {
    if byte_off > len {
        bail!("buffer offset {byte_off} is outside a buffer of {len} bytes");
    }
    Ok((base as *mut u8).wrapping_add(byte_off))
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = ffi::glimmer_cuda_free(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Page-locked (pinned) host DDR4 buffer for 25 GB/s PCIe 4.0 x16 KV parking!
pub struct PinnedHostBuf {
    ptr: *mut c_void,
    bytes: usize,
    /// Where `ptr` points to in tests that fill a buffer without a GPU. Empty otherwise.
    ordinary: Vec<u64>,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cuda_host_alloc_pinned(&mut ptr, bytes.max(16)) }, "cudaHostAlloc")?;
        Ok(Self { ptr, bytes, ordinary: Vec::new() })
    }

    /// Ordinary memory full of zeros, for tests: page-locked memory needs a GPU.
    #[doc(hidden)]
    pub fn ordinary_for_test(bytes: usize) -> Self {
        let mut ordinary = vec![0u64; bytes.div_ceil(8).max(1)];
        Self { ptr: ordinary.as_mut_ptr().cast(), bytes, ordinary }
    }

    /// Zero-byte non-owning stub for GPU-free unit tests of metadata pools (`Drop` skips `cudaFreeHost`).
    #[doc(hidden)]
    pub fn empty_for_test() -> Self {
        Self {
            ptr: ptr::null_mut(),
            bytes: 0,
            ordinary: Vec::new(),
        }
    }
    pub fn as_ptr(&self) -> *const c_void { self.ptr }
    pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
    pub fn len_bytes(&self) -> usize { self.bytes }
    pub fn at(&self, byte_off: usize) -> Result<*mut u8> {
        offset_ptr(self.ptr, self.bytes, byte_off)
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() {
            return &mut []; // a slice may not point at null, even an empty one
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        if self.ptr.is_null() {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.bytes / 4) }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ordinary.is_empty() {
            unsafe { let _ = ffi::glimmer_cuda_host_free_pinned(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaStream {
    pub(crate) ptr: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cuda_stream_create(&mut ptr) }, "cudaStreamCreate")?;
        Ok(Self { ptr })
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::glimmer_cuda_stream_sync(self.ptr) }, "cudaStreamSynchronize")
    }
    pub fn wait_event(&self, ev: &CudaEvent) -> Result<()> {
        check(unsafe { ffi::glimmer_cuda_stream_wait_event(self.ptr, ev.ptr) }, "cudaStreamWaitEvent")
    }
    pub fn as_raw(&self) -> *mut c_void { self.ptr }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = ffi::glimmer_cuda_stream_destroy(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaEvent {
    pub(crate) ptr: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn timing() -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cuda_timing_event_create(&mut ptr) }, "cudaEventCreate")?;
        Ok(Self { ptr })
    }
    pub fn elapsed_ms(&self, end: &Self) -> Result<f64> {
        let mut ms = 0.0;
        end.sync()?;
        check(unsafe { ffi::glimmer_cuda_elapsed_ms(self.ptr, end.ptr, &mut ms) }, "cudaEventElapsedTime")?;
        Ok(f64::from(ms))
    }
    pub fn new() -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cuda_event_create(&mut ptr) }, "cudaEventCreate")?;
        Ok(Self { ptr })
    }
    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::glimmer_cuda_event_record(self.ptr, stream.ptr) }, "cudaEventRecord")
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::glimmer_cuda_event_sync(self.ptr) }, "cudaEventSynchronize")
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = ffi::glimmer_cuda_event_destroy(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CublasHandle {
    pub(crate) ptr: *mut c_void,
}

unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    pub fn new(stream: &CudaStream) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check(unsafe { ffi::glimmer_cublas_create(&mut ptr, stream.ptr) }, "cublasCreate")?;
        Ok(Self { ptr })
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = ffi::glimmer_cublas_destroy(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaGraphExec {
    ptr: *mut c_void,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn capture<F: FnOnce() -> Result<()>>(stream: &CudaStream, f: F) -> Result<Self> {
        check(unsafe { ffi::glimmer_graph_begin_capture(stream.ptr) }, "cudaStreamBeginCapture")?;
        let res = f();
        let mut exec = ptr::null_mut();
        let end_rc = unsafe { ffi::glimmer_graph_end_capture(stream.ptr, &mut exec) };
        // Take ownership before looking at errors, so that a half-recorded graph is freed.
        let graph = Self { ptr: exec };
        res?;
        check(end_rc, "cudaStreamEndCapture")?;
        Ok(graph)
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::glimmer_graph_launch(self.ptr, stream.ptr) }, "cudaGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = ffi::glimmer_graph_destroy(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

// -----------------------------------------------------------------------------
// Safe wrappers over production sm_89 runtime kernels
// -----------------------------------------------------------------------------
pub fn rt_rmsnorm(
    stream: &CudaStream, x: &GpuBuf, w: Option<&GpuBuf>, out: &GpuBuf, rows: i32, dim: i32, eps: f32,
) -> Result<()> {
    let w_ptr = w.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    check(
        unsafe { ffi::glimmer_rt_rmsnorm(stream.ptr, x.as_f32_ptr(), w_ptr, out.as_f32_mut_ptr(), rows, dim, eps) },
        "rt_rmsnorm",
    )
}

pub fn rt_postnorm_res_add(
    stream: &CudaStream, branch: &GpuBuf, w: &GpuBuf, residual: &GpuBuf, out: &GpuBuf,
    rows: i32, dim: i32, eps: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_postnorm_res_add(
                stream.ptr, branch.as_f32_ptr(), w.as_f32_ptr(), residual.as_f32_ptr(),
                out.as_f32_mut_ptr(), rows, dim, eps,
            )
        },
        "rt_postnorm_res_add",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_postnorm_abl_res_add(
    stream: &CudaStream, branch: &GpuBuf, w: &GpuBuf, residual: &GpuBuf, q: &GpuBuf, out: &GpuBuf,
    rows: i32, dim: i32, kk: i32, k_stride: i32, abl_scale: f32, eps: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_postnorm_abl_res_add(
                stream.ptr, branch.as_f32_ptr(), w.as_f32_ptr(), residual.as_f32_ptr(), q.as_f32_ptr(),
                out.as_f32_mut_ptr(), rows, dim, kk, k_stride, abl_scale, eps,
            )
        },
        "rt_postnorm_abl_res_add",
    )
}

pub fn rt_abl_gate_dot(
    stream: &CudaStream, x_res: &GpuBuf, last_row_idx: usize, w_gate: &GpuBuf,
    out_scores: &GpuBuf, gate_idx: i32, dim: i32, bias: f32,
) -> Result<()> {
    let (row, score) = (dim as usize * 4, gate_idx as usize * 4);
    if dim <= 0 || gate_idx < 0 || (last_row_idx + 1) * row > x_res.len_bytes() || row > w_gate.len_bytes()
        || score + 4 > out_scores.len_bytes()
    {
        bail!("rt_abl_gate_dot: row {last_row_idx} or gate {gate_idx} is outside its buffer");
    }
    check(
        unsafe {
            ffi::glimmer_rt_abl_gate_dot(
                stream.ptr,
                x_res.as_f32_ptr().add(last_row_idx * (dim as usize)),
                w_gate.as_f32_ptr(),
                out_scores.as_f32_mut_ptr(),
                gate_idx,
                dim,
                bias,
            )
        },
        "rt_abl_gate_dot",
    )
}

pub fn rt_qk_norm_rope(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, q_w: &GpuBuf, k_w: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, apply_rope: bool, rope_base: f32, eps: f32,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_qk_norm_rope(
                stream.ptr, q.as_f32_mut_ptr(), k.as_f32_mut_ptr(), q_w.as_f32_ptr(), k_w.as_f32_ptr(),
                start_pos, d_pos_ptr, seq_len, if apply_rope { 1 } else { 0 }, rope_base, eps,
            )
        },
        "rt_qk_norm_rope",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_qk_norm_rope_tree(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, q_w: &GpuBuf, k_w: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, d_tree_depths: Option<&GpuBuf>,
    seq_len: i32, apply_rope: bool, rope_base: f32, eps: f32,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let d_depths_ptr = d_tree_depths.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_qk_norm_rope_tree(
                stream.ptr, q.as_f32_mut_ptr(), k.as_f32_mut_ptr(), q_w.as_f32_ptr(), k_w.as_f32_ptr(),
                start_pos, d_pos_ptr, d_depths_ptr, seq_len, if apply_rope { 1 } else { 0 }, rope_base, eps,
            )
        },
        "rt_qk_norm_rope_tree",
    )
}

pub fn rt_qk_norm_rope_batched(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, q_w: &GpuBuf, k_w: &GpuBuf,
    d_positions: &GpuBuf, batch: i32, apply_rope: bool, rope_base: f32, eps: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_qk_norm_rope_batched(
                stream.ptr, q.as_f32_mut_ptr(), k.as_f32_mut_ptr(), q_w.as_f32_ptr(), k_w.as_f32_ptr(),
                d_positions.as_ptr() as *const i32, batch, if apply_rope { 1 } else { 0 }, rope_base, eps,
            )
        },
        "rt_qk_norm_rope_batched",
    )
}

pub fn rt_sigmoid_mul(stream: &CudaStream, attn_out: &GpuBuf, gate: &GpuBuf, out: &GpuBuf, n: usize) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_sigmoid_mul(stream.ptr, attn_out.as_f32_ptr(), gate.as_f32_ptr(), out.as_f32_mut_ptr(), n) },
        "rt_sigmoid_mul",
    )
}

pub fn rt_swiglu(stream: &CudaStream, gate: &GpuBuf, up: &GpuBuf, out: &GpuBuf, n: usize) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_swiglu(stream.ptr, gate.as_f32_ptr(), up.as_f32_ptr(), out.as_f32_mut_ptr(), n) },
        "rt_swiglu",
    )
}

pub fn rt_logit_softcap_argmax(
    stream: &CudaStream, logits: &GpuBuf, vocab_size: i32, scale: f32, softcap: f32, order: VocabOrder,
    d_argmax: Option<&GpuBuf>,
) -> Result<()> {
    let out_ptr = d_argmax.map(|b| b.as_mut_ptr() as *mut u32).unwrap_or(ptr::null_mut());
    check(
        unsafe { ffi::glimmer_rt_logit_softcap_argmax(stream.ptr, logits.as_f32_mut_ptr(), vocab_size, scale, softcap, order, out_ptr) },
        "rt_logit_softcap_argmax",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_exl3_linear_ks_off(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, suh: &GpuBuf, svh: &GpuBuf, trellis: &GpuBuf,
    aux: Option<&GpuBuf>, y: &GpuBuf,
    next_suh: Option<&GpuBuf>, next_xr: Option<&GpuBuf>,
    ws_xr: &GpuBuf, ws_xr_off: usize,
    ws_z: &GpuBuf, ws_z_off: usize,
    ws_xr_tmp: &GpuBuf, ws_xi8: &GpuBuf,
    ws_wtmp: &GpuBuf, ws_sx: &GpuBuf, ws_ci32: &GpuBuf,
    m: i32, k: i32, n: i32, k2: i32, use_int8_prefill: bool, epilogue_mode: i32, skip_prerot: bool,
    ks_override: i32,
) -> Result<()> {
    let aux_ptr = aux.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    let next_suh_ptr = next_suh.map(|b| b.as_ptr()).unwrap_or(ptr::null());
    let next_xr_ptr = next_xr.map(|b| b.as_mut_ptr()).unwrap_or(ptr::null_mut());
    check(
        unsafe {
            ffi::glimmer_rt_exl3_linear_ks(
                stream.ptr, cublas.ptr,
                x.as_f32_ptr(), suh.as_ptr(), svh.as_ptr(), trellis.as_ptr(), aux_ptr, y.as_f32_mut_ptr(),
                next_suh_ptr, next_xr_ptr,
                ws_xr.at(ws_xr_off)? as *mut c_void,
                ws_z.at(ws_z_off)? as *mut f32,
                ws_xr_tmp.as_f32_mut_ptr(),
                ws_xi8.as_mut_ptr() as *mut i8, ws_wtmp.as_mut_ptr(),
                ws_sx.as_f32_mut_ptr(), ws_ci32.as_mut_ptr() as *mut i32,
                m, k, n, k2,
                if use_int8_prefill { 1 } else { 0 },
                epilogue_mode,
                if skip_prerot { 1 } else { 0 },
                ks_override,
            )
        },
        "rt_exl3_linear_ks_off",
    )
}

/// For checks: turn FP16 sums in long prompts on or off for the whole process, or go back to `GLIMMER_FP16_SUMS`.
pub fn rt_set_f16_sums(choice: Option<bool>) {
    unsafe { ffi::glimmer_rt_set_f16_sums(choice.map_or(-1, i32::from)) };
}

/// Whether a row of the main model comes out the same whatever is computed with it (`GLIMMER_SAME_ROWS=1`).
pub fn rt_same_rows() -> bool {
    unsafe { ffi::glimmer_rt_same_rows() != 0 }
}

/// Which settings change how the model's sums are rounded (`GLIMMER_SAME_ROWS`, `GLIMMER_FP16_SUMS`,
/// `GLIMMER_EXL3_BM32`). 0 if all are the usual ones.
pub fn rt_arithmetic() -> u32 {
    unsafe { ffi::glimmer_rt_arithmetic() }
}

pub fn rt_sigmoid_mul_prerot(
    stream: &CudaStream, attn_out: &GpuBuf, gate: &GpuBuf,
    next_suh: &GpuBuf, next_xr: &GpuBuf, m: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_sigmoid_mul_prerot(
                stream.ptr, attn_out.as_f32_ptr(), gate.as_f32_ptr(),
                next_suh.as_ptr(), next_xr.as_mut_ptr(), m, n,
            )
        },
        "rt_sigmoid_mul_prerot",
    )
}

pub fn rt_swiglu_prerot(
    stream: &CudaStream, gate: &GpuBuf, up: &GpuBuf,
    next_suh: &GpuBuf, next_xr: &GpuBuf, m: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_swiglu_prerot(
                stream.ptr, gate.as_f32_ptr(), up.as_f32_ptr(),
                next_suh.as_ptr(), next_xr.as_mut_ptr(), m, n,
            )
        },
        "rt_swiglu_prerot",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_exl3_linear_fused(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, suh: &GpuBuf, svh: &GpuBuf, trellis: &GpuBuf,
    aux: Option<&GpuBuf>, y: &GpuBuf,
    next_suh: Option<&GpuBuf>, next_xr: Option<&GpuBuf>,
    ws_xr: &GpuBuf, ws_z: &GpuBuf, ws_xr_tmp: &GpuBuf, ws_xi8: &GpuBuf,
    ws_wtmp: &GpuBuf, ws_sx: &GpuBuf, ws_ci32: &GpuBuf,
    m: i32, k: i32, n: i32, k2: i32, use_int8_prefill: bool, epilogue_mode: i32, skip_prerot: bool,
) -> Result<()> {
    let aux_ptr = aux.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    let next_suh_ptr = next_suh.map(|b| b.as_ptr()).unwrap_or(ptr::null());
    let next_xr_ptr = next_xr.map(|b| b.as_mut_ptr()).unwrap_or(ptr::null_mut());
    check(
        unsafe {
            ffi::glimmer_rt_exl3_linear_fused(
                stream.ptr, cublas.ptr,
                x.as_f32_ptr(), suh.as_ptr(), svh.as_ptr(), trellis.as_ptr(), aux_ptr, y.as_f32_mut_ptr(),
                next_suh_ptr, next_xr_ptr,
                ws_xr.as_mut_ptr(), ws_z.as_f32_mut_ptr(), ws_xr_tmp.as_f32_mut_ptr(),
                ws_xi8.as_mut_ptr() as *mut i8, ws_wtmp.as_mut_ptr(),
                ws_sx.as_f32_mut_ptr(), ws_ci32.as_mut_ptr() as *mut i32,
                m, k, n, k2,
                if use_int8_prefill { 1 } else { 0 },
                epilogue_mode,
                if skip_prerot { 1 } else { 0 },
            )
        },
        "rt_exl3_linear_fused",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_exl3_linear_epilogue(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, suh: &GpuBuf, svh: &GpuBuf, trellis: &GpuBuf,
    aux: Option<&GpuBuf>, y: &GpuBuf,
    ws_xr: &GpuBuf, ws_z: &GpuBuf, ws_xr_tmp: &GpuBuf, ws_xi8: &GpuBuf,
    ws_wtmp: &GpuBuf, ws_sx: &GpuBuf, ws_ci32: &GpuBuf,
    m: i32, k: i32, n: i32, k2: i32, use_int8_prefill: bool, epilogue_mode: i32,
) -> Result<()> {
    let aux_ptr = aux.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_exl3_linear_epilogue(
                stream.ptr, cublas.ptr,
                x.as_f32_ptr(), suh.as_ptr(), svh.as_ptr(), trellis.as_ptr(), aux_ptr, y.as_f32_mut_ptr(),
                ws_xr.as_mut_ptr(), ws_z.as_f32_mut_ptr(), ws_xr_tmp.as_f32_mut_ptr(),
                ws_xi8.as_mut_ptr() as *mut i8, ws_wtmp.as_mut_ptr(),
                ws_sx.as_f32_mut_ptr(), ws_ci32.as_mut_ptr() as *mut i32,
                m, k, n, k2, if use_int8_prefill { 1 } else { 0 }, epilogue_mode,
            )
        },
        "rt_exl3_linear_epilogue",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_exl3_linear(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, suh: &GpuBuf, svh: &GpuBuf, trellis: &GpuBuf, y: &GpuBuf,
    ws_xr: &GpuBuf, ws_z: &GpuBuf, ws_xr_tmp: &GpuBuf, ws_xi8: &GpuBuf,
    ws_wtmp: &GpuBuf, ws_sx: &GpuBuf, ws_ci32: &GpuBuf,
    m: i32, k: i32, n: i32, k2: i32, use_int8_prefill: bool,
) -> Result<()> {
    rt_exl3_linear_epilogue(
        stream, cublas, x, suh, svh, trellis, None, y,
        ws_xr, ws_z, ws_xr_tmp, ws_xi8, ws_wtmp, ws_sx, ws_ci32,
        m, k, n, k2, use_int8_prefill, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q6k_linear(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, w_q6k: &GpuBuf, y: &GpuBuf, ws_w16: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32,
) -> Result<()> {
    // Above 16 rows the kernel first expands the whole matrix to FP16 in `ws_w16`.
    let expanded = k as usize * n as usize * 2;
    if m > 16 && expanded > ws_w16.len_bytes() {
        bail!("rt_q6k_linear: {m} rows need {expanded} bytes of scratch, but only {} are available", ws_w16.len_bytes());
    }
    check(
        unsafe {
            ffi::glimmer_rt_q6k_linear(
                stream.ptr, cublas.ptr, x.as_f32_ptr(), w_q6k.as_ptr(), y.as_f32_mut_ptr(),
                ws_w16.as_mut_ptr(), ws_x16.as_mut_ptr(), m, k, n,
            )
        },
        "rt_q6k_linear",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, w_f16: &GpuBuf, y: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_f16_linear(
                stream.ptr, cublas.ptr, x.as_f32_ptr(), w_f16.as_ptr(), y.as_f32_mut_ptr(),
                ws_x16.as_mut_ptr(), m, k, n,
            )
        },
        "rt_f16_linear",
    )
}

/// Like [`rt_f16_linear`], but each row comes out the same whatever is computed with it. `ws_parts` holds up to 16
/// sums for every output, and may be `y`.
#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear_rows(
    stream: &CudaStream, x: &GpuBuf, w_f16: &GpuBuf, y: &GpuBuf, ws_x16: &GpuBuf, ws_parts: &GpuBuf, m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_f16_linear_rows(
                stream.ptr, x.as_f32_ptr(), w_f16.as_ptr(), y.as_f32_mut_ptr(), ws_x16.as_mut_ptr(),
                ws_parts.as_f32_mut_ptr(), ws_parts.len_bytes(), m, k, n,
            )
        },
        "rt_f16_linear_rows",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_attn(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_ring: &GpuBuf, v_ring: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_swa_attn(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_ring.as_mut_ptr(), v_ring.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, d_pos_ptr, seq_len, swa_ring, window,
            )
        },
        "rt_swa_attn",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_attn_q4(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, max_ctx: i32, use_tc_v2: bool,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_global_attn_q4(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, d_pos_ptr, seq_len, max_ctx, if use_tc_v2 { 1 } else { 0 },
            )
        },
        "rt_global_attn_q4",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_attn_slot(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_pool: &GpuBuf, v_pool: &GpuBuf, slot_byte_off: usize,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_swa_attn(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_pool.at(slot_byte_off)? as *mut c_void,
                v_pool.at(slot_byte_off)? as *mut c_void,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, d_pos_ptr, seq_len, swa_ring, window,
            )
        },
        "rt_swa_attn_slot",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_attn_tree(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_pool: &GpuBuf, v_pool: &GpuBuf, slot_byte_off: usize,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, d_slot: Option<&GpuBuf>,
    d_tree_depths: Option<&GpuBuf>, d_tree_masks: Option<&GpuBuf>,
    seq_len: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    let d_pos_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let d_slot_ptr = d_slot.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let d_depths_ptr = d_tree_depths.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let d_masks_ptr = d_tree_masks.map(|b| b.as_ptr() as *const u32).unwrap_or(ptr::null());
    let off = if d_slot.is_some() { 0 } else { slot_byte_off };
    check(
        unsafe {
            ffi::glimmer_rt_swa_attn_tree(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_pool.at(off)? as *mut c_void,
                v_pool.at(off)? as *mut c_void,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, d_pos_ptr, d_slot_ptr, d_depths_ptr, d_masks_ptr,
                seq_len, swa_ring, window,
            )
        },
        "rt_swa_attn_tree",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_decode_batched_tree(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_pool: &GpuBuf, v_pool: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_slots: &GpuBuf, d_positions: &GpuBuf,
    d_rope_positions: Option<&GpuBuf>, d_tree_base: Option<&GpuBuf>, d_tree_masks: Option<&GpuBuf>,
    batch: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    let drp = d_rope_positions.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dtb = d_tree_base.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dtm = d_tree_masks.map(|b| b.as_ptr() as *const u32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_swa_decode_batched_tree(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_pool.as_mut_ptr(), v_pool.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_slots.as_ptr() as *const i32, d_positions.as_ptr() as *const i32,
                drp, dtb, dtm, batch, swa_ring, window,
            )
        },
        "rt_swa_decode_batched_tree",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_decode_batched(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_pool: &GpuBuf, v_pool: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_slots: &GpuBuf, d_positions: &GpuBuf, batch: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_swa_decode_batched(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_pool.as_mut_ptr(), v_pool.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_slots.as_ptr() as *const i32, d_positions.as_ptr() as *const i32,
                batch, swa_ring, window,
            )
        },
        "rt_swa_decode_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_prefill_q4_paged(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    d_block_table: &GpuBuf, o: &GpuBuf, start_pos: i32, seq_len: i32, max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_global_prefill_q4_paged(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                d_block_table.as_ptr() as *const i32, o.as_f32_mut_ptr(), start_pos, seq_len, max_ctx,
            )
        },
        "rt_global_prefill_q4_paged",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_verify_q4_paged(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    d_block_table: &GpuBuf, part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, max_ctx: i32,
) -> Result<()> {
    let dp = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_global_verify_q4_paged(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                d_block_table.as_ptr() as *const i32,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, dp, seq_len, max_ctx,
            )
        },
        "rt_global_verify_q4_paged",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_verify_q4_paged_tree(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    d_block_table: &GpuBuf, part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, d_tree_masks: Option<&GpuBuf>, seq_len: i32, max_ctx: i32,
) -> Result<()> {
    let dp = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dm = d_tree_masks.map(|b| b.as_ptr() as *const u32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_global_verify_q4_paged_tree(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                d_block_table.as_ptr() as *const i32,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, dp, dm, seq_len, max_ctx,
            )
        },
        "rt_global_verify_q4_paged_tree",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_decode_q4_paged_batched_tree(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_block_tables: &GpuBuf, bt_stride: i32, d_positions: &GpuBuf,
    d_tree_base: Option<&GpuBuf>, d_tree_masks: Option<&GpuBuf>,
    batch: i32, max_ctx: i32, use_tc_v2: bool,
) -> Result<()> {
    let dtb = d_tree_base.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dtm = d_tree_masks.map(|b| b.as_ptr() as *const u32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_global_decode_q4_paged_batched_tree(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_block_tables.as_ptr() as *const i32, bt_stride, d_positions.as_ptr() as *const i32,
                dtb, dtm, batch, max_ctx, if use_tc_v2 { 1 } else { 0 },
            )
        },
        "rt_global_decode_q4_paged_batched_tree",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_decode_q4_paged_batched_qtiled(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_block_tables: &GpuBuf, bt_stride: i32, d_positions: &GpuBuf,
    d_tree_base: Option<&GpuBuf>, d_tree_masks: Option<&GpuBuf>,
    d_tile_row_start: &GpuBuf, d_tile_row_count: &GpuBuf,
    max_tiles: i32, batch: i32, max_ctx: i32,
) -> Result<()> {
    let dtb = d_tree_base.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dtm = d_tree_masks.map(|b| b.as_ptr() as *const u32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_global_decode_q4_paged_batched_qtiled(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_block_tables.as_ptr() as *const i32, bt_stride, d_positions.as_ptr() as *const i32,
                dtb, dtm,
                d_tile_row_start.as_ptr() as *const i32,
                d_tile_row_count.as_ptr() as *const i32,
                max_tiles, batch, max_ctx,
            )
        },
        "rt_global_decode_q4_paged_batched_qtiled",
    )
}

pub fn rt_swa_compact_f16_slot(
    stream: &CudaStream, k_pool: &GpuBuf, v_pool: &GpuBuf, slot_byte_off: usize,
    d_path: &GpuBuf, n_commit: i32, base_pos: i32, swa_ring: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_swa_compact_f16(
                stream.ptr,
                k_pool.at(slot_byte_off)? as *mut c_void,
                v_pool.at(slot_byte_off)? as *mut c_void,
                d_path.as_ptr() as *const i32, n_commit, base_pos, swa_ring,
            )
        },
        "rt_swa_compact_f16_slot",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_compact_f16_all_layers(
    stream: &CudaStream, d_k_rings: &GpuBuf, d_v_rings: &GpuBuf, n_swa_layers: i32,
    slot_idx: i32, d_path: &GpuBuf, n_commit: i32, base_pos: i32, swa_ring: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_swa_compact_f16_all_layers(
                stream.ptr,
                d_k_rings.as_ptr() as *const *mut c_void,
                d_v_rings.as_ptr() as *const *mut c_void,
                n_swa_layers,
                slot_idx,
                d_path.as_ptr() as *const i32,
                n_commit,
                base_pos,
                swa_ring,
            )
        },
        "rt_swa_compact_f16_all_layers",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_compact_q4_paged(
    stream: &CudaStream, k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    d_block_table: &GpuBuf, bt_byte_off: usize, d_path: &GpuBuf, n_commit: i32, base_pos: i32, max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_global_compact_q4_paged(
                stream.ptr, k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                d_block_table.at(bt_byte_off)? as *const i32,
                d_path.as_ptr() as *const i32, n_commit, base_pos, max_ctx,
            )
        },
        "rt_global_compact_q4_paged",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_compact_q4_paged_all_layers(
    stream: &CudaStream,
    d_k_qs_arr: &GpuBuf, d_k_sc_arr: &GpuBuf,
    d_v_qs_arr: &GpuBuf, d_v_sc_arr: &GpuBuf,
    n_glob_layers: i32,
    d_block_table: &GpuBuf, bt_byte_off: usize, d_path: &GpuBuf,
    n_commit: i32, base_pos: i32, max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_global_compact_q4_paged_all_layers(
                stream.ptr,
                d_k_qs_arr.as_ptr() as *const *mut c_void,
                d_k_sc_arr.as_ptr() as *const *mut c_void,
                d_v_qs_arr.as_ptr() as *const *mut c_void,
                d_v_sc_arr.as_ptr() as *const *mut c_void,
                n_glob_layers,
                d_block_table.at(bt_byte_off)? as *const i32,
                d_path.as_ptr() as *const i32,
                n_commit,
                base_pos,
                max_ctx,
            )
        },
        "rt_global_compact_q4_paged_all_layers",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_global_decode_q4_paged_batched(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_block_tables: &GpuBuf, bt_stride: i32, d_positions: &GpuBuf, batch: i32, max_ctx: i32,
    use_tc_v2: bool,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_global_decode_q4_paged_batched(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_block_tables.as_ptr() as *const i32, bt_stride, d_positions.as_ptr() as *const i32,
                batch, max_ctx, if use_tc_v2 { 1 } else { 0 },
            )
        },
        "rt_global_decode_q4_paged_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_attn_q8_slot(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    qs_byte_off: usize, sc_byte_off: usize,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    let dp = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_swa_attn_q8(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs.at(qs_byte_off)? as *mut c_void,
                k_sc.at(sc_byte_off)? as *mut c_void,
                v_qs.at(qs_byte_off)? as *mut c_void,
                v_sc.at(sc_byte_off)? as *mut c_void,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                start_pos, dp, seq_len, swa_ring, window,
            )
        },
        "rt_swa_attn_q8_slot",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_swa_decode_batched_q8(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf,
    k_qs_pool: &GpuBuf, k_sc_pool: &GpuBuf, v_qs_pool: &GpuBuf, v_sc_pool: &GpuBuf,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_slots: &GpuBuf, d_positions: &GpuBuf, batch: i32, swa_ring: i32, window: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_swa_decode_batched_q8(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(),
                k_qs_pool.as_mut_ptr(), k_sc_pool.as_mut_ptr(), v_qs_pool.as_mut_ptr(), v_sc_pool.as_mut_ptr(),
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(), o.as_f32_mut_ptr(),
                d_slots.as_ptr() as *const i32, d_positions.as_ptr() as *const i32,
                batch, swa_ring, window,
            )
        },
        "rt_swa_decode_batched_q8",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_kv_park_pages_layer(
    stream: &CudaStream, k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    dst: &PinnedHostBuf, dst_byte_off: usize, pages: &[i32], max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_kv_park_pages_layer(
                stream.ptr, k_qs.as_ptr(), k_sc.as_ptr(), v_qs.as_ptr(), v_sc.as_ptr(),
                dst.at(dst_byte_off)? as *mut c_void,
                pages.as_ptr(), pages.len() as i32, max_ctx,
            )
        },
        "rt_kv_park_pages_layer",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_kv_restore_pages_layer(
    stream: &CudaStream, k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    src: &PinnedHostBuf, src_byte_off: usize, pages: &[i32], max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_kv_restore_pages_layer(
                stream.ptr, k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                src.at(src_byte_off)? as *const c_void,
                pages.as_ptr(), pages.len() as i32, max_ctx,
            )
        },
        "rt_kv_restore_pages_layer",
    )
}

pub fn rt_kv_park_global_layer(
    stream: &CudaStream, k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    dst: &PinnedHostBuf, dst_byte_off: usize, seq_len: i32, max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_kv_park_global_layer(
                stream.ptr, k_qs.as_ptr(), k_sc.as_ptr(), v_qs.as_ptr(), v_sc.as_ptr(),
                dst.at(dst_byte_off)? as *mut c_void,
                seq_len, max_ctx,
            )
        },
        "rt_kv_park_global_layer",
    )
}

pub fn rt_kv_restore_global_layer(
    stream: &CudaStream, k_qs: &GpuBuf, k_sc: &GpuBuf, v_qs: &GpuBuf, v_sc: &GpuBuf,
    src: &PinnedHostBuf, src_byte_off: usize, seq_len: i32, max_ctx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_kv_restore_global_layer(
                stream.ptr, k_qs.as_mut_ptr(), k_sc.as_mut_ptr(), v_qs.as_mut_ptr(), v_sc.as_mut_ptr(),
                src.at(src_byte_off)? as *const c_void,
                seq_len, max_ctx,
            )
        },
        "rt_kv_restore_global_layer",
    )
}

// -----------------------------------------------------------------------------
// Phase 3 DFlash 2 & M<=16 verification safe wrappers
// -----------------------------------------------------------------------------
pub fn rt_repack_kquant(
    stream: &CudaStream, src: &GpuBuf, dst: &GpuBuf, n: i32, nb: i32, qtype: i32,
) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_repack_kquant(stream.ptr, src.as_ptr(), dst.as_mut_ptr(), n, nb, qtype) },
        "rt_repack_kquant",
    )
}

pub fn rt_repack_q6k_permuted(
    stream: &CudaStream, src: &GpuBuf, dst: &GpuBuf, d_perm_to_vocab: &GpuBuf, n: i32, nb: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_repack_q6k_permuted(
                stream.ptr, src.as_ptr(), dst.as_mut_ptr(), d_perm_to_vocab.as_ptr() as *const u32, n, nb,
            )
        },
        "rt_repack_q6k_permuted",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q6k_gemm_m16_sub(
    stream: &CudaStream, x: &GpuBuf, w_q6k: &GpuBuf, y: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n_out: i32, n_stride: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_q6k_gemm_m16_sub(
                stream.ptr, x.as_f32_ptr(), w_q6k.as_ptr(), y.as_f32_mut_ptr(), ws_x16.as_mut_ptr(),
                m, k, n_out, n_stride,
            )
        },
        "rt_q6k_gemm_m16_sub",
    )
}

pub fn rt_dflash_compact_taps(
    stream: &CudaStream, taps: &GpuBuf, d_path: &GpuBuf, n_commit: i32, tap_dim: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_dflash_compact_taps(
                stream.ptr, taps.as_f32_mut_ptr(), d_path.as_ptr() as *const i32, n_commit, tap_dim,
            )
        },
        "rt_dflash_compact_taps",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q2k_linear_xoff(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, ws_x16_off: usize, m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_q2k_linear(
                stream.ptr, cublas.ptr, x.as_f32_ptr(), w.as_ptr(), y.as_f32_mut_ptr(),
                ws_w16.as_mut_ptr(), ws_w16.len_bytes(),
                ws_x16.at(ws_x16_off)? as *mut c_void,
                m, k, n,
            )
        },
        "rt_q2k_linear_xoff",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q2k_linear(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, m: i32, k: i32, n: i32,
) -> Result<()> {
    rt_q2k_linear_xoff(stream, cublas, x, w, y, ws_w16, ws_x16, 0, m, k, n)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q3k_linear_xoff(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, ws_x16_off: usize, m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_q3k_linear(
                stream.ptr, cublas.ptr, x.as_f32_ptr(), w.as_ptr(), y.as_f32_mut_ptr(),
                ws_w16.as_mut_ptr(), ws_w16.len_bytes(),
                ws_x16.at(ws_x16_off)? as *mut c_void,
                m, k, n,
            )
        },
        "rt_q3k_linear_xoff",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q3k_linear(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, m: i32, k: i32, n: i32,
) -> Result<()> {
    rt_q3k_linear_xoff(stream, cublas, x, w, y, ws_w16, ws_x16, 0, m, k, n)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q4k_linear_xoff(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, ws_x16_off: usize, m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_q4k_linear(
                stream.ptr, cublas.ptr, x.as_f32_ptr(), w.as_ptr(), y.as_f32_mut_ptr(),
                ws_w16.as_mut_ptr(), ws_w16.len_bytes(),
                ws_x16.at(ws_x16_off)? as *mut c_void,
                m, k, n,
            )
        },
        "rt_q4k_linear_xoff",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q4k_linear(
    stream: &CudaStream, cublas: &CublasHandle, x: &GpuBuf, w: &GpuBuf, y: &GpuBuf,
    ws_w16: &GpuBuf, ws_x16: &GpuBuf, m: i32, k: i32, n: i32,
) -> Result<()> {
    rt_q4k_linear_xoff(stream, cublas, x, w, y, ws_w16, ws_x16, 0, m, k, n)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_q6k_gemm_m16(
    stream: &CudaStream, x: &GpuBuf, w_q6k: &GpuBuf, y: &GpuBuf, ws_x16: &GpuBuf, m: i32, k: i32, n: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_q6k_gemm_m16(
                stream.ptr, x.as_f32_ptr(), w_q6k.as_ptr(), y.as_f32_mut_ptr(), ws_x16.as_mut_ptr(), m, k, n,
            )
        },
        "rt_q6k_gemm_m16",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_batch_softcap_argmax(
    stream: &CudaStream, logits: &GpuBuf, m: i32, vocab_size: i32, scale: f32, softcap: f32,
    apply_softcap: bool, order: VocabOrder, d_argmax_out: Option<&GpuBuf>, ws_tmp: Option<&GpuBuf>,
) -> Result<()> {
    let out_ptr = d_argmax_out.map(|b| b.as_mut_ptr() as *mut u32).unwrap_or(ptr::null_mut());
    let tmp_ptr = ws_tmp.map(|b| b.as_mut_ptr()).unwrap_or(ptr::null_mut());
    check(
        unsafe {
            ffi::glimmer_rt_batch_softcap_argmax(
                stream.ptr, logits.as_f32_mut_ptr(), m, vocab_size, scale, softcap,
                if apply_softcap { 1 } else { 0 }, order, out_ptr, tmp_ptr,
            )
        },
        "rt_batch_softcap_argmax",
    )
}

pub fn rt_batch_top16(
    stream: &CudaStream, logits: &GpuBuf, m: i32, vocab_size: i32,
    d_top_ids: &GpuBuf, d_top_vals: &GpuBuf, ws_tmp: &GpuBuf,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_batch_top16(
                stream.ptr, logits.as_f32_ptr(), m, vocab_size,
                d_top_ids.as_mut_ptr() as *mut u32, d_top_vals.as_f32_mut_ptr(),
                ws_tmp.as_mut_ptr(),
            )
        },
        "rt_batch_top16",
    )
}

pub fn rt_batch_top64(
    stream: &CudaStream, logits: &GpuBuf, m: i32, vocab_size: i32, order: VocabOrder,
    d_top_ids: &GpuBuf, d_top_vals: &GpuBuf, ws_tmp: &GpuBuf,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_batch_top64(
                stream.ptr, logits.as_f32_ptr(), m, vocab_size, order,
                d_top_ids.as_mut_ptr() as *mut u32, d_top_vals.as_f32_mut_ptr(),
                ws_tmp.as_mut_ptr(),
            )
        },
        "rt_batch_top64",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_batch_softcap_top64(
    stream: &CudaStream, logits: &GpuBuf, m: i32, vocab_size: i32, scale: f32, softcap: f32,
    order: VocabOrder, d_top_ids: &GpuBuf, d_top_vals: &GpuBuf, ws_tmp: &GpuBuf,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_batch_softcap_top64(
                stream.ptr, logits.as_f32_mut_ptr(), m, vocab_size, scale, softcap, order,
                d_top_ids.as_mut_ptr() as *mut u32, d_top_vals.as_f32_mut_ptr(),
                ws_tmp.as_mut_ptr(),
            )
        },
        "rt_batch_softcap_top64",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_conv(
    stream: &CudaStream, x: &GpuBuf, dyn_w: &GpuBuf, base: &GpuBuf, out: &GpuBuf,
    b: i32, e: i32, g: i32, side: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_dflash_conv(
                stream.ptr, x.as_f32_ptr(), dyn_w.as_f32_ptr(), base.as_f32_ptr(), out.as_f32_mut_ptr(),
                b, e, g, side,
            )
        },
        "rt_dflash_conv",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_conv_batched(
    stream: &CudaStream, x: &GpuBuf, dyn_w: &GpuBuf, base: &GpuBuf, out: &GpuBuf,
    b_total: i32, seq_len: i32, e: i32, g: i32, side: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_dflash_conv_batched(
                stream.ptr, x.as_f32_ptr(), dyn_w.as_f32_ptr(), base.as_f32_ptr(), out.as_f32_mut_ptr(),
                b_total, seq_len, e, g, side,
            )
        },
        "rt_dflash_conv_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_qk_norm_rope_neox(
    stream: &CudaStream, q: Option<&GpuBuf>, k: &GpuBuf, q_w: Option<&GpuBuf>, k_w: &GpuBuf,
    n_q: i32, n_kv: i32, start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, rope_base: f32, eps: f32,
) -> Result<()> {
    let q_ptr = q.map(|b| b.as_f32_mut_ptr()).unwrap_or(ptr::null_mut());
    let qw_ptr = q_w.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    let dp_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_dflash_qk_norm_rope_neox(
                stream.ptr, q_ptr, k.as_f32_mut_ptr(), qw_ptr, k_w.as_f32_ptr(),
                n_q, n_kv, start_pos, dp_ptr, seq_len, rope_base, eps,
            )
        },
        "rt_dflash_qk_norm_rope_neox",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_qk_norm_rope_neox_batched(
    stream: &CudaStream, q: Option<&GpuBuf>, k: &GpuBuf, q_w: Option<&GpuBuf>, k_w: &GpuBuf,
    n_q: i32, n_kv: i32, d_positions: &GpuBuf, total_rows: i32, rope_base: f32, eps: f32,
) -> Result<()> {
    let q_ptr = q.map(|b| b.as_f32_mut_ptr()).unwrap_or(ptr::null_mut());
    let qw_ptr = q_w.map(|b| b.as_f32_ptr()).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_dflash_qk_norm_rope_neox_batched(
                stream.ptr, q_ptr, k.as_f32_mut_ptr(), qw_ptr, k_w.as_f32_ptr(),
                n_q, n_kv, d_positions.as_ptr() as *const i32, total_rows, rope_base, eps,
            )
        },
        "rt_dflash_qk_norm_rope_neox_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_ring_append_batched(
    stream: &CudaStream, k: &GpuBuf, v: &GpuBuf, k_ring_pool: &GpuBuf, v_ring_pool: &GpuBuf,
    slot_stride_halfs: usize, d_df_slots: &GpuBuf, d_positions: &GpuBuf, total_rows: i32, ring_size: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_dflash_ring_append_batched(
                stream.ptr, k.as_f32_ptr(), v.as_f32_ptr(),
                k_ring_pool.as_mut_ptr(), v_ring_pool.as_mut_ptr(), slot_stride_halfs,
                d_df_slots.as_ptr() as *const i32, d_positions.as_ptr() as *const i32,
                total_rows, ring_size,
            )
        },
        "rt_dflash_ring_append_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_attn_noncausal_batched(
    stream: &CudaStream, q: &GpuBuf, k_blk: &GpuBuf, v_blk: &GpuBuf,
    k_ring_pool: &GpuBuf, v_ring_pool: &GpuBuf, slot_stride_halfs: usize,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    d_seq_df_slots: &GpuBuf, d_seq_base_pos: &GpuBuf, d_seq_min_pos: Option<&GpuBuf>,
    n_seqs: i32, seq_len: i32, ring_size: i32, window: i32,
) -> Result<()> {
    let dmin_ptr = d_seq_min_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_dflash_attn_noncausal_batched(
                stream.ptr, q.as_f32_ptr(), k_blk.as_f32_ptr(), v_blk.as_f32_ptr(),
                k_ring_pool.as_ptr(), v_ring_pool.as_ptr(), slot_stride_halfs,
                part_o.as_f32_mut_ptr(), part_m.as_f32_mut_ptr(), part_l.as_f32_mut_ptr(),
                o.as_f32_mut_ptr(),
                d_seq_df_slots.as_ptr() as *const i32, d_seq_base_pos.as_ptr() as *const i32,
                dmin_ptr,
                n_seqs, seq_len, ring_size, window,
            )
        },
        "rt_dflash_attn_noncausal_batched",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_ring_append(
    stream: &CudaStream, k: &GpuBuf, v: &GpuBuf, k_ring: &GpuBuf, v_ring: &GpuBuf,
    start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, ring_size: i32,
) -> Result<()> {
    rt_dflash_ring_append_slot(stream, k, v, k_ring, v_ring, 0, start_pos, d_pos, seq_len, ring_size)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_ring_append_slot(
    stream: &CudaStream, k: &GpuBuf, v: &GpuBuf, k_ring: &GpuBuf, v_ring: &GpuBuf,
    slot_byte_off: usize, start_pos: i32, d_pos: Option<&GpuBuf>, seq_len: i32, ring_size: i32,
) -> Result<()> {
    let dp_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_dflash_ring_append(
                stream.ptr,
                k.as_f32_ptr(),
                v.as_f32_ptr(),
                k_ring.at(slot_byte_off)? as *mut c_void,
                v_ring.at(slot_byte_off)? as *mut c_void,
                start_pos,
                dp_ptr,
                seq_len,
                ring_size,
            )
        },
        "rt_dflash_ring_append_slot",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_attn_noncausal(
    stream: &CudaStream, q: &GpuBuf, k_blk: &GpuBuf, v_blk: &GpuBuf,
    k_ring: &GpuBuf, v_ring: &GpuBuf, part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    base_pos: i32, d_pos: Option<&GpuBuf>, d_min_pos: Option<&GpuBuf>, b: i32, ring_size: i32, window: i32,
) -> Result<()> {
    rt_dflash_attn_noncausal_slot(
        stream, q, k_blk, v_blk, k_ring, v_ring, 0, part_o, part_m, part_l, o, base_pos, d_pos, d_min_pos, b, ring_size, window,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_dflash_attn_noncausal_slot(
    stream: &CudaStream, q: &GpuBuf, k_blk: &GpuBuf, v_blk: &GpuBuf,
    k_ring: &GpuBuf, v_ring: &GpuBuf, slot_byte_off: usize,
    part_o: &GpuBuf, part_m: &GpuBuf, part_l: &GpuBuf, o: &GpuBuf,
    base_pos: i32, d_pos: Option<&GpuBuf>, d_min_pos: Option<&GpuBuf>, b: i32, ring_size: i32, window: i32,
) -> Result<()> {
    let dp_ptr = d_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let dmin_ptr = d_min_pos.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_dflash_attn_noncausal(
                stream.ptr,
                q.as_f32_ptr(),
                k_blk.as_f32_ptr(),
                v_blk.as_f32_ptr(),
                k_ring.at(slot_byte_off)? as *const c_void,
                v_ring.at(slot_byte_off)? as *const c_void,
                part_o.as_f32_mut_ptr(),
                part_m.as_f32_mut_ptr(),
                part_l.as_f32_mut_ptr(),
                o.as_f32_mut_ptr(),
                base_pos,
                dp_ptr,
                dmin_ptr,
                b,
                ring_size,
                window,
            )
        },
        "rt_dflash_attn_noncausal_slot",
    )
}

pub fn rt_dflash_copy_tap(
    stream: &CudaStream, src: &GpuBuf, dst_concat: &GpuBuf, m: i32, e: i32, n_taps: i32, tap_idx: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_dflash_copy_tap(
                stream.ptr, src.as_f32_ptr(), dst_concat.as_f32_mut_ptr(), m, e, n_taps, tap_idx,
            )
        },
        "rt_dflash_copy_tap",
    )
}

pub fn rt_add_f32(stream: &CudaStream, a: &GpuBuf, b: &GpuBuf, out: &GpuBuf, n: usize) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_add_f32(stream.ptr, a.as_f32_ptr(), b.as_f32_ptr(), out.as_f32_mut_ptr(), n) },
        "rt_add_f32",
    )
}

// -----------------------------------------------------------------------------
// Phase 5 Vision & Video ViT safe wrappers
// -----------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
pub fn rt_vit_layernorm(
    stream: &CudaStream, x: &GpuBuf, w: &GpuBuf, b: &GpuBuf, out: &GpuBuf,
    rows: i32, dim: i32, eps: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_layernorm(
                stream.ptr, x.as_f32_ptr(), w.as_f32_ptr(), b.as_f32_ptr(),
                out.as_f32_mut_ptr(), rows, dim, eps,
            )
        },
        "rt_vit_layernorm",
    )
}

pub fn rt_vit_add_bias(stream: &CudaStream, y: &GpuBuf, bias: &GpuBuf, rows: i32, dim: i32) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_vit_add_bias(stream.ptr, y.as_f32_mut_ptr(), bias.as_f32_ptr(), rows, dim) },
        "rt_vit_add_bias",
    )
}

pub fn rt_vit_gelu_erf(stream: &CudaStream, x: &GpuBuf, n: usize) -> Result<()> {
    check(unsafe { ffi::glimmer_rt_vit_gelu_erf(stream.ptr, x.as_f32_mut_ptr(), n) }, "rt_vit_gelu_erf")
}

pub fn rt_vit_rope_2d(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, pos_w: &GpuBuf, pos_h: &GpuBuf, n_tok: i32, rope_base: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_rope_2d(
                stream.ptr, q.as_f32_mut_ptr(), k.as_f32_mut_ptr(),
                pos_w.as_ptr() as *const i32, pos_h.as_ptr() as *const i32, n_tok, rope_base,
            )
        },
        "rt_vit_rope_2d",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_vit_attn(
    stream: &CudaStream, q: &GpuBuf, k: &GpuBuf, v: &GpuBuf, o: &GpuBuf, kv16_scratch: &GpuBuf,
    win_start: Option<&GpuBuf>, win_end: Option<&GpuBuf>, n_tok: i32, is_global: bool,
) -> Result<()> {
    let ws = win_start.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    let we = win_end.map(|b| b.as_ptr() as *const i32).unwrap_or(ptr::null());
    check(
        unsafe {
            ffi::glimmer_rt_vit_attn(
                stream.ptr, q.as_f32_ptr(), k.as_f32_ptr(), v.as_f32_ptr(), o.as_f32_mut_ptr(),
                kv16_scratch.as_mut_ptr(),
                ws, we, n_tok, if is_global { 1 } else { 0 },
            )
        },
        "rt_vit_attn",
    )
}

pub fn rt_vit_gather_rows(
    stream: &CudaStream, src: &GpuBuf, perm: &GpuBuf, dst: &GpuBuf, n_rows: i32, dim: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_gather_rows(
                stream.ptr, src.as_f32_ptr(), perm.as_ptr() as *const i32, dst.as_f32_mut_ptr(), n_rows, dim,
            )
        },
        "rt_vit_gather_rows",
    )
}

pub fn rt_vit_avgpool_2x2(
    stream: &CudaStream, src: &GpuBuf, dst: &GpuBuf, grid_w: i32, grid_h: i32, c: i32,
) -> Result<()> {
    check(
        unsafe { ffi::glimmer_rt_vit_avgpool_2x2(stream.ptr, src.as_f32_ptr(), dst.as_f32_mut_ptr(), grid_w, grid_h, c) },
        "rt_vit_avgpool_2x2",
    )
}

pub fn rt_vit_pixel_shuffle(
    stream: &CudaStream, src: &GpuBuf, ds_perm: &GpuBuf, dst: &GpuBuf, n_out: i32, c: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_pixel_shuffle(
                stream.ptr, src.as_f32_ptr(), ds_perm.as_ptr() as *const i32, dst.as_f32_mut_ptr(), n_out, c,
            )
        },
        "rt_vit_pixel_shuffle",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear_beta(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, w_f16: &GpuBuf, y: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32, beta: f32,
) -> Result<()> {
    rt_f16_linear_beta_off(stream, cublas, x, w_f16, 0, y, ws_x16, m, k, n, beta)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear_beta_off(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, w_f16: &GpuBuf, w_byte_off: usize, y: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32, beta: f32,
) -> Result<()> {
    rt_f16_linear_beta_xy_off(stream, cublas, x, 0, w_f16, w_byte_off, y, 0, ws_x16, m, k, n, beta)
}

#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear_beta_xy_off(
    stream: &CudaStream, cublas: &CublasHandle,
    x: &GpuBuf, x_byte_off: usize, w_f16: &GpuBuf, w_byte_off: usize,
    y: &GpuBuf, y_byte_off: usize, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32, beta: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_f16_linear_beta(
                stream.ptr,
                cublas.ptr,
                x.at(x_byte_off)? as *const f32,
                w_f16.at(w_byte_off)? as *const c_void,
                y.at(y_byte_off)? as *mut f32,
                ws_x16.as_mut_ptr(),
                m,
                k,
                n,
                beta,
            )
        },
        "rt_f16_linear_beta_xy_off",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_vit_layernorm_off(
    stream: &CudaStream, x: &GpuBuf, w_buf: &GpuBuf, w_off: usize, b_buf: &GpuBuf, b_off: usize,
    out: &GpuBuf, rows: i32, dim: i32, eps: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_layernorm(
                stream.ptr,
                x.as_f32_ptr(),
                w_buf.at(w_off)? as *const f32,
                b_buf.at(b_off)? as *const f32,
                out.as_f32_mut_ptr(),
                rows,
                dim,
                eps,
            )
        },
        "rt_vit_layernorm_off",
    )
}

pub fn rt_vit_add_bias_off(
    stream: &CudaStream, y: &GpuBuf, bias_buf: &GpuBuf, bias_off: usize, rows: i32, dim: i32,
) -> Result<()> {
    rt_vit_add_bias_y_off(stream, y, 0, bias_buf, bias_off, rows, dim)
}

pub fn rt_vit_add_bias_y_off(
    stream: &CudaStream, y: &GpuBuf, y_byte_off: usize, bias_buf: &GpuBuf, bias_off: usize, rows: i32, dim: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_add_bias(
                stream.ptr,
                y.at(y_byte_off)? as *mut f32,
                bias_buf.at(bias_off)? as *const f32,
                rows,
                dim,
            )
        },
        "rt_vit_add_bias_y_off",
    )
}

pub fn rt_vit_add_bias_gelu_erf_off(
    stream: &CudaStream, y: &GpuBuf, bias_buf: &GpuBuf, bias_off: usize, rows: i32, dim: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_add_bias_gelu_erf(
                stream.ptr,
                y.as_f32_mut_ptr(),
                bias_buf.at(bias_off)? as *const f32,
                rows,
                dim,
            )
        },
        "rt_vit_add_bias_gelu_erf_off",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_vit_add_bias_residual_off(
    stream: &CudaStream, res: &GpuBuf, res_byte_off: usize, y: &GpuBuf, y_byte_off: usize,
    bias_buf: &GpuBuf, bias_off: usize, rows: i32, dim: i32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_add_bias_residual(
                stream.ptr,
                res.at(res_byte_off)? as *mut f32,
                y.at(y_byte_off)? as *const f32,
                bias_buf.at(bias_off)? as *const f32,
                rows,
                dim,
            )
        },
        "rt_vit_add_bias_residual_off",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_f16_linear_precast_beta_off(
    stream: &CudaStream, cublas: &CublasHandle,
    w_f16: &GpuBuf, w_byte_off: usize, y: &GpuBuf, ws_x16: &GpuBuf,
    m: i32, k: i32, n: i32, beta: f32,
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_f16_linear_precast_beta(
                stream.ptr,
                cublas.ptr,
                w_f16.at(w_byte_off)? as *const c_void,
                y.as_f32_mut_ptr(),
                ws_x16.as_ptr(),
                m,
                k,
                n,
                beta,
            )
        },
        "rt_f16_linear_precast_beta_off",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rt_vit_resize_patchify_rgb8(
    stream: &CudaStream, rgb: &GpuBuf, out: &GpuBuf,
    src_w: i32, src_h: i32, dst_w: i32, dst_h: i32, patch: i32,
    mean: [f32; 3], std: [f32; 3],
) -> Result<()> {
    check(
        unsafe {
            ffi::glimmer_rt_vit_resize_patchify_rgb8(
                stream.ptr, rgb.as_ptr() as *const u8, out.as_f32_mut_ptr(),
                src_w, src_h, dst_w, dst_h, patch,
                mean[0], mean[1], mean[2], std[0], std[1], std[2],
            )
        },
        "rt_vit_resize_patchify_rgb8",
    )
}

/// Copy `nbytes` between device buffers at arbitrary byte offsets on `stream`.
///
/// # Safety
/// Caller ensures `dst_off + nbytes <= dst.len_bytes()` and `src_off + nbytes <= src.len_bytes()`.
pub unsafe fn rt_memcpy_d2d_offset(
    dst: &GpuBuf,
    dst_off: usize,
    src: &GpuBuf,
    src_off: usize,
    nbytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    check(
        ffi::glimmer_cuda_memcpy_d2d(
            dst.at(dst_off)? as *mut c_void,
            src.at(src_off)? as *const c_void,
            nbytes,
            stream.ptr,
        ),
        "rt_memcpy_d2d_offset",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_outside_a_buffer_are_errors() {
        let base = 0x1000 as *mut c_void;
        assert_eq!(offset_ptr(base, 64, 63).unwrap() as usize, 0x103F);
        assert!(offset_ptr(base, 64, 64).is_ok());
        assert!(offset_ptr(base, 64, 65).is_err());
        assert!(offset_ptr(base, 64, usize::MAX).is_err());
    }
}
