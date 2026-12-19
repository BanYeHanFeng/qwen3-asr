//! `htp_iface` 的 fastrpc 封包（ABI 照 qaic 由 htp_iface.idl 生成的 htp_iface_stub.c）。

use crate::fastrpc::{AeResult, Driver, RemoteArg, RemoteBuf};
use std::ffi::{c_char, c_void, CString};

fn scalars(method: u32, n_in: u32, n_out: u32) -> u32 {
    (method << 24) | (n_in << 16) | (n_out << 8)
}

unsafe fn invoke_in<T: Copy>(drv: &Driver, handle: u64, method: u32, payload: T) -> AeResult {
    let mut p = payload;
    let mut pra = [RemoteArg {
        buf: RemoteBuf { pv: &mut p as *mut T as *mut c_void, n_len: std::mem::size_of::<T>() },
    }];
    unsafe {
        (drv.remote_handle64_invoke)(
            handle,
            scalars(method, 1, 0),
            pra.as_mut_ptr(),
        )
    }
}

pub fn open(drv: &Driver, uri: &str) -> Result<u64, String> {
    let curi = CString::new(uri).map_err(|_| "uri contains NUL".to_string())?;
    let mut handle: u64 = 0;
    let err = unsafe { (drv.remote_handle64_open)(curi.as_ptr(), &mut handle) };
    if err != 0 {
        return Err(format!("htp_iface_open failed: 0x{err:08x}"));
    }
    Ok(handle)
}

pub fn close(drv: &Driver, handle: u64) -> AeResult {
    unsafe { (drv.remote_handle64_close)(handle) }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct StartArgs {
    pub sess_id: u32,
    pub dsp_queue_id: u64,
    pub n_hvx: u32,
    pub n_hmx: u32,
    pub vtcm_size: u64,
    pub max_vmem: u64,
    pub power_mode: u32,
}

pub fn start(drv: &Driver, handle: u64, args: StartArgs) -> AeResult {
    unsafe { invoke_in(drv, handle, 2, args) }
}

pub fn stop(drv: &Driver, handle: u64) -> AeResult {
    unsafe { (drv.remote_handle64_invoke)(handle, scalars(3, 0, 0), std::ptr::null_mut()) }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct MmapArgs {
    fd: u32,
    size: u64,
}

pub fn mmap(drv: &Driver, handle: u64, fd: u32, size: u64) -> AeResult {
    unsafe { invoke_in(drv, handle, 4, MmapArgs { fd, size }) }
}

pub fn munmap(drv: &Driver, handle: u64, fd: u32) -> AeResult {
    unsafe { invoke_in(drv, handle, 5, fd) }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct PmuConf {
    pub events: [u32; 8],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct ProfilerArgs {
    mode: u32,
    pmu: PmuConf,
}

pub fn profiler(drv: &Driver, handle: u64, mode: u32, pmu: &PmuConf) -> AeResult {
    unsafe { invoke_in(drv, handle, 6, ProfilerArgs { mode, pmu: *pmu }) }
}

pub fn etm(drv: &Driver, handle: u64, enable: u32) -> AeResult {
    unsafe { invoke_in(drv, handle, 7, enable) }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HwInfo {
    pub n_threads: u32,
    pub n_hvx: u32,
    pub n_hmx: u32,
    pub vtcm_size: u64,
}

pub fn hwinfo(drv: &Driver, handle: u64) -> Result<HwInfo, AeResult> {
    let mut out = [0u64; 3];
    let mut pra = [RemoteArg {
        buf: RemoteBuf { pv: out.as_mut_ptr() as *mut c_void, n_len: std::mem::size_of_val(&out) },
    }];
    let err = unsafe { (drv.remote_handle64_invoke)(handle, scalars(8, 0, 1), pra.as_mut_ptr()) };
    if err != 0 {
        return Err(err);
    }
    let words = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u32, 6) };
    Ok(HwInfo {
        n_threads: words[0],
        n_hvx: words[1],
        n_hmx: words[2],
        vtcm_size: out[2],
    })
}

pub fn cstr_from_uri(buf: &[c_char]) -> String {
    unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}
