//! FastRPC 驱动动态绑定（只 dlopen 系统 libcdsprpc.so，不链接任何 C 库）。
//! 结构体布局与 SDK 6.7 头文件（remote.h / dspqueue.h / rpcmem.h）一致。

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::OnceLock;

pub type AeResult = c_int;
pub const AEE_SUCCESS: AeResult = 0;
pub const AEE_EWOULDBLOCK: AeResult = 0x18;
pub const AEE_EEXPIRED: AeResult = 0x19;

// ---- session / handle control request ids (SDK remote.h 枚举实际值)
pub const DSPRPC_CONTROL_LATENCY: u32 = 1;
pub const DSPRPC_GET_DSP_INFO: u32 = 2;
pub const DSPRPC_CONTROL_UNSIGNED_MODULE: u32 = 2;
pub const FASTRPC_GET_EFFECTIVE_DOMAIN_ID: u32 = 14;
pub const FASTRPC_GET_URI: u32 = 15;
pub const CDSP_DOMAIN_ID: i32 = 3;
pub const ARCH_VER: u32 = 6;

// ---- fastrpc_map_flags
pub const FASTRPC_MAP_FD: c_int = 2;
pub const FASTRPC_MAP_FD_DELAYED: c_int = 3;

// ---- rpcmem
pub const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

// ---- dspqueue
pub const DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER: u32 = 1 << 0;
pub const DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT: u32 = 1 << 1;
pub const DSPQUEUE_TIMEOUT_NONE: u32 = 0xffff_ffff;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemoteBuf {
    pub pv: *mut c_void,
    pub n_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h: u32,
    pub h64: u64,
}

impl Default for RemoteArg {
    fn default() -> Self {
        RemoteArg { h64: 0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DspQueueBuffer {
    pub fd: u32,
    pub size: u32,
    pub offset: u32,
    pub flags: u32,
    pub ptr: *mut c_void,
}

impl Default for DspQueueBuffer {
    fn default() -> Self {
        DspQueueBuffer { fd: 0, size: 0, offset: 0, flags: 0, ptr: std::ptr::null_mut() }
    }
}

#[repr(C)]
pub struct FastrpcCapability {
    pub domain: u32,
    pub attribute_id: u32,
    pub capability: u32,
}

#[repr(C)]
pub struct RemoteControlUnsignedModule {
    pub domain: c_int,
    pub enable: c_int,
}

#[repr(C)]
pub struct RemoteControlLatency {
    pub enable: u32,
    pub latency: u32,
}

#[repr(C)]
pub struct RemoteEffectiveDomainId {
    pub domain_name: *const c_char,
    pub domain_name_len: u32,
    pub session_id: u32,
    pub effective_domain_id: u32,
}

#[repr(C)]
pub struct RemoteGetUri {
    pub domain_name: *const c_char,
    pub domain_name_len: u32,
    pub session_id: u32,
    pub module_uri: *const c_char,
    pub module_uri_len: u32,
    pub uri: *mut c_char,
    pub uri_len: u32,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

fn dl_message() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            String::new()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

#[derive(Clone, Copy)]
pub struct Driver {
    pub rpcmem_alloc: unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void,
    pub rpcmem_alloc2: Option<unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void>,
    pub rpcmem_free: unsafe extern "C" fn(*mut c_void),
    pub rpcmem_to_fd: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub fastrpc_mmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int,
    pub fastrpc_munmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int,
    #[allow(clippy::type_complexity)]
    pub dspqueue_create: unsafe extern "C" fn(
        c_int,
        u32,
        u32,
        u32,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut *mut c_void,
    ) -> AeResult,
    pub dspqueue_close: unsafe extern "C" fn(*mut c_void) -> AeResult,
    pub dspqueue_export: unsafe extern "C" fn(*mut c_void, *mut u64) -> AeResult,
    #[allow(clippy::type_complexity)]
    pub dspqueue_write: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        *mut DspQueueBuffer,
        u32,
        *const u8,
        u32,
    ) -> AeResult,
    #[allow(clippy::type_complexity)]
    pub dspqueue_read: unsafe extern "C" fn(
        *mut c_void,
        *mut u32,
        u32,
        *mut u32,
        *mut DspQueueBuffer,
        u32,
        *mut u32,
        *mut u8,
        u32,
    ) -> AeResult,
    pub remote_handle64_open: unsafe extern "C" fn(*const c_char, *mut u64) -> AeResult,
    pub remote_handle64_invoke: unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> AeResult,
    pub remote_handle64_close: unsafe extern "C" fn(u64) -> AeResult,
    pub remote_handle_control: unsafe extern "C" fn(u32, *mut c_void, u32) -> AeResult,
    pub remote_handle64_control: unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> AeResult,
    pub remote_session_control: unsafe extern "C" fn(u32, *mut c_void, u32) -> AeResult,
}

static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();

pub fn driver() -> Result<Driver, String> {
    DRIVER
        .get_or_init(load_driver)
        .clone()
}

fn load_driver() -> Result<Driver, String> {
    let name = CString::new("libcdsprpc.so").unwrap();
    let handle = unsafe { dlopen(name.as_ptr(), 2 /* RTLD_NOW */) };
    if handle.is_null() {
        return Err(format!("dlopen libcdsprpc.so failed: {}", dl_message()));
    }

    unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str, required: bool) -> Result<Option<T>, String> {
        let cname = CString::new(name).unwrap();
        let p = unsafe { dlsym(handle, cname.as_ptr()) };
        if p.is_null() {
            if required {
                return Err(format!("dlsym {name} failed: {}", dl_message()));
            }
            return Ok(None);
        }
        Ok(Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) }))
    }

    unsafe {
        let drv = Driver {
            rpcmem_alloc: sym(handle, "rpcmem_alloc", true)?.unwrap(),
            rpcmem_alloc2: sym(handle, "rpcmem_alloc2", false)?,
            rpcmem_free: sym(handle, "rpcmem_free", true)?.unwrap(),
            rpcmem_to_fd: sym(handle, "rpcmem_to_fd", true)?.unwrap(),
            fastrpc_mmap: sym(handle, "fastrpc_mmap", true)?.unwrap(),
            fastrpc_munmap: sym(handle, "fastrpc_munmap", true)?.unwrap(),
            dspqueue_create: sym(handle, "dspqueue_create", true)?.unwrap(),
            dspqueue_close: sym(handle, "dspqueue_close", true)?.unwrap(),
            dspqueue_export: sym(handle, "dspqueue_export", true)?.unwrap(),
            dspqueue_write: sym(handle, "dspqueue_write", true)?.unwrap(),
            dspqueue_read: sym(handle, "dspqueue_read", true)?.unwrap(),
            remote_handle64_open: sym(handle, "remote_handle64_open", true)?.unwrap(),
            remote_handle64_invoke: sym(handle, "remote_handle64_invoke", true)?.unwrap(),
            remote_handle64_close: sym(handle, "remote_handle64_close", true)?.unwrap(),
            remote_handle_control: sym(handle, "remote_handle_control", true)?.unwrap(),
            remote_handle64_control: sym(handle, "remote_handle64_control", true)?.unwrap(),
            remote_session_control: sym(handle, "remote_session_control", true)?.unwrap(),
        };
        Ok(drv)
    }
}
