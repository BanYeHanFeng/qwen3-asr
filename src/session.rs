//! FastRPC/DSPQueue 会话：与 skel 的连接、消息缓冲区与 op batch 提交。

use crate::fastrpc::*;
use crate::htp::*;
use crate::iface;
use std::ffi::{c_char, c_void, CString};
use std::ptr;

pub const N_HVX: u32 = 6;
pub const N_HMX: u32 = 1;
pub const VTCM_SIZE: u64 = 8 * 1024 * 1024;
pub const POWER_MODE: u32 = HTP_POWER_MODE_BURST;
pub const RING_DEPTH: usize = 8;
pub const TRACE_EV_BYTES: usize = 8;

/// rpcmem 分配 + fastrpc 映射的共享 buffer（CPU 可直读）。
pub struct Buffer {
    drv: Driver,
    pub domain: i32,
    pub base: *mut u8,
    pub size: usize,
    pub fd: i32,
    pub pinned: bool,
    mapped: bool,
}

impl Buffer {
    pub fn new(drv: &Driver, domain: i32, size: usize, pinned: bool) -> Result<Buffer, String> {
        // 4K 对齐数据区 + 4K guard page（与 A 路线同口径）
        let total = (size + 4095) & !4095usize;
        let total = total + 4096;
        let base = unsafe {
            match drv.rpcmem_alloc2 {
                Some(f) => f(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total),
                None => (drv.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total as i32),
            }
        };
        if base.is_null() {
            return Err(format!("rpcmem_alloc failed (size {total})"));
        }
        let fd = unsafe { (drv.rpcmem_to_fd)(base) };
        if fd < 0 {
            unsafe { (drv.rpcmem_free)(base) };
            return Err("rpcmem_to_fd failed".to_string());
        }
        let mut b = Buffer {
            drv: *drv,
            domain,
            base: base as *mut u8,
            size: total,
            fd,
            pinned,
            mapped: false,
        };
        b.mmap()?;
        Ok(b)
    }

    pub fn mmap(&mut self) -> Result<(), String> {
        if self.mapped {
            return Ok(());
        }
        let flags = if self.pinned { FASTRPC_MAP_FD } else { FASTRPC_MAP_FD_DELAYED };
        let mut err = unsafe {
            (self.drv.fastrpc_mmap)(
                self.domain,
                self.fd,
                self.base as *mut c_void,
                0,
                self.size,
                flags,
            )
        };
        if err != 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            err = unsafe {
                (self.drv.fastrpc_mmap)(
                    self.domain,
                    self.fd,
                    self.base as *mut c_void,
                    0,
                    self.size,
                    flags,
                )
            };
        }
        if err != 0 {
            return Err(format!(
                "fastrpc_mmap failed: fd {} size {} err 0x{:08x}",
                self.fd, self.size, err as u32
            ));
        }
        self.mapped = true;
        Ok(())
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.base, self.size) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.mapped {
            unsafe { (self.drv.fastrpc_munmap)(self.domain, self.fd, self.base as *mut c_void, self.size) };
        }
        unsafe { (self.drv.rpcmem_free)(self.base as *mut c_void) };
    }
}

pub struct Session {
    pub drv: Driver,
    pub handle: u64,
    pub session_id: u32,
    pub domain_id: i32,
    pub queue: *mut c_void,
    pub queue_id: u64,
    pub hw: iface::HwInfo,
    pub n_hvx: u32,
    pub n_hmx: u32,
    pub vtcm_size: u64,
    pub max_vmem: u64,
    pub msg: Buffer,
    pub seq: u64,
    pub trace_n: u32,
    started: bool,
}

pub fn default_lib_dir() -> String {
    if let Ok(d) = std::env::var("QWEN3_ASR_LIB_DIR") {
        if !d.is_empty() {
            return d;
        }
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    for cand in [dir.join("lib"), dir.clone(), dir.join("../lib")] {
        if let Ok(rd) = cand.read_dir() {
            for e in rd.flatten() {
                if e.file_name().to_string_lossy().starts_with("libggml-htp-") {
                    let mut s = cand.to_string_lossy().into_owned();
                    if !s.ends_with('/') {
                        s.push('/');
                    }
                    return s;
                }
            }
        }
    }
    let mut s = dir.join("lib").to_string_lossy().into_owned();
    s.push('/');
    s
}

pub struct SessionConfig {
    pub msg_size: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig { msg_size: 256 * 1024 }
    }
}

impl Session {
    pub fn open(cfg: SessionConfig) -> Result<Session, String> {
        let drv = driver()?;

        // 1. Hexagon arch（DSPRPC_GET_DSP_INFO + ARCH_VER）
        let mut cap = FastrpcCapability { domain: CDSP_DOMAIN_ID as u32, attribute_id: ARCH_VER, capability: 0 };
        let err = unsafe { (drv.remote_handle_control)(DSPRPC_GET_DSP_INFO, &mut cap as *mut _ as *mut c_void, 12) };
        let val = cap.capability & 0xff;
        let arch = if err == 0 { (val >> 4) * 10 + (val & 0x0f) } else { 0 };
        if arch != 79 {
            return Err(format!("unexpected hexagon arch v{arch} (need v79), err 0x{err:08x}"));
        }

        // 2. effective domain id
        let dom_name = CString::new("cdsp").unwrap();
        let mut eff = RemoteEffectiveDomainId {
            domain_name: dom_name.as_ptr(),
            domain_name_len: 4,
            session_id: 0,
            effective_domain_id: 0,
        };
        let err = unsafe {
            (drv.remote_session_control)(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &mut eff as *mut _ as *mut c_void, 24)
        };
        let domain_id = if err == 0 { eff.effective_domain_id as i32 } else { CDSP_DOMAIN_ID };

        // 3. 未签名 skel 必须
        let mut u = RemoteControlUnsignedModule { domain: domain_id, enable: 1 };
        let err = unsafe {
            (drv.remote_session_control)(DSPRPC_CONTROL_UNSIGNED_MODULE, &mut u as *mut _ as *mut c_void, 8)
        };
        if err != 0 {
            return Err(format!("enable unsigned module failed: 0x{err:08x}"));
        }

        // 4. URI + open
        let lib_dir = default_lib_dir();
        let htp_uri = format!("{}libggml-htp-v79.so?htp_iface_skel_handle_invoke&_modver=1.0", {
            let mut p = format!("file:///{lib_dir}");
            if !p.ends_with('/') {
                p.push('/');
            }
            p
        });
        let curi = CString::new(htp_uri.clone()).unwrap();
        let mut uri_buf = vec![0 as c_char; htp_uri.len() + 256];
        let mut gu = RemoteGetUri {
            domain_name: dom_name.as_ptr(),
            domain_name_len: 4,
            session_id: 0,
            module_uri: curi.as_ptr(),
            module_uri_len: htp_uri.len() as u32,
            uri: uri_buf.as_mut_ptr(),
            uri_len: uri_buf.len() as u32,
        };
        let err = unsafe {
            (drv.remote_session_control)(FASTRPC_GET_URI, &mut gu as *mut _ as *mut c_void, 48)
        };
        let session_uri = if err == 0 {
            iface::cstr_from_uri(&uri_buf)
        } else {
            format!("{htp_uri}&_dom=cdsp&_session=0")
        };

        let handle = iface::open(&drv, &session_uri)?;

        // 5. hwinfo
        let hw = iface::hwinfo(&drv, handle).map_err(|e| format!("hwinfo failed: 0x{e:08x}"))?;
        let n_hvx = N_HVX.min(hw.n_hvx).min(hw.n_threads.saturating_sub(1));
        let n_hmx = if hw.n_hmx > 0 { N_HMX } else { 0 };
        let vtcm_size = hw.vtcm_size;

        // 6. latency QoS
        let mut lat = RemoteControlLatency { enable: 1, latency: 0 };
        let err = unsafe {
            (drv.remote_handle64_control)(handle, DSPRPC_CONTROL_LATENCY, &mut lat as *mut _ as *mut c_void, 8)
        };
        if err != 0 {
            crate::elog!("warn: latency control failed: 0x{err:08x}");
        }

        // 7. dspqueue
        let mut queue: *mut c_void = ptr::null_mut();
        let err = unsafe { (drv.dspqueue_create)(domain_id, 0, 2048, 4096, ptr::null(), ptr::null(), ptr::null_mut(), &mut queue) };
        if err != 0 {
            iface::close(&drv, handle);
            return Err(format!("dspqueue_create failed: 0x{err:08x}"));
        }
        let mut queue_id: u64 = 0;
        let err = unsafe { (drv.dspqueue_export)(queue, &mut queue_id) };
        if err != 0 {
            unsafe { (drv.dspqueue_close)(queue) };
            iface::close(&drv, handle);
            return Err(format!("dspqueue_export failed: 0x{err:08x}"));
        }

        // 8. 消息区（pinned）
        let msg = Buffer::new(&drv, domain_id, cfg.msg_size, true)?;
        let max_vmem = HTP_OP_MAX_VMEM_DEFAULT - msg.size as u64;

        // 9. iface start
        let args = iface::StartArgs {
            sess_id: 0,
            dsp_queue_id: queue_id,
            n_hvx,
            n_hmx,
            vtcm_size,
            max_vmem,
            power_mode: POWER_MODE,
        };
        let err = iface::start(&drv, handle, args);
        if err != 0 {
            unsafe { (drv.dspqueue_close)(queue) };
            iface::close(&drv, handle);
            return Err(format!("htp_iface_start failed: 0x{err:08x}"));
        }

        let trace_n: u32 = std::env::var("QAS_TRACE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if trace_n > 0 {
            // skel: HTP_PROF_TRACE = 3（逐线程事件环，见 htp-trace.h）
            iface::profiler(&drv, handle, 3, &iface::PmuConf::default());
        } else if std::env::var("QAS_PROF").is_ok() {
            iface::profiler(&drv, handle, 1, &iface::PmuConf::default());
        }

        Ok(Session {
            drv,
            handle,
            session_id: 0,
            domain_id,
            queue,
            queue_id,
            hw,
            n_hvx,
            n_hmx,
            vtcm_size,
            max_vmem,
            msg,
            seq: 0,
            trace_n,
            started: true,
        })
    }

    /// 消息区按环切成 RING_DEPTH 个 slot（与 A 的 opqueue 一样，seq 轮转，不立刻复用刚发过的 slot）。
    pub fn ring_off(&self) -> usize {
        let slot_size = (self.msg.size / RING_DEPTH) & !4095usize;
        ((self.seq as usize) % RING_DEPTH) * slot_size
    }

    /// 提交消息区中 slot_offset 处已写好的 [bufs|tensors|ops]。
    pub fn submit(&mut self, slot_offset: usize, msg_len: usize, n_bufs: u32, n_tensors: u32, n_ops: u32) -> Result<HtpOpBatchRsp, String> {
        self.seq += 1;
        let req = HtpOpBatchReq { seq: self.seq, n_bufs, n_tensors, n_ops, n_traces: self.trace_n };

        // skel 校验 dbuf.size 时把每 op 的 perf desc（232 B）也算进去（即使 profiler 关闭）
        let prof_size = 232 * n_ops as usize;
        let tr_size = self.trace_n as usize * self.hw.n_threads as usize * TRACE_EV_BYTES;
        let mut dbuf = DspQueueBuffer {
            fd: self.msg.fd as u32,
            size: (msg_len + prof_size + tr_size) as u32,
            offset: slot_offset as u32,
            flags: DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT,
            ptr: unsafe { self.msg.base.add(slot_offset) } as *mut c_void,
        };

        let err = unsafe {
            (self.drv.dspqueue_write)(
                self.queue,
                0,
                1,
                &mut dbuf,
                std::mem::size_of::<HtpOpBatchReq>() as u32,
                &req as *const HtpOpBatchReq as *const u8,
                DSPQUEUE_TIMEOUT_NONE,
            )
        };
        if err != 0 {
            return Err(format!("dspqueue_write failed: 0x{err:08x}"));
        }

        let mut rsp = HtpOpBatchRsp::default();
        let mut rsp_size = std::mem::size_of::<HtpOpBatchRsp>() as u32;
        let mut rflags: u32 = 0;
        let mut n_dbufs: u32 = 1;
        let mut rdbuf = DspQueueBuffer::default();
        let err = unsafe {
            (self.drv.dspqueue_read)(
                self.queue,
                &mut rflags,
                1,
                &mut n_dbufs,
                &mut rdbuf,
                std::mem::size_of::<HtpOpBatchRsp>() as u32,
                &mut rsp_size,
                &mut rsp as *mut HtpOpBatchRsp as *mut u8,
                DSPQUEUE_TIMEOUT_NONE,
            )
        };
        if err != 0 {
            return Err(format!("dspqueue_read failed: 0x{err:08x}"));
        }
        if rsp_size as usize != std::mem::size_of::<HtpOpBatchRsp>() || n_dbufs != 1 {
            return Err(format!("bad response: size {rsp_size} dbufs {n_dbufs}"));
        }
        if rsp.status > HTP_STATUS_OK {
            return Err(format!(
                "dsp-rsp status {} ({}) ops {} tensors {}",
                rsp.status,
                status_str(rsp.status),
                rsp.n_ops,
                rsp.n_tensors
            ));
        }
        if std::env::var("QAS_PROF").is_ok() {
            let p = unsafe { self.msg.base.add(slot_offset + msg_len) as *const u32 };
            let ts = crate::clock::stamp();
            for i in 0..rsp.n_ops as usize {
                let d = unsafe { std::slice::from_raw_parts(p.add(i * 12), 4) };
                crate::log::emit_at(
                    &ts,
                    "prof",
                    &[
                        ("seq", crate::log::num(self.seq)),
                        ("idx", crate::log::num(i)),
                        ("opcode", crate::log::num(d[0])),
                        ("usecs", crate::log::num(d[1])),
                        ("cycles", crate::log::num(d[3].wrapping_sub(d[2]))),
                    ],
                );
            }
        }
        if self.trace_n > 0 {
            // 逐线程事件环：紧跟在 n_ops × sizeof(htp_prof_desc)=48 B 之后，每线程 trace_n × 8 B
            let base = unsafe { self.msg.base.add(slot_offset + msg_len + 48 * n_ops as usize) as *const u8 };
            let nth = self.hw.n_threads as usize;
            let ts = crate::clock::stamp();
            for t in 0..nth {
                let cnt = (rsp.n_traces[t] as usize).min(self.trace_n as usize);
                for i in 0..cnt {
                    let e = unsafe {
                        std::slice::from_raw_parts(base.add((t * self.trace_n as usize + i) * TRACE_EV_BYTES), TRACE_EV_BYTES)
                    };
                    let cyc = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                    let id = u16::from_le_bytes([e[4], e[5]]);
                    let info = u16::from_le_bytes([e[6], e[7]]);
                    crate::log::emit_at(
                        &ts,
                        "tr",
                        &[
                            ("seq", crate::log::num(self.seq)),
                            ("thread", crate::log::num(t)),
                            ("i", crate::log::num(i)),
                            ("id", crate::log::num(id)),
                            ("info", crate::log::num(info)),
                            ("cycles", crate::log::num(cyc)),
                        ],
                    );
                }
            }
        }
        Ok(rsp)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.started {
            let _ = iface::stop(&self.drv, self.handle);
            self.started = false;
        }
        unsafe { (self.drv.dspqueue_close)(self.queue) };
        let _ = iface::close(&self.drv, self.handle);
    }
}
