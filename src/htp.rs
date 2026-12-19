//! skel 协议结构体与常量（照 htp/htp-ops.h，布局即 ABI）。

pub const HTP_STATUS_OK: u32 = 1;
pub const HTP_STATUS_INTERNAL_ERR: u32 = 2;
pub const HTP_STATUS_NO_SUPPORT: u32 = 3;
pub const HTP_STATUS_INVAL_PARAMS: u32 = 4;
pub const HTP_STATUS_VTCM_TOO_SMALL: u32 = 5;

pub const HTP_OP_MAX_DIMS: usize = 4;
pub const HTP_OP_MAX_INPUTS: usize = 10;
pub const HTP_OP_MAX_OUTPUTS: usize = 4;
pub const HTP_OP_MAX_PARAMS: usize = 16;
pub const HTP_OP_MAX_KERN_PARAMS: usize = 32;
pub const HTP_OP_MAX_BUFS: usize = 64;
pub const HTP_OP_MAX_TENSORS: usize = 65534;
pub const HTP_OP_MAX_NTHREADS: usize = 10;

pub const HTP_OP_MAX_VMEM_DEFAULT: u64 = 3355443200;

pub const HTP_TENSOR_WEIGHT: u32 = 1 << 0;
pub const HTP_TENSOR_TILED: u32 = 1 << 1;
pub const HTP_TENSOR_FENCE: u32 = 1 << 2;

pub const HTP_BUF_EXTENDED: u32 = 1 << 0;

pub const HTP_POWER_MODE_BURST: u32 = 7;

// htp_data_type
pub const HTP_TYPE_F32: u32 = 0;
pub const HTP_TYPE_F16: u32 = 1;
pub const HTP_TYPE_Q4_0: u32 = 2;
pub const HTP_TYPE_Q5_0: u32 = 6;
pub const HTP_TYPE_Q8_0: u32 = 8;
pub const HTP_TYPE_Q4_K: u32 = 12;
pub const HTP_TYPE_Q5_K: u32 = 13;
pub const HTP_TYPE_IQ4_NL: u32 = 20;
pub const HTP_TYPE_IQ4_XS: u32 = 23;
pub const HTP_TYPE_I32: u32 = 26;
pub const HTP_TYPE_I64: u32 = 27;
pub const HTP_TYPE_BF16: u32 = 30;

// htp_op_code（值即 htp/htp-ops.h 枚举顺序）
pub const HTP_OP_MUL: u32 = 0;
pub const HTP_OP_ADD: u32 = 1;
pub const HTP_OP_SUB: u32 = 2;
pub const HTP_OP_DIV: u32 = 3;
pub const HTP_OP_MUL_MAT: u32 = 4;
pub const HTP_OP_MUL_MAT_ID: u32 = 5;
pub const HTP_OP_MUL_MAT_NX: u32 = 6;
pub const HTP_OP_MUL_MAT_ID_NX: u32 = 7;
pub const HTP_OP_MUL_MAT_ADD: u32 = 8;
pub const HTP_OP_RMS_NORM: u32 = 9;
pub const HTP_OP_RMS_NORM_MUL: u32 = 10;
pub const HTP_OP_RMS_NORM_MUL_ADD: u32 = 11;
pub const HTP_OP_RMS_NORM_MUL_GLU: u32 = 12;
pub const HTP_OP_UNARY_SILU: u32 = 13;
pub const HTP_OP_UNARY_GELU: u32 = 14;
pub const HTP_OP_UNARY_SIGMOID: u32 = 15;
pub const HTP_OP_UNARY_EXP: u32 = 16;
pub const HTP_OP_UNARY_NEG: u32 = 17;
pub const HTP_OP_UNARY_SOFTPLUS: u32 = 18;
pub const HTP_OP_UNARY_TANH: u32 = 19;
pub const HTP_OP_UNARY_ABS: u32 = 20;
pub const HTP_OP_UNARY_LOG: u32 = 21;
pub const HTP_OP_UNARY_RELU: u32 = 22;
pub const HTP_OP_UNARY_STEP: u32 = 23;
pub const HTP_OP_GLU_SWIGLU: u32 = 24;
pub const HTP_OP_GLU_SWIGLU_OAI: u32 = 25;
pub const HTP_OP_GLU_GEGLU: u32 = 26;
pub const HTP_OP_GLU_GEGLU_QUICK: u32 = 27;
pub const HTP_OP_SOFTMAX: u32 = 28;
pub const HTP_OP_ADD_ID: u32 = 29;
pub const HTP_OP_ROPE: u32 = 30;
pub const HTP_OP_FLASH_ATTN_EXT: u32 = 31;
pub const HTP_OP_SET_ROWS: u32 = 32;
pub const HTP_OP_GET_ROWS: u32 = 33;
pub const HTP_OP_SCALE: u32 = 34;
pub const HTP_OP_CPY: u32 = 35;
pub const HTP_OP_CPY_FENCE: u32 = 36;
pub const HTP_OP_ARGSORT: u32 = 37;
pub const HTP_OP_TOP_K: u32 = 38;
pub const HTP_OP_SQR: u32 = 39;
pub const HTP_OP_SQRT: u32 = 40;
pub const HTP_OP_SUM: u32 = 41;
pub const HTP_OP_SUM_ROWS: u32 = 42;
pub const HTP_OP_SSM_CONV: u32 = 43;
pub const HTP_OP_REPEAT: u32 = 44;
pub const HTP_OP_CUMSUM: u32 = 45;
pub const HTP_OP_FILL: u32 = 46;
pub const HTP_OP_DIAG: u32 = 47;
pub const HTP_OP_SOLVE_TRI: u32 = 48;
pub const HTP_OP_L2_NORM: u32 = 49;
pub const HTP_OP_GATED_DELTA_NET: u32 = 50;
pub const HTP_OP_TRI: u32 = 51;
pub const HTP_OP_PAD: u32 = 52;
pub const HTP_OP_NORM: u32 = 53;
pub const HTP_OP_CONCAT: u32 = 54;
pub const HTP_OP_CLAMP: u32 = 55;
pub const HTP_OP_LEAKY_RELU: u32 = 56;
pub const HTP_OP_IM2COL: u32 = 57;
pub const HTP_OP_CONV_2D: u32 = 58;
pub const HTP_OP_CONV_2D_DW: u32 = 59;
pub const HTP_OP_FENCE: u32 = 60;
pub const HTP_OP_ALLREDUCE: u32 = 61;
pub const HTP_OP_ALLREDUCE_ADD: u32 = 62;
pub const HTP_OP_GLU_SWIGLU_CLAMP: u32 = 63;
pub const HTP_OP_MDEV_GROUP: u32 = 64;
pub const HTP_OP_ROLL: u32 = 65;
pub const HTP_OP_ARGMAX: u32 = 66;
pub const HTP_OP_UNARY_GELU_ERF: u32 = 67;
pub const HTP_OP_GLU_GEGLU_ERF: u32 = 68;
pub const HTP_OP_POOL_2D: u32 = 69;
pub const HTP_OP_POOL_1D: u32 = 70;
pub const HTP_OP_UNARY_GELU_QUICK: u32 = 71;
pub const HTP_OP_IM2COL_3D: u32 = 72;
pub const HTP_OP_HADAMARD: u32 = 73;
pub const HTP_OP_GLU_REGLU: u32 = 74;
pub const HTP_OP_GLU_SIGMOID: u32 = 75;
pub const HTP_OP_UNARY_CEIL: u32 = 76;
pub const HTP_OP_UNARY_SGN: u32 = 77;
pub const HTP_OP_UPSCALE: u32 = 78;
pub const HTP_OP_CONV_3D: u32 = 79;
pub const HTP_OP_DSV4_HC_PRE: u32 = 80;
pub const HTP_OP_DSV4_HC_POST: u32 = 81;
pub const HTP_OP_DSV4_HC_COMB: u32 = 82;
pub const HTP_OP_TOP_K_MASK: u32 = 83;
pub const HTP_OP_LIGHTNING_INDEXER: u32 = 84;
pub const HTP_OP_SSM_SCAN: u32 = 85;
pub const HTP_OP_TIMESTEP_EMBEDDING: u32 = 86;
pub const HTP_OP_MUL_MAT_NX_GLU: u32 = 87;
pub const HTP_OP_MUL_ID: u32 = 88;
pub const HTP_OP_MUL_MAT_NX_SWIGLU: u32 = 87;
pub const HTP_OP_ROPE_FWHT: u32 = 89;
pub const HTP_OP_SET_ROWS_FWHT: u32 = 90;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HtpTensor {
    pub data: u64,
    pub size: u32,
    pub flags: u32,
    pub ty: u32,
    pub bi: u16,
    pub ti: u16,
    pub ne: [u32; HTP_OP_MAX_DIMS],
    pub nb: [u32; HTP_OP_MAX_DIMS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HtpBufDesc {
    pub base: u64,
    pub size: u64,
    pub flags: u32,
    pub fd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HtpOpDesc {
    pub opcode: u32,
    pub flags: u32,
    pub params: [i32; HTP_OP_MAX_PARAMS],
    pub kernel_params: [i32; HTP_OP_MAX_KERN_PARAMS],
    pub src: [u16; HTP_OP_MAX_INPUTS],
    pub dst: [u16; HTP_OP_MAX_OUTPUTS],
    pub pad: [u16; 2],
}

impl Default for HtpOpDesc {
    fn default() -> Self {
        HtpOpDesc {
            opcode: 0,
            flags: 0,
            params: [0; HTP_OP_MAX_PARAMS],
            kernel_params: [0; HTP_OP_MAX_KERN_PARAMS],
            src: [0xffff; HTP_OP_MAX_INPUTS],
            dst: [0xffff; HTP_OP_MAX_OUTPUTS],
            pad: [0; 2],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HtpOpBatchReq {
    pub seq: u64,
    pub n_bufs: u32,
    pub n_tensors: u32,
    pub n_ops: u32,
    pub n_traces: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HtpOpBatchRsp {
    pub seq: u64,
    pub cycles_start: u64,
    pub cycles_stop: u64,
    pub status: u32,
    pub n_bufs: u32,
    pub n_tensors: u32,
    pub n_ops: u32,
    pub usecs: u32,
    pub n_traces: [u32; HTP_OP_MAX_NTHREADS],
}

impl Default for HtpOpBatchRsp {
    fn default() -> Self {
        HtpOpBatchRsp {
            seq: 0,
            cycles_start: 0,
            cycles_stop: 0,
            status: 0,
            n_bufs: 0,
            n_tensors: 0,
            n_ops: 0,
            usecs: 0,
            n_traces: [0; HTP_OP_MAX_NTHREADS],
        }
    }
}

pub fn status_str(status: u32) -> &'static str {
    match status {
        HTP_STATUS_OK => "OK",
        HTP_STATUS_INTERNAL_ERR => "INTERNAL_ERR",
        HTP_STATUS_NO_SUPPORT => "NO_SUPPORT",
        HTP_STATUS_INVAL_PARAMS => "INVAL_PARAMS",
        HTP_STATUS_VTCM_TOO_SMALL => "VTCM_TOO_SMALL",
        _ => "UNKNOWN",
    }
}
