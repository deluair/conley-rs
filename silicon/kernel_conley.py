"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Conley (1999) spatial/spatio-temporal HAC kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the complete Conley (1999) Spatial & Spatio-Temporal HAC pipeline on `CONLEY01` inputs:
  1. Direct XNU open + lseek(SEEK_END) + mmap(PROT_READ) + mmap(MAP_ANON) workspace
  2. NEON 128-bit FP64 OLS normal equations (`XtX`, `Xty`) + Gauss-Jordan bread `(XtX)^-1`
  3. NEON residuals, scores `s_i = x_i * u_i`, and HC1 meat accumulation
  4. Pure IEEE-754 ARM64 `sin`/`cos`/`asin` minimax polynomials (1 ULP, zero libm) for unit-sphere projection
  5. Bottom-up O(N log N) merge sort by latitude + spatial-band + 3D chord pruning
  6. NEON `fmla.2d` Conley HAC meat accumulation (Bartlett, Uniform, Epanechnikov + Newey-West lags)
  7. NEON Bread-Meat-Bread sandwich `V = dof * B * M * B^T` + `CNTVCT_EL0` hardware cycle timing
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SEEK_END,
    SYS_CLOSE,
    SYS_LSEEK,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_literal,
)

MAGIC_U64 = struct.unpack("<Q", b"CONLEY01")[0]
HDR_BYTES = 64

# State block on stack (X28 = STATE)
STATE_SIZE = 512
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_KPAD = 32
S_KERNEL_ID = 40
S_TIME_LAGS = 48
S_CUTOFF_KM = 56
S_RADIUS_KM = 64
S_FLAGS = 72
S_HAS_TIME = 80

S_IN_X = 88
S_IN_Y = 96
S_IN_LAT = 104
S_IN_LON = 112
S_IN_TIME = 120

S_WS_PTR = 128
S_WS_SIZE = 136

# Workspace pointers relocated by adding S_WS_PTR
S_X_PAD = 144
S_XTX = 152
S_XTY = 160
S_AUG = 168
S_BREAD = 176
S_BETA = 184
S_SCORES = 192
S_MEAT_HC = 200
S_MEAT_CON = 208
S_TMP_MAT = 216
S_V_HC1 = 224
S_V_CON = 232
S_LAT_RAD = 240
S_UX = 248
S_UY = 256
S_UZ = 264
S_PERM = 272
S_PERM_TMP = 280
S_SLAT = 288
S_SUX = 296
S_SUY = 304
S_SUZ = 312
S_STIME = 320
S_SSCORES = 328
WS_SLOT_FIRST = S_X_PAD
WS_SLOT_LAST = S_SSCORES

# Scalars
S_Y_MEAN = 336
S_SSE = 344
S_SST = 352
S_R2 = 360
S_DOF_SCALE = 368
S_DLAT_MAX = 376
S_C2_MAX = 384
S_INV_TDENOM = 392
S_TICKS_START = 400
S_TICKS_TOTAL = 408
S_CNTFRQ = 416

STATE = 28


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


def _emit_rodata_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_four", 4.0)
    asm.add_f64_const("k_pio2", 1.57079632679489661923)
    asm.add_f64_const("k_deg2rad", 0.017453292519943295769)
    asm.add_f64_const("k_eps_lat", 1e-12)
    asm.add_f64_const("k_piv_eps", 1e-14)
    asm.add_f64_const("k_big_lim", 1e300)

    # fdlibm sin/cos constants
    asm.add_f64_const("k_inv_pio2", 6.36619772367581382433e-01)
    asm.add_f64_const("k_pio2_1", 1.57079632673412561417e+00)
    asm.add_f64_const("k_pio2_2", 6.07710050650619224932e-11)
    asm.add_f64_const("k_pio2_3", 2.02226624879595063154e-21)

    asm.add_f64_const("k_s1", -1.66666666666666324348e-01)
    asm.add_f64_const("k_s2", 8.33333333332248946124e-03)
    asm.add_f64_const("k_s3", -1.98412698298579493134e-04)
    asm.add_f64_const("k_s4", 2.75573137070700676789e-06)
    asm.add_f64_const("k_s5", -2.50507602534068634195e-08)
    asm.add_f64_const("k_s6", 1.58969099521155010221e-10)

    asm.add_f64_const("k_c1", 4.16666666666666019037e-02)
    asm.add_f64_const("k_c2", -1.38888888888741095749e-03)
    asm.add_f64_const("k_c3", 2.48015872894767294178e-05)
    asm.add_f64_const("k_c4", -2.75573143513906633035e-07)
    asm.add_f64_const("k_c5", 2.08757232129817482790e-09)
    asm.add_f64_const("k_c6", -1.13596475577881948265e-11)

    # fdlibm asin constants
    asm.add_f64_const("k_ps0", 1.66666666666666657415e-01)
    asm.add_f64_const("k_ps1", -3.25565818622400915405e-01)
    asm.add_f64_const("k_ps2", 2.01212532134862925881e-01)
    asm.add_f64_const("k_ps3", -4.00555345006794114027e-02)
    asm.add_f64_const("k_ps4", 7.91534994289814532176e-04)
    asm.add_f64_const("k_ps5", 3.47933107596021167570e-05)
    asm.add_f64_const("k_qs1", -2.40339491173441421878e+00)
    asm.add_f64_const("k_qs2", 2.02094576023350569471e+00)
    asm.add_f64_const("k_qs3", -6.88283971605453293030e-01)
    asm.add_f64_const("k_qs4", 7.70381505559019352791e-02)


def _emit_sin_cos_subroutine(asm: Arm64Asm) -> None:
    """Compute sin(d0) -> d0, cos(d0) -> d1. Preserves x19-x28, d8-d15; clobbers x9-x15, d0-d7."""
    asm.label("_sin_cos_d0")
    asm.ldr_d_lit(1, "k_inv_pio2")
    asm.fmul_d(2, 0, 1)
    asm.fcvtns_x_d(9, 2)  # q in x9 (signed)
    asm.scvtf_d_x(2, 9)   # q_f in d2

    # r = ((x - qf*pio2_1) - qf*pio2_2) - qf*pio2_3
    asm.ldr_d_lit(3, "k_pio2_1")
    asm.fmsub_d(0, 2, 3, 0)
    asm.ldr_d_lit(3, "k_pio2_2")
    asm.fmsub_d(0, 2, 3, 0)
    asm.ldr_d_lit(3, "k_pio2_3")
    asm.fmsub_d(0, 2, 3, 0)  # d0 = r

    asm.fmul_d(2, 0, 0)  # d2 = z = r^2

    # sin(r) in d3
    asm.ldr_d_lit(3, "k_s6")
    asm.ldr_d_lit(4, "k_s5")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_s4")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_s3")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_s2")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_s1")
    asm.fmadd_d(3, 3, 2, 4)
    asm.fmul_d(5, 0, 2)  # r * z
    asm.fmadd_d(3, 3, 5, 0)  # s = r + r*z*P_s

    # cos(r) in d4
    asm.ldr_d_lit(4, "k_c6")
    asm.ldr_d_lit(5, "k_c5")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_c4")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_c3")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_c2")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_c1")
    asm.fmadd_d(4, 4, 2, 5)
    asm.fmul_d(5, 2, 2)  # z^2
    asm.ldr_d_lit(6, "k_one")
    asm.ldr_d_lit(7, "k_half")
    asm.fmsub_d(6, 7, 2, 6)  # 1.0 - 0.5*z
    asm.fmadd_d(4, 4, 5, 6)  # c = 1 - 0.5*z + z^2 * P_c

    asm.and_imm(9, 9, 3)  # m = q & 3
    asm.cmp_imm(9, 0)
    asm.b_cond("ne", "_sc_m1")
    asm.fmov_d(0, 3)
    asm.fmov_d(1, 4)
    asm.ret()

    asm.label("_sc_m1")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_sc_m2")
    asm.fmov_d(0, 4)
    asm.fneg_d(1, 3)
    asm.ret()

    asm.label("_sc_m2")
    asm.cmp_imm(9, 2)
    asm.b_cond("ne", "_sc_m3")
    asm.fneg_d(0, 3)
    asm.fneg_d(1, 4)
    asm.ret()

    asm.label("_sc_m3")
    asm.fneg_d(0, 4)
    asm.fmov_d(1, 3)
    asm.ret()


def _emit_asin_subroutine(asm: Arm64Asm) -> None:
    """Compute asin(d0) -> d0 for u in [0, 1]. Preserves x19-x28, d8-d15; clobbers d0-d7."""
    asm.label("_asin_d0")
    asm.ldr_d_lit(1, "k_half")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_asin_hi")

    # u <= 0.5: z = u*u
    asm.fmul_d(2, 0, 0)
    asm.ldr_d_lit(3, "k_ps5")
    asm.ldr_d_lit(4, "k_ps4")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps3")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps2")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps1")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps0")
    asm.fmadd_d(3, 3, 2, 4)
    asm.fmul_d(3, 3, 2)  # P(z)

    asm.ldr_d_lit(4, "k_qs4")
    asm.ldr_d_lit(5, "k_qs3")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_qs2")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_qs1")
    asm.fmadd_d(4, 4, 2, 5)
    asm.ldr_d_lit(5, "k_one")
    asm.fmadd_d(4, 4, 2, 5)  # Q(z)

    asm.fdiv_d(3, 3, 4)
    asm.fmadd_d(0, 0, 3, 0)
    asm.ret()

    asm.label("_asin_hi")
    # z = 0.5 * (1.0 - u), t = sqrt(z)
    asm.ldr_d_lit(5, "k_one")
    asm.fsub_d(2, 5, 0)
    asm.fmul_d(2, 2, 1)
    asm.fsqrt_d(6, 2)  # d6 = t

    asm.ldr_d_lit(3, "k_ps5")
    asm.ldr_d_lit(4, "k_ps4")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps3")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps2")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps1")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "k_ps0")
    asm.fmadd_d(3, 3, 2, 4)
    asm.fmul_d(3, 3, 2)

    asm.ldr_d_lit(4, "k_qs4")
    asm.ldr_d_lit(7, "k_qs3")
    asm.fmadd_d(4, 4, 2, 7)
    asm.ldr_d_lit(7, "k_qs2")
    asm.fmadd_d(4, 4, 2, 7)
    asm.ldr_d_lit(7, "k_qs1")
    asm.fmadd_d(4, 4, 2, 7)
    asm.fmadd_d(4, 4, 2, 5)

    asm.fdiv_d(3, 3, 4)
    asm.fmadd_d(6, 6, 3, 6)  # t + t * R(z)
    asm.ldr_d_lit(7, "k_pio2")
    asm.ldr_d_lit(1, "k_two")
    asm.fmsub_d(0, 1, 6, 7)
    asm.ret()


def _emit_zero_buf_subroutine(asm: Arm64Asm) -> None:
    """Zero x1 bytes (multiple of 16) at x0 using NEON movi_2d_zero."""
    asm.label("_zero_buf")
    asm.movi_2d_zero(0)
    asm.cbz(1, "_zero_buf_done")
    asm.label("_zero_buf_loop")
    asm.str_q(0, 0, 0)
    asm.add_imm(0, 0, 16)
    asm.subs_imm(1, 1, 16)
    asm.b_cond("gt", "_zero_buf_loop")
    asm.label("_zero_buf_done")
    asm.ret()


def _emit_invert_xtx_subroutine(asm: Arm64Asm) -> None:
    """Invert K x K matrix S_XTX -> S_BREAD via partial-pivot Gauss-Jordan on S_AUG."""
    asm.label("_invert_xtx")
    asm.stp_pre(FP, LR, SP, -16)
    _ld_s(asm, 19, S_K)      # k
    _ld_s(asm, 20, S_KPAD)   # k_pad
    _ld_s(asm, 21, S_XTX)    # xtx
    _ld_s(asm, 22, S_AUG)    # aug
    asm.lsl_imm(23, 19, 1)   # w = 2*k

    # Fill aug[i, 0..k] = xtx[i, 0..k], aug[i, k..2k] = I
    asm.movz(9, 0)  # i
    asm.label("_inv_fill_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_inv_fill_done")
    asm.movz(10, 0)  # j
    asm.label("_inv_fill_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_inv_fill_j_done")
    asm.madd(11, 9, 20, 10)  # xtx idx = i*k_pad + j
    asm.ldr_d_reg_lsl3(0, 21, 11)
    asm.madd(12, 9, 23, 10)  # aug idx = i*w + j
    asm.str_d_reg_lsl3(0, 22, 12)
    asm.add(13, 12, 19)      # aug idx = i*w + k + j
    asm.cmp(9, 10)
    asm.b_cond("ne", "_inv_zero_id")
    asm.ldr_d_lit(1, "k_one")
    asm.b("_inv_st_id")
    asm.label("_inv_zero_id")
    asm.ldr_d_lit(1, "k_zero")
    asm.label("_inv_st_id")
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_fill_j")
    asm.label("_inv_fill_j_done")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_fill_i")
    asm.label("_inv_fill_done")

    # Gauss-Jordan elimination over col = 0..k-1
    asm.movz(9, 0)  # col
    asm.label("_inv_col_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_inv_elim_done")

    asm.mov(10, 9)  # piv = col
    asm.madd(11, 9, 23, 9)
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.fabs_d(0, 0)  # max_val

    asm.add_imm(12, 9, 1)  # row
    asm.label("_inv_piv_scan")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_inv_piv_found")
    asm.madd(11, 12, 23, 9)
    asm.ldr_d_reg_lsl3(1, 22, 11)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_inv_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(10, 12)
    asm.label("_inv_piv_next")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_piv_scan")
    asm.label("_inv_piv_found")

    # Check singularity: max_val < 1e-14 -> exit 4
    asm.ldr_d_lit(1, "k_piv_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_inv_piv_ok")
    emit_exit(asm, 4)
    asm.label("_inv_piv_ok")

    # Swap row col and row piv if piv != col
    asm.cmp(10, 9)
    asm.b_cond("eq", "_inv_no_swap")
    asm.movz(12, 0)  # j
    asm.label("_inv_swap_loop")
    asm.cmp(12, 23)
    asm.b_cond("ge", "_inv_no_swap")
    asm.madd(13, 9, 23, 12)
    asm.madd(14, 10, 23, 12)
    asm.ldr_d_reg_lsl3(0, 22, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_inv_swap_loop")
    asm.label("_inv_no_swap")

    # Normalize pivot row
    asm.madd(11, 9, 23, 9)
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(0, 1, 0)  # inv_piv
    asm.movz(12, 0)
    asm.label("_inv_scale_loop")
    asm.cmp(12, 23)
    asm.b_cond("ge", "_inv_scale_done")
    asm.madd(13, 9, 23, 12)
    asm.ldr_d_reg_lsl3(1, 22, 13)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 22, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_inv_scale_loop")
    asm.label("_inv_scale_done")

    # Eliminate all other rows
    asm.movz(12, 0)  # row
    asm.label("_inv_elim_row")
    asm.cmp(12, 19)
    asm.b_cond("ge", "_inv_next_col")
    asm.cmp(12, 9)
    asm.b_cond("eq", "_inv_elim_next_row")
    asm.madd(11, 12, 23, 9)
    asm.ldr_d_reg_lsl3(0, 22, 11)  # factor
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_inv_elim_next_row")

    asm.movz(13, 0)  # j
    asm.label("_inv_elim_j")
    asm.cmp(13, 23)
    asm.b_cond("ge", "_inv_elim_next_row")
    asm.madd(14, 9, 23, 13)
    asm.madd(15, 12, 23, 13)
    asm.ldr_d_reg_lsl3(1, 22, 14)
    asm.ldr_d_reg_lsl3(2, 22, 15)
    asm.fmsub_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 22, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_inv_elim_j")

    asm.label("_inv_elim_next_row")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_elim_row")

    asm.label("_inv_next_col")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_col_loop")
    asm.label("_inv_elim_done")

    # Copy right half of AUG -> S_BREAD (zero-padded to k_pad x k_pad)
    _ld_s(asm, 0, S_BREAD)
    asm.mul(1, 20, 20)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    _ld_s(asm, 24, S_BREAD)
    asm.movz(9, 0)
    asm.label("_inv_copy_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_inv_copy_done")
    asm.movz(10, 0)
    asm.label("_inv_copy_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_inv_copy_j_done")
    asm.madd(11, 9, 23, 10)
    asm.add(11, 11, 19)
    asm.ldr_d_reg_lsl3(0, 22, 11)
    asm.madd(12, 9, 20, 10)
    asm.str_d_reg_lsl3(0, 24, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_copy_j")
    asm.label("_inv_copy_j_done")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_copy_i")
    asm.label("_inv_copy_done")

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_sandwich_neon_subroutine(asm: Arm64Asm) -> None:
    """Compute V_OUT (x1) = scale (d0) * BREAD * MEAT (x0) * BREAD^T using 128-bit NEON fmla.2d.

    Preserves x28, FP, LR; clobbers x0-x15, x19-x25, d0-d7, v0-v7.
    """
    asm.label("_sandwich_neon")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(19, 0)  # meat_ptr
    asm.mov(20, 1)  # v_out_ptr
    asm.fmov_d(7, 0)  # scale in d7

    _ld_s(asm, 21, S_K)
    _ld_s(asm, 22, S_KPAD)
    _ld_s(asm, 23, S_BREAD)
    _ld_s(asm, 24, S_TMP_MAT)
    asm.lsl_imm(25, 22, 3)  # row_bytes = k_pad * 8

    # Zero TMP_MAT
    asm.mov(0, 24)
    asm.mul(1, 22, 22)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    # Step 1: TMP_MAT = BREAD * MEAT
    asm.movz(9, 0)  # i
    asm.label("_sw_i1")
    asm.cmp(9, 21)
    asm.b_cond("ge", "_sw_s1_done")
    asm.mul(11, 9, 25)
    asm.add(11, 24, 11)  # &tmp[i, 0]
    asm.mul(12, 9, 25)
    asm.add(12, 23, 12)  # &bread[i, 0]

    asm.movz(10, 0)  # l
    asm.label("_sw_l1")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_sw_i1_next")
    asm.ldr_d_reg_lsl3(0, 12, 10)  # bread[i, l]
    asm.dup_2d_elem0(0, 0)
    asm.mul(13, 10, 25)
    asm.add(13, 19, 13)  # &meat[l, 0]

    asm.movz(14, 0)  # byte_off j = 0 .. row_bytes step 16
    asm.label("_sw_j1")
    asm.cmp(14, 25)
    asm.b_cond("ge", "_sw_l1_next")
    asm.add(15, 13, 14)
    asm.ldr_q(1, 15, 0)
    asm.add(15, 11, 14)
    asm.ldr_q(2, 15, 0)
    asm.fmla_2d(2, 0, 1)
    asm.str_q(2, 15, 0)
    asm.add_imm(14, 14, 16)
    asm.b("_sw_j1")

    asm.label("_sw_l1_next")
    asm.add_imm(10, 10, 1)
    asm.b("_sw_l1")

    asm.label("_sw_i1_next")
    asm.add_imm(9, 9, 1)
    asm.b("_sw_i1")
    asm.label("_sw_s1_done")

    # Step 2: V_OUT[i, j] = scale * dot(TMP_MAT[i, :], BREAD[j, :])
    asm.movz(9, 0)  # i
    asm.label("_sw_i2")
    asm.cmp(9, 21)
    asm.b_cond("ge", "_sw_done")
    asm.mul(11, 9, 25)
    asm.add(11, 24, 11)  # &tmp[i, 0]
    asm.mul(12, 9, 25)
    asm.add(12, 20, 12)  # &v_out[i, 0]

    asm.movz(10, 0)  # j
    asm.label("_sw_j2")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_sw_i2_next")
    asm.mul(13, 10, 25)
    asm.add(13, 23, 13)  # &bread[j, 0]

    asm.movi_2d_zero(0)  # v0 accumulator
    asm.movz(14, 0)  # byte_off l = 0 .. row_bytes step 16
    asm.label("_sw_l2")
    asm.cmp(14, 25)
    asm.b_cond("ge", "_sw_l2_done")
    asm.add(15, 11, 14)
    asm.ldr_q(1, 15, 0)
    asm.add(15, 13, 14)
    asm.ldr_q(2, 15, 0)
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(14, 14, 16)
    asm.b("_sw_l2")

    asm.label("_sw_l2_done")
    asm.faddp_d(0, 0)
    asm.fmul_d(0, 0, 7)
    asm.str_d_reg_lsl3(0, 12, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_sw_j2")

    asm.label("_sw_i2_next")
    asm.add_imm(9, 9, 1)
    asm.b("_sw_i2")

    asm.label("_sw_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mergesort_lat_subroutine(asm: Arm64Asm) -> None:
    """Bottom-up O(N log N) merge sort on S_PERM[0..N] ordered by S_LAT_RAD."""
    asm.label("_mergesort_lat")
    asm.stp_pre(FP, LR, SP, -16)
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_LAT_RAD)
    _ld_s(asm, 21, S_PERM)
    _ld_s(asm, 22, S_PERM_TMP)

    # Init perm[i] = i
    asm.movz(9, 0)
    asm.label("_ms_init")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_ms_init_done")
    asm.str_w_reg_lsl2(9, 21, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_ms_init")
    asm.label("_ms_init_done")

    asm.movz(23, 1)  # width = 1
    asm.label("_ms_width_loop")
    asm.cmp(23, 19)
    asm.b_cond("ge", "_ms_done")

    asm.movz(24, 0)  # left = 0
    asm.label("_ms_left_loop")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_ms_copy_back")

    asm.add(9, 24, 23)  # mid = min(left + width, n)
    asm.cmp(9, 19)
    asm.csel(9, 9, 19, "lt")
    asm.add(10, 9, 23)  # right = min(mid + width, n)
    asm.cmp(10, 19)
    asm.csel(10, 10, 19, "lt")

    asm.mov(11, 24)  # i = left
    asm.mov(12, 9)   # j = mid
    asm.mov(13, 24)  # out = left

    asm.label("_ms_merge")
    asm.cmp(11, 9)
    asm.b_cond("ge", "_ms_tail_j")
    asm.cmp(12, 10)
    asm.b_cond("ge", "_ms_tail_i")

    asm.ldr_w_reg_lsl2(14, 21, 11)  # idx_i
    asm.ldr_w_reg_lsl2(15, 21, 12)  # idx_j
    asm.ldr_d_reg_lsl3(0, 20, 14)   # lat[idx_i]
    asm.ldr_d_reg_lsl3(1, 20, 15)   # lat[idx_j]
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_ms_take_j")

    asm.str_w_reg_lsl2(14, 22, 13)
    asm.add_imm(11, 11, 1)
    asm.add_imm(13, 13, 1)
    asm.b("_ms_merge")

    asm.label("_ms_take_j")
    asm.str_w_reg_lsl2(15, 22, 13)
    asm.add_imm(12, 12, 1)
    asm.add_imm(13, 13, 1)
    asm.b("_ms_merge")

    asm.label("_ms_tail_i")
    asm.cmp(11, 9)
    asm.b_cond("ge", "_ms_next_block")
    asm.ldr_w_reg_lsl2(14, 21, 11)
    asm.str_w_reg_lsl2(14, 22, 13)
    asm.add_imm(11, 11, 1)
    asm.add_imm(13, 13, 1)
    asm.b("_ms_tail_i")

    asm.label("_ms_tail_j")
    asm.cmp(12, 10)
    asm.b_cond("ge", "_ms_next_block")
    asm.ldr_w_reg_lsl2(15, 21, 12)
    asm.str_w_reg_lsl2(15, 22, 13)
    asm.add_imm(12, 12, 1)
    asm.add_imm(13, 13, 1)
    asm.b("_ms_tail_j")

    asm.label("_ms_next_block")
    asm.lsl_imm(14, 23, 1)
    asm.add(24, 24, 14)
    asm.b("_ms_left_loop")

    asm.label("_ms_copy_back")
    asm.movz(9, 0)
    asm.label("_ms_cb_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_ms_next_width")
    asm.ldr_w_reg_lsl2(14, 22, 9)
    asm.str_w_reg_lsl2(14, 21, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_ms_cb_loop")

    asm.label("_ms_next_width")
    asm.lsl_imm(23, 23, 1)
    asm.b("_ms_width_loop")

    asm.label("_ms_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_conley_kernel(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _emit_rodata_constants(asm)

    # ---------------- Entry Point (_start via LC_MAIN) ----------------
    asm.label("_start")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(FP, SP)
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.mov(STATE, SP)

    # Check argc == 2
    asm.cmp_imm(0, 2)
    asm.b_cond("eq", "_argc_ok")
    emit_write_literal(asm, "msg_usage", b"Usage: silicon_conley <input.bin>\n")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    asm.ldr(19, 1, 8)  # argv[1] path

    # SYS_OPEN(path, O_RDONLY=0, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)
    asm.label("_open_ok")
    asm.mov(19, 0)  # fd

    # SYS_LSEEK(fd, 0, SEEK_END=2)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 2)
    asm.label("_lseek_ok")
    asm.mov(20, 0)  # file_size
    _st_s(asm, 20, S_FILE_SIZE)
    asm.cmp_imm(20, HDR_BYTES)
    asm.b_cond("ge", "_size_hdr_ok")
    emit_exit(asm, 2)
    asm.label("_size_hdr_ok")

    # SYS_MMAP(0, file_size, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 20)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 19)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_file_ok")
    emit_exit(asm, 2)
    asm.label("_mmap_file_ok")
    asm.mov(21, 0)  # file_ptr
    _st_s(asm, 21, S_FILE_PTR)

    # SYS_CLOSE(fd)
    asm.mov(0, 19)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Validate CONLEY01 magic and header fields
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, MAGIC_U64)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 2)
    asm.label("_magic_ok")

    asm.ldr(19, 21, 8)   # n
    asm.ldr(20, 21, 16)  # k
    asm.ldr(22, 21, 24)  # kernel_id
    asm.ldr(23, 21, 32)  # time_lags
    asm.ldr_d(0, 21, 40) # cutoff_km
    asm.ldr_d(1, 21, 48) # radius_km
    asm.ldr(24, 21, 56)  # flags

    asm.cbnz(19, "_n_ok")
    emit_exit(asm, 2)
    asm.label("_n_ok")
    asm.cbnz(20, "_k_ok")
    emit_exit(asm, 2)
    asm.label("_k_ok")
    asm.cmp_imm(22, 2)
    asm.b_cond("ls", "_kern_ok")
    emit_exit(asm, 2)
    asm.label("_kern_ok")

    # Validate cutoff_km > 0 and finite, radius_km > 0 and finite
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_cut_gt0")
    emit_exit(asm, 2)
    asm.label("_cut_gt0")
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_rad_gt0")
    emit_exit(asm, 2)
    asm.label("_rad_gt0")
    asm.ldr_d_lit(2, "k_big_lim")
    asm.fcmp_d(0, 2)
    asm.b_cond("lo", "_cut_fin")
    emit_exit(asm, 2)
    asm.label("_cut_fin")
    asm.fcmp_d(1, 2)
    asm.b_cond("lo", "_rad_fin")
    emit_exit(asm, 2)
    asm.label("_rad_fin")

    _st_s(asm, 19, S_N)
    _st_s(asm, 20, S_K)
    asm.add_imm(25, 20, 1)
    asm.movn(9, 1)
    asm.and_reg(25, 25, 9)  # k_pad = (k + 1) & ~1
    _st_s(asm, 25, S_KPAD)
    _st_s(asm, 22, S_KERNEL_ID)
    _st_s(asm, 23, S_TIME_LAGS)
    _st_sd(asm, 0, S_CUTOFF_KM)
    _st_sd(asm, 1, S_RADIUS_KM)
    _st_s(asm, 24, S_FLAGS)

    asm.ubfx(26, 24, 1, 1)  # has_time = (flags >> 1) & 1
    _st_s(asm, 26, S_HAS_TIME)

    # Check exact file_size = 64 + (n*k + 3*n)*8 + (has_time ? n*8 : 0)
    asm.mul(9, 19, 20)
    asm.add(10, 19, 19, 1)  # 3*n
    asm.add(9, 9, 10)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, HDR_BYTES)
    asm.cbz(26, "_no_time_sz")
    asm.add(9, 9, 19, 3)
    asm.label("_no_time_sz")
    _ld_s(asm, 10, S_FILE_SIZE)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_fsize_ok")
    emit_exit(asm, 2)
    asm.label("_fsize_ok")

    # Compute input array pointers
    asm.add_imm(9, 21, HDR_BYTES)  # X
    _st_s(asm, 9, S_IN_X)
    asm.mul(10, 19, 20)
    asm.add(9, 9, 10, 3)           # y
    _st_s(asm, 9, S_IN_Y)
    asm.add(9, 9, 19, 3)           # lat
    _st_s(asm, 9, S_IN_LAT)
    asm.add(9, 9, 19, 3)           # lon
    _st_s(asm, 9, S_IN_LON)
    asm.add(9, 9, 19, 3)           # time (if has_time)
    _st_s(asm, 9, S_IN_TIME)

    # Finite-input guard on X, y, lat, lon (fail-closed exit 5 on NaN/Inf)
    _ld_s(asm, 9, S_IN_X)
    asm.mul(10, 19, 20)
    asm.add(11, 19, 19, 1)
    asm.add(10, 10, 11)
    asm.ldr_d_lit(1, "k_big_lim")
    asm.label("_chk_finite_loop")
    asm.ldr_d(0, 9, 0)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 1)
    asm.b_cond("lo", "_chk_finite_ok")
    emit_exit(asm, 5)
    asm.label("_chk_finite_ok")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("gt", "_chk_finite_loop")

    # Reserve workspace layout offsets in X21
    asm.movz(21, 0)
    asm.mul(10, 19, 25)
    asm.lsl_imm(10, 10, 3)  # n * k_pad * 8
    asm.mul(11, 25, 25)
    asm.lsl_imm(11, 11, 3)  # k_pad * k_pad * 8
    asm.lsl_imm(12, 25, 3)  # k_pad * 8
    asm.mul(13, 20, 20)
    asm.lsl_imm(13, 13, 4)  # k * 2k * 8
    asm.lsl_imm(14, 19, 3)  # n * 8
    asm.lsl_imm(15, 19, 2)  # n * 4

    _emit_reserve(asm, 10, S_X_PAD)
    _emit_reserve(asm, 11, S_XTX)
    _emit_reserve(asm, 12, S_XTY)
    _emit_reserve(asm, 13, S_AUG)
    _emit_reserve(asm, 11, S_BREAD)
    _emit_reserve(asm, 12, S_BETA)
    _emit_reserve(asm, 10, S_SCORES)
    _emit_reserve(asm, 11, S_MEAT_HC)
    _emit_reserve(asm, 11, S_MEAT_CON)
    _emit_reserve(asm, 11, S_TMP_MAT)
    _emit_reserve(asm, 11, S_V_HC1)
    _emit_reserve(asm, 11, S_V_CON)
    _emit_reserve(asm, 14, S_LAT_RAD)
    _emit_reserve(asm, 14, S_UX)
    _emit_reserve(asm, 14, S_UY)
    _emit_reserve(asm, 14, S_UZ)
    _emit_reserve(asm, 15, S_PERM)
    _emit_reserve(asm, 15, S_PERM_TMP)
    _emit_reserve(asm, 14, S_SLAT)
    _emit_reserve(asm, 14, S_SUX)
    _emit_reserve(asm, 14, S_SUY)
    _emit_reserve(asm, 14, S_SUZ)
    _emit_reserve(asm, 14, S_STIME)
    _emit_reserve(asm, 10, S_SSCORES)

    # Page-align workspace size to 16 KiB
    asm.mov_imm64(9, 0x3FFF)
    asm.add(21, 21, 9)
    asm.movn(9, 0x3FFF)
    asm.and_reg(21, 21, 9)
    _st_s(asm, 21, S_WS_SIZE)
    emit_mmap_anon(asm, 21, 22)
    _st_s(asm, 22, S_WS_PTR)

    # Relocate workspace pointers
    asm.movz(9, WS_SLOT_FIRST)
    asm.label("_reloc_loop")
    asm.add(11, STATE, 9)
    asm.ldr(10, 11, 0)
    asm.add(10, 10, 22)
    asm.str(10, 11, 0)
    asm.add_imm(9, 9, 8)
    asm.cmp_imm(9, WS_SLOT_LAST)
    asm.b_cond("le", "_reloc_loop")

    # ---------------- Start Hardware Cycle Counter ----------------
    asm.isb()
    asm.mrs_cntvct(19)
    _st_s(asm, 19, S_TICKS_START)

    # Zero accumulators: X_PAD, XTX, XTY, MEAT_HC, MEAT_CON
    _ld_s(asm, 0, S_X_PAD)
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 25, S_KPAD)
    asm.mul(1, 19, 25)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    _ld_s(asm, 0, S_XTX)
    asm.mul(1, 25, 25)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    _ld_s(asm, 0, S_XTY)
    asm.lsl_imm(1, 25, 3)
    asm.bl("_zero_buf")

    _ld_s(asm, 0, S_MEAT_HC)
    asm.mul(1, 25, 25)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    _ld_s(asm, 0, S_MEAT_CON)
    asm.mul(1, 25, 25)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_buf")

    # ---------------- Stage 1: Copy X -> X_PAD + NEON XtX & Xty ----------------
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 25, S_KPAD)
    asm.lsl_imm(26, 25, 3)    # k_pad_bytes
    _ld_s(asm, 21, S_IN_X)
    _ld_s(asm, 22, S_IN_Y)
    _ld_s(asm, 23, S_X_PAD)
    _ld_s(asm, 24, S_XTX)
    _ld_s(asm, 27, S_XTY)

    asm.movi_2d_zero(8)  # d8 = y_sum accumulator

    asm.movz(9, 0)  # i
    asm.label("_s1_i")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_s1_done")

    # Copy row X[i, 0..k] -> X_PAD[i, 0..k]
    asm.movz(10, 0)
    asm.label("_s1_cp")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_s1_cp_done")
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_s1_cp")
    asm.label("_s1_cp_done")

    # y_i in d0, y_sum += y_i
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.fadd_d(8, 8, 0)
    asm.dup_2d_elem0(0, 0)  # v0 = [y_i, y_i]

    # Xty += x_pad_i * y_i (NEON 2-wide)
    asm.movz(10, 0)
    asm.label("_s1_xty")
    asm.cmp(10, 26)
    asm.b_cond("ge", "_s1_xty_done")
    asm.add(11, 23, 10)
    asm.ldr_q(1, 11, 0)
    asm.add(12, 27, 10)
    asm.ldr_q(2, 12, 0)
    asm.fmla_2d(2, 1, 0)
    asm.str_q(2, 12, 0)
    asm.add_imm(10, 10, 16)
    asm.b("_s1_xty")
    asm.label("_s1_xty_done")

    # XtX += x_pad_i^T * x_pad_i (NEON 2-wide)
    asm.movz(10, 0)  # a = 0..k-1
    asm.label("_s1_xtx_a")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_s1_next_i")
    asm.ldr_d_reg_lsl3(0, 23, 10)
    asm.dup_2d_elem0(0, 0)  # v0 = [xa, xa]
    asm.mul(11, 10, 26)
    asm.add(11, 24, 11)  # &xtx[a, 0]

    asm.movz(12, 0)  # b_off = 0..k_pad_bytes step 16
    asm.label("_s1_xtx_b")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_s1_xtx_a_next")
    asm.add(13, 23, 12)
    asm.ldr_q(1, 13, 0)
    asm.add(14, 11, 12)
    asm.ldr_q(2, 14, 0)
    asm.fmla_2d(2, 1, 0)
    asm.str_q(2, 14, 0)
    asm.add_imm(12, 12, 16)
    asm.b("_s1_xtx_b")

    asm.label("_s1_xtx_a_next")
    asm.add_imm(10, 10, 1)
    asm.b("_s1_xtx_a")

    asm.label("_s1_next_i")
    asm.add(21, 21, 20, 3)  # X += k*8
    asm.add(23, 23, 26)     # X_PAD += k_pad*8
    asm.add_imm(9, 9, 1)
    asm.b("_s1_i")

    asm.label("_s1_done")
    asm.ucvtf_d_x(9, 19)
    asm.fdiv_d(8, 8, 9)
    _st_sd(asm, 8, S_Y_MEAN)

    # ---------------- Stage 2: Invert XtX -> BREAD & Beta = BREAD * Xty ----------------
    asm.bl("_invert_xtx")

    _ld_s(asm, 20, S_K)
    _ld_s(asm, 25, S_KPAD)
    asm.lsl_imm(26, 25, 3)
    _ld_s(asm, 21, S_BREAD)
    _ld_s(asm, 22, S_XTY)
    _ld_s(asm, 23, S_BETA)

    asm.movz(9, 0)
    asm.label("_beta_i")
    asm.cmp(9, 25)
    asm.b_cond("ge", "_beta_done")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_beta_zero_pad")
    asm.mul(10, 9, 26)
    asm.add(10, 21, 10)  # &bread[i, 0]
    asm.movi_2d_zero(0)
    asm.movz(11, 0)
    asm.label("_beta_j")
    asm.cmp(11, 26)
    asm.b_cond("ge", "_beta_j_done")
    asm.add(12, 10, 11)
    asm.ldr_q(1, 12, 0)
    asm.add(13, 22, 11)
    asm.ldr_q(2, 13, 0)
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(11, 11, 16)
    asm.b("_beta_j")
    asm.label("_beta_j_done")
    asm.faddp_d(0, 0)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_beta_i")

    asm.label("_beta_zero_pad")
    asm.ldr_d_lit(0, "k_zero")
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_beta_i")
    asm.label("_beta_done")

    # ---------------- Stage 3: Residuals, R2, SCORES, MEAT_HC, Unit-Sphere (ux, uy, uz) ----------------
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 25, S_KPAD)
    asm.lsl_imm(26, 25, 3)

    _ld_sd(asm, 8, S_Y_MEAN)   # d8 = y_mean
    asm.movi_2d_zero(9)        # d9 = sse
    asm.movi_2d_zero(10)       # d10 = sst
    asm.ldr_d_lit(11, "k_deg2rad")

    asm.movz(21, 0)  # i = 0..n-1
    asm.label("_s3_i")
    asm.cmp(21, 19)
    asm.b_cond("ge", "_s3_done")

    _ld_s(asm, 9, S_X_PAD)
    asm.mul(10, 21, 26)
    asm.add(9, 9, 10)   # &x_pad[i, 0]
    _ld_s(asm, 11, S_BETA)

    # yhat = dot(x_pad[i], beta)
    asm.movi_2d_zero(0)
    asm.movz(12, 0)
    asm.label("_s3_dot")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_s3_dot_done")
    asm.add(13, 9, 12)
    asm.ldr_q(1, 13, 0)
    asm.add(14, 11, 12)
    asm.ldr_q(2, 14, 0)
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(12, 12, 16)
    asm.b("_s3_dot")
    asm.label("_s3_dot_done")
    asm.faddp_d(0, 0)  # d0 = yhat

    _ld_s(asm, 12, S_IN_Y)
    asm.ldr_d_reg_lsl3(1, 12, 21)  # y[i]
    asm.fsub_d(2, 1, 0)            # u = y[i] - yhat
    asm.fmadd_d(9, 2, 2, 9)        # sse += u^2
    asm.fsub_d(3, 1, 8)            # dy = y[i] - y_mean
    asm.fmadd_d(10, 3, 3, 10)      # sst += dy^2

    # scores[i, 0..k_pad] = x_pad[i] * u
    asm.mul(10, 21, 26)
    _ld_s(asm, 13, S_SCORES)
    asm.add(13, 13, 10)            # &scores[i, 0]

    asm.dup_2d_elem0(0, 2)         # v0 = [u, u]
    asm.movz(12, 0)
    asm.label("_s3_sc")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_s3_sc_done")
    asm.add(14, 9, 12)
    asm.ldr_q(1, 14, 0)
    asm.fmul_2d(1, 1, 0)
    asm.add(15, 13, 12)
    asm.str_q(1, 15, 0)
    asm.add_imm(12, 12, 16)
    asm.b("_s3_sc")
    asm.label("_s3_sc_done")

    # MEAT_HC += scores[i]^T * scores[i]
    _ld_s(asm, 14, S_MEAT_HC)
    asm.movz(12, 0)  # a = 0..k-1
    asm.label("_s3_hc_a")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_s3_hc_done")
    asm.ldr_d_reg_lsl3(0, 13, 12)
    asm.dup_2d_elem0(0, 0)
    asm.mul(15, 12, 26)
    asm.add(15, 14, 15)  # &meat_hc[a, 0]

    asm.movz(11, 0)  # b_off
    asm.label("_s3_hc_b")
    asm.cmp(11, 26)
    asm.b_cond("ge", "_s3_hc_a_next")
    asm.add(22, 13, 11)
    asm.ldr_q(1, 22, 0)
    asm.add(23, 15, 11)
    asm.ldr_q(2, 23, 0)
    asm.fmla_2d(2, 1, 0)
    asm.str_q(2, 23, 0)
    asm.add_imm(11, 11, 16)
    asm.b("_s3_hc_b")

    asm.label("_s3_hc_a_next")
    asm.add_imm(12, 12, 1)
    asm.b("_s3_hc_a")
    asm.label("_s3_hc_done")

    # Unit-sphere coordinates (ux, uy, uz) and lat_rad[i]
    _ld_s(asm, 12, S_IN_LAT)
    asm.ldr_d_reg_lsl3(0, 12, 21)
    asm.fmul_d(0, 0, 11)  # lat_rad
    _ld_s(asm, 13, S_LAT_RAD)
    asm.str_d_reg_lsl3(0, 13, 21)
    asm.bl("_sin_cos_d0")  # d0 = slat, d1 = clat
    asm.fmov_d(12, 0)      # d12 = slat
    asm.fmov_d(13, 1)      # d13 = clat

    _ld_s(asm, 12, S_IN_LON)
    asm.ldr_d_reg_lsl3(0, 12, 21)
    asm.fmul_d(0, 0, 11)   # lon_rad
    asm.bl("_sin_cos_d0")  # d0 = slon, d1 = clon

    asm.fmul_d(2, 13, 1)   # ux = clat * clon
    asm.fmul_d(3, 13, 0)   # uy = clat * slon
    _ld_s(asm, 14, S_UX)
    asm.str_d_reg_lsl3(2, 14, 21)
    _ld_s(asm, 14, S_UY)
    asm.str_d_reg_lsl3(3, 14, 21)
    _ld_s(asm, 14, S_UZ)
    asm.str_d_reg_lsl3(12, 14, 21)

    asm.add_imm(21, 21, 1)
    asm.b("_s3_i")

    asm.label("_s3_done")
    # r2 = 1.0 - sse / sst
    asm.ldr_d_lit(0, "k_zero")
    asm.fcmp_d_zero(10)
    asm.b_cond("le", "_s3_r2_st")
    asm.fdiv_d(0, 9, 10)
    asm.ldr_d_lit(1, "k_one")
    asm.fsub_d(0, 1, 0)
    asm.label("_s3_r2_st")
    _st_sd(asm, 0, S_R2)

    # Compute dof_scale = (flags & 1 && n > k) ? n / (n - k) : 1.0
    _ld_s(asm, 9, S_FLAGS)
    asm.and_imm(9, 9, 1)
    asm.ldr_d_lit(0, "k_one")
    asm.cbz(9, "_dof_st")
    asm.cmp(19, 20)
    asm.b_cond("le", "_dof_st")
    asm.sub(10, 19, 20)
    asm.ucvtf_d_x(1, 19)
    asm.ucvtf_d_x(2, 10)
    asm.fdiv_d(0, 1, 2)
    asm.label("_dof_st")
    _st_sd(asm, 0, S_DOF_SCALE)

    # ---------------- Stage 4: Merge sort by lat_rad & permute contiguous arrays ----------------
    asm.bl("_mergesort_lat")

    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 25, S_KPAD)
    asm.lsl_imm(26, 25, 3)
    _ld_s(asm, 21, S_PERM)
    _ld_s(asm, 22, S_HAS_TIME)

    asm.movz(9, 0)  # pos = 0..n-1
    asm.label("_perm_loop")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_perm_done")
    asm.ldr_w_reg_lsl2(10, 21, 9)  # orig_idx

    _ld_s(asm, 11, S_LAT_RAD)
    _ld_s(asm, 12, S_SLAT)
    asm.ldr_d_reg_lsl3(0, 11, 10)
    asm.str_d_reg_lsl3(0, 12, 9)

    _ld_s(asm, 11, S_UX)
    _ld_s(asm, 12, S_SUX)
    asm.ldr_d_reg_lsl3(0, 11, 10)
    asm.str_d_reg_lsl3(0, 12, 9)

    _ld_s(asm, 11, S_UY)
    _ld_s(asm, 12, S_SUY)
    asm.ldr_d_reg_lsl3(0, 11, 10)
    asm.str_d_reg_lsl3(0, 12, 9)

    _ld_s(asm, 11, S_UZ)
    _ld_s(asm, 12, S_SUZ)
    asm.ldr_d_reg_lsl3(0, 11, 10)
    asm.str_d_reg_lsl3(0, 12, 9)

    asm.cbz(22, "_perm_no_t")
    _ld_s(asm, 11, S_IN_TIME)
    _ld_s(asm, 12, S_STIME)
    asm.ldr_reg_lsl3(13, 11, 10)
    asm.str_reg_lsl3(13, 12, 9)
    asm.label("_perm_no_t")

    _ld_s(asm, 11, S_SCORES)
    _ld_s(asm, 12, S_SSCORES)
    asm.mul(13, 10, 26)
    asm.add(11, 11, 13)
    asm.mul(14, 9, 26)
    asm.add(12, 12, 14)

    asm.movz(15, 0)
    asm.label("_perm_sc")
    asm.cmp(15, 26)
    asm.b_cond("ge", "_perm_next")
    asm.add(23, 11, 15)
    asm.ldr_q(0, 23, 0)
    asm.add(24, 12, 15)
    asm.str_q(0, 24, 0)
    asm.add_imm(15, 15, 16)
    asm.b("_perm_sc")

    asm.label("_perm_next")
    asm.add_imm(9, 9, 1)
    asm.b("_perm_loop")
    asm.label("_perm_done")

    # ---------------- Stage 5: Spatial-Band + 3D Chord Pruning + NEON Conley Meat ----------------
    _ld_sd(asm, 0, S_CUTOFF_KM)
    _ld_sd(asm, 1, S_RADIUS_KM)
    asm.fdiv_d(2, 0, 1)
    asm.ldr_d_lit(3, "k_eps_lat")
    asm.fadd_d(2, 2, 3)
    _st_sd(asm, 2, S_DLAT_MAX)

    asm.ldr_d_lit(3, "k_two")
    asm.fmul_d(3, 3, 1)
    asm.fdiv_d(0, 0, 3)  # cutoff / (2*R)
    asm.ldr_d_lit(4, "k_pio2")
    asm.fmin_d(0, 0, 4)
    asm.bl("_sin_cos_d0")  # u_max = d0
    asm.fmul_d(0, 0, 0)
    asm.ldr_d_lit(4, "k_four")
    asm.fmul_d(0, 0, 4)
    asm.ldr_d_lit(3, "k_eps_lat")
    asm.fadd_d(0, 0, 3)
    _st_sd(asm, 0, S_C2_MAX)

    _ld_s(asm, 9, S_TIME_LAGS)
    asm.add_imm(9, 9, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d_lit(1, "k_one")
    asm.fdiv_d(0, 1, 0)
    _st_sd(asm, 0, S_INV_TDENOM)

    # Persistent registers during spatial sweep (x19..x27, d8..d15 preserved across _asin_d0!)
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 25, S_KPAD)
    asm.lsl_imm(26, 25, 3)   # k_pad_bytes

    _ld_sd(asm, 8, S_DLAT_MAX)
    _ld_sd(asm, 9, S_C2_MAX)
    _ld_sd(asm, 10, S_CUTOFF_KM)
    _ld_sd(asm, 11, S_RADIUS_KM)
    _ld_sd(asm, 12, S_INV_TDENOM)

    asm.movz(21, 0)  # i = 0..n-1
    asm.label("_con_i")
    asm.cmp(21, 19)
    asm.b_cond("ge", "_con_done")

    _ld_s(asm, 22, S_SSCORES)
    asm.mul(9, 21, 26)
    asm.add(22, 22, 9)       # s_i ptr in x22
    _ld_s(asm, 23, S_MEAT_CON)

    # Self-term: MEAT_CON += s_i^T * s_i (NEON fmla.2d)
    asm.movz(10, 0)
    asm.label("_con_self_a")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_con_self_done")
    asm.ldr_d_reg_lsl3(0, 22, 10)
    asm.dup_2d_elem0(0, 0)
    asm.mul(11, 10, 26)
    asm.add(11, 23, 11)
    asm.movz(12, 0)
    asm.label("_con_self_b")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_con_self_a_next")
    asm.add(13, 22, 12)
    asm.ldr_q(1, 13, 0)
    asm.add(14, 11, 12)
    asm.ldr_q(2, 14, 0)
    asm.fmla_2d(2, 1, 0)
    asm.str_q(2, 14, 0)
    asm.add_imm(12, 12, 16)
    asm.b("_con_self_b")
    asm.label("_con_self_a_next")
    asm.add_imm(10, 10, 1)
    asm.b("_con_self_a")
    asm.label("_con_self_done")

    # Load i coords into d13 (lat_i), d14 (ux_i), d15 (uy_i), d16 (uz_i)
    # and hoist S_SLAT/S_SUX/S_SUY/S_SUZ base pointers into x1..x4 for fast rejection loop
    _ld_s(asm, 1, S_SLAT)
    _ld_s(asm, 2, S_SUX)
    _ld_s(asm, 3, S_SUY)
    _ld_s(asm, 4, S_SUZ)
    asm.ldr_d_reg_lsl3(13, 1, 21)
    asm.ldr_d_reg_lsl3(14, 2, 21)
    asm.ldr_d_reg_lsl3(15, 3, 21)
    asm.ldr_d_reg_lsl3(16, 4, 21)

    asm.add_imm(24, 21, 1)  # j = i + 1
    asm.b("_con_j")

    asm.label("_con_j_reload")
    _ld_s(asm, 1, S_SLAT)
    _ld_s(asm, 2, S_SUX)
    _ld_s(asm, 3, S_SUY)
    _ld_s(asm, 4, S_SUZ)

    asm.label("_con_j")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_con_i_next")

    # Band check: if slat[j] - lat_i > dlat_max: break
    asm.ldr_d_reg_lsl3(0, 1, 24)
    asm.fsub_d(0, 0, 13)
    asm.fcmp_d(0, 8)
    asm.b_cond("gt", "_con_i_next")

    # 3D chord squared c2 = dx^2 + dy^2 + dz^2
    asm.ldr_d_reg_lsl3(0, 2, 24)
    asm.fsub_d(0, 14, 0)
    asm.fmul_d(0, 0, 0)

    asm.ldr_d_reg_lsl3(17, 3, 24)
    asm.fsub_d(17, 15, 17)
    asm.fmadd_d(0, 17, 17, 0)

    asm.ldr_d_reg_lsl3(18, 4, 24)
    asm.fsub_d(18, 16, 18)
    asm.fmadd_d(0, 18, 18, 0)  # d0 = c2

    asm.fcmp_d(0, 9)
    asm.b_cond("le", "_con_j_hit")
    asm.add_imm(24, 24, 1)
    asm.b("_con_j")

    asm.label("_con_j_hit")
    # Temporal check if has_time
    asm.ldr_d_lit(7, "k_one")  # d7 = wt
    _ld_s(asm, 9, S_HAS_TIME)
    asm.cbz(9, "_con_time_ok")
    _ld_s(asm, 10, S_STIME)
    asm.ldr_reg_lsl3(11, 10, 21)
    asm.ldr_reg_lsl3(12, 10, 24)
    asm.subs(11, 11, 12)
    asm.b_cond("ge", "_con_dt_pos")
    asm.neg(11, 11)
    asm.label("_con_dt_pos")
    _ld_s(asm, 12, S_TIME_LAGS)
    asm.cmp(11, 12)
    asm.b_cond("gt", "_con_j_next")
    asm.ucvtf_d_x(1, 11)
    asm.fmsub_d(7, 1, 12, 7)
    asm.label("_con_time_ok")

    # u = min(1.0, 0.5 * sqrt(c2))
    asm.fsqrt_d(0, 0)
    asm.ldr_d_lit(1, "k_half")
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, "k_one")
    asm.fmin_d(0, 0, 1)
    asm.fmov_d(17, 7)  # save wt in d17 across _asin_d0! (d16 holds uz_i)
    asm.bl("_asin_d0")  # d0 = asin(u)

    asm.ldr_d_lit(1, "k_two")
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 11)  # d = 2 * R * asin(u)
    asm.fcmp_d(0, 10)     # compare d vs cutoff_km
    asm.b_cond("gt", "_con_j_next")

    # Kernel weight ws in d0
    _ld_s(asm, 9, S_KERNEL_ID)
    asm.cbnz(9, "_con_k_not_bart")
    # Bartlett: 1 - d / cutoff
    asm.fdiv_d(0, 0, 10)
    asm.ldr_d_lit(1, "k_one")
    asm.fsub_d(0, 1, 0)
    asm.b("_con_k_done")

    asm.label("_con_k_not_bart")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_con_k_epan")
    # Uniform: 1.0
    asm.ldr_d_lit(0, "k_one")
    asm.b("_con_k_done")

    asm.label("_con_k_epan")
    # Epanechnikov: 1 - (d / cutoff)^2
    asm.fdiv_d(0, 0, 10)
    asm.ldr_d_lit(1, "k_one")
    asm.fmsub_d(0, 0, 0, 1)

    asm.label("_con_k_done")
    asm.fmul_d(0, 0, 17)  # w = ws * wt
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_con_j_next")

    # NEON rank-2 meat update: MEAT_CON += w * (s_i s_j^T + s_j s_i^T)
    _ld_s(asm, 9, S_SSCORES)
    asm.mul(10, 24, 26)
    asm.add(9, 9, 10)  # s_j ptr in x9

    asm.movz(10, 0)  # a = 0..k-1
    asm.label("_con_upd_a")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_con_j_next")
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fmul_d(1, 1, 0)
    asm.dup_2d_elem0(1, 1)  # v1 = [w * si[a], w * si[a]]
    asm.ldr_d_reg_lsl3(2, 9, 10)
    asm.fmul_d(2, 2, 0)
    asm.dup_2d_elem0(2, 2)  # v2 = [w * sj[a], w * sj[a]]

    asm.mul(11, 10, 26)
    asm.add(11, 23, 11)  # &meat_con[a, 0]

    asm.movz(12, 0)  # b_off = 0..k_pad_bytes step 16
    asm.label("_con_upd_b")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_con_upd_a_next")
    asm.add(13, 9, 12)
    asm.ldr_q(3, 13, 0)  # sj[b..b+2]
    asm.add(14, 22, 12)
    asm.ldr_q(4, 14, 0)  # si[b..b+2]
    asm.add(15, 11, 12)
    asm.ldr_q(5, 15, 0)  # M[a, b..b+2]
    asm.fmla_2d(5, 1, 3)
    asm.fmla_2d(5, 2, 4)
    asm.str_q(5, 15, 0)
    asm.add_imm(12, 12, 16)
    asm.b("_con_upd_b")

    asm.label("_con_upd_a_next")
    asm.add_imm(10, 10, 1)
    asm.b("_con_upd_a")

    asm.label("_con_j_next")
    asm.add_imm(24, 24, 1)
    asm.b("_con_j_reload")

    asm.label("_con_i_next")
    asm.add_imm(21, 21, 1)
    asm.b("_con_i")
    asm.label("_con_done")

    # ---------------- Stage 6: Sandwiches (V_HC1, V_CON) & Timing Stop ----------------
    _ld_s(asm, 0, S_MEAT_HC)
    _ld_s(asm, 1, S_V_HC1)
    _ld_sd(asm, 0, S_DOF_SCALE)
    asm.bl("_sandwich_neon")

    _ld_s(asm, 0, S_MEAT_CON)
    _ld_s(asm, 1, S_V_CON)
    _ld_sd(asm, 0, S_DOF_SCALE)
    asm.bl("_sandwich_neon")

    asm.isb()
    asm.mrs_cntvct(19)
    asm.mrs_cntfrq(20)
    _ld_s(asm, 21, S_TICKS_START)
    asm.sub(19, 19, 21)
    _st_s(asm, 19, S_TICKS_TOTAL)
    _st_s(asm, 20, S_CNTFRQ)

    # ---------------- Output KEY=VALUE Lines ----------------
    emit_write_literal(asm, "lbl_n", b"N_OBS=")
    _ld_s(asm, 0, S_N)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_k", b"K_FEATURES=")
    _ld_s(asm, 0, S_K)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_kern", b"KERNEL_ID=")
    _ld_s(asm, 0, S_KERNEL_ID)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_tlag", b"TIME_LAGS=")
    _ld_s(asm, 0, S_TIME_LAGS)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_cut", b"CUTOFF_KM=")
    _ld_sd(asm, 0, S_CUTOFF_KM)
    asm.bl("_print_f64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_r2", b"R2=")
    _ld_sd(asm, 0, S_R2)
    asm.bl("_print_f64")
    emit_print_newline(asm)

    # BETA_j
    asm.movz(19, 0)
    asm.label("_pr_beta")
    _ld_s(asm, 20, S_K)
    asm.cmp(19, 20)
    asm.b_cond("ge", "_pr_beta_done")
    emit_write_literal(asm, "lbl_beta", b"BETA_")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq1", b"=")
    _ld_s(asm, 21, S_BETA)
    asm.ldr_d_reg_lsl3(0, 21, 19)
    asm.bl("_print_f64")
    emit_print_newline(asm)
    asm.add_imm(19, 19, 1)
    asm.b("_pr_beta")
    asm.label("_pr_beta_done")

    # SE_HC1_j
    asm.movz(19, 0)
    asm.label("_pr_hc1")
    _ld_s(asm, 20, S_K)
    asm.cmp(19, 20)
    asm.b_cond("ge", "_pr_hc1_done")
    emit_write_literal(asm, "lbl_hc1", b"SE_HC1_")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq2", b"=")
    _ld_s(asm, 21, S_V_HC1)
    _ld_s(asm, 22, S_KPAD)
    asm.madd(23, 19, 22, 19)
    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.fsqrt_d(0, 0)
    asm.bl("_print_f64")
    emit_print_newline(asm)
    asm.add_imm(19, 19, 1)
    asm.b("_pr_hc1")
    asm.label("_pr_hc1_done")

    # SE_CONLEY_j
    asm.movz(19, 0)
    asm.label("_pr_se_con")
    _ld_s(asm, 20, S_K)
    asm.cmp(19, 20)
    asm.b_cond("ge", "_pr_se_con_done")
    emit_write_literal(asm, "lbl_secon", b"SE_CONLEY_")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq3", b"=")
    _ld_s(asm, 21, S_V_CON)
    _ld_s(asm, 22, S_KPAD)
    asm.madd(23, 19, 22, 19)
    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.fsqrt_d(0, 0)
    asm.bl("_print_f64")
    emit_print_newline(asm)
    asm.add_imm(19, 19, 1)
    asm.b("_pr_se_con")
    asm.label("_pr_se_con_done")

    # V_CONLEY_a_b
    asm.movz(19, 0)
    asm.label("_pr_v_a")
    _ld_s(asm, 20, S_K)
    asm.cmp(19, 20)
    asm.b_cond("ge", "_pr_v_done")
    asm.mov(21, 19)
    asm.label("_pr_v_b")
    _ld_s(asm, 20, S_K)
    asm.cmp(21, 20)
    asm.b_cond("ge", "_pr_v_a_next")
    emit_write_literal(asm, "lbl_vcon", b"V_CONLEY_")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_us", b"_")
    asm.mov(0, 21)
    asm.bl("_print_u64")
    emit_write_literal(asm, "lbl_eq4", b"=")
    _ld_s(asm, 22, S_V_CON)
    _ld_s(asm, 23, S_KPAD)
    asm.madd(24, 19, 23, 21)
    asm.ldr_d_reg_lsl3(0, 22, 24)
    asm.bl("_print_f64")
    emit_print_newline(asm)
    asm.add_imm(21, 21, 1)
    asm.b("_pr_v_b")
    asm.label("_pr_v_a_next")
    asm.add_imm(19, 19, 1)
    asm.b("_pr_v_a")
    asm.label("_pr_v_done")

    emit_write_literal(asm, "lbl_ticks", b"TICKS_TOTAL=")
    _ld_s(asm, 0, S_TICKS_TOTAL)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    emit_write_literal(asm, "lbl_freq", b"CNTFRQ=")
    _ld_s(asm, 0, S_CNTFRQ)
    asm.bl("_print_u64")
    emit_print_newline(asm)

    # Clean up mmaps
    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    emit_exit(asm, 0)

    # ---------------- Subroutines ----------------
    _emit_sin_cos_subroutine(asm)
    _emit_asin_subroutine(asm)
    _emit_zero_buf_subroutine(asm)
    _emit_invert_xtx_subroutine(asm)
    _emit_sandwich_neon_subroutine(asm)
    _emit_mergesort_lat_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_conley")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit raw ARM64+NEON Mach-O kernel for conley-rs")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "build" / "silicon_conley",
        help="Output Mach-O path (default: build/silicon_conley)",
    )
    args = parser.parse_args()
    meta = build_conley_kernel(args.out)
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']} B "
        f"({meta['instruction_count']} insns, code={meta['code_bytes']} B, rodata={meta['rodata_bytes']} B)"
    )


if __name__ == "__main__":
    main()
