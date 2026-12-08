//! Native SM 6.2 FP16 (`half` / `i16`) lowering helpers and verification
//! tests for hardware that supports native 16-bit shader ops.

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::{Lower, Why, host_native16, inline_f16};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value};

impl Lower<'_> {
    /// Whether this lowering emits native SM 6.2 16-bit float ops (`half` / `i16`).
    pub(super) fn native_f16(&self) -> bool {
        (super::super::shader_opt() & super::super::bitcode::opt::NATIVE_F16 != 0) && host_native16()
    }

    /// Removes and returns any cached low/high native `half` values for `v`.
    pub(super) fn remove_f16(&mut self, v: Value) -> (Option<V>, Option<V>) {
        (
            self.f16_vals.remove(&(v, false)),
            self.f16_vals.remove(&(v, true)),
        )
    }

    /// Restores cached low/high native `half` values for `v`.
    pub(super) fn restore_f16(&mut self, v: Value, saved: (Option<V>, Option<V>)) {
        if let Some(lo) = saved.0 {
            self.f16_vals.insert((v, false), lo);
        } else {
            self.f16_vals.remove(&(v, false));
        }
        if let Some(hi) = saved.1 {
            self.f16_vals.insert((v, true), hi);
        } else {
            self.f16_vals.remove(&(v, true));
        }
    }

    /// Extracts low or high 16 bits from an `i32` SSA value as a DXIL `half`.
    pub(super) fn half_from_i32(&mut self, mut x: V, high: bool) -> V {
        let c = self.cur;
        if high {
            let k16 = self.s.m.i32(16);
            x = self.s.m.bin(c, Bin::LShr, x, k16);
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let i16v = self.s.m.cast(c, Cast::Trunc, x, i16t);
        self.s.m.cast(c, Cast::Bitcast, i16v, f16t)
    }

    /// Zero-extends a DXIL `half` into the low 16 bits of an `i32`.
    pub(super) fn half_to_i32_low(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let i16v = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, i16v, self.s.t.i32)
    }

    /// Emits `dx.op.unary.f16` for native `half`.
    pub(super) fn unary_f16(&mut self, op: u32, h: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[h])
    }

    /// Emits `dx.op.binary.f16` for native `half`.
    pub(super) fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    /// Emits `dx.op.tertiary.f16` FMad (`46`) for native `half`.
    pub(super) fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, c])
    }

    /// Native `half` maximum (`max`) or minimum preserving RDNA2 signed-zero ordering.
    pub(super) fn half_max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        if self.s.m.half_nonzero_k(a) || self.s.m.half_nonzero_k(b) {
            return r;
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let mag = self.s.m.i16(0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, mag);
        let zero = self.s.m.i16(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, f16t);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Reads an operand as a native DXIL `half`, using `f16_vals` when safe and applying `abs`/`neg`.
    pub(super) fn half_f16_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        k: usize,
        high: bool,
        abs: bool,
        neg: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        if let Operand::Const(kc @ 240..=248) = *op {
            // An inline FP16 constant occupies the low word of its 32-bit source.
            let mut bits = if high { 0 } else { inline_f16(kc) as u16 };
            if abs {
                bits &= 0x7FFF;
            }
            if neg {
                bits ^= 0x8000;
            }
            return Ok(self.s.m.f16(bits));
        }
        let mut h = match self.src0 {
            Some(x) if k == 0 => self.half_from_i32(x, high),
            _ => {
                let reg_val = match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                if !self.free_on
                    && let Some(val) = reg_val
                    && let Some(&cached) = self.f16_vals.get(&(val, high))
                {
                    cached
                } else {
                    let raw = self.f16_operand(inst, op)?;
                    self.half_from_i32(raw, high)
                }
            }
        };
        if abs {
            h = self.unary_f16(6, h);
        }
        if neg {
            let nz = self.s.m.f16(0x8000);
            h = self.s.m.bin(c, Bin::Sub, nz, h);
        }
        Ok(h)
    }

    /// Source `k` of a 16-bit float instruction as a native `half` with `opsel`/`abs`/`neg`.
    pub(super) fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => {}
                5 => high = true,
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        self.half_f16_op(inst, &op, k, high, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0)
    }

    /// Writes a native `half` result into `inst`'s destination half and caches `(new, half)` when unguarded.
    pub(super) fn write_half_native(&mut self, inst: &Inst, h: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let high = v.opsel >> 3 & 1 != 0;
        let x = self.half_to_i32_low(h);
        self.write_half(inst, x, guard)?;
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.f16_vals.insert((new, high), h);
            if let Some(old) = inst.read(Reg::V(reg))
                && let Some(&other) = self.f16_vals.get(&(old, !high))
            {
                self.f16_vals.insert((new, !high), other);
            }
        }
        Ok(())
    }

    /// Lowers a VOP3P `v_pk_*_f16` instruction natively in DXIL `half`.
    pub(super) fn packed16_native(
        &mut self,
        inst: &Inst,
        op: &str,
        guard: Option<V>,
        n: usize,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let mut h_res = [self.s.m.f16(0); 2];
        let mut halves = Vec::with_capacity(2);
        for (idx, high) in [false, true].into_iter().enumerate() {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let sop = *v.src.get(k).ok_or("a missing operand")?;
                let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                let neg = (if high { v.neg_hi } else { v.neg }) >> k & 1 != 0;
                xs.push(self.half_f16_op(inst, &sop, k, sel, false, neg)?);
            }
            let mut r = match op {
                "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                "min_f16" => self.half_max_min(false, xs[0], xs[1]),
                "max_f16" => self.half_max_min(true, xs[0], xs[1]),
                _ => self.fmad_f16(xs[0], xs[1], xs[2]),
            };
            if v.clamp {
                r = self.unary_f16(7, r);
            }
            h_res[idx] = r;
            halves.push(self.half_to_i32_low(r));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.f16_vals.insert((new, false), h_res[0]);
            self.f16_vals.insert((new, true), h_res[1]);
        }
        Ok(())
    }
}
