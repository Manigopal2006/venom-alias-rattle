//! seL4-inspired runtime memory capability descriptor and isolation guard.
//!
//! Matches the C-ABI layout constructed in Python (`venom/capability.py`) before
//! invoking compiled ARM64 machine code.

pub const CAP_READ: u8 = 0x01;
pub const CAP_WRITE: u8 = 0x02;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorCapability {
    pub base_ptr: *mut u8,
    pub byte_len: usize,
    pub strides: [usize; 4],
    pub shape: [usize; 4],
    pub permissions: u8, // 0x01 = READ, 0x02 = WRITE
}

impl TensorCapability {
    #[allow(dead_code)]
    pub fn can_read(&self) -> bool {
        self.permissions & CAP_READ != 0
    }

    #[allow(dead_code)]
    pub fn can_write(&self) -> bool {
        self.permissions & CAP_WRITE != 0
    }

    #[allow(dead_code)]
    pub fn end_addr(&self) -> Result<usize, String> {
        let start = self.base_ptr as usize;
        start
            .checked_add(self.byte_len)
            .ok_or_else(|| "Capability address range overflows usize".into())
    }

    #[allow(dead_code)]
    pub fn validate(&self, required_perm: u8, elem_bytes: usize, rank: usize) -> Result<(), String> {
        if self.permissions & required_perm != required_perm {
            return Err(format!(
                "Capability lacks required permissions (have 0x{:02x}, need 0x{:02x})",
                self.permissions, required_perm
            ));
        }
        if rank > 4 {
            return Err(format!("Capability supports up to rank 4, got rank {rank}"));
        }
        if self.byte_len > 0 {
            if self.base_ptr.is_null() {
                return Err("Null base pointer for non-empty tensor capability".into());
            }
            if elem_bytes > 0 && (self.base_ptr as usize) % elem_bytes != 0 {
                return Err(format!(
                    "Misaligned tensor pointer 0x{:x} for {elem_bytes}-byte elements",
                    self.base_ptr as usize
                ));
            }
            let _ = self.end_addr()?;
        }
        // Verify shape/stride span does not exceed declared byte_len.
        if rank > 0 && self.byte_len > 0 {
            let mut max_offset: usize = 0;
            for i in 0..rank {
                if self.shape[i] == 0 {
                    return Ok(());
                }
                let steps = self.shape[i] - 1;
                let term = steps
                    .checked_mul(self.strides[i])
                    .ok_or_else(|| "Stride span overflow in capability".to_string())?;
                max_offset = max_offset
                    .checked_add(term)
                    .ok_or_else(|| "Max byte offset overflow in capability".to_string())?;
            }
            let required_bytes = max_offset
                .checked_add(elem_bytes)
                .ok_or_else(|| "Required byte length overflow in capability".to_string())?;
            if required_bytes > self.byte_len {
                return Err(format!(
                    "Tensor shape/strides require {required_bytes} bytes but capability grants {}",
                    self.byte_len
                ));
            }
        }
        Ok(())
    }
}

/// Ensures mutable output capability does not overlap any input capability.
#[allow(dead_code)]
pub fn check_no_aliasing(inputs: &[TensorCapability], output: &TensorCapability) -> Result<(), String> {
    if output.byte_len == 0 {
        return Ok(());
    }
    let out_start = output.base_ptr as usize;
    let out_end = output.end_addr()?;
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.byte_len == 0 {
            continue;
        }
        let in_start = inp.base_ptr as usize;
        let in_end = inp.end_addr()?;
        if out_start < in_end && in_start < out_end {
            return Err(format!(
                "Memory aliasing violation: output [0x{out_start:x}, 0x{out_end:x}) overlaps input[{idx}] [0x{in_start:x}, 0x{in_end:x})"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_layout_and_aliasing() {
        let mut a = [0f32; 4];
        let mut b = [0f32; 4];
        let cap_a = TensorCapability {
            base_ptr: a.as_mut_ptr() as *mut u8,
            byte_len: 16,
            strides: [4, 0, 0, 0],
            shape: [4, 0, 0, 0],
            permissions: CAP_READ,
        };
        let cap_b = TensorCapability {
            base_ptr: b.as_mut_ptr() as *mut u8,
            byte_len: 16,
            strides: [4, 0, 0, 0],
            shape: [4, 0, 0, 0],
            permissions: CAP_READ | CAP_WRITE,
        };
        assert!(cap_a.validate(CAP_READ, 4, 1).is_ok());
        assert!(cap_a.validate(CAP_WRITE, 4, 1).is_err());
        assert!(check_no_aliasing(&[cap_a], &cap_b).is_ok());
        assert!(check_no_aliasing(&[cap_a], &cap_a).is_err());
    }

    #[test]
    fn capability_struct_offsets() {
        assert_eq!(std::mem::offset_of!(TensorCapability, base_ptr), 0);
        assert_eq!(std::mem::offset_of!(TensorCapability, byte_len), 8);
        assert_eq!(std::mem::offset_of!(TensorCapability, strides), 16);
        assert_eq!(std::mem::offset_of!(TensorCapability, shape), 48);
        assert_eq!(std::mem::offset_of!(TensorCapability, permissions), 80);
    }

    #[test]
    fn capability_rejects_out_of_bounds_stride() {
        let mut buf = [0u8; 8];
        let bad = TensorCapability {
            base_ptr: buf.as_mut_ptr(),
            byte_len: 8,
            strides: [4, 0, 0, 0],
            shape: [4, 0, 0, 0],
            permissions: CAP_READ,
        };
        assert!(bad.validate(CAP_READ, 4, 1).is_err());
    }
}
