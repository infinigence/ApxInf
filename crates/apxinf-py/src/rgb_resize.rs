use std::{arch::aarch64::*, sync::OnceLock, thread};

use numpy::{PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

const INPUT: usize = 256;
const OUTPUT: usize = 378;
const INPUT_ROW: usize = INPUT * 3;
const OUTPUT_ROW: usize = OUTPUT * 3;
const BAND: usize = OUTPUT / 2;

#[derive(Clone, Copy)]
struct Coordinate {
    left: usize,
    right: usize,
    left_weight: f32,
    right_weight: f32,
}

struct Group {
    output: usize,
    input: usize,
    left: [u8; 16],
    right: [u8; 16],
    left_weight: [f32; 16],
    right_weight: [f32; 16],
}

struct Geometry {
    rows: [Coordinate; OUTPUT],
    columns: Vec<Group>,
}

fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let rows = std::array::from_fn(|position| {
            let scale = INPUT as f32 / OUTPUT as f32;
            let source = scale.mul_add(position as f32 + 0.5, -0.5).max(0.0);
            let left = (source as usize).min(INPUT - 1);
            let right_weight = (source - left as f32).clamp(0.0, 1.0);
            Coordinate {
                left,
                right: (left + 1).min(INPUT - 1),
                left_weight: 1.0 - right_weight,
                right_weight,
            }
        });
        let columns = (0..OUTPUT_ROW).step_by(16).map(|offset| {
            let output = offset.min(OUTPUT_ROW - 16);
            let input = (rows[output / 3].left * 3).min(INPUT_ROW - 32);
            let mut group = Group {
                output, input, left: [0; 16], right: [0; 16],
                left_weight: [0.0; 16], right_weight: [0.0; 16],
            };
            for lane in 0..16 {
                let index = output + lane;
                let coord = rows[index / 3];
                let left = coord.left * 3 + index % 3 - input;
                let right = coord.right * 3 + index % 3 - input;
                assert!(left < 32 && right < 32);
                group.left[lane] = left as u8;
                group.right[lane] = right as u8;
                group.left_weight[lane] = coord.left_weight;
                group.right_weight[lane] = coord.right_weight;
            }
            group
        }).collect();
        Geometry { rows, columns }
    })
}

unsafe fn blend8(left: uint8x8_t, right: uint8x8_t, group: &Group, lane: usize, out: *mut f32) {
    let left = vmovl_u8(left);
    let right = vmovl_u8(right);
    let a = [vget_low_u16(left), vget_high_u16(left)];
    let b = [vget_low_u16(right), vget_high_u16(right)];
    for index in 0..2 {
        let offset = index * 4;
        let a = vcvtq_f32_u32(vmovl_u16(a[index]));
        let b = vcvtq_f32_u32(vmovl_u16(b[index]));
        let wa = vld1q_f32(group.left_weight.as_ptr().add(lane + offset));
        let wb = vld1q_f32(group.right_weight.as_ptr().add(lane + offset));
        vst1q_f32(out.add(offset), vfmaq_f32(vmulq_f32(b, wb), a, wa));
    }
}

fn horizontal(input: &[u8], output: &mut [f32; OUTPUT_ROW], columns: &[Group]) {
    for group in columns {
        // Every group covers 16 output bytes within the row. The last group can overlap.
        unsafe {
            let source = vld1q_u8_x2(input.as_ptr().add(group.input));
            let left = vqtbl2q_u8(source, vld1q_u8(group.left.as_ptr()));
            let right = vqtbl2q_u8(source, vld1q_u8(group.right.as_ptr()));
            let dst = output.as_mut_ptr().add(group.output);
            blend8(vget_low_u8(left), vget_low_u8(right), group, 0, dst);
            blend8(vget_high_u8(left), vget_high_u8(right), group, 8, dst.add(8));
        }
    }
}

fn resize_band(input: &[u8], destination: &mut [u8], start: usize, geometry: &Geometry) {
    let mut rows = [[0.0; OUTPUT_ROW]; 2];
    let mut cached = [None; 2];
    for (y, dst) in destination.chunks_exact_mut(OUTPUT_ROW).enumerate() {
        let coord = geometry.rows[start + y];
        for row in [coord.left, coord.right] {
            let slot = row % 2;
            if cached[slot] != Some(row) {
                let offset = row * INPUT_ROW;
                horizontal(&input[offset..offset + INPUT_ROW], &mut rows[slot], &geometry.columns);
                cached[slot] = Some(row);
            }
        }
        let left = &rows[coord.left % 2];
        let right = &rows[coord.right % 2];
        for offset in (0..OUTPUT_ROW).step_by(16) {
            let offset = offset.min(OUTPUT_ROW - 16);
            // Both horizontal rows and the destination contain all 16 lanes.
            unsafe {
                let blend = |lane| {
                    let a = vld1q_f32(left.as_ptr().add(offset + lane));
                    let b = vld1q_f32(right.as_ptr().add(offset + lane));
                    let value = vfmaq_n_f32(vmulq_n_f32(b, coord.right_weight), a, coord.left_weight);
                    vqmovn_s32(vcvtnq_s32_f32(value))
                };
                let low = vqmovun_s16(vcombine_s16(blend(0), blend(4)));
                let high = vqmovun_s16(vcombine_s16(blend(8), blend(12)));
                vst1q_u8(dst.as_mut_ptr().add(offset), vcombine_u8(low, high));
            }
        }
    }
}

/// Resize the validated pair of HWC LIBERO frames into one fresh NHWC array.
#[pyfunction]
pub(super) fn _resize_libero_camera_pair<'py>(
    py: Python<'py>,
    first: PyReadonlyArray3<'py, u8>,
    second: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray4<u8>>> {
    let inputs = [first, second];
    let read = |image: &'_ PyReadonlyArray3<'py, u8>| {
        if image.shape() != [INPUT, INPUT, 3] || !image.is_c_contiguous() {
            return Err(PyValueError::new_err("LIBERO resize requires contiguous 256×256 HWC uint8"));
        }
        Ok(())
    };
    for image in &inputs {
        read(image)?;
    }
    let [first, second] = inputs.each_ref().map(|image| image.as_slice().expect("C contiguous"));
    let geometry = geometry();
    let mut out = vec![0; 2 * OUTPUT * OUTPUT_ROW];
    let (first_out, second_out) = out.split_at_mut(OUTPUT * OUTPUT_ROW);
    let (a, b) = first_out.split_at_mut(BAND * OUTPUT_ROW);
    let (c, d) = second_out.split_at_mut(BAND * OUTPUT_ROW);
    thread::scope(|scope| {
        scope.spawn(|| resize_band(first, a, 0, geometry));
        scope.spawn(|| resize_band(first, b, BAND, geometry));
        scope.spawn(|| resize_band(second, c, 0, geometry));
        resize_band(second, d, BAND, geometry);
    });
    PyArray1::from_vec_bound(py, out).reshape([2, OUTPUT, OUTPUT, 3])
}
