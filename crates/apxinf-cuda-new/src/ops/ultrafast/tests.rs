// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::{capture, CudaContext, ExecutionSession, CUDA_TEST_LOCK};
use std::{fs, path::PathBuf};

#[test]
fn contracts_are_unique_and_bounded() {
    let mut keys = std::collections::HashSet::new();
    for s in SPECS {
        assert!(std::ptr::eq(s.op.spec(s.rows).unwrap(), s));
        assert!(keys.insert((s.implementation_id(), s.rows)));
        assert!(s.workspace <= 1 << 20);
        assert_eq!(s.rows, s.native().rows as usize);
        assert!(s.args.iter().any(|a| a.access != Access::Read));
        assert!(s.args.len() <= 10);
        for b in s.args {
            assert!(b.bytes().unwrap() > 0);
        }
    }
    for m in [0, 137, 161, usize::MAX] {
        assert!(Op::Causal.spec(m).is_err());
    }
    assert!(extent(Element::Bf16, &[2, 8], 7).is_err());
    assert!(extent(Element::F32, &[usize::MAX, 2], 2).is_err());
    assert!(extent(Element::F32, &[0], 0).is_err());
}

#[test]
fn replay_keeps_code_and_rebinds_data() -> Result<()> {
    let _lock = CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let lib = Library::new(&ctx)?;
    let spec = Op::Euler.spec(0)?;
    let array = |b: &Binding| b.bind(CudaBuffer::alloc_zeros(b.bytes()?, 0).map_err(Error::Cuda)?);
    let x = array(&spec.args[0])?;
    let v = array(&spec.args[1])?;
    let y = array(&spec.args[2])?;
    assert!(lib.launch(Op::Euler, 0, &[&x, &v, &x]).is_err());
    assert!(lib.launch(Op::Euler, 0, &[&x, &v]).is_err());
    assert!(lib
        .launch(Op::Euler, 0, &[&x, &v, &v.view(0, &[5280], 5280)?])
        .is_err());
    let mut session = ExecutionSession::with_virtual_capacity(65536)?;
    let run = |s: &ExecutionSession| {
        // Reuse the same activation offset during capture, as in a transformer.
        for _ in 0..2 {
            let tmp = spec.args[2].bind(s.workspace().allocate(spec.args[2].bytes()?, 0)?)?;
            lib.launch(Op::Euler, 0, &[&x, &v, &tmp])?;
            lib.launch(Op::Euler, 0, &[&tmp, &v, &y])?;
        }
        Ok(())
    };
    session.prepare_right_sized(0, |s| s.prepare(|| run(s)))?;
    let graph = capture(&ctx, || session.run(|| run(&session)))?;
    assert_eq!(graph.node_count()?, 4);
    drop(lib);
    drop(session);
    for value in [2.0_f32, -1., 0.] {
        let input = half::bf16::from_f32(value).to_le_bytes().repeat(5280);
        v.storage
            .copy_from_host_on(&input, ctx.stream())
            .map_err(Error::Cuda)?;
        graph.replay()?;
        let mut got = vec![0; input.len()];
        y.storage
            .copy_to_host_on(&mut got, ctx.stream())
            .map_err(Error::Cuda)?;
        assert_eq!(
            got,
            half::bf16::from_f32(value * 0.5).to_le_bytes().repeat(5280)
        );
    }
    Ok(())
}

// Reference files are compact logical arrays. In particular, don't mistake
// packed K/V or Q/K/V views for contiguous matrices when replaying them.
const GUARD: usize = 256;
fn padded(b: &Binding, data: Option<&[u8]>) -> Vec<u8> {
    let mut result = vec![0xa5; b.bytes().unwrap() + 2 * GUARD];
    if let Some(raw) = data {
        let width = b.shape.last().unwrap() * b.element.bytes();
        let stride = b.stride * b.element.bytes();
        assert_eq!(
            raw.len(),
            b.shape.iter().product::<usize>() * b.element.bytes()
        );
        for (i, chunk) in raw.chunks_exact(width).enumerate() {
            result[GUARD + i * stride..GUARD + i * stride + width].copy_from_slice(chunk);
        }
    }
    result
}

#[test]
#[ignore = "requires on-device operator fixtures from verification"]
fn reference_cases() -> Result<()> {
    let _lock = CUDA_TEST_LOCK.lock().unwrap();
    let root = PathBuf::from(std::env::var_os("APXINF_ULTRAFAST_CASES").unwrap());
    let cases = fs::read_to_string(root.join("cases")).unwrap();
    let ctx = CudaContext::new(0).map_err(Error::Cuda)?;
    let lib = Library::new(&ctx)?;
    let mut failures = 0;
    assert!(!cases.trim().is_empty());
    for line in cases.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        let [name, op, rows, mode] = fields[..] else {
            panic!("invalid case {line}");
        };
        assert_eq!(mode, "exact");
        let s = SPECS
            .iter()
            .find(|s| format!("{:?}", s.op) == op && s.rows == rows.parse::<usize>().unwrap())
            .unwrap();
        let mut inputs = Vec::new();
        let mut args = Vec::new();
        for b in s.args {
            let path = root.join(format!("{name}-{}", b.name));
            let raw = (b.access != Access::Write).then(|| fs::read(&path).unwrap());
            let data = padded(b, raw.as_deref());
            let allocation = CudaBuffer::alloc(data.len(), 0).map_err(Error::Cuda)?;
            allocation
                .copy_from_host_on(&data, ctx.stream())
                .map_err(Error::Cuda)?;
            args.push(b.bind(allocation.view(GUARD, b.bytes()?).map_err(Error::Cuda)?)?);
            inputs.push((allocation, data));
        }
        let refs: Vec<_> = args.iter().collect();
        let run = || lib.launch(s.op, s.rows, &refs);
        run()?;
        let graph = capture(&ctx, run)?;
        assert!(graph.node_count()? > 0, "{line}");
        for phase in ["normal", "graph"] {
            if phase == "graph" {
                for ((allocation, init), b) in inputs.iter().zip(s.args) {
                    if b.access != Access::Read {
                        allocation
                            .copy_from_host_on(init, ctx.stream())
                            .map_err(Error::Cuda)?;
                    }
                }
                graph.replay()?;
            }
            for ((allocation, init), b) in inputs.iter().zip(s.args) {
                let mut got = vec![0; init.len()];
                allocation
                    .copy_to_host_on(&mut got, ctx.stream())
                    .map_err(Error::Cuda)?;
                assert_eq!(&got[..GUARD], &init[..GUARD], "{line} {} prefix", b.name);
                assert_eq!(
                    &got[got.len() - GUARD..],
                    &init[init.len() - GUARD..],
                    "{line} {} suffix",
                    b.name
                );
                if b.access == Access::Read {
                    assert!(
                        got == *init,
                        "read-only argument changed: {line} {}",
                        b.name
                    );
                    continue;
                }
                let output = &got[GUARD..got.len() - GUARD];
                let file = root.join(format!("{name}-{}.out", b.name));
                let expected = fs::read(&file).unwrap();
                assert_eq!(output.len(), expected.len());
                if output != expected {
                    let count = output
                        .iter()
                        .zip(expected)
                        .filter(|(a, b)| **a != *b)
                        .count();
                    eprintln!("MISMATCH {line} {} {phase}: {count} bytes", b.name);
                    failures += 1;
                }
            }
        }
        eprintln!("checked {line}");
    }
    assert_eq!(failures, 0);
    Ok(())
}
