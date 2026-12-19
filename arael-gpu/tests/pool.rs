//! The device's pool (CUDA, else HIP, else the CPU device): a dropped block
//! is handed out again, zeroed, a fresh one below 64 MiB has room for a
//! quarter more, so solves of a slightly changed structure allocate nothing
//! new. From 64 MiB on a block has the size asked, and a block a larger
//! request outgrew goes back to the driver.
#![cfg(any(feature = "cuda", feature = "hip", feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use std::sync::Arc;

use arael_faer::schur::schur_symbolic;
use arael_faer::supernodal::{SupernodalParams, SupernodalSymbolic, nd_block_order};
#[cfg(feature = "cuda")]
use arael_gpu::cuda::CudaDevice as Dev;
#[cfg(all(feature = "hip", not(feature = "cuda")))]
use arael_gpu::hip::HipDevice as Dev;
#[cfg(all(feature = "metal", target_vendor = "apple", not(any(feature = "cuda", feature = "hip"))))]
use arael_gpu::metal::MetalDevice as Dev;
#[cfg(all(feature = "cpu", not(any(feature = "cuda", feature = "hip", all(feature = "metal", target_vendor = "apple")))))]
use arael_gpu::cpu::CpuDevice as Dev;
use arael_gpu::test_util::{ba_like, rel_residual};
use arael_gpu::{Device, GpuFactor, GpuPrecision, GpuSchur};

#[test]
fn dropped_blocks_are_reused_zeroed_and_with_room_to_grow() {
    let dev = Dev::new(0).unwrap();
    let sizes = [100usize, 4096, 1 << 20, 3 << 20];
    let blocks: Vec<_> = sizes
        .iter()
        .map(|&n| {
            let mut b = dev.alloc(n).unwrap();
            dev.write(&mut b, 0, &vec![7u8; n]).unwrap();
            b
        })
        .collect();
    let (made, reserved) = (dev.allocations(), dev.reserved_bytes());
    assert_eq!(made, sizes.len());
    assert!(reserved >= sizes.iter().map(|n| n + n / 4).sum::<usize>(), "{reserved}");
    drop(blocks);
    // the same sizes, then a fifth larger: the dropped blocks serve both
    for grow in [1.0, 1.2] {
        let again: Vec<_> = sizes.iter().map(|&n| dev.alloc((n as f64 * grow) as usize).unwrap()).collect();
        assert_eq!((dev.allocations(), dev.reserved_bytes()), (made, reserved), "grown by {grow}");
        for b in &again {
            let mut back = vec![1u8; b.len()];
            dev.read(b, 0, &mut back).unwrap();
            assert!(back.iter().all(|&v| v == 0), "a reused block comes back zeroed");
        }
    }
    // twice as large is a new block
    let big = dev.alloc(2 * sizes[3]).unwrap();
    assert_eq!(dev.allocations(), made + 1);
    assert_eq!(big.len(), 2 * sizes[3]);
}

/// From 64 MiB on a block has the size asked, rounded up to 16 MiB: the
/// room to spare of blocks of gigabytes is what a device runs out of. A
/// larger request gives the free large blocks back to the driver, after
/// the work queued on them has run; a block in use stays.
#[test]
fn large_blocks_have_the_size_asked_and_outgrown_ones_go_back() {
    const MIB: usize = 1 << 20;
    let dev = Dev::new(0).unwrap();
    let small = dev.alloc(4096).unwrap();
    let mut a = dev.alloc(100 * MIB).unwrap();
    let mut held = dev.alloc(70 * MIB).unwrap();
    dev.write(&mut held, 0, &[9u8; 64]).unwrap();
    let base = 5120 + 112 * MIB + 80 * MIB;
    assert_eq!((dev.allocations(), dev.reserved_bytes()), (3, base));
    assert_eq!((dev.live_bytes(), dev.peak_bytes()), (4096 + 170 * MIB, 4096 + 170 * MIB));

    // the same size again takes the block
    drop(a);
    assert_eq!(dev.live_bytes(), 4096 + 70 * MIB);
    a = dev.alloc(100 * MIB).unwrap();
    assert_eq!((dev.allocations(), dev.reserved_bytes()), (3, base));

    // a copy into the block is still queued when a larger request sends it
    // back to the driver
    let mut host = dev.alloc_host(100 * MIB).unwrap();
    dev.host_mut(&mut host).unwrap().fill(7);
    dev.write_from_host(&mut a, 0, &host, 0..100 * MIB).unwrap();
    drop(a);
    let mut b = dev.alloc(200 * MIB).unwrap();
    assert_eq!((dev.allocations(), dev.reserved_bytes()), (4, 5120 + 80 * MIB + 208 * MIB));
    assert_eq!((dev.live_bytes(), dev.peak_bytes()), (4096 + 270 * MIB, 4096 + 270 * MIB));

    // the fresh block is zeroed and holds what is written, and the block
    // in use kept its bytes
    let mut back = [1u8; 64];
    for at in [0, 200 * MIB - 64] {
        dev.read(&b, at, &mut back).unwrap();
        assert_eq!(back, [0u8; 64], "at {at}");
    }
    dev.write(&mut b, 200 * MIB - 64, &[5u8; 64]).unwrap();
    dev.read(&b, 200 * MIB - 64, &mut back).unwrap();
    assert_eq!(back, [5u8; 64]);
    dev.read(&held, 0, &mut back).unwrap();
    assert_eq!(back, [9u8; 64]);
    drop((small, b, held));
    assert_eq!((dev.live_bytes(), dev.peak_bytes()), (0, 4096 + 270 * MIB));
}

/// A fresh reduction and factor per solve, as a caller solving problem after
/// problem makes them: after the first structure, a different structure of
/// the same size and one 5% larger allocate nothing.
#[test]
fn solves_of_slightly_changed_structures_allocate_nothing() {
    let dev = Arc::new(Dev::new(0).unwrap());
    let mut after = Vec::new();
    for (np, nl, seed) in [(80usize, 1200usize, 2u64), (80, 1200, 4), (84, 1260, 5), (76, 1140, 6)] {
        let (h, dense, rhs, elim) = ba_like(np, nl, seed);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let order = nd_block_order(&sym.s);
        let sn = SupernodalSymbolic::new(&sym.s, Some(&order), &SupernodalParams::default()).unwrap();
        let n = h.symbolic().ncols();
        let wide = arael_gpu::test_util::wide(&*dev);
        let mut g = GpuSchur::new(&dev, &sym, h.symbolic(), wide).unwrap();
        let mut f = GpuFactor::new(&dev, GpuPrecision::F32, &sn, &sym.s, &Default::default(), wide).unwrap();
        let mut delta = vec![0.0f64; n];
        for _ in 0..3 {
            g.solve(&mut f, h.vals(), &rhs, Some((4, 1e-10)), &mut delta).unwrap();
        }
        assert!(rel_residual(&dense, n, &delta, &rhs) < 1e-8);
        after.push(dev.allocations());
    }
    assert!(after.iter().all(|&a| a == after[0]), "allocations after each structure: {after:?}");
}
