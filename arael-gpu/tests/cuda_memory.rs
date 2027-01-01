//! What the CUDA driver holds for this process after the pool gives blocks
//! back. Alone in its process: every CUDA block of it is this test's.
#![cfg(feature = "cuda")]

use arael_gpu::Device;
use arael_gpu::cuda::CudaDevice;
use cudarc::driver::sys;

/// The bytes of the card the driver's memory pool holds for the process.
fn held() -> u64 {
    let (mut pool, mut bytes) = (std::ptr::null_mut(), 0u64);
    // SAFETY: out-parameters; the attribute is a u64.
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, 0).result().unwrap();
        let attr = sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT;
        sys::cuMemPoolGetAttribute(pool, attr, (&raw mut bytes).cast()).result().unwrap();
    }
    bytes
}

/// A block the pool gives back is free on the card when the call that gave
/// it back returns: to make room for another size, or by a trim. Without
/// that, the block asked for next does not fit on a card that is nearly
/// full.
#[test]
fn a_block_given_back_is_free_on_the_card() {
    const MIB: usize = 1 << 20;
    let dev = CudaDevice::new(0).unwrap();
    drop(dev.alloc(1024 * MIB).unwrap());
    assert!(held() >= 1024 * MIB as u64, "the pool keeps it");
    // a free block over an eighth larger goes back before the fresh one is made
    let block = dev.alloc(512 * MIB).unwrap();
    assert_eq!(dev.reserved_bytes(), 512 * MIB);
    assert!(held() < 768 * MIB as u64, "{} MiB held after the larger block went back", held() >> 20);
    drop(block);
    dev.trim().unwrap();
    assert_eq!(dev.reserved_bytes(), 0);
    assert!(held() < 256 * MIB as u64, "{} MiB held after a trim", held() >> 20);
}
