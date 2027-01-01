//! [`Pool`]: the memory a device has allocated, kept for reuse. A block
//! that is dropped goes back to its device's pool, and a request takes the
//! smallest free block that fits it before asking the driver, so solving
//! the same structure again allocates nothing.
//!
//! A request below [`LARGE`] gets a fresh block with room to spare (a
//! quarter more, rounded up to a size class): a solve of a slightly
//! changed structure allocates nothing either. A large request gets the
//! size asked, rounded up to 16 MiB, and takes a free block only when
//! that block is at most an eighth larger, or less than 16 MiB larger: a
//! block serves the request it was made for. When no free block fits a large
//! request, the free large blocks go back to the driver before the fresh
//! one is made: a structure that has changed left them, and they would
//! stay reserved for nothing. The room to spare of large blocks is what a
//! device runs out of first: a quarter and a size class on the blocks of a
//! large bundle adjustment come to 6 GB and more.
//!
//! When the driver refuses a fresh block, every free block goes back to
//! it and the block is asked for once more. A limit set on the pool
//! ([`Pool::set_limit`]) refuses a block as the driver does, and while the
//! pool holds more than the limit no free block is handed out again.
//!
//! The pool of pinned host memory ([`Pool::pinned`]) has size classes for
//! every request and keeps its blocks: pinning a fresh block takes about
//! 0.4 s a GiB, where a fresh device block takes 1 ms a GiB more than a
//! reused one.
//!
//! The memory left in a pool is released when the device and its last
//! block are gone.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::GpuError;

/// The bytes from which a request of device memory is large.
pub(crate) const LARGE: usize = 64 << 20;

/// What the size of a large block is rounded up to.
const GRANULE: usize = 16 << 20;

/// Memory of one runtime, `R` (released by its own drop), and what the
/// pool holds of it.
pub(crate) struct Pool<R> {
    /// Blocks not in use, with their sizes.
    free: Mutex<Vec<(usize, R)>>,
    /// Bytes of every block the pool holds, in use or free.
    reserved: AtomicUsize,
    /// Blocks made.
    allocations: AtomicUsize,
    /// Bytes asked for of the blocks in use.
    live: AtomicUsize,
    /// The most bytes in use at once since the last mark.
    peak: AtomicUsize,
    /// The most bytes `reserved` may come to; `usize::MAX` for no limit.
    limit: AtomicUsize,
    /// The bytes from which a request is large; `usize::MAX` in a pool
    /// without large requests.
    large: usize,
}

/// The block a request got ([`Pool::alloc`]).
pub(crate) struct Taken<R> {
    /// The block's own size, at least the bytes asked. The CPU device
    /// keeps the size in its block and does not read this.
    #[cfg_attr(not(any(feature = "cuda", feature = "hip", all(feature = "metal", target_vendor = "apple"))), allow(dead_code))]
    pub cap: usize,
    pub mem: R,
    /// Whether the driver made it for this request; else it comes from the
    /// pool with what its last user left in it. The Metal runtime reads
    /// it: a fresh buffer there is zeroed.
    #[cfg_attr(not(all(feature = "metal", target_vendor = "apple")), allow(dead_code))]
    pub fresh: bool,
}

impl<R> Pool<R> {
    /// A pool of device memory.
    pub fn new() -> Self {
        Self::with_large(LARGE)
    }

    /// A pool of pinned host memory: size classes for every request, and
    /// no block goes back to the driver before the pool is dropped.
    pub fn pinned() -> Self {
        Self::with_large(usize::MAX)
    }

    fn with_large(large: usize) -> Self {
        Pool {
            free: Mutex::new(Vec::new()),
            reserved: AtomicUsize::new(0),
            allocations: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            limit: AtomicUsize::new(usize::MAX),
            large,
        }
    }

    /// A block of at least `bytes`: the smallest free block that fits, else
    /// a fresh one from `make`, which is given the block's size.
    ///
    /// `release` gives blocks back to the driver, after the work queued on
    /// them has run. It gets every free block when the pool holds more than
    /// its limit, the free large blocks when no free block fits a large
    /// request, and every free block when `make` fails, after which `make`
    /// is called once more.
    pub fn alloc(
        &self,
        bytes: usize,
        mut make: impl FnMut(usize) -> Result<R, GpuError>,
        mut release: impl FnMut(Vec<R>) -> Result<(), GpuError>,
    ) -> Result<Taken<R>, GpuError> {
        if self.reserved_bytes() > self.limit.load(Ordering::Relaxed) {
            let left = self.take_free();
            if !left.is_empty() {
                release(left)?;
            }
        }
        if let Some((cap, mem)) = self.take(bytes) {
            self.used(bytes);
            return Ok(Taken { cap, mem, fresh: false });
        }
        let cap = self.capacity(bytes).ok_or_else(|| GpuError::Limit(format!("block for {bytes} bytes exceeds the addressable size")))?;
        if bytes >= self.large {
            let left = self.drain(|free| free >= self.large);
            if !left.is_empty() {
                release(left)?;
            }
        }
        let mut make = |cap: usize| {
            let limit = self.limit.load(Ordering::Relaxed);
            if self.reserved_bytes().saturating_add(cap) > limit {
                return Err(GpuError::Memory(format!("the limit set is {:.1} MB", limit as f64 / 1e6)));
            }
            make(cap)
        };
        let mem = match make(cap) {
            Ok(mem) => mem,
            Err(refused) => {
                let unused = if self.large == usize::MAX { Vec::new() } else { self.take_free() };
                if unused.is_empty() {
                    return Err(self.refused(refused, bytes, cap));
                }
                release(unused)?;
                make(cap).map_err(|e| self.refused(e, bytes, cap))?
            }
        };
        self.reserved.fetch_add(cap, Ordering::Relaxed);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        self.used(bytes);
        Ok(Taken { cap, mem, fresh: true })
    }

    /// A block of `cap` bytes, `bytes` of them asked for, back into the pool.
    pub fn give(&self, cap: usize, bytes: usize, mem: R) {
        self.live.fetch_sub(bytes, Ordering::Relaxed);
        self.free.lock().unwrap_or_else(|e| e.into_inner()).push((cap, mem));
    }

    /// The most bytes the pool may hold, in use or free; `None` for no
    /// limit. When it holds more, its free blocks go at the next
    /// [`alloc`](Self::alloc) and the blocks in use stay.
    pub fn set_limit(&self, bytes: Option<usize>) {
        self.limit.store(bytes.unwrap_or(usize::MAX), Ordering::Relaxed);
    }

    /// Every free block, taken out of the pool for good.
    pub fn take_free(&self) -> Vec<R> {
        self.drain(|_| true)
    }

    /// Blocks made over the pool's life.
    pub fn allocations(&self) -> usize {
        self.allocations.load(Ordering::Relaxed)
    }

    /// Bytes the pool holds, in use or free.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved.load(Ordering::Relaxed)
    }

    /// Bytes asked for of the blocks in use.
    pub fn live_bytes(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }

    /// The most bytes in use at once since [`mark`](Self::mark), or over
    /// the pool's life.
    pub fn peak_bytes(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }

    /// Resets the peak to the bytes currently in use across the pool.
    pub fn mark(&self) {
        self.peak.store(self.live.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    /// The size of a fresh block for a request of `bytes`; `None` when it
    /// is above `isize::MAX`, the most a Rust allocation or slice holds.
    fn capacity(&self, bytes: usize) -> Option<usize> {
        let cap = if bytes >= self.large { bytes.checked_next_multiple_of(GRANULE)? } else { class_size(bytes)? };
        (cap <= isize::MAX as usize).then_some(cap)
    }

    /// Whether a free block of `cap` bytes serves a request of `bytes`. A
    /// large request takes a block at most an eighth larger, or less than a
    /// [`GRANULE`] larger: a larger one is kept for the request it was made
    /// for, and a block made for a request (rounded up to a granule, more
    /// than an eighth for requests of 64 to 128 MiB) serves it again. A
    /// request that is not large takes any block of the size classes.
    fn fits(&self, cap: usize, bytes: usize) -> bool {
        if cap < bytes {
            false
        } else if bytes >= self.large {
            cap - bytes <= bytes / 8 || cap - bytes < GRANULE
        } else {
            self.large == usize::MAX || class_size(self.large - 1).is_none_or(|max| cap <= max)
        }
    }

    /// The smallest free block that fits `bytes`, and its size, taken out
    /// of the pool.
    fn take(&self, bytes: usize) -> Option<(usize, R)> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let best = free.iter().enumerate().filter(|(_, (cap, _))| self.fits(*cap, bytes)).min_by_key(|(_, (cap, _))| *cap)?.0;
        Some(free.swap_remove(best))
    }

    /// The free blocks whose size `which` picks, taken out of the pool for
    /// good.
    fn drain(&self, which: impl Fn(usize) -> bool) -> Vec<R> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut k = 0;
        while k < free.len() {
            if which(free[k].0) {
                let (cap, mem) = free.swap_remove(k);
                self.reserved.fetch_sub(cap, Ordering::Relaxed);
                out.push(mem);
            } else {
                k += 1;
            }
        }
        out
    }

    fn used(&self, bytes: usize) {
        let now = self.live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(now, Ordering::Relaxed);
    }

    /// The refusal of a block of `cap` bytes for a request of `bytes`, by
    /// the driver or the limit, with what the pool holds.
    fn refused(&self, e: GpuError, bytes: usize, cap: usize) -> GpuError {
        let mb = |b: usize| b as f64 / 1e6;
        let held = format!(
            "no block of {:.1} MB ({:.1} MB asked), with {:.1} MB in use and {:.1} MB reserved",
            mb(cap),
            mb(bytes),
            mb(self.live_bytes()),
            mb(self.reserved_bytes())
        );
        match e {
            GpuError::Driver(why) => GpuError::Driver(format!("{why}: {held}")),
            GpuError::Limit(why) => GpuError::Limit(format!("{why}: {held}")),
            GpuError::Memory(why) => GpuError::Memory(format!("{why}: {held}")),
            e => e,
        }
    }
}

/// The size of a fresh block for a request of `bytes` that is not large: a
/// quarter more, rounded up to a size class (four per power of two, 256
/// bytes at least), so a later request up to about 1.25 times as large
/// fits it. `None` when the size overflows `usize`.
///
/// ```ignore
/// assert_eq!(class_size(1000), Some(1280));
/// assert_eq!(class_size(1 << 20), Some(1310720));
/// ```
fn class_size(bytes: usize) -> Option<usize> {
    let want = bytes.checked_add(bytes / 4)?.max(256);
    let step = (1usize << (usize::BITS - 1 - want.leading_zeros())) / 4;
    want.checked_next_multiple_of(step)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// A driver that names its blocks by the size made, refuses the first
    /// `refuse` of them, and records what is given back to it.
    #[derive(Default)]
    struct Driver {
        refuse: std::cell::Cell<usize>,
        made: std::cell::RefCell<Vec<usize>>,
        released: std::cell::RefCell<Vec<usize>>,
    }

    impl Driver {
        fn alloc(&self, pool: &Pool<usize>, bytes: usize) -> Result<Taken<usize>, GpuError> {
            pool.alloc(
                bytes,
                |cap| {
                    if self.refuse.get() > 0 {
                        self.refuse.set(self.refuse.get() - 1);
                        return Err(GpuError::Driver("out of memory".into()));
                    }
                    self.made.borrow_mut().push(cap);
                    Ok(cap)
                },
                |blocks| {
                    self.released.borrow_mut().extend(blocks);
                    Ok(())
                },
            )
        }

        /// A block of `bytes` made, used and given back.
        fn cycle(&self, pool: &Pool<usize>, bytes: usize) {
            let t = self.alloc(pool, bytes).unwrap();
            pool.give(t.cap, bytes, t.mem);
        }

        fn released(&self) -> Vec<usize> {
            let mut r = self.released.borrow().clone();
            r.sort();
            r
        }
    }

    #[test]
    fn an_oversized_request_leaves_the_pool_and_driver_untouched() {
        for pool in [Pool::new(), Pool::pinned()] {
            let driver = Driver::default();
            driver.cycle(&pool, LARGE);
            let reserved = pool.reserved_bytes();
            // Overflow in headroom, granule rounding, class rounding, or slice length.
            for bytes in [usize::MAX - 1, usize::MAX, usize::MAX / 4 * 3, isize::MAX as usize] {
                assert!(matches!(driver.alloc(&pool, bytes), Err(GpuError::Limit(_))), "{bytes}");
            }
            assert_eq!(driver.made.borrow().as_slice(), &[reserved]);
            assert!(driver.released().is_empty());
            assert_eq!((pool.live_bytes(), pool.peak_bytes()), (0, LARGE));
            assert_eq!((pool.allocations(), pool.reserved_bytes()), (1, reserved));
            assert!(!driver.alloc(&pool, LARGE).unwrap().fresh);
        }
    }

    #[test]
    fn the_last_addressable_granule_fits() {
        let pool = Pool::new();
        let driver = Driver::default();
        let last = (isize::MAX as usize / GRANULE) * GRANULE;
        assert_eq!(driver.alloc(&pool, last).unwrap().cap, last);
        assert!(matches!(driver.alloc(&pool, last + 1), Err(GpuError::Limit(_))));
    }

    #[test]
    fn a_small_request_takes_no_large_block_at_any_limit() {
        for large in [MIB, LARGE] {
            let pool = Pool::with_large(large);
            let driver = Driver::default();
            driver.cycle(&pool, 2 * large.max(GRANULE));
            assert!(driver.alloc(&pool, 1000).unwrap().fresh, "{large}");
        }
    }

    #[test]
    fn a_class_holds_a_quarter_more_than_asked() {
        for bytes in [0, 1, 255, 256, 1000, 4096, 100_000, 1 << 20, 12_345_678] {
            let cap = class_size(bytes).unwrap();
            assert!(cap >= bytes + bytes / 4 && cap >= 256, "{bytes}: {cap}");
            // a class wastes at most a quarter of its power of two
            assert!(cap <= (bytes + bytes / 4).max(256) * 5 / 4 + 1, "{bytes}: {cap}");
        }
        assert_eq!(class_size(1000), Some(1280));
        assert_eq!(class_size(1 << 20), Some(1310720));
        let pool = Pool::<usize>::new();
        assert_eq!(pool.capacity(1000), Some(1280));
        assert_eq!(pool.capacity(LARGE - 1), Some(80 * MIB));
    }

    /// The 10.5 GB of a large reduction's pair list took a 15.0 GB block.
    #[test]
    fn a_large_block_has_the_size_asked() {
        let pool = Pool::<usize>::new();
        assert_eq!(pool.capacity(LARGE), Some(64 * MIB));
        assert_eq!(pool.capacity(LARGE + 1), Some(80 * MIB));
        let pairs = 10_519_000_000;
        let cap = pool.capacity(pairs).unwrap();
        assert!(cap >= pairs && cap - pairs < GRANULE, "{cap}");
        assert_eq!(cap % GRANULE, 0);
        // pinned host memory keeps its classes
        assert_eq!(Pool::<usize>::pinned().capacity(pairs), class_size(pairs));
        assert!(class_size(pairs).unwrap() > 15_000_000_000);
    }

    #[test]
    fn a_request_takes_the_smallest_block_that_holds_it() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        // blocks of 1280, 5120 and 2560 bytes
        let held: Vec<_> = [1024, 4096, 2048].map(|bytes| (bytes, driver.alloc(&pool, bytes).unwrap())).into();
        for (bytes, t) in held {
            pool.give(t.cap, bytes, t.mem);
        }
        let take = |bytes| {
            let t = driver.alloc(&pool, bytes).unwrap();
            (t.mem, t.fresh)
        };
        assert_eq!(take(1500), (2560, false));
        assert_eq!(take(1500), (5120, false));
        assert_eq!(take(1500), (2048, true));
        assert_eq!(take(100), (1280, false));
        assert_eq!((pool.allocations(), pool.reserved_bytes()), (4, 1280 + 5120 + 2560 + 2048));
        assert!(driver.released().is_empty());
    }

    /// The same requests again, in another order, allocate nothing.
    #[test]
    fn the_same_structure_allocates_nothing_again() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        let sizes = [10_519 * MIB, 4_750 * MIB, 2_695 * MIB, 1_029 * MIB, 145 * MIB, 3 * MIB, 4096];
        let held: Vec<_> = sizes.map(|bytes| (bytes, driver.alloc(&pool, bytes).unwrap())).into();
        let reserved = pool.reserved_bytes();
        assert!(reserved - sizes.iter().sum::<usize>() < 5 * GRANULE + 2 * MIB, "{reserved}");
        for (bytes, t) in held {
            pool.give(t.cap, bytes, t.mem);
        }
        // every block stays in use until the round ends
        for bytes in sizes.into_iter().rev() {
            let t = driver.alloc(&pool, bytes).unwrap();
            assert!(!t.fresh && t.cap >= bytes, "{bytes}");
        }
        assert_eq!((pool.allocations(), pool.reserved_bytes()), (sizes.len(), reserved));
        assert!(driver.released().is_empty());
    }

    /// A large block rounded up to a granule more than an eighth over its
    /// request (requests of 64 to 128 MiB) serves that request again. The
    /// requests of a Ladybug-372 GPU solve, solved four times, allocate
    /// once and give nothing back.
    #[test]
    fn a_large_block_serves_its_own_request_again() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        for bytes in (LARGE..2 * LARGE).step_by(3 * MIB + 7) {
            let t = driver.alloc(&pool, bytes).unwrap();
            pool.give(t.cap, bytes, t.mem);
            let again = driver.alloc(&pool, bytes).unwrap();
            assert!(!again.fresh && again.cap == t.cap, "{bytes}");
            pool.give(again.cap, bytes, again.mem);
        }
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        let sizes = [1_268_736, 43_337_728, 8_273_920, 72_656_896, 16_273_408, 58_656_768, 5_274_112];
        assert!(sizes[3] >= LARGE && sizes[3].next_multiple_of(GRANULE) - sizes[3] > sizes[3] / 8);
        for _ in 0..4 {
            let held: Vec<_> = sizes.map(|bytes| (bytes, driver.alloc(&pool, bytes).unwrap())).into();
            for (bytes, t) in held {
                pool.give(t.cap, bytes, t.mem);
            }
        }
        assert_eq!(pool.allocations(), sizes.len());
        assert!(driver.released().is_empty(), "{:?}", driver.released());
    }

    /// A small request after a large solve must not hold the solve's block.
    #[test]
    fn a_large_request_takes_no_block_much_larger_than_itself() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        driver.cycle(&pool, 10_240 * MIB);
        // an eighth larger at most
        let near = driver.alloc(&pool, 9_216 * MIB).unwrap();
        assert!(!near.fresh);
        pool.give(near.cap, 9_216 * MIB, near.mem);
        // a request that is not large takes no large block
        let small = driver.alloc(&pool, MIB).unwrap();
        assert!(small.fresh && small.cap == class_size(MIB).unwrap());
        assert!(driver.released().is_empty());
        let far = driver.alloc(&pool, 4_096 * MIB).unwrap();
        assert!(far.fresh && far.cap == 4_096 * MIB);
    }

    /// A structure that grows leaves its blocks behind: four requests of
    /// growing size left 22 GB reserved with nothing in use.
    #[test]
    fn a_large_miss_gives_the_free_large_blocks_back() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        driver.cycle(&pool, MIB);
        for gib in [1, 4, 10] {
            driver.cycle(&pool, gib * 1024 * MIB);
        }
        assert_eq!(driver.released(), [1024 * MIB, 4096 * MIB]);
        assert_eq!(pool.reserved_bytes(), 10_240 * MIB + class_size(MIB).unwrap());
        assert_eq!(pool.allocations(), 4);
        // a block in use stays
        let held = driver.alloc(&pool, 10_240 * MIB).unwrap();
        assert!(!held.fresh);
        driver.cycle(&pool, 12_288 * MIB);
        assert_eq!(driver.released(), [1024 * MIB, 4096 * MIB]);
        pool.give(held.cap, 10_240 * MIB, held.mem);
        assert_eq!(pool.reserved_bytes(), 10_240 * MIB + 12_288 * MIB + class_size(MIB).unwrap());
    }

    #[test]
    fn a_refused_block_is_asked_for_again_after_the_free_ones_go_back() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        driver.cycle(&pool, MIB);
        driver.cycle(&pool, 2048 * MIB);
        driver.refuse.set(1);
        // not large: the free large block stays until the driver refuses
        let t = driver.alloc(&pool, 32 * MIB).unwrap();
        assert!(t.fresh);
        assert_eq!(driver.released(), [class_size(MIB).unwrap(), 2048 * MIB]);
        assert_eq!(pool.reserved_bytes(), class_size(32 * MIB).unwrap());

        // refused again with nothing to give back: the error says what was asked
        driver.refuse.set(2);
        let Err(GpuError::Driver(why)) = driver.alloc(&pool, 4096 * MIB) else { panic!("a refused block") };
        assert_eq!(why, "out of memory: no block of 4295.0 MB (4295.0 MB asked), with 33.6 MB in use and 41.9 MB reserved");
        assert_eq!(driver.refuse.get(), 1, "one call when the pool has nothing free");
        // refused twice with a free block: one more call
        pool.give(t.cap, 32 * MIB, t.mem);
        driver.refuse.set(2);
        assert!(driver.alloc(&pool, 4096 * MIB).is_err());
        assert_eq!((driver.refuse.get(), pool.reserved_bytes()), (0, 0));
    }

    /// A limit refuses what would pass it, free blocks given back first;
    /// without one the driver decides. Set below what the pool holds, it
    /// keeps the blocks in use and hands out no free one again.
    #[test]
    fn a_limit_refuses_what_passes_it() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        pool.set_limit(Some(1024 * MIB));
        let held = driver.alloc(&pool, 512 * MIB).unwrap();
        driver.cycle(&pool, 256 * MIB);
        // a free block makes room
        let t = driver.alloc(&pool, 512 * MIB).unwrap();
        assert_eq!((driver.released(), pool.reserved_bytes()), (vec![256 * MIB], 1024 * MIB));
        let Err(GpuError::Memory(why)) = driver.alloc(&pool, 1) else { panic!("a block past the limit") };
        assert_eq!(why, "the limit set is 1073.7 MB: no block of 0.0 MB (0.0 MB asked), with 1073.7 MB in use and 1073.7 MB reserved");
        assert_eq!(driver.made.borrow().len(), 3, "the driver was not asked");
        // at what is held a free block serves again
        pool.give(t.cap, 512 * MIB, t.mem);
        let t = driver.alloc(&pool, 512 * MIB).unwrap();
        assert!(!t.fresh);
        // below it the free block goes back, whatever is asked for next, and
        // the one in use stays
        pool.give(t.cap, 512 * MIB, t.mem);
        pool.set_limit(Some(600 * MIB));
        let small = driver.alloc(&pool, 64 * MIB).unwrap();
        assert!(small.fresh);
        assert_eq!((driver.released(), pool.reserved_bytes()), (vec![256 * MIB, 512 * MIB], 576 * MIB));
        // within the limit again, free blocks serve as before
        pool.give(small.cap, 64 * MIB, small.mem);
        let small = driver.alloc(&pool, 64 * MIB).unwrap();
        assert!(!small.fresh);
        pool.give(small.cap, 64 * MIB, small.mem);
        pool.set_limit(None);
        let t = driver.alloc(&pool, 512 * MIB).unwrap();
        assert!(driver.alloc(&pool, 4096 * MIB).unwrap().fresh);
        // the free blocks taken out leave those in use
        pool.give(t.cap, 512 * MIB, t.mem);
        assert_eq!((pool.take_free(), pool.reserved_bytes()), (vec![512 * MIB], (512 + 4096) * MIB));
        pool.give(held.cap, 512 * MIB, held.mem);
    }

    #[test]
    fn the_pool_counts_the_bytes_in_use_and_their_peak() {
        let (pool, driver) = (Pool::<usize>::new(), Driver::default());
        let a = driver.alloc(&pool, 1000).unwrap();
        let b = driver.alloc(&pool, 300 * MIB).unwrap();
        assert_eq!((pool.live_bytes(), pool.peak_bytes()), (1000 + 300 * MIB, 1000 + 300 * MIB));
        pool.give(b.cap, 300 * MIB, b.mem);
        assert_eq!((pool.live_bytes(), pool.peak_bytes()), (1000, 1000 + 300 * MIB));
        let c = driver.alloc(&pool, 290 * MIB).unwrap();
        assert!(!c.fresh);
        assert_eq!((pool.live_bytes(), pool.peak_bytes()), (1000 + 290 * MIB, 1000 + 300 * MIB));
        // a mark starts the peak again from what is in use
        pool.mark();
        assert_eq!(pool.peak_bytes(), 1000 + 290 * MIB);
        pool.give(c.cap, 290 * MIB, c.mem);
        pool.mark();
        let d = driver.alloc(&pool, 100 * MIB).unwrap();
        assert_eq!((pool.live_bytes(), pool.peak_bytes()), (1000 + 100 * MIB, 1000 + 100 * MIB));
        pool.give(a.cap, 1000, a.mem);
        pool.give(d.cap, 100 * MIB, d.mem);
        assert_eq!((pool.live_bytes(), pool.peak_bytes()), (0, 1000 + 100 * MIB));
    }

    /// Pinning is slow: a pinned pool has room to spare in every block and
    /// gives none back.
    #[test]
    fn a_pinned_pool_keeps_its_blocks() {
        let (pool, driver) = (Pool::<usize>::pinned(), Driver::default());
        driver.cycle(&pool, 1024 * MIB);
        driver.cycle(&pool, 4096 * MIB);
        // a far larger block serves a small request
        let t = driver.alloc(&pool, MIB).unwrap();
        assert!(!t.fresh && t.cap == class_size(1024 * MIB).unwrap());
        driver.refuse.set(1);
        assert!(driver.alloc(&pool, 8192 * MIB).is_err());
        assert!(driver.released().is_empty());
        assert_eq!(pool.reserved_bytes(), class_size(1024 * MIB).unwrap() + class_size(4096 * MIB).unwrap());
    }
}
