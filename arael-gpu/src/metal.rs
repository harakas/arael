//! [`Device`] on Metal: the GPU of an Apple silicon Mac (M1 on), through
//! Metal.framework. Metal ships with macOS, so nothing is installed for it
//! and a build needs no Xcode.
//!
//! Kernels compile at run time from the same source as on CUDA and HIP.
//! Metal has no f64: a factor is f32 and the wide scalar df32. Memory is
//! shared between the host and the GPU. The stream is a command queue, the
//! side stream ([`crate::Lane`]) a second one.
//!
//! [`MetalDevice::time_kernels`] times each launch on the GPU, summed per
//! kernel; [`Device::time_launches`] times each launch in order.
//!
//! ```ignore
//! let dev = arael_gpu::metal::MetalDevice::new(0)?;
//! let k = dev.compile("KERNEL void k(GLOBAL float* x) { x[global_x()] = 1.0f; }", "", "k")?;
//! ```

// How it works. A source compiles with arael_gpu.h's Metal branch in front
// and each entry's parameters rewritten into Metal's buffer bindings
// (`signature`). Launches are encoded into an open command buffer,
// committed when the host waits, every COMMIT_EVERY launches and when the
// next launch goes to the other queue. The buffers are untracked: each
// queue keeps its work in order with a fence, and a fork or join orders one
// queue after the other with an event. A write when nothing is queued is a
// copy into the buffer, otherwise a copy queued behind the work before it,
// as on a CUDA stream; a read waits, then copies out of the buffer. A timed
// launch is a command buffer of its own, its GPU start to its end. A stamp
// is a command buffer of one empty dispatch, whose GPU end marks when the
// main queue passed it.

mod signature;

use core::ffi::{c_char, c_void};
use core::ptr::NonNull;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

use objc2::msg_send;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCopyAllDevices, MTLDevice, MTLFence, MTLGPUFamily, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSharedEvent, MTLSize,
};

use crate::modules::{ModuleCache, Source};
use crate::pool::Pool;
use crate::{Arch, Arg, Device, GpuError, Lane, Launch, MAX_ARGS};
use signature::{Entry, Param};

/// Launches per command buffer before it is committed without a wait, so
/// the GPU starts while the host still encodes.
pub(crate) const COMMIT_EVERY: usize = 128;

/// Every buffer's storage: shared with the host, and untracked, its order
/// the device's own ([`Stream`]).
const BUFFER_OPTIONS: MTLResourceOptions = MTLResourceOptions::StorageModeShared.union(MTLResourceOptions::HazardTrackingModeUntracked);

/// A Metal buffer in shared storage, the host's and the GPU's at once.
struct Buf(Retained<ProtocolObject<dyn MTLBuffer>>);

// SAFETY: Metal's buffers are thread-safe objects; their contents are read
// and written in the order the device's operations give.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    fn ptr(&self) -> *mut u8 {
        self.0.contents().as_ptr().cast()
    }
}

/// A command buffer and its serial number on its queue.
struct CmdBuf {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    serial: u64,
}

/// One of the device's queues: the command buffer being encoded, its
/// compute encoder, and the command buffers committed and not yet seen
/// complete. The buffers are untracked (Metal orders nothing on them): the
/// queue's encoders wait for its fence as they begin and update it as they
/// end, so its work runs in order, and the queues order each other through
/// the device's event ([`Streams`]).
struct Stream {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    fence: Retained<ProtocolObject<dyn MTLFence>>,
    open: Option<CmdBuf>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// Launches in the open command buffer.
    launches: usize,
    /// Committed, oldest first.
    flight: VecDeque<CmdBuf>,
    /// The serial of the next command buffer.
    next: u64,
    /// The first error of a command buffer seen complete without a wait,
    /// for the next wait to return.
    failed: Option<String>,
}

/// The device's main queue and its side queue ([`Lane`]), and the event
/// that orders one after the other: a fork signals it on the main queue and
/// waits for it on the side queue, a join the other way round.
struct Streams {
    main: Stream,
    side: Stream,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// The event's last value signalled.
    signalled: u64,
    /// The lane of the last launch: a lane's command buffer is committed
    /// when the next launch goes to the other, so it runs while the host
    /// encodes the other's.
    last: Lane,
    /// Whether launches are timed per kernel ([`MetalDevice::time_kernels`]).
    timing: bool,
    /// Each timed kernel's launches and GPU seconds, until taken.
    times: HashMap<String, (usize, f64)>,
    /// Whether each launch is timed ([`Device::time_launches`]).
    launch_timing: bool,
    /// The GPU seconds of each launch timed so, in launch order, until taken.
    launch_times: Vec<f64>,
}

/// A kernel's GPU time over its launches while [`MetalDevice::time_kernels`]
/// was on.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTime {
    /// The kernel's entry point.
    pub name: String,
    /// Its launches timed.
    pub launches: usize,
    /// Their GPU time in all, in seconds.
    pub seconds: f64,
}

// SAFETY: command buffers, encoders, fences and the event are used only
// under the device's lock on its streams, one thread at a time.
unsafe impl Send for Streams {}

/// A stamp's committed command buffer ([`Device::stamp`]).
struct StampCb(Retained<ProtocolObject<dyn MTLCommandBuffer>>);

// SAFETY: a committed command buffer is only waited for and its times read,
// which Metal allows from any thread; it is kept under the device's lock on
// its stamps.
unsafe impl Send for StampCb {}

/// One Metal GPU and two command queues of its own: the stream and the side
/// stream.
pub struct MetalDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    arch: Arch,
    streams: Mutex<Streams>,
    /// The side stream's forks open.
    forks: crate::Forks,
    modules: Arc<ModuleCache<Module, MetalKernel>>,
    /// The open capture: its thread and what it recorded.
    capture: Mutex<Option<(ThreadId, Vec<Op>)>>,
    pool: Arc<Pool<Buf>>,
    host_pool: Arc<Pool<HostMem>>,
    /// Each stamp's command buffer ([`Device::stamp`]): one empty dispatch,
    /// run when the main queue reaches the stamp.
    stamps: Mutex<[Option<StampCb>; crate::STAMPS]>,
}

impl core::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalDevice").field("arch", &self.arch).finish_non_exhaustive()
    }
}

/// Device memory on a [`MetalDevice`], from its pool and back to it on drop.
pub struct MetalBlock {
    /// Some until the drop; its own size may exceed `len`.
    mem: Option<Buf>,
    len: usize,
    pool: Arc<Pool<Buf>>,
}

impl MetalBlock {
    /// Its size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn buf(&self) -> &Buf {
        self.mem.as_ref().expect("a block's memory until its drop")
    }
}

impl Drop for MetalBlock {
    fn drop(&mut self) {
        if let Some(mem) = self.mem.take() {
            self.pool.give(mem.0.length(), self.len, mem);
        }
    }
}

/// A host block's memory and the serial of the last command buffer that
/// copies from it.
struct HostMem {
    buf: Buf,
    last_use: AtomicU64,
}

/// Host memory on a [`MetalDevice`] ([`Device::alloc_host`]), shared with
/// the GPU, from its pool and back to it on drop.
pub struct MetalHost {
    mem: Option<HostMem>,
    cap: usize,
    len: usize,
    pool: Arc<Pool<HostMem>>,
}

impl MetalHost {
    /// Its size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn mem(&self) -> &HostMem {
        self.mem.as_ref().expect("a host block's memory until its drop")
    }
}

impl Drop for MetalHost {
    fn drop(&mut self) {
        // copies from it may still run: the next taker waits for them
        if let Some(mem) = self.mem.take() {
            self.pool.give(self.cap, self.len, mem);
        }
    }
}

/// A compiled source.
struct Module {
    /// Its entries, as the rewrite read them.
    entries: Vec<Entry>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// A compiled entry point on a [`MetalDevice`].
#[derive(Clone)]
pub struct MetalKernel {
    inner: Arc<KernelInner>,
}

struct KernelInner {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    entry: Entry,
}

impl core::fmt::Debug for MetalKernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalKernel").field("name", &self.inner.entry.name).finish_non_exhaustive()
    }
}

impl MetalKernel {
    /// The most threads a block of this kernel may have: at most 1024, fewer
    /// when its registers do not allow them.
    pub fn max_threads(&self) -> usize {
        self.inner.pipeline.maxTotalThreadsPerThreadgroup()
    }

    /// Shared memory its source declares, in bytes.
    pub fn static_shared_bytes(&self) -> usize {
        self.inner.pipeline.staticThreadgroupMemoryLength()
    }
}

/// A launch argument as a graph keeps it.
enum Bound {
    Buffer(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
    Bytes([u8; 8], usize),
    /// An [`Arg::Bytes`] table's bytes, in aligned words.
    Table(Vec<u64>, usize),
}

/// A launch as a graph keeps it: the kernel, its shape and its arguments
/// (the blocks' buffers retained; the blocks outlive the graph).
struct Recorded {
    kernel: MetalKernel,
    launch: Launch,
    args: Vec<Bound>,
}

// SAFETY: a recorded buffer's handle is only bound by a replay, under the
// device's lock; Metal's buffers are thread-safe objects.
unsafe impl Send for Recorded {}

/// What a capture records: a launch on its lane, a fork, a join.
enum Op {
    Launch(Lane, Recorded),
    Fork,
    Join,
}

/// The launches, forks and joins a capture recorded, encoded again by a
/// replay.
pub struct MetalGraph {
    ops: Vec<Op>,
}

/// Metal compilations in this process.
static COMPILES: AtomicUsize = AtomicUsize::new(0);

/// Kernel sources Metal's compiler has compiled in this process: those no
/// device held in memory. (Metal keeps its own cache of compiled sources;
/// arael's disk cache is not used.)
pub fn compiles() -> usize {
    COMPILES.load(Ordering::Relaxed)
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.end_encoder();
    }
}

impl Stream {
    /// A stream on `queue`, its fence from `device`.
    fn new(device: &ProtocolObject<dyn MTLDevice>, queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Result<Self, GpuError> {
        let fence = device.newFence().ok_or_else(|| GpuError::Driver("no fence".into()))?;
        Ok(Stream { queue, fence, open: None, encoder: None, launches: 0, flight: VecDeque::new(), next: 0, failed: None })
    }

    /// The open command buffer, made when there is none.
    fn open(&mut self) -> Result<&CmdBuf, GpuError> {
        if self.open.is_none() {
            let cb = self.queue.commandBuffer().ok_or_else(|| GpuError::Driver("no command buffer from the queue".into()))?;
            self.open = Some(CmdBuf { cb, serial: self.next });
            self.next += 1;
        }
        Ok(self.open.as_ref().unwrap())
    }

    /// The compute encoder of the open command buffer, made when there is
    /// none, after the queue's work before it.
    fn encoder(&mut self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>, GpuError> {
        if self.encoder.is_none() {
            let enc = self.open()?.cb.computeCommandEncoder().ok_or_else(|| GpuError::Driver("no compute encoder".into()))?;
            enc.waitForFence(&self.fence);
            self.encoder = Some(enc);
        }
        Ok(self.encoder.as_deref().unwrap())
    }

    /// Ends the compute encoder, if any, updating the fence the queue's next
    /// encoder waits for. Also on drop: Metal aborts the process when an
    /// encoder is released without `endEncoding`, as a panic unwinding past
    /// encoded launches would release it.
    fn end_encoder(&mut self) {
        if let Some(enc) = self.encoder.take() {
            enc.updateFence(&self.fence);
            enc.endEncoding();
        }
    }

    /// `encode` on a blit encoder of the open command buffer, after the
    /// launches before it.
    fn blit(&mut self, encode: impl FnOnce(&ProtocolObject<dyn MTLBlitCommandEncoder>)) -> Result<(), GpuError> {
        self.end_encoder();
        let blit = self.open()?.cb.blitCommandEncoder().ok_or_else(|| GpuError::Driver("no blit encoder".into()))?;
        blit.waitForFence(&self.fence);
        encode(&blit);
        blit.updateFence(&self.fence);
        blit.endEncoding();
        Ok(())
    }

    /// Signals `event` with `value` once the queue's work before it has run.
    fn signal(&mut self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) -> Result<(), GpuError> {
        self.end_encoder();
        self.open()?.cb.encodeSignalEvent_value(ProtocolObject::from_ref(event), value);
        Ok(())
    }

    /// Holds the queue's work after this until `event` reaches `value`.
    fn wait_for(&mut self, event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) -> Result<(), GpuError> {
        self.end_encoder();
        self.open()?.cb.encodeWaitForEvent_value(ProtocolObject::from_ref(event), value);
        Ok(())
    }

    /// Commits the open command buffer, if any, without waiting.
    fn commit(&mut self) {
        self.end_encoder();
        if let Some(open) = self.open.take() {
            open.cb.commit();
            self.flight.push_back(open);
        }
        self.launches = 0;
    }

    /// Drops the committed command buffers that have completed, keeping
    /// the first error for the next wait.
    fn reap(&mut self) {
        while let Some(front) = self.flight.front() {
            match front.cb.status() {
                MTLCommandBufferStatus::Completed => {}
                MTLCommandBufferStatus::Error => {
                    let why = status_error(&front.cb);
                    self.failed.get_or_insert(why);
                }
                _ => return,
            }
            self.flight.pop_front();
        }
    }

    /// Nothing queued, encoded or running.
    fn idle(&mut self) -> bool {
        self.reap();
        self.open.is_none() && self.flight.is_empty()
    }

    /// Waits until the command buffers up to `serial` have completed (all
    /// with `u64::MAX`); the first error of one, or of one seen before.
    fn wait_until(&mut self, serial: u64) -> Result<(), GpuError> {
        if self.open.as_ref().is_some_and(|o| o.serial <= serial) {
            self.commit();
        }
        while let Some(front) = self.flight.front() {
            if front.serial > serial {
                break;
            }
            front.cb.waitUntilCompleted();
            if front.cb.status() == MTLCommandBufferStatus::Error {
                let why = status_error(&front.cb);
                self.failed.get_or_insert(why);
            }
            self.flight.pop_front();
        }
        match self.failed.take() {
            Some(why) => Err(GpuError::Driver(format!("a command buffer failed: {why}"))),
            None => Ok(()),
        }
    }

    /// Commits the open command buffer, waits for it, and returns its GPU
    /// seconds.
    fn time_open(&mut self) -> Result<f64, GpuError> {
        let Some(serial) = self.open.as_ref().map(|o| o.serial) else {
            return Ok(0.0);
        };
        self.commit();
        let cb = self.flight.back().expect("the command buffer just committed").cb.clone();
        self.wait_until(serial)?;
        // SAFETY: both take no arguments and return a CFTimeInterval (an
        // f64, seconds); the command buffer has completed.
        let (start, end): (f64, f64) = unsafe { (msg_send![&*cb, GPUStartTime], msg_send![&*cb, GPUEndTime]) };
        Ok(end - start)
    }
}

impl Streams {
    fn lane(&mut self, lane: Lane) -> &mut Stream {
        match lane {
            Lane::Main => &mut self.main,
            Lane::Side => &mut self.side,
        }
    }

    /// The side queue's work after this starts after the main queue's
    /// before it; the main queue's work so far is committed.
    fn fork(&mut self) -> Result<(), GpuError> {
        self.signalled += 1;
        self.main.signal(&self.event, self.signalled)?;
        self.main.commit();
        self.side.wait_for(&self.event, self.signalled)
    }

    /// The main queue's work after this starts after the side queue's
    /// before it; the side queue's work so far is committed.
    fn join(&mut self) -> Result<(), GpuError> {
        self.signalled += 1;
        self.side.signal(&self.event, self.signalled)?;
        self.side.commit();
        self.main.wait_for(&self.event, self.signalled)
    }

    /// Waits until both queues' work has run; the first error of either.
    fn wait_all(&mut self) -> Result<(), GpuError> {
        let main = self.main.wait_until(u64::MAX);
        let side = self.side.wait_until(u64::MAX);
        main.and(side)
    }
}

/// The error of a failed command buffer, as text.
fn status_error(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> String {
    cb.error().map_or_else(|| "no error given".to_string(), |e| e.localizedDescription().to_string())
}

/// The GPU cores of the first Apple GPU, from the IO registry (Metal does
/// not report them).
fn gpu_cores() -> Result<u32, GpuError> {
    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
        fn IORegistryEntryCreateCFProperty(entry: u32, key: *const c_void, allocator: *const c_void, options: u32) -> *const c_void;
        fn IOObjectRelease(object: u32) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(allocator: *const c_void, s: *const c_char, encoding: u32) -> *const c_void;
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFNumberGetValue(number: *const c_void, the_type: isize, value: *mut c_void) -> bool;
        fn CFRelease(cf: *const c_void);
    }
    const UTF8: u32 = 0x0800_0100;
    const SINT32: isize = 3;
    let missing = || GpuError::Unavailable("the GPU's core count is not in the IO registry (AGXAccelerator, gpu-core-count)".into());
    // SAFETY: IOKit and CoreFoundation calls on objects made here, each
    // released once; IOServiceGetMatchingService consumes the dictionary.
    unsafe {
        let service = IOServiceGetMatchingService(0, IOServiceMatching(c"AGXAccelerator".as_ptr()));
        if service == 0 {
            return Err(missing());
        }
        let key = CFStringCreateWithCString(core::ptr::null(), c"gpu-core-count".as_ptr(), UTF8);
        let value = IORegistryEntryCreateCFProperty(service, key, core::ptr::null(), 0);
        CFRelease(key);
        IOObjectRelease(service);
        if value.is_null() {
            return Err(missing());
        }
        let mut cores = 0i32;
        let ok = CFGetTypeID(value) == CFNumberGetTypeID() && CFNumberGetValue(value, SINT32, (&mut cores as *mut i32).cast());
        CFRelease(value);
        if !ok || cores <= 0 {
            return Err(missing());
        }
        Ok(cores as u32)
    }
}

/// The Metal devices of this Mac that [`MetalDevice::new`] opens (Apple
/// GPUs of family 7 or later, M1 on), each with its index there, without
/// opening one.
///
/// ```ignore
/// let gpu = arael_gpu::metal::devices().into_iter().next();
/// ```
pub fn devices() -> Vec<crate::DeviceInfo> {
    autoreleasepool(|_| {
        MTLCopyAllDevices()
            .iter()
            .enumerate()
            .filter(|(_, device)| device.supportsFamily(MTLGPUFamily::Apple7))
            .map(|(index, device)| crate::DeviceInfo { index, name: device.name().to_string(), integrated: device.hasUnifiedMemory() })
            .collect()
    })
}

impl MetalDevice {
    /// Metal device `index` (0 is the Mac's GPU). [`GpuError::Unavailable`]
    /// when there is no such device or it is not an Apple GPU of family 7
    /// or later (M1 on).
    pub fn new(index: usize) -> Result<Self, GpuError> {
        autoreleasepool(|_| {
            let devices = MTLCopyAllDevices();
            let device = devices.iter().nth(index).ok_or_else(|| GpuError::Unavailable(format!("no Metal device {index} ({} found)", devices.len())))?;
            let name = device.name().to_string();
            if !device.supportsFamily(MTLGPUFamily::Apple7) {
                return Err(GpuError::Unavailable(format!("Metal device {index} ({name}) is not an Apple GPU of family 7 or later")));
            }
            let family = [(MTLGPUFamily::Apple10, 10), (MTLGPUFamily::Apple9, 9), (MTLGPUFamily::Apple8, 8)]
                .into_iter()
                .find(|(f, _)| device.supportsFamily(*f))
                .map_or(7, |(_, n)| n);
            let queue = || device.newCommandQueue().ok_or_else(|| GpuError::Driver("no command queue".into()));
            let streams = Streams {
                main: Stream::new(&device, queue()?)?,
                side: Stream::new(&device, queue()?)?,
                event: device.newSharedEvent().ok_or_else(|| GpuError::Driver("no shared event".into()))?,
                signalled: 0,
                last: Lane::Main,
                timing: false,
                times: HashMap::new(),
                launch_timing: false,
                launch_times: Vec::new(),
            };
            let arch = Arch {
                name,
                vendor: crate::Vendor::Apple,
                target: format!("apple{family}"),
                // checked against each pipeline's execution width
                warp: 32,
                shared_bytes: device.maxThreadgroupMemoryLength() as u32,
                multiprocessors: gpu_cores()?,
                has_f64: false,
                // Metal flushes subnormals, in safe math too
                flushes_subnormals: true,
                integrated: device.hasUnifiedMemory(),
            };
            let dev = MetalDevice {
                device,
                arch,
                streams: Mutex::new(streams),
                forks: crate::Forks::default(),
                modules: ModuleCache::new(),
                capture: Mutex::new(None),
                pool: Arc::new(Pool::new()),
                host_pool: Arc::new(Pool::pinned()),
                stamps: Mutex::new(Default::default()),
            };
            dev.set_memory_limit(None);
            Ok(dev)
        })
    }

    /// The most bytes the system recommends the GPU to hold
    /// (recommendedMaxWorkingSetSize), the limit without one set: Metal
    /// gives blocks past it, and past the Mac's memory, without an error.
    fn working_set(&self) -> Option<usize> {
        Some(self.device.recommendedMaxWorkingSetSize() as usize).filter(|&b| b > 0)
    }

    fn streams(&self) -> MutexGuard<'_, Streams> {
        self.streams.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts (`true`) or stops (`false`) timing each launch on the GPU,
    /// for [`take_kernel_times`](Self::take_kernel_times). A timed launch
    /// runs in a command buffer of its own, which the host waits for, so
    /// timed launches overlap neither one another nor the host's encoding.
    ///
    /// ```ignore
    /// dev.time_kernels(true);
    /// factor.factorize_device(vals, fail)?;
    /// dev.time_kernels(false);
    /// for t in dev.take_kernel_times() {
    ///     println!("{} {} {:.3} ms", t.name, t.launches, t.seconds * 1e3);
    /// }
    /// ```
    pub fn time_kernels(&self, on: bool) {
        self.streams().timing = on;
    }

    /// The GPU time of each kernel launched while timing was on, the
    /// largest first; the sums start again from zero.
    pub fn take_kernel_times(&self) -> Vec<KernelTime> {
        let times = core::mem::take(&mut self.streams().times);
        let mut v: Vec<KernelTime> = times.into_iter().map(|(name, (launches, seconds))| KernelTime { name, launches, seconds }).collect();
        v.sort_by(|a, b| b.seconds.total_cmp(&a.seconds).then_with(|| a.name.cmp(&b.name)));
        v
    }

    /// `op` into the calling thread's open capture (`None`), or, without
    /// one, back to run now.
    fn record(&self, op: impl FnOnce() -> Op) -> Option<Op> {
        let me = std::thread::current().id();
        let mut capture = self.capture.lock().unwrap_or_else(|e| e.into_inner());
        match capture.as_mut() {
            Some((t, ops)) if *t == me => {
                ops.push(op());
                None
            }
            _ => Some(op()),
        }
    }

    /// Whether the calling thread has a capture open.
    fn capturing(&self) -> bool {
        let me = std::thread::current().id();
        self.capture.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(t, _)| *t == me)
    }

    fn not_capturing(&self, op: &str) -> Result<(), GpuError> {
        if self.capturing() {
            return Err(GpuError::Capture(format!("{op} while a capture is open on the device")));
        }
        Ok(())
    }

    /// A shared buffer of `bytes` (zeroed by Metal), untracked ([`Stream`]).
    fn new_buffer(&self, bytes: usize) -> Result<Buf, GpuError> {
        self.device
            .newBufferWithLength_options(bytes.max(1), BUFFER_OPTIONS)
            .map(Buf)
            .ok_or_else(|| GpuError::Memory(format!("a Metal buffer of {bytes} bytes")))
    }

    /// Builds a Metal library and its argument bindings on a cache miss.
    fn module(&self, entry: &str, unit: &str) -> Result<Arc<Module>, GpuError> {
        let (msl, entries) = signature::rewrite(unit).map_err(|log| GpuError::Compile { entry: entry.to_string(), log })?;
        let options = MTLCompileOptions::new();
        if objc2::available!(macos = 15.0) {
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        } else {
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
        }
        COMPILES.fetch_add(1, Ordering::Relaxed);
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&msl), Some(&options))
            .map_err(|e| GpuError::Compile { entry: entry.to_string(), log: e.localizedDescription().to_string() })?;
        Ok(Arc::new(Module { entries, library }))
    }

    fn kernels(&self, source: Source<'_>, defines: &str, entries: &[&str]) -> Result<Vec<MetalKernel>, GpuError> {
        crate::fault::check("compile")?;
        self.not_capturing("a compile")?;
        autoreleasepool(|_| {
            self.modules.kernels(
                source,
                defines,
                entries,
                |text| self.unit(text, defines),
                |name, unit| self.module(name, unit),
                |module, name| self.pipeline(module, name),
            )
        })
    }

    /// Builds the pipeline for one entry of a loaded library.
    fn pipeline(&self, module: &Module, name: &str) -> Result<MetalKernel, GpuError> {
        let entry = module
            .entries
            .iter()
            .find(|e| e.name == name)
            .cloned()
            .ok_or_else(|| GpuError::Compile { entry: name.to_string(), log: "no such kernel entry in the source".into() })?;
        let function = module
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| GpuError::Compile { entry: name.to_string(), log: "not in the compiled library".into() })?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| GpuError::Compile { entry: name.to_string(), log: e.localizedDescription().to_string() })?;
        if pipeline.threadExecutionWidth() != self.arch.warp as usize {
            return Err(GpuError::Unavailable(format!(
                "kernel `{name}` runs {} lanes in lockstep on {}, the kernels need {}",
                pipeline.threadExecutionWidth(),
                self.arch.name,
                self.arch.warp
            )));
        }
        Ok(MetalKernel { inner: Arc::new(KernelInner { pipeline, entry }) })
    }

    /// Encodes one launch of `kernel` on the open command buffer.
    fn encode(&self, streams: &mut Streams, lane: Lane, kernel: &MetalKernel, launch: &Launch, args: &[Bound]) -> Result<(), GpuError> {
        if streams.last != lane {
            // the other lane's work runs while this one's is encoded
            let last = streams.last;
            streams.lane(last).commit();
            streams.last = lane;
        }
        let timing = streams.timing || streams.launch_timing;
        let s = streams.lane(lane);
        if timing {
            // a command buffer of its own: the copies queued before stay out of its time
            s.commit();
        }
        let enc = s.encoder()?;
        enc.setComputePipelineState(&kernel.inner.pipeline);
        for (i, a) in args.iter().enumerate() {
            match a {
                // SAFETY: a live buffer and an offset within it.
                Bound::Buffer(b, offset) => unsafe { enc.setBuffer_offset_atIndex(Some(b), *offset, i) },
                // SAFETY: `len` bytes of the value, copied by Metal now.
                Bound::Bytes(v, len) => unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast(), *len, i) },
                // SAFETY: `len` bytes of the table's words (at least that many), copied by Metal now.
                Bound::Table(words, len) => unsafe { enc.setBytes_length_atIndex(NonNull::new(words.as_ptr() as *mut u64).expect("a table's words").cast(), *len, i) },
            }
        }
        if kernel.inner.entry.dynamic_shared {
            // SAFETY: a length within the device's limit (checked at launch), a multiple of 16.
            unsafe { enc.setThreadgroupMemoryLength_atIndex((launch.shared_bytes as usize).next_multiple_of(16).max(16), 0) };
        }
        let [gx, gy, gz] = launch.grid;
        let [bx, by, bz] = launch.block;
        let size = |x: u32, y: u32, z: u32| MTLSize { width: x as usize, height: y as usize, depth: z as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(size(gx, gy, gz), size(bx, by, bz));
        s.launches += 1;
        if timing {
            let seconds = s.time_open()?;
            if streams.launch_timing {
                streams.launch_times.push(seconds);
            }
            if streams.timing {
                let name = &kernel.inner.entry.name;
                match streams.times.get_mut(name) {
                    Some(t) => *t = (t.0 + 1, t.1 + seconds),
                    None => {
                        streams.times.insert(name.clone(), (1, seconds));
                    }
                }
            }
        } else if s.launches >= COMMIT_EVERY {
            s.commit();
        }
        Ok(())
    }
}

impl Device for MetalDevice {
    type Block = MetalBlock;
    type Kernel = MetalKernel;
    type Graph = MetalGraph;
    type Host = MetalHost;
    const RUNTIME: &'static str = "metal";

    fn arch(&self) -> &Arch {
        &self.arch
    }

    /// Zero by choice, not for lack of a number ([`Device::l2_cache_bytes`]):
    /// Schur grouping's cache check, which a zero skips, is not wanted on
    /// Apple GPUs.
    fn l2_cache_bytes(&self) -> usize {
        0
    }

    fn allocations(&self) -> usize {
        self.pool.allocations()
    }

    fn reserved_bytes(&self) -> usize {
        self.pool.reserved_bytes()
    }

    fn live_bytes(&self) -> usize {
        self.pool.live_bytes()
    }

    fn peak_bytes(&self) -> usize {
        self.pool.peak_bytes()
    }

    fn mark_peak(&self) {
        self.pool.mark();
    }

    fn set_memory_limit(&self, bytes: Option<usize>) {
        self.pool.set_limit(bytes.or_else(|| self.working_set()));
    }

    fn trim(&self) -> Result<(), GpuError> {
        // queued work may still read a block the pool holds
        self.sync()?;
        drop(self.pool.take_free());
        Ok(())
    }

    fn host_allocations(&self) -> usize {
        self.host_pool.allocations()
    }

    fn alloc(&self, bytes: usize) -> Result<MetalBlock, GpuError> {
        crate::fault::check("alloc")?;
        self.not_capturing("an allocation")?;
        autoreleasepool(|_| {
            let taken = self.pool.alloc(
                bytes,
                |cap| self.new_buffer(cap),
                |blocks| {
                    // queued work may still read a buffer the pool held
                    self.sync()?;
                    drop(blocks);
                    Ok(())
                },
            )?;
            let fresh = taken.fresh;
            let block = MetalBlock { mem: Some(taken.mem), len: bytes, pool: self.pool.clone() };
            // a fresh buffer is zeroed; a reused one may still be read by queued work
            if !fresh && bytes > 0 {
                let s = &mut self.streams().main;
                if s.idle() {
                    // SAFETY: `bytes` within the buffer, nothing queued uses it.
                    unsafe { core::ptr::write_bytes(block.buf().ptr(), 0, bytes) };
                } else {
                    let buf = &block.buf().0;
                    s.blit(|b| b.fillBuffer_range_value(buf, NSRange::new(0, bytes), 0))?;
                }
            }
            Ok(block)
        })
    }

    fn write(&self, dst: &mut MetalBlock, offset: usize, src: &[u8]) -> Result<(), GpuError> {
        crate::fault::check("write")?;
        self.not_capturing("a write")?;
        assert!(offset + src.len() <= dst.len, "a write past the block's {} bytes", dst.len);
        if src.is_empty() {
            return Ok(());
        }
        autoreleasepool(|_| {
            let s = &mut self.streams().main;
            if s.idle() {
                // SAFETY: within the block; nothing queued uses it.
                unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst.buf().ptr().add(offset), src.len()) };
                return Ok(());
            }
            // SAFETY: Metal copies `src` into the new buffer now.
            let staging = unsafe { self.device.newBufferWithBytes_length_options(NonNull::from(src).cast(), src.len(), BUFFER_OPTIONS) }
                .ok_or_else(|| GpuError::Limit(format!("a Metal staging buffer of {} bytes", src.len())))?;
            let to = &dst.buf().0;
            // SAFETY: both ranges within their buffers.
            s.blit(|b| unsafe { b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&staging, 0, to, offset, src.len()) })
        })
    }

    fn alloc_host(&self, bytes: usize) -> Result<MetalHost, GpuError> {
        crate::fault::check("alloc_host")?;
        autoreleasepool(|_| {
            let taken = self.host_pool.alloc(
                bytes,
                |cap| Ok(HostMem { buf: self.new_buffer(cap)?, last_use: AtomicU64::new(0) }),
                // a pool of host memory gives nothing back
                |_| Ok(()),
            )?;
            Ok(MetalHost { mem: Some(taken.mem), cap: taken.cap, len: bytes, pool: self.host_pool.clone() })
        })
    }

    fn host_mut<'a>(&self, host: &'a mut MetalHost) -> Result<&'a mut [u8], GpuError> {
        crate::fault::check("host_mut")?;
        let mem = host.mem();
        let last = mem.last_use.load(Ordering::Acquire);
        if last > 0 {
            // serials start at 0; last_use holds the serial plus one
            autoreleasepool(|_| self.streams().main.wait_until(last - 1))?;
        }
        // SAFETY: the buffer holds `len` bytes, no copy from it pending.
        Ok(unsafe { core::slice::from_raw_parts_mut(mem.buf.ptr(), host.len) })
    }

    fn write_from_host(&self, dst: &mut MetalBlock, offset: usize, host: &MetalHost, range: core::ops::Range<usize>) -> Result<(), GpuError> {
        crate::fault::check("write_from_host")?;
        self.not_capturing("a write")?;
        assert!(range.start <= range.end && range.end <= host.len, "a copy past the host block's {} bytes", host.len);
        assert!(offset + range.len() <= dst.len, "a write past the block's {} bytes", dst.len);
        if range.is_empty() {
            return Ok(());
        }
        autoreleasepool(|_| {
            let s = &mut self.streams().main;
            let mem = host.mem();
            let (from, to) = (&mem.buf.0, &dst.buf().0);
            // SAFETY: both ranges within their buffers; the host block is not
            // written before this command buffer completes (host_mut waits).
            s.blit(|b| unsafe { b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(from, range.start, to, offset, range.len()) })?;
            let serial = s.open.as_ref().expect("the blit's command buffer").serial;
            mem.last_use.store(serial + 1, Ordering::Release);
            Ok(())
        })
    }

    fn read(&self, src: &MetalBlock, offset: usize, dst: &mut [u8]) -> Result<(), GpuError> {
        self.read_many(&mut [(src, offset, dst)])
    }

    fn read_many(&self, reads: &mut [(&MetalBlock, usize, &mut [u8])]) -> Result<(), GpuError> {
        crate::fault::check("read")?;
        self.not_capturing("a read")?;
        autoreleasepool(|_| self.streams().main.wait_until(u64::MAX))?;
        for (src, offset, dst) in reads.iter_mut() {
            assert!(*offset + dst.len() <= src.len, "a read past the block's {} bytes", src.len);
            // SAFETY: within the block; the work before has completed.
            unsafe { core::ptr::copy_nonoverlapping(src.buf().ptr().add(*offset), dst.as_mut_ptr(), dst.len()) };
        }
        Ok(())
    }

    fn compile_many(&self, source: &str, defines: &str, entries: &[&str]) -> Result<Vec<MetalKernel>, GpuError> {
        self.kernels(Source::Text(source), defines, entries)
    }

    fn compile_static(&self, sources: &[&'static str], defines: &str, entries: &[&str]) -> Result<Vec<MetalKernel>, GpuError> {
        self.kernels(Source::Parts(sources), defines, entries)
    }

    fn launch(&self, kernel: &MetalKernel, launch: Launch, args: &[Arg<'_, MetalBlock>]) -> Result<(), GpuError> {
        self.launch_on(Lane::Main, kernel, launch, args)
    }

    fn launch_on(&self, lane: Lane, kernel: &MetalKernel, launch: Launch, args: &[Arg<'_, MetalBlock>]) -> Result<(), GpuError> {
        if launch.is_empty() {
            return Ok(());
        }
        crate::fault::check("launch")?;
        self.forks.check(lane);
        assert!(args.len() <= MAX_ARGS, "a launch takes at most {MAX_ARGS} arguments");
        let entry = &kernel.inner.entry;
        assert_eq!(args.len(), entry.params.len(), "kernel `{}` takes {} arguments", entry.name, entry.params.len());
        let threads = (launch.block[0] * launch.block[1] * launch.block[2]) as usize;
        if threads > kernel.max_threads() {
            return Err(GpuError::Limit(format!("kernel `{}` runs at most {} threads per block, not {threads}", entry.name, kernel.max_threads())));
        }
        let shared = kernel.static_shared_bytes() + if entry.dynamic_shared { launch.shared_bytes as usize } else { 0 };
        if shared > self.arch.shared_bytes as usize {
            return Err(GpuError::Limit(format!("kernel `{}` takes {shared} bytes of shared memory, the device {}", entry.name, self.arch.shared_bytes)));
        }
        let mut bound = Vec::with_capacity(args.len());
        for (i, (arg, param)) in args.iter().zip(&entry.params).enumerate() {
            let b = match (*arg, param) {
                (Arg::Block(b, offset), Param::Buffer) => {
                    assert!(offset <= b.len, "argument offset {offset} past the block's {} bytes", b.len);
                    Bound::Buffer(b.buf().0.clone(), offset)
                }
                (Arg::U32(v), Param::Scalar(_)) => Bound::Bytes((v as u64).to_le_bytes(), 4),
                (Arg::I32(v), Param::Scalar(_)) => Bound::Bytes((v as u32 as u64).to_le_bytes(), 4),
                (Arg::F32(v), Param::Scalar(_)) => Bound::Bytes((v.to_bits() as u64).to_le_bytes(), 4),
                (Arg::Bits(v), Param::Scalar(_)) => Bound::Bytes(v.to_le_bytes(), 8),
                (Arg::Bytes(bytes), Param::Table(_)) => Bound::Table(crate::table_words(bytes), bytes.len()),
                (Arg::Bytes(_), p) => panic!("kernel `{}`: argument {i} is a table, the parameter {p:?}", entry.name),
                (_, Param::Table(t)) => panic!("kernel `{}`: argument {i} is not a table, the parameter a `TABLE_PARAM({t})`", entry.name),
                (Arg::F64(_), _) => panic!("kernel `{}`: argument {i} is an f64, which Metal does not have", entry.name),
                (_, Param::Buffer) => panic!("kernel `{}`: argument {i} is a value, the parameter a buffer", entry.name),
                (Arg::Block(..), Param::Scalar(t)) => panic!("kernel `{}`: argument {i} is a buffer, the parameter a `{t}`", entry.name),
            };
            bound.push(b);
        }
        let recorded = Recorded { kernel: kernel.clone(), launch, args: bound };
        let Some(recorded) = self.record(|| Op::Launch(lane, recorded)) else {
            return Ok(());
        };
        let Op::Launch(_, r) = recorded else { unreachable!("a launch was offered") };
        autoreleasepool(|_| self.encode(&mut self.streams(), lane, kernel, &launch, &r.args))
    }

    fn fork(&self) -> Result<(), GpuError> {
        crate::fault::check("fork")?;
        if self.record(|| Op::Fork).is_some() {
            autoreleasepool(|_| self.streams().fork())?;
        }
        self.forks.fork();
        Ok(())
    }

    fn join(&self) -> Result<(), GpuError> {
        crate::fault::check("join")?;
        self.forks.join();
        if self.record(|| Op::Join).is_some() {
            autoreleasepool(|_| self.streams().join())?;
        }
        Ok(())
    }

    fn sync(&self) -> Result<(), GpuError> {
        crate::fault::check("sync")?;
        self.not_capturing("a wait")?;
        autoreleasepool(|_| self.streams().wait_all())
    }

    fn capture(&self, record: impl FnOnce() -> Result<(), GpuError>) -> Result<MetalGraph, GpuError> {
        crate::fault::check("capture")?;
        /// Closes the capture on every way out, a panicking recording's too.
        struct Open<'a>(&'a Mutex<Option<(ThreadId, Vec<Op>)>>);
        impl Open<'_> {
            fn take(&self) -> Vec<Op> {
                self.0.lock().unwrap_or_else(|e| e.into_inner()).take().map(|(_, r)| r).unwrap_or_default()
            }
        }
        impl Drop for Open<'_> {
            fn drop(&mut self) {
                self.take();
            }
        }
        {
            let mut capture = self.capture.lock().unwrap_or_else(|e| e.into_inner());
            if capture.is_some() {
                return Err(GpuError::Capture("a capture is already open on this device".into()));
            }
            *capture = Some((std::thread::current().id(), Vec::new()));
        }
        let open = Open(&self.capture);
        let forks = self.forks.open();
        let recorded = record();
        let ops = open.take();
        // the recording's error first; an empty recording replays as nothing
        recorded?;
        self.forks.check_capture(forks)?;
        Ok(MetalGraph { ops })
    }

    fn replay(&self, graph: &MetalGraph) -> Result<(), GpuError> {
        crate::fault::check("replay")?;
        self.not_capturing("a replay")?;
        autoreleasepool(|_| {
            let mut s = self.streams();
            for op in &graph.ops {
                match op {
                    Op::Launch(lane, r) => self.encode(&mut s, *lane, &r.kernel, &r.launch, &r.args)?,
                    Op::Fork => s.fork()?,
                    Op::Join => s.join()?,
                }
            }
            Ok(())
        })
    }

    fn time_launches(&self, on: bool) {
        self.streams().launch_timing = on;
    }

    fn take_times(&self) -> Vec<f64> {
        core::mem::take(&mut self.streams().launch_times)
    }

    /// A command buffer of one empty dispatch, committed on the main queue
    /// behind its work so far: it completes when the queue has passed this
    /// point. A stamp is not recorded into a capture: one made while a
    /// capture is open is an error.
    fn stamp(&self, slot: usize) -> Result<(), GpuError> {
        assert!(slot < crate::STAMPS, "stamp {slot} of {}", crate::STAMPS);
        self.not_capturing("a stamp")?;
        let kernel = self.compile_static(&["KERNEL void k_stamp() {}"], "", &["k_stamp"])?.remove(0);
        autoreleasepool(|_| {
            let mut streams = self.streams();
            if streams.last != Lane::Main {
                let last = streams.last;
                streams.lane(last).commit();
                streams.last = Lane::Main;
            }
            let s = &mut streams.main;
            s.commit();
            let enc = s.encoder()?;
            enc.setComputePipelineState(&kernel.inner.pipeline);
            let one = MTLSize { width: 1, height: 1, depth: 1 };
            enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
            let cb = s.open.as_ref().expect("the stamp's command buffer").cb.clone();
            s.commit();
            self.stamps.lock().unwrap_or_else(|e| e.into_inner())[slot] = Some(StampCb(cb));
            Ok(())
        })
    }

    /// From the GPU end of stamp `from`'s command buffer to the end of stamp
    /// `to`'s, after waiting for both. (A command buffer's start time can
    /// precede its wait for the queue's work before it; its end cannot.)
    fn span(&self, from: usize, to: usize) -> Result<Option<f64>, GpuError> {
        let (a, b) = {
            let stamps = self.stamps.lock().unwrap_or_else(|e| e.into_inner());
            let (Some(a), Some(b)) = (&stamps[from], &stamps[to]) else { return Ok(None) };
            (a.0.clone(), b.0.clone())
        };
        let mut ends = [0.0f64; 2];
        for (end, cb) in ends.iter_mut().zip([&a, &b]) {
            cb.waitUntilCompleted();
            if cb.status() == MTLCommandBufferStatus::Error {
                return Err(GpuError::Driver(format!("a stamp's command buffer failed: {}", status_error(cb))));
            }
            // SAFETY: takes no arguments and returns a CFTimeInterval (an
            // f64, seconds); the command buffer has completed.
            *end = unsafe { msg_send![&**cb, GPUEndTime] };
        }
        Ok(Some(ends[1] - ends[0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HEADER;

    #[test]
    fn repeated_entry_lookups_share_the_compute_pipeline() {
        let dev = MetalDevice::new(0).unwrap();
        let parts = ["KERNEL void first() {}", "KERNEL void second() {}"];
        let first = dev.compile_static(&parts, "", &["first"]).unwrap();
        let both = dev.compile_many(&parts.join("\n"), "", &["second", "first"]).unwrap();
        assert!(Arc::ptr_eq(&first[0].inner, &both[1].inner));
        assert!(!Arc::ptr_eq(&first[0].inner, &both[0].inner));
    }

    /// The device's description: an Apple GPU of family 7 or later, 32
    /// lanes, no f64, its cores counted.
    #[test]
    fn the_device_describes_itself() {
        let dev = MetalDevice::new(0).unwrap();
        let a = dev.arch();
        assert!(a.target.starts_with("apple"), "{a:?}");
        assert_eq!(a.vendor, crate::Vendor::Apple);
        assert_eq!(a.warp, 32);
        assert!(!a.has_f64);
        assert!(a.multiprocessors >= 7, "{a:?}");
        assert!(a.shared_bytes >= 32 * 1024, "{a:?}");
        // no L2 size, so Schur grouping applies whatever the problem's size
        assert_eq!(dev.l2_cache_bytes(), 0);
        assert!(matches!(MetalDevice::new(99), Err(GpuError::Unavailable(_))));
    }

    /// Without a limit set the device holds no more than the system
    /// recommends, and says that the memory is out; a limit set takes its
    /// place, and goes with `None`. The blocks are never written, so they
    /// take no memory of the Mac.
    #[test]
    fn memory_past_the_recommended_working_set_is_refused() {
        let dev = MetalDevice::new(0).unwrap();
        let recommended = dev.device.recommendedMaxWorkingSetSize() as usize;
        let block = recommended / 8;
        let held = |most: usize| {
            let mut blocks = Vec::new();
            while blocks.len() < most {
                match dev.alloc(block) {
                    Ok(b) => blocks.push(b),
                    Err(e) => {
                        assert!(matches!(e, GpuError::Memory(_)), "{e}");
                        break;
                    }
                }
            }
            (blocks.len(), dev.reserved_bytes())
        };
        let (n, reserved) = held(12);
        assert!((6..=8).contains(&n) && reserved <= recommended, "{n} blocks, {reserved} bytes of {recommended}");
        dev.set_memory_limit(Some(2 * recommended));
        assert_eq!(held(10).0, 10);
        dev.set_memory_limit(None);
        assert!(held(12).0 <= 8);
    }

    /// A panic with a launch encoded and not yet committed unwinds: the
    /// device dropped on the way ends its open encoder.
    #[test]
    fn a_panic_past_encoded_launches_unwinds() {
        let caught = std::panic::catch_unwind(|| {
            let dev = MetalDevice::new(0).unwrap();
            let k = dev.compile("KERNEL void one(GLOBAL float* x) { x[global_x()] = 1.0f; }", "", "one").unwrap();
            let x = dev.alloc(4 * 256).unwrap();
            dev.launch(&k, Launch::linear(256, 256), &[Arg::Block(&x, 0)]).unwrap();
            panic!("past an encoded launch");
        });
        assert!(caught.is_err());
    }

    /// Writes queued behind launches land after them, and a reused block is
    /// zeroed behind the launches that still read it.
    #[test]
    fn writes_and_zeroing_are_ordered_behind_launches() {
        let dev = MetalDevice::new(0).unwrap();
        let src = "KERNEL void add(GLOBAL float* x, GLOBAL const float* y, u32 n) { u32 i = global_x(); if (i < n) x[i] += y[i]; }";
        let k = dev.compile(src, "", "add").unwrap();
        let n = 1000u32;
        let x = dev.alloc(4 * n as usize).unwrap();
        let mut y = dev.alloc(4 * n as usize).unwrap();
        dev.write(&mut y, 0, bytemuck::cast_slice(&vec![1.0f32; n as usize])).unwrap();
        dev.launch(&k, Launch::linear(n, 256), &[Arg::Block(&x, 0), Arg::Block(&y, 0), Arg::U32(n)]).unwrap();
        // queued: lands between the two launches
        dev.write(&mut y, 0, bytemuck::cast_slice(&vec![2.0f32; n as usize])).unwrap();
        dev.launch(&k, Launch::linear(n, 256), &[Arg::Block(&x, 0), Arg::Block(&y, 0), Arg::U32(n)]).unwrap();
        let mut out = vec![0f32; n as usize];
        dev.read(&x, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert!(out.iter().all(|&v| v == 3.0), "{:?}", &out[..4]);
        // y back to the pool while a launch reading it is queued, then taken and zeroed
        dev.launch(&k, Launch::linear(n, 256), &[Arg::Block(&x, 0), Arg::Block(&y, 0), Arg::U32(n)]).unwrap();
        drop(y);
        let z = dev.alloc(4 * n as usize).unwrap();
        dev.launch(&k, Launch::linear(n, 256), &[Arg::Block(&x, 0), Arg::Block(&z, 0), Arg::U32(n)]).unwrap();
        dev.read(&x, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert!(out.iter().all(|&v| v == 5.0), "{:?}", &out[..4]);
        assert_eq!(dev.allocations(), 2);
    }

    /// Timed launches are summed per kernel, the largest first, and still
    /// compute; untimed ones are not counted; taking the sums resets them.
    #[test]
    fn launches_are_timed_per_kernel_while_timing_is_on() {
        let dev = MetalDevice::new(0).unwrap();
        let src = "KERNEL void add(GLOBAL float* x, u32 n) { u32 i = global_x(); if (i < n) x[i] += 1.0f; }\n\
                   KERNEL void slow(GLOBAL float* x, u32 n) { u32 i = global_x(); if (i < n) for (u32 k = 0; k < 4096u; ++k) x[i] = x[i] * 0.5f + 1.0f; }";
        let add = dev.compile(src, "", "add").unwrap();
        let slow = dev.compile(src, "", "slow").unwrap();
        let n = 1 << 20;
        let x = dev.alloc(4 * n as usize).unwrap();
        let args = [Arg::Block(&x, 0), Arg::U32(n)];
        dev.launch(&add, Launch::linear(n, 256), &args).unwrap();
        dev.time_kernels(true);
        for _ in 0..3 {
            dev.launch(&add, Launch::linear(n, 256), &args).unwrap();
        }
        dev.launch(&slow, Launch::linear(n, 256), &args).unwrap();
        dev.time_kernels(false);
        dev.launch(&add, Launch::linear(n, 256), &args).unwrap();
        let mut out = vec![0f32; n as usize];
        dev.read(&x, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        assert!(out.iter().all(|&v| v == 3.0), "{:?}", &out[..4]);
        let times = dev.take_kernel_times();
        assert_eq!(times.iter().map(|t| (t.name.as_str(), t.launches)).collect::<Vec<_>>(), [("slow", 1), ("add", 3)], "{times:?}");
        assert!(times.iter().all(|t| t.seconds > 0.0), "{times:?}");
        assert!(dev.take_kernel_times().is_empty());
    }

    /// Every kernel source compiles on Metal: the factor's, the reduction's,
    /// the LM vectors' and the assembly's, in f32 with df32 as the wide
    /// scalar.
    #[test]
    fn every_kernel_source_compiles() {
        use crate::test_util::ba_like;
        use crate::{ASSEMBLY, GpuSchur, GpuSupernodal, LmVectors, WIDE, Wide};
        use arael_faer::schur::schur_symbolic;
        use arael_faer::supernodal::{SupernodalParams, SupernodalSymbolic, nd_block_order};
        let dev = Arc::new(MetalDevice::new(0).unwrap());
        let (h, _, _, elim) = ba_like(30, 200, 5);
        let sym = schur_symbolic(h.symbolic(), &elim).unwrap();
        let order = nd_block_order(&sym.s);
        let sn = SupernodalSymbolic::new(&sym.s, Some(&order), &SupernodalParams::default()).unwrap();
        GpuSupernodal::<f32, _>::new(&dev, &sn, &sym.s, &Default::default(), Wide::Df32).unwrap();
        GpuSchur::new(&dev, &sym, h.symbolic(), Wide::Df32).unwrap();
        LmVectors::new(&dev, &[0u32, 4, 8], Wide::Df32).unwrap();
        let defines = format!("{}#define SCALAR float\n", Wide::Df32.defines());
        dev.compile(&format!("{WIDE}\n{ASSEMBLY}"), &defines, "k_gather_params").unwrap();
    }

    /// The unit compiled is the rewritten one; an entry the rewrite cannot
    /// read is a compile error naming it.
    #[test]
    fn an_unreadable_entry_is_a_compile_error() {
        let dev = MetalDevice::new(0).unwrap();
        match dev.compile("KERNEL void k(float* x) { x[0] = 1.0f; }", "", "k") {
            Err(GpuError::Compile { log, .. }) => assert!(log.contains("pointer without GLOBAL"), "{log}"),
            other => panic!("{other:?}"),
        }
        let unit = dev.unit("KERNEL void k(GLOBAL float* x) { x[0] = 1.0f; }", "");
        assert!(unit.contains(HEADER));
    }
}
