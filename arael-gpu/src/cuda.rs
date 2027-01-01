//! [`Device`] on CUDA, for NVIDIA GPUs. It needs the CUDA driver library
//! (`libcuda`) and NVRTC, CUDA's run-time compiler (`libnvrtc`), both
//! loaded at run time through cudarc, so a build needs no CUDA toolkit.

use crate::disk::DiskCache;
use crate::modules::{ModuleCache, Source};
use crate::pool::Pool;
use crate::{Arch, Arg, Device, GpuError, Lane, Launch, MAX_ARGS};
use cudarc::driver::sys::{self, CUdevice_attribute, CUfunction_attribute};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, result};
use cudarc::nvrtc::{self, Ptx};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// One CUDA device and a stream of its own, and a side stream
/// ([`Device::launch_on`]).
pub struct CudaDevice {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// At the device's highest priority, so its blocks start as soon as the
    /// main stream's leave room.
    side: Arc<CudaStream>,
    /// Recorded on the main stream and waited for by the side at a fork.
    fork_event: CudaEvent,
    /// Recorded on the side stream and waited for by the main at a join.
    join_event: CudaEvent,
    /// The side stream's forks open.
    forks: crate::Forks,
    arch: Arch,
    l2_cache_bytes: usize,
    open_warnings: Vec<String>,
    modules: Arc<ModuleCache<CudaModule, CudaKernel>>,
    /// Functions used by the current stream capture, moved to the graph
    /// so a cache flush can release unrelated modules.
    recording: Mutex<Vec<CudaFunction>>,
    /// A graph capture is open on the stream.
    capturing: AtomicBool,
    /// Launches are timed ([`Device::time_launches`]).
    timing: AtomicBool,
    timer: Mutex<Timer>,
    /// The stamps' events ([`Device::stamp`]), each made at its first use.
    stamps: Mutex<[Option<CudaEvent>; crate::STAMPS]>,
    /// The device memory the blocks come from and go back to.
    pool: Arc<Pool<CudaSlice<u8>>>,
    /// The pinned host memory the host blocks come from and go back to.
    host_pool: Arc<Pool<PinnedMem>>,
}

impl core::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaDevice").field("arch", &self.arch).finish_non_exhaustive()
    }
}

/// Device memory on a [`CudaDevice`], from its pool and back to it on drop.
pub struct CudaBlock {
    /// Some until the drop; its own size may exceed `len`.
    mem: Option<CudaSlice<u8>>,
    len: usize,
    pool: Arc<Pool<CudaSlice<u8>>>,
}

impl CudaBlock {
    /// Its size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn mem(&self) -> &CudaSlice<u8> {
        self.mem.as_ref().expect("a block's memory until its drop")
    }

    fn mem_mut(&mut self) -> &mut CudaSlice<u8> {
        self.mem.as_mut().expect("a block's memory until its drop")
    }
}

impl Drop for CudaBlock {
    fn drop(&mut self) {
        if let Some(mem) = self.mem.take() {
            self.pool.give(mem.len(), self.len, mem);
        }
    }
}

/// A compiled entry point on a [`CudaDevice`]; holds its module.
#[derive(Clone, Debug)]
pub struct CudaKernel {
    function: CudaFunction,
}

impl CudaKernel {
    /// Local memory per thread, in bytes: per-thread arrays the compiler
    /// could not keep in registers, and spills.
    pub fn local_bytes(&self) -> Result<usize, GpuError> {
        Ok(self.function.local_size_bytes().map_err(driver)? as usize)
    }

    /// Registers per thread.
    pub fn registers(&self) -> Result<usize, GpuError> {
        Ok(self.function.num_regs().map_err(driver)? as usize)
    }
}

/// A launch as the driver takes it: what a capture made while timing
/// keeps, to issue again at each replay.
struct TimedLaunch {
    function: CudaFunction,
    lane: Lane,
    launch: Launch,
    values: [u64; MAX_ARGS],
    args: usize,
    tables: Tables,
}

/// A launch's [`Arg::Bytes`] arguments: (argument index, its bytes in
/// aligned words). Empty, and not allocated, for a launch without one.
type Tables = Vec<(usize, Vec<u64>)>;

/// The timing of launches ([`Device::time_launches`]).
struct Timer {
    /// Recorded on a launch's stream before and after it.
    start: CudaEvent,
    end: CudaEvent,
    /// Seconds per launch since the last [`Device::take_times`].
    times: Vec<f64>,
    /// The launches of the capture open while timing.
    capture: Option<Vec<TimedLaunch>>,
}

/// A captured graph on a [`CudaDevice`], instantiated for replay; or, when
/// captured while timing, its launches (`exec` null).
pub struct CudaGraph {
    exec: sys::CUgraphExec,
    timed: Vec<TimedLaunch>,
    _functions: Vec<CudaFunction>,
    // Keeps the context the graph belongs to alive.
    ctx: Arc<CudaContext>,
}

// SAFETY: the executable graph is a driver handle, usable from any thread
// with its context bound; `replay` takes `&CudaGraph` but launches are
// ordered by the driver behind the graph's earlier launches. Not `Sync`:
// the driver does not synchronize calls on one graph from several threads.
unsafe impl Send for CudaGraph {}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() && self.ctx.bind_to_thread().is_ok() {
            // SAFETY: the handle came from instantiate and is destroyed once.
            // An error here has nobody to go to: the graph is gone either way.
            let _ = unsafe { result::graph::exec_destroy(self.exec) };
        }
    }
}

/// A capture open on a stream, ended on drop if [`OpenCapture::end`] was
/// not reached (a failed or panicking recording), so the stream is usable
/// again.
struct OpenCapture<'a> {
    dev: &'a CudaDevice,
    open: bool,
}

impl<'a> OpenCapture<'a> {
    fn begin(dev: &'a CudaDevice) -> Result<Self, GpuError> {
        if dev.capturing.swap(true, Ordering::AcqRel) {
            return Err(GpuError::Capture("a capture is already open on this device".into()));
        }
        let mut open = OpenCapture { dev, open: false };
        dev.ctx.bind_to_thread().map_err(driver)?;
        // Thread-local: the capture forbids unsafe calls on this thread only,
        // so other threads (and contexts) keep working while it is open.
        // SAFETY: the stream is the device's own and alive.
        unsafe { result::stream::begin_capture(dev.stream.cu_stream(), sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }
            .map_err(driver)?;
        open.open = true;
        Ok(open)
    }

    /// Ends the capture; its graph, or null when nothing was recorded.
    fn end(mut self) -> Result<RawGraph, GpuError> {
        self.open = false;
        self.dev.ctx.bind_to_thread().map_err(driver)?;
        // SAFETY: the capture was begun on this stream by `begin`.
        let graph = unsafe { result::stream::end_capture(self.dev.stream.cu_stream()) }.map_err(driver)?;
        Ok(RawGraph(graph))
    }
}

impl Drop for OpenCapture<'_> {
    fn drop(&mut self) {
        if self.open {
            if self.dev.ctx.bind_to_thread().is_ok() {
                // SAFETY: as in `end`; the partial graph is discarded.
                if let Ok(graph) = unsafe { result::stream::end_capture(self.dev.stream.cu_stream()) } {
                    drop(RawGraph(graph));
                }
            }
        }
        self.dev.recording.lock().unwrap().clear();
        self.dev.capturing.store(false, Ordering::Release);
    }
}

/// A captured, not instantiated graph, destroyed on drop.
struct RawGraph(sys::CUgraph);

impl Drop for RawGraph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the handle came from end_capture and is destroyed once.
            let _ = unsafe { result::graph::destroy(self.0) };
        }
    }
}

// `launch` passes scalars in the low bytes of 8-byte slots.
const _: () = assert!(cfg!(target_endian = "little"), "the CUDA runtime assumes a little-endian host");

fn driver(e: impl core::fmt::Display) -> GpuError {
    GpuError::Driver(e.to_string())
}

/// The error of an allocation the driver refused.
fn refusal(e: result::DriverError) -> GpuError {
    if e.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY { GpuError::Memory(e.to_string()) } else { driver(e) }
}

/// Panics unless parameter `index` of `function` takes `bytes` bytes, the
/// size of the [`Arg::Bytes`] given for it: the driver copies the
/// parameter's size from the argument, past it if the argument is smaller.
/// A driver before CUDA 12.4 has no parameter sizes to check against.
fn check_table(function: &CudaFunction, index: usize, bytes: usize) {
    use std::sync::OnceLock;
    let (mut offset, mut size) = (0usize, 0usize);
    // Safety: a query of the function's parameter; the outputs live through the call.
    let info = |offset: &mut usize, size: &mut usize| unsafe { cudarc::driver::sys::cuFuncGetParamInfo(function.cu_function(), index, offset, size) };
    // the symbol's lookup panics when the driver has none
    static HAS_INFO: OnceLock<bool> = OnceLock::new();
    if !*HAS_INFO.get_or_init(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| info(&mut 0, &mut 0))).is_ok()) {
        return;
    }
    if info(&mut offset, &mut size) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        assert_eq!(size, bytes, "a table argument of {bytes} bytes for parameter {index}, which takes {size}");
    }
}

/// The CUDA devices of this machine, by index, without opening one.
/// [`GpuError::Unavailable`] when the CUDA driver library or NVRTC is not
/// installed, or the driver does not start (a machine without an NVIDIA
/// GPU).
///
/// ```ignore
/// let discrete = arael_gpu::cuda::devices()?.into_iter().find(|d| !d.integrated);
/// ```
pub fn devices() -> Result<Vec<crate::DeviceInfo>, GpuError> {
    // cudarc panics when it loads a library that is missing: ask first.
    // SAFETY: loading the vendor's libraries runs their initializers.
    if !unsafe { sys::is_culib_present() } {
        return Err(GpuError::Unavailable("the CUDA driver library is not installed".into()));
    }
    if !unsafe { nvrtc::sys::is_culib_present() } {
        return Err(GpuError::Unavailable("NVRTC, CUDA's run-time compiler, is not installed".into()));
    }
    let unavailable = |e: result::DriverError| GpuError::Unavailable(format!("the CUDA driver does not start ({e})"));
    result::init().map_err(unavailable)?;
    let count = result::device::get_count().map_err(unavailable)?;
    (0..count)
        .map(|i| {
            let dev = result::device::get(i).map_err(driver)?;
            // SAFETY: `dev` is the device `get` returned.
            let integrated = unsafe { result::device::get_attribute(dev, CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED) }.map_err(driver)? != 0;
            Ok(crate::DeviceInfo { index: i as usize, name: result::device::get_name(dev).map_err(driver)?, integrated })
        })
        .collect()
}

/// The L2 size of device `index` from its `query`. The size only tunes
/// the work ([`Device::l2_cache_bytes`]), so a failed query gives zero
/// and a warning instead of failing the device.
fn l2_size(index: usize, query: Result<i32, GpuError>) -> (usize, Vec<String>) {
    match query {
        Ok(bytes) => (bytes.max(0) as usize, Vec::new()),
        Err(e) => (0, vec![format!("CUDA device {index}: the L2 cache size query failed ({e}); the device reports none")]),
    }
}

impl CudaDevice {
    /// Device `index`. [`GpuError::Unavailable`] when there is no such
    /// device or the CUDA driver is not installed.
    pub fn new(index: usize) -> Result<Self, GpuError> {
        // cudarc loads the driver library on first use and panics if it is missing.
        let ctx = std::panic::catch_unwind(|| CudaContext::new(index))
            .map_err(|_| GpuError::Unavailable("the CUDA driver library is not installed".into()))?
            .map_err(|e| GpuError::Unavailable(format!("CUDA device {index}: {e}")))?;
        // Streams are ordered by our own events, not by events
        // cudarc records on every buffer use.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(driver)?;
        ctx.bind_to_thread().map_err(driver)?;
        let (_, highest) = result::stream::get_priority_range().map_err(driver)?;
        let side = ctx.new_stream_with_priority(highest).map_err(driver)?;
        let fork_event = ctx.new_event(None).map_err(driver)?;
        let join_event = ctx.new_event(None).map_err(driver)?;
        // the timer's events keep their timing, which cudarc's default flag drops
        let timed = || ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(driver);
        let timer = Timer { start: timed()?, end: timed()?, times: Vec::new(), capture: None };
        let (major, minor) = ctx.compute_capability().map_err(driver)?;
        let attr = |a| ctx.attribute(a).map_err(driver);
        let arch = Arch {
            name: ctx.name().map_err(driver)?,
            vendor: crate::Vendor::Nvidia,
            target: format!("sm_{major}{minor}"),
            warp: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)? as u32,
            shared_bytes: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?
                as u32,
            multiprocessors: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32,
            has_f64: true,
            flushes_subnormals: false,
            integrated: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)? != 0,
        };
        let (l2_cache_bytes, open_warnings) = l2_size(index, attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE));
        Ok(CudaDevice {
            ctx,
            stream,
            side,
            fork_event,
            join_event,
            forks: crate::Forks::default(),
            arch,
            l2_cache_bytes,
            open_warnings,
            modules: ModuleCache::new(),
            recording: Mutex::new(Vec::new()),
            capturing: AtomicBool::new(false),
            timing: AtomicBool::new(false),
            timer: Mutex::new(timer),
            stamps: Mutex::new(Default::default()),
            pool: Arc::new(Pool::new()),
            host_pool: Arc::new(Pool::pinned()),
        })
    }

    /// [`GpuError::Capture`] while a capture is open: `op` would be
    /// recorded into it or would break it.
    fn timer(&self) -> std::sync::MutexGuard<'_, Timer> {
        self.timer.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues `function` on `stream` with the argument slots `values`.
    fn issue(&self, function: &CudaFunction, stream: &CudaStream, launch: Launch, values: &mut [u64; MAX_ARGS], args: usize, tables: &mut Tables) -> Result<(), GpuError> {
        let mut params = [core::ptr::null_mut::<core::ffi::c_void>(); MAX_ARGS];
        for (p, v) in params.iter_mut().zip(values.iter_mut()) {
            *p = v as *mut u64 as *mut core::ffi::c_void;
        }
        // a table's parameter points at its words: the driver copies as many
        // bytes as the kernel's parameter has
        for (i, words) in tables.iter_mut() {
            params[*i] = words.as_mut_ptr() as *mut core::ffi::c_void;
        }
        let [gx, gy, gz] = launch.grid;
        let [bx, by, bz] = launch.block;
        self.ctx.bind_to_thread().map_err(driver)?;
        // Safety: the kernel's parameters are the caller's to match; the
        // argument slots live until the call returns, and the launch only
        // queues.
        unsafe { result::launch_kernel(function.cu_function(), (gx, gy, gz), (bx, by, bz), launch.shared_bytes, stream.cu_stream(), &mut params[..args]) }.map_err(driver)
    }

    /// `launch` alone on its stream, between two events whose distance is
    /// its time on the device.
    fn run_timed(&self, timer: &mut Timer, launch: &TimedLaunch) -> Result<(), GpuError> {
        let stream = match launch.lane {
            Lane::Main => &self.stream,
            Lane::Side => &self.side,
        };
        timer.start.record(stream).map_err(driver)?;
        let mut values = launch.values;
        let mut tables = launch.tables.clone();
        self.issue(&launch.function, stream, launch.launch, &mut values, launch.args, &mut tables)?;
        timer.end.record(stream).map_err(driver)?;
        timer.end.synchronize().map_err(driver)?;
        let ms = timer.start.elapsed_ms(&timer.end).map_err(driver)?;
        timer.times.push(ms as f64 * 1e-3);
        Ok(())
    }

    /// A capture while timing: `record`'s launches kept, not run; the
    /// graph's replays issue them one by one.
    fn capture_timed(&self, record: impl FnOnce() -> Result<(), GpuError>) -> Result<CudaGraph, GpuError> {
        /// The capture closed again, a failed or panicking recording included.
        struct Open<'a>(&'a CudaDevice);
        impl Drop for Open<'_> {
            fn drop(&mut self) {
                self.0.timer().capture = None;
                self.0.capturing.store(false, Ordering::Release);
            }
        }
        if self.capturing.swap(true, Ordering::AcqRel) {
            return Err(GpuError::Capture("a capture is already open on this device".into()));
        }
        let open = Open(self);
        let forks = self.forks.open();
        self.timer().capture = Some(Vec::new());
        let recorded = record();
        let timed = self.timer().capture.take().unwrap_or_default();
        drop(open);
        let joined = self.forks.check_capture(forks);
        recorded?;
        joined?;
        if timed.is_empty() {
            return Err(GpuError::Capture("the capture recorded nothing".into()));
        }
        Ok(CudaGraph { exec: core::ptr::null_mut(), timed, _functions: Vec::new(), ctx: self.ctx.clone() })
    }

    fn not_capturing(&self, op: &str) -> Result<(), GpuError> {
        if self.capturing.load(Ordering::Acquire) {
            return Err(GpuError::Capture(format!("{op} while a capture is open on the device")));
        }
        Ok(())
    }

    fn kernels(&self, source: Source<'_>, defines: &str, entries: &[&str]) -> Result<Vec<CudaKernel>, GpuError> {
        crate::fault::check("compile")?;
        self.not_capturing("a compile")?;
        self.modules.kernels(
            source,
            defines,
            entries,
            |text| self.unit(text, defines),
            |entry, full| self.module_in(entry, full, DiskCache::open("cuda").as_ref()),
            |code, entry| {
                let function = code.load_function(entry).map_err(driver)?;
                // Opt in to the full shared memory of the device once per function.
                let fixed = function.shared_size_bytes().map_err(driver)?;
                function
                    .set_attribute(
                        CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        self.arch.shared_bytes as i32 - fixed,
                    )
                    .map_err(driver)?;
                Ok(CudaKernel { function })
            },
        )
    }

    /// Loads a module from disk or compiles it, replacing a cached
    /// binary that the driver refuses.
    fn module_in(&self, entry: &str, source: &str, disk: Option<&DiskCache>) -> Result<Arc<CudaModule>, GpuError> {
        let opts = self.compile_options();
        let key = self.cache_key(&opts, source)?;
        let cached = disk.and_then(|d| d.load(key.as_bytes())).and_then(|cubin| self.load(cubin).ok());
        let module = match cached {
            Some(module) => module,
            None => {
                let cubin = compile_cubin(entry, source, &opts)?;
                if let Some(d) = disk {
                    d.store(key.as_bytes(), &cubin);
                }
                self.load(cubin)?
            }
        };
        Ok(module)
    }

    /// What a cubin of `source` compiled with `opts` depends on.
    fn cache_key(&self, opts: &[String], source: &str) -> Result<String, GpuError> {
        Ok(format!("{}\nnvrtc {}\n{source}", opts.join(" "), nvrtc_version()?))
    }

    /// A cubin loaded as a module.
    fn load(&self, cubin: Vec<u8>) -> Result<Arc<CudaModule>, GpuError> {
        self.ctx.load_module(Ptx::from_binary(cubin)).map_err(driver)
    }

    /// NVRTC's options: the device's architecture, so the output is its
    /// machine code (a cubin, which loads without the driver's JIT), and
    /// NVRTC's defaults stated: contraction on, correctly rounded division
    /// and square root, subnormals kept (the plan's "default math").
    fn compile_options(&self) -> Vec<String> {
        [&*format!("--gpu-architecture={}", self.arch.target), "--std=c++17", "--fmad=true", "--prec-div=true", "--prec-sqrt=true", "--ftz=false"]
            .map(String::from)
            .to_vec()
    }
}

/// NVRTC's version, `major.minor`.
fn nvrtc_version() -> Result<String, GpuError> {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: two out-parameters.
    unsafe { nvrtc::sys::nvrtcVersion(&mut major, &mut minor) }.result().map_err(|e| GpuError::Unavailable(format!("NVRTC: {e:?}")))?;
    Ok(format!("{major}.{minor}"))
}

/// NVRTC compilations in this process.
static COMPILES: AtomicUsize = AtomicUsize::new(0);

/// Kernel sources NVRTC has compiled in this process: those neither a
/// device's memory nor the disk cache held.
pub fn compiles() -> usize {
    COMPILES.load(Ordering::Relaxed)
}

/// `source` compiled with `opts` by NVRTC to a cubin.
fn compile_cubin(entry: &str, source: &str, opts: &[String]) -> Result<Vec<u8>, GpuError> {
    use nvrtc::{result, sys};
    COMPILES.fetch_add(1, Ordering::Relaxed);
    let failed = |what: &str, e: nvrtc::result::NvrtcError| GpuError::Compile { entry: entry.to_string(), log: format!("{what}: {e:?}") };
    let src = std::ffi::CString::new(source).map_err(|_| GpuError::Compile { entry: entry.to_string(), log: "a NUL byte in the source".into() })?;
    let name = std::ffi::CString::new(format!("{entry}.cu")).expect("an entry name without NUL");
    let prog = result::create_program(&src, Some(&name)).map_err(|e| failed("create the program", e))?;
    /// Destroys the program on every way out.
    struct Program(sys::nvrtcProgram);
    impl Drop for Program {
        fn drop(&mut self) {
            // SAFETY: created above, destroyed once.
            let _ = unsafe { result::destroy_program(self.0) };
        }
    }
    let prog = Program(prog);
    // SAFETY: a live program; `src` and `name` outlive it.
    if let Err(e) = unsafe { result::compile_program(prog.0, opts) } {
        // SAFETY: as above.
        let log = unsafe { result::get_program_log(prog.0) }.map_err(|e| failed("read the compile log", e))?;
        // SAFETY: NVRTC's log is NUL-terminated.
        let log = unsafe { std::ffi::CStr::from_ptr(log.as_ptr()) }.to_string_lossy().into_owned();
        return Err(GpuError::Compile { entry: entry.to_string(), log: format!("{e:?}\n{log}") });
    }
    let mut size = 0usize;
    // SAFETY: a compiled program and an out-parameter.
    unsafe { sys::nvrtcGetCUBINSize(prog.0, &mut size) }.result().map_err(|e| failed("size the cubin", e))?;
    let mut cubin = vec![0u8; size];
    // SAFETY: `cubin` holds the size NVRTC asked for.
    unsafe { sys::nvrtcGetCUBIN(prog.0, cubin.as_mut_ptr().cast()) }.result().map_err(|e| failed("read the cubin", e))?;
    Ok(cubin)
}

/// A pinned host allocation and the event recorded after each copy from
/// it, freed when its pool goes.
struct PinnedMem {
    ptr: *mut u8,
    event: CudaEvent,
}

// SAFETY: page-locked host memory and an event, valid on any thread of the
// process; writes to the memory go through `host_mut`, which waits for the
// copies from it.
unsafe impl Send for PinnedMem {}
unsafe impl Sync for PinnedMem {}

impl Drop for PinnedMem {
    fn drop(&mut self) {
        // SAFETY: allocated by cuMemHostAlloc in `alloc_host`, freed once,
        // after the copies from it completed.
        let _ = self.event.synchronize();
        let _ = unsafe { result::free_host(self.ptr.cast()) };
    }
}

/// Pinned host memory on a [`CudaDevice`] ([`Device::alloc_host`]), from its
/// pool and back to it on drop.
pub struct CudaHost {
    /// Some until the drop; its own size, `cap`, may exceed `len`.
    mem: Option<PinnedMem>,
    cap: usize,
    len: usize,
    pool: Arc<Pool<PinnedMem>>,
}

impl CudaHost {
    /// Its size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn mem(&self) -> &PinnedMem {
        self.mem.as_ref().expect("a host block's memory until its drop")
    }
}

impl Drop for CudaHost {
    fn drop(&mut self) {
        // copies from it may still run: the next taker waits for them
        if let Some(mem) = self.mem.take() {
            self.pool.give(self.cap, self.len, mem);
        }
    }
}

impl Device for CudaDevice {
    type Block = CudaBlock;
    type Kernel = CudaKernel;
    type Graph = CudaGraph;
    type Host = CudaHost;
    const RUNTIME: &'static str = "cuda";

    fn arch(&self) -> &Arch {
        &self.arch
    }

    fn l2_cache_bytes(&self) -> usize {
        self.l2_cache_bytes
    }

    fn open_warnings(&self) -> &[String] {
        &self.open_warnings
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
        self.pool.set_limit(bytes);
    }

    fn trim(&self) -> Result<(), GpuError> {
        // queued work may still read a block the pool holds
        self.sync()?;
        drop(self.pool.take_free());
        // and the driver's memory pool gives them back to the card
        self.sync()
    }

    fn host_allocations(&self) -> usize {
        self.host_pool.allocations()
    }

    fn alloc(&self, bytes: usize) -> Result<CudaBlock, GpuError> {
        crate::fault::check("alloc")?;
        self.not_capturing("an allocation")?;
        let taken = self.pool.alloc(
            bytes,
            // SAFETY: u8 has no invalid values; the bytes asked for are zeroed below.
            |cap| unsafe { self.stream.alloc::<u8>(cap) }.map_err(refusal),
            |blocks| {
                // queued work may still read a block the pool held
                self.sync()?;
                drop(blocks);
                // a freed block goes to the driver's memory pool, which
                // gives it back to the card at the next wait
                self.sync()
            },
        )?;
        // back to the pool if the zeroing fails
        let mut block = CudaBlock { mem: Some(taken.mem), len: bytes, pool: self.pool.clone() };
        if bytes > 0 {
            self.stream.memset_zeros(&mut block.mem_mut().slice_mut(0..bytes)).map_err(driver)?;
        }
        Ok(block)
    }

    fn write(&self, dst: &mut CudaBlock, offset: usize, src: &[u8]) -> Result<(), GpuError> {
        crate::fault::check("write")?;
        self.not_capturing("a write")?;
        assert!(offset + src.len() <= dst.len, "a write past the block's {} bytes", dst.len);
        let mut view = dst.mem_mut().slice_mut(offset..offset + src.len());
        self.stream.memcpy_htod(src, &mut view).map_err(driver)
    }

    fn alloc_host(&self, bytes: usize) -> Result<CudaHost, GpuError> {
        crate::fault::check("alloc_host")?;
        let taken = self.host_pool.alloc(
            bytes,
            |cap| {
                self.ctx.bind_to_thread().map_err(driver)?;
                let event = self.ctx.new_event(None).map_err(driver)?;
                // SAFETY: a fresh allocation, its contents left undefined.
                let ptr = unsafe { result::malloc_host(cap, 0) }.map_err(driver)?;
                Ok(PinnedMem { ptr: ptr.cast(), event })
            },
            // a pool of pinned memory gives nothing back
            |_| Ok(()),
        )?;
        Ok(CudaHost { mem: Some(taken.mem), cap: taken.cap, len: bytes, pool: self.host_pool.clone() })
    }

    fn host_mut<'a>(&self, host: &'a mut CudaHost) -> Result<&'a mut [u8], GpuError> {
        crate::fault::check("host_mut")?;
        let mem = host.mem();
        mem.event.synchronize().map_err(driver)?;
        // SAFETY: the allocation holds `len` bytes, no copy from it pending.
        Ok(unsafe { core::slice::from_raw_parts_mut(mem.ptr, host.len) })
    }

    fn write_from_host(&self, dst: &mut CudaBlock, offset: usize, host: &CudaHost, range: core::ops::Range<usize>) -> Result<(), GpuError> {
        crate::fault::check("write_from_host")?;
        self.not_capturing("a write")?;
        assert!(range.start <= range.end && range.end <= host.len, "a copy past the host block's {} bytes", host.len);
        assert!(offset + range.len() <= dst.len, "a write past the block's {} bytes", dst.len);
        if range.is_empty() {
            return Ok(());
        }
        let mem = host.mem();
        let at = dst.mem_mut().device_ptr_mut(&self.stream).0 + offset as u64;
        // SAFETY: within the block and the host memory; the host memory is
        // not written before the event recorded below has passed.
        unsafe {
            let src = core::slice::from_raw_parts(mem.ptr.add(range.start), range.len());
            result::memcpy_htod_async(at, src, self.stream.cu_stream()).map_err(driver)?;
        }
        mem.event.record(&self.stream).map_err(driver)
    }

    fn read(&self, src: &CudaBlock, offset: usize, dst: &mut [u8]) -> Result<(), GpuError> {
        crate::fault::check("read")?;
        self.not_capturing("a read")?;
        assert!(offset + dst.len() <= src.len, "a read past the block's {} bytes", src.len);
        let view = src.mem().slice(offset..offset + dst.len());
        self.stream.memcpy_dtoh(&view, dst).map_err(driver)?;
        self.stream.synchronize().map_err(driver)
    }

    fn read_many(&self, reads: &mut [(&CudaBlock, usize, &mut [u8])]) -> Result<(), GpuError> {
        crate::fault::check("read")?;
        self.not_capturing("a read")?;
        for (src, offset, dst) in reads.iter_mut() {
            assert!(*offset + dst.len() <= src.len, "a read past the block's {} bytes", src.len);
            let view = src.mem().slice(*offset..*offset + dst.len());
            self.stream.memcpy_dtoh(&view, &mut **dst).map_err(driver)?;
        }
        self.stream.synchronize().map_err(driver)
    }

    fn compile_many(&self, source: &str, defines: &str, entries: &[&str]) -> Result<Vec<CudaKernel>, GpuError> {
        self.kernels(Source::Text(source), defines, entries)
    }

    fn compile_static(&self, sources: &[&'static str], defines: &str, entries: &[&str]) -> Result<Vec<CudaKernel>, GpuError> {
        self.kernels(Source::Parts(sources), defines, entries)
    }

    fn launch(&self, kernel: &CudaKernel, launch: Launch, args: &[Arg<'_, CudaBlock>]) -> Result<(), GpuError> {
        self.launch_on(Lane::Main, kernel, launch, args)
    }

    fn launch_on(&self, lane: Lane, kernel: &CudaKernel, launch: Launch, args: &[Arg<'_, CudaBlock>]) -> Result<(), GpuError> {
        // the driver refuses a grid of no block
        if launch.is_empty() {
            return Ok(());
        }
        crate::fault::check("launch")?;
        self.forks.check(lane);
        let stream = match lane {
            Lane::Main => &self.stream,
            Lane::Side => &self.side,
        };
        assert!(args.len() <= MAX_ARGS, "a launch takes at most {MAX_ARGS} arguments");
        // Each argument's value in a slot of its own, the driver reading as
        // many bytes from the slot as the kernel's parameter has (the low
        // bytes on a little-endian host).
        let mut values = [0u64; MAX_ARGS];
        let mut tables = Tables::new();
        for (i, (slot, arg)) in values.iter_mut().zip(args).enumerate() {
            *slot = match *arg {
                Arg::Block(b, offset) => {
                    assert!(offset <= b.len, "argument offset {offset} past the block's {} bytes", b.len);
                    b.mem().device_ptr(&self.stream).0 + offset as u64
                }
                Arg::U32(v) => v as u64,
                Arg::I32(v) => v as u32 as u64,
                Arg::F32(v) => v.to_bits() as u64,
                Arg::F64(v) => v.to_bits(),
                Arg::Bits(v) => v,
                Arg::Bytes(bytes) => {
                    check_table(&kernel.function, i, bytes.len());
                    tables.push((i, crate::table_words(bytes)));
                    0
                }
            };
        }
        if self.timing.load(Ordering::Acquire) {
            let timed = TimedLaunch { function: kernel.function.clone(), lane, launch, values, args: args.len(), tables };
            let mut timer = self.timer();
            return match timer.capture.as_mut() {
                // kept for the graph's replays
                Some(launches) => {
                    launches.push(timed);
                    Ok(())
                }
                None => self.run_timed(&mut timer, &timed),
            };
        }
        if self.capturing.load(Ordering::Acquire) {
            let mut used = self.recording.lock().unwrap();
            if !used.iter().any(|f| f.cu_function() == kernel.function.cu_function()) {
                used.push(kernel.function.clone());
            }
        }
        self.issue(&kernel.function, stream, launch, &mut values, args.len(), &mut tables)
    }

    fn time_launches(&self, on: bool) {
        self.timing.store(on, Ordering::Release);
    }

    fn take_times(&self) -> Vec<f64> {
        core::mem::take(&mut self.timer().times)
    }

    /// An event recorded on the main stream; it keeps its timing, which
    /// cudarc's default flag drops.
    fn stamp(&self, slot: usize) -> Result<(), GpuError> {
        let mut stamps = self.stamps.lock().unwrap_or_else(|e| e.into_inner());
        if stamps[slot].is_none() {
            stamps[slot] = Some(self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(driver)?);
        }
        stamps[slot].as_ref().expect("made above").record(&self.stream).map_err(driver)
    }

    fn span(&self, from: usize, to: usize) -> Result<Option<f64>, GpuError> {
        let stamps = self.stamps.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(a), Some(b)) = (&stamps[from], &stamps[to]) else { return Ok(None) };
        Ok(Some(a.elapsed_ms(b).map_err(driver)? as f64 * 1e-3))
    }

    /// The side stream waits for an event recorded on the main one; in a
    /// capture, the wait brings the side stream into it.
    fn fork(&self) -> Result<(), GpuError> {
        crate::fault::check("fork")?;
        self.fork_event.record(&self.stream).map_err(driver)?;
        self.side.wait(&self.fork_event).map_err(driver)?;
        self.forks.fork();
        Ok(())
    }

    /// The main stream waits for an event recorded on the side one; in a
    /// capture, the wait joins the side stream back.
    fn join(&self) -> Result<(), GpuError> {
        crate::fault::check("join")?;
        self.forks.join();
        self.join_event.record(&self.side).map_err(driver)?;
        self.stream.wait(&self.join_event).map_err(driver)
    }

    fn sync(&self) -> Result<(), GpuError> {
        crate::fault::check("sync")?;
        self.not_capturing("a wait")?;
        self.stream.synchronize().map_err(driver)?;
        self.side.synchronize().map_err(driver)
    }

    /// Stream capture in thread-local mode, instantiated and uploaded: the
    /// capture forbids nothing on other threads.
    fn capture(&self, record: impl FnOnce() -> Result<(), GpuError>) -> Result<CudaGraph, GpuError> {
        crate::fault::check("capture")?;
        if self.timing.load(Ordering::Acquire) {
            return self.capture_timed(record);
        }
        let forks = self.forks.open();
        let open = OpenCapture::begin(self)?;
        let recorded = record();
        let functions = core::mem::take(&mut *self.recording.lock().unwrap());
        // ours first: CUDA's own error for a fork not joined says less
        let joined = self.forks.check_capture(forks);
        let graph = open.end();
        // the recording's error first: it is why the capture broke, if it did
        recorded?;
        joined?;
        let graph = graph?;
        if graph.0.is_null() {
            return Err(GpuError::Capture("the capture recorded nothing".into()));
        }
        self.ctx.bind_to_thread().map_err(driver)?;
        // SAFETY: a valid graph from end_capture; the executable graph is
        // independent of it.
        let exec = unsafe { result::graph::instantiate(graph.0, sys::CUgraphInstantiate_flags(0)) }.map_err(driver)?;
        drop(graph);
        let graph = CudaGraph { exec, timed: Vec::new(), _functions: functions, ctx: self.ctx.clone() };
        // the first replay then pays no setup
        // SAFETY: the executable graph and the stream are alive.
        unsafe { result::graph::upload(graph.exec, self.stream.cu_stream()) }.map_err(driver)?;
        Ok(graph)
    }

    fn replay(&self, graph: &CudaGraph) -> Result<(), GpuError> {
        crate::fault::check("replay")?;
        self.not_capturing("a replay")?;
        assert!(Arc::ptr_eq(&graph.ctx, &self.ctx), "a graph replays on the context it was captured on");
        if graph.exec.is_null() {
            let mut timer = self.timer();
            return graph.timed.iter().try_for_each(|launch| self.run_timed(&mut timer, launch));
        }
        self.ctx.bind_to_thread().map_err(driver)?;
        // SAFETY: the executable graph is alive; its blocks are the caller's
        // to keep alive (the capture's contract).
        unsafe { result::graph::launch(graph.exec, self.stream.cu_stream()) }.map_err(driver)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HEADER;

    /// A failed L2 size query opens the device with no size and a warning.
    #[test]
    fn a_failed_l2_query_gives_no_size_and_a_warning() {
        assert_eq!(l2_size(0, Ok(75_497_472)), (75_497_472, Vec::new()));
        let (bytes, warnings) = l2_size(1, Err(GpuError::Driver("CUDA_ERROR_INVALID_VALUE".into())));
        assert_eq!(bytes, 0);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].starts_with("CUDA device 1: the L2 cache size query failed") && warnings[0].contains("CUDA_ERROR_INVALID_VALUE"), "{warnings:?}");
        let dev = CudaDevice::new(0).unwrap();
        assert!(dev.l2_cache_bytes() > 0 && dev.open_warnings().is_empty(), "{:?}", dev.open_warnings());
    }

    /// A cached entry whose binary the driver refuses (not a cubin at all,
    /// its length and checksum right) is compiled again and written over.
    #[test]
    fn a_cached_binary_the_driver_refuses_is_compiled_again() {
        let dir = std::env::temp_dir().join(format!("arael-cuda-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let disk = DiskCache::at(dir.clone());
        let dev = CudaDevice::new(0).unwrap();
        let source = format!("{}\n{HEADER}\nKERNEL void k(GLOBAL float* x) {{ x[0] = 1.0f; }}", dev.arch.defines());
        let key = dev.cache_key(&dev.compile_options(), &source).unwrap();
        disk.store(key.as_bytes(), b"not a cubin");
        assert_eq!(disk.load(key.as_bytes()).as_deref(), Some(&b"not a cubin"[..]));
        let module = dev.module_in("k", &source, Some(&disk)).unwrap();
        module.load_function("k").unwrap();
        let cubin = disk.load(key.as_bytes()).expect("the entry written over");
        assert_ne!(cubin, b"not a cubin");
        // which a device without it in memory loads
        CudaDevice::new(0).unwrap().load(cubin).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
