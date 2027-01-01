# arael Python solver types, shared by every generated module: the
# enums, the configuration, the options, the result and its reports,
# and AraelError. The ctypes structures mirror the C ABI, so their field
# order must not change. A generated module instantiates the
# per-precision ones at its root's precision with lm_types().

import ctypes
import enum
import warnings


class AraelError(Exception):
    """A failed solve (status < 0), a caught Rust panic (status -2),
    or a failed covariance query. After a caught panic the model's
    parameters are unchanged and a session in use was invalidated;
    validate() reports the underlying mistake as text.

    Attributes:
        status: the status code.
        message: the last_error text.
        partial: the best accepted LmResult, for a solve that got past
            its first assembly; None otherwise.
        failure: a SolveFailure, the structured cause of a solver
            failure (status -1); None otherwise.
    """

    def __init__(self, status, message, partial=None, failure=None):
        super().__init__("%s (status %d)" % (message, status))
        self.status = int(status)
        self.message = message
        self.partial = partial
        self.failure = failure


class LmStatus(enum.IntEnum):
    """Why a solve stopped (matches the Rust LmStatus mapping)."""
    CONVERGED = 0
    COST_THRESHOLD = 1
    MAX_ITERATIONS = 2
    GRADIENT_TOLERANCE = 3
    PARAMETER_TOLERANCE = 4
    PREDICTED_REDUCTION = 5
    LAMBDA_CEILING = 6
    DRIVER_TERMINATED = 7
    OBSERVER_TERMINATED = 8
    TIME_LIMIT = 9
    RETRY_BUDGET_EXHAUSTED = 10
    ABORTED = 11
    OTHER = 12  # a status newer than this interface; the report names it
    SOLVER_FAILED = -1
    PANICKED = -2

    def is_success(self):
        """Did the solve reach a minimum, as opposed to running out
        of something? (Rust's LmStatus::is_success.)"""
        return self in (LmStatus.CONVERGED, LmStatus.COST_THRESHOLD,
                        LmStatus.GRADIENT_TOLERANCE,
                        LmStatus.PARAMETER_TOLERANCE,
                        LmStatus.PREDICTED_REDUCTION,
                        LmStatus.DRIVER_TERMINATED,
                        LmStatus.OBSERVER_TERMINATED)

    def as_str(self):
        """Rust's LmStatus::as_str (plus the two skin-only codes)."""
        return _STATUS_STR[self]


_STATUS_STR = {
    LmStatus.CONVERGED: "converged",
    LmStatus.COST_THRESHOLD: "cost threshold reached",
    LmStatus.MAX_ITERATIONS: "hit max_iters",
    LmStatus.GRADIENT_TOLERANCE: "gradient flat",
    LmStatus.PARAMETER_TOLERANCE: "step negligible",
    LmStatus.PREDICTED_REDUCTION: "predicted gain negligible",
    LmStatus.LAMBDA_CEILING: "damping exhausted",
    LmStatus.DRIVER_TERMINATED: "driver stopped it",
    LmStatus.OBSERVER_TERMINATED: "observer stopped it",
    LmStatus.TIME_LIMIT: "out of time",
    LmStatus.RETRY_BUDGET_EXHAUSTED: "retry budget exhausted",
    LmStatus.ABORTED: "aborted",
    LmStatus.OTHER: "other (a status newer than this interface)",
    LmStatus.SOLVER_FAILED: "solver failed",
    LmStatus.PANICKED: "panicked",
}


class LmPreset(enum.IntEnum):
    """The base preset a config starts from; it also supplies the one
    Rust field the struct does not expose, the lambda driver.
    ILL_CONDITIONED selects the Nielsen driver (its other fields match
    CONSERVATIVE); DEFAULTS and CONSERVATIVE are the same config."""
    DEFAULTS = 0
    CONSERVATIVE = 1
    WELL_CONDITIONED = 2
    ILL_CONDITIONED = 3


class CovMode(enum.IntEnum):
    PER_QUERY = 0
    ALL_MARGINALS = 1
    TRI_DIAGONAL = 2
    OTHER = 3  # a value newer than this interface


class CovOrdering(enum.IntEnum):
    """Elimination ordering for a covariance assembly. It decides what the
    covariance costs, never what it is.

    AUTO prices minimum degree against nested dissection over the model's
    block graph and keeps the cheaper factor. NESTED_DISSECTION is what a
    trajectory that revisits wants -- a loop closure, a figure-8 crossing --
    where poses far apart in the ordering are coupled."""
    AUTO = 0
    AMD = 1
    NESTED_DISSECTION = 2
    NATURAL = 3
    OTHER = 4  # a value newer than this interface


class LogLevel(enum.IntEnum):
    """Severity threshold for arael's diagnostics (matches the Rust
    log::Level): a level admits everything at or below itself."""
    OFF = 0
    ERROR = 1
    WARN = 2
    INFO = 3


# The C log sink: the user pointer, the message's level and the message.
log_sink_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32,
                               ctypes.c_char_p)


class ReducedOrdering(enum.IntEnum):
    """How the reduced system was ordered (matches the Rust enum)."""
    NATURAL_BANDED = 0
    NATURAL_DENSE = 1
    AMD = 2
    ND = 3
    NATURAL = 4
    OTHER = 5  # a value newer than this interface


class SchurPolicy(enum.IntEnum):
    """Whether and when the sparse backend marginalizes (matches the
    Rust enum). AUTO prices the reduction; its tuning lives on
    SparseOptions."""
    AUTO = 0
    FORCE = 1
    NEVER = 2


class SolveOrdering(enum.IntEnum):
    """Elimination ordering of the factorized system (arael's
    SolveOrdering)."""
    AUTO = 0
    AMD = 1
    MARGINALIZE_FIRST = 2
    NATURAL = 3
    NESTED_DISSECTION = 4
    OTHER = 5  # a value newer than this interface


class SolveFailureKind(enum.IntEnum):
    """What broke a solve (Rust's SolveFailureKind with its Setup
    payload flattened in), as AraelError.failure.kind.

    NONE: no structured failure stored.
    BAND_OVERFLOW: a Hessian element fell outside the declared band.
    UNCONSTRAINED_PARAMETER: a parameter no constraint touches.
    SYMBOLIC_FACTORIZATION: the symbolic Cholesky factorization failed.
    COUPLED_MARGINALIZATION: two blocks selected for marginalization are
        coupled by a constraint.
    MARGINALIZE_MISSING_DIAGONAL: a block selected for marginalization
        has no diagonal tile.
    BAD_MARGINALIZE_SET: the marginalization set is not a valid
        whole-block set.
    ITERATIVE_SCHUR_WITHOUT_REDUCTION: an iterative Schur route was asked
        for but nothing was marginalized.
    SOLVER_UNAVAILABLE: the requested solver is not available: not
        compiled in (a GPU runtime among them), or not for this scalar
        (f64 on Metal).
    DEGENERATE_DIAGONAL: a parameter's Gauss-Newton diagonal went bad.
    DEVICE: a GPU operation failed, in the setup or a step of the
        solve; the error's message holds the operation and the
        runtime's message.
    NAN_COST: the cost was NaN with every Gauss-Newton diagonal entry
        good: a residual or its loss evaluated to NaN. SolveFailure.lowest
        holds the lowest cost before it.
    COST_JUMP: after an accepted step the cost jumped (infinite, or far
        above the lowest so far): the cost is not continuous there.
        SolveFailure.lowest and .cost hold the two costs.
    NON_FINITE_LAMBDA means the damping was NaN or infinite. The
        message names the source and value.
    OTHER: a kind newer than this interface; the error's message
        describes it.
    """
    NONE = 0
    BAND_OVERFLOW = 1
    UNCONSTRAINED_PARAMETER = 2
    SYMBOLIC_FACTORIZATION = 3
    COUPLED_MARGINALIZATION = 4
    MARGINALIZE_MISSING_DIAGONAL = 5
    BAD_MARGINALIZE_SET = 6
    ITERATIVE_SCHUR_WITHOUT_REDUCTION = 7
    SOLVER_UNAVAILABLE = 8
    DEGENERATE_DIAGONAL = 9
    DEVICE = 10
    NAN_COST = 11
    COST_JUMP = 12
    OTHER = 13
    NON_FINITE_LAMBDA = 14


class DiagonalFault(enum.IntEnum):
    """How a Gauss-Newton diagonal entry was bad
    (DEGENERATE_DIAGONAL): NaN or negative mean a poisoned assembly,
    zero means no constraint curvature reaches the parameter at this
    iterate."""
    NONE = -1
    NAN = 0
    NEGATIVE = 1
    ZERO = 2


class SolveFailure(ctypes.Structure):
    """The structured failure behind AraelError.failure: the kind and
    the indices a caller can act on (-1 where not applicable). param
    is the scalar parameter index (UNCONSTRAINED_PARAMETER,
    DEGENERATE_DIAGONAL); row/col the element (BAND_OVERFLOW) or
    block (COUPLED_MARGINALIZATION) position; kd the declared
    half-bandwidth; block the marginalization block index; reduced
    whether the failed symbolic factorization was of the reduced
    system; lowest the lowest cost before a NAN_COST or a COST_JUMP and
    cost the cost a COST_JUMP jumped to (NaN where not applicable)."""
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("fault", ctypes.c_int32),
        ("param", ctypes.c_int64),
        ("row", ctypes.c_int64),
        ("col", ctypes.c_int64),
        ("kd", ctypes.c_int64),
        ("block", ctypes.c_int64),
        ("reduced", ctypes.c_bool),
        ("lowest", ctypes.c_double),
        ("cost", ctypes.c_double),
    ]


class SchurGrouping(enum.IntEnum):
    """Pairing of kept blocks in a direct Schur solve."""
    OFF = 0
    AUTO = 1


class SchurGroupingStatus(enum.IntEnum):
    """Outcome of the grouping check, including the first rejection reason."""
    OFF = 0
    GROUPED = 1
    NO_REDUCTION = 2
    AUTOMATIC_POLICY = 3
    ITERATIVE = 4
    EXPLICIT_ORDERING = 5
    TOO_FEW_KEPT = 6
    NO_CANDIDATES = 7
    SHARED_BLOCK = 8
    INVALID_ENDPOINT = 9
    WIDTH_LIMIT = 10
    CACHE = 11
    DEVICE_LIMIT = 12
    EXTRA_EDGE = 13
    MISSING_EDGE = 14
    DIFFERENT_NEIGHBORS = 15
    NO_NEIGHBORS = 16
    INDEX_OVERFLOW = 17
    INVALID_STRUCTURE = 18
    DECLINED = 19
    OTHER = 20  # a value newer than this interface


class SchurMethod(enum.IntEnum):
    """How the reduced Schur system is solved (arael's SchurMethod).
    The iterative routes need a reduction: pair them with
    SchurPolicy.FORCE, or a solve without one fails.

    FACTORIZE: Cholesky factorization.
    ITERATIVE: preconditioned conjugate gradients on the formed reduced
        system; runs on a GPU.
    ITERATIVE_IMPLICIT: the same conjugate gradients without forming the
        reduced system; on the host only.
    """
    FACTORIZE = 0
    ITERATIVE = 1
    ITERATIVE_IMPLICIT = 2


class EnvelopeMode(enum.IntEnum):
    """How the reduced Schur system is factored (matches the Rust
    enum): in block form under its envelope, or by the general sparse
    Cholesky. The envelope route uses less memory on suitable systems;
    AUTO prices it per problem."""
    AUTO = 0
    ALWAYS = 1
    NEVER = 2


def _enum_property(field, enum_cls):
    """Property mapping a raw u32 field to an enum. The setter
    validates: a value outside the enum raises ValueError."""

    def get(self):
        return enum_cls(getattr(self, field))

    def set(self, value):
        setattr(self, field, int(enum_cls(value)))

    return property(get, set)


class BlockSupernodalMode(enum.IntEnum):
    """When the block supernodal Cholesky factorizes instead of faer's
    scalar one (matches the Rust enum), in the seats the scalar route
    otherwise holds: the whole Hessian, and a reduced Schur system the
    envelope route declined. AUTO takes it wherever the model has block
    structure, at any thread count."""
    AUTO = 0
    ALWAYS = 1
    NEVER = 2


class GpuBackend(enum.IntEnum):
    """The GPU runtime of SparseOptions.gpu.

    NONE: no GPU; the solve runs on the host.
    CUDA: CUDA, on an NVIDIA GPU.
    HIP: HIP, on an AMD GPU.
    CPU: the CPU device: the GPU kernels run on the host, for tests
        without a GPU.
    METAL: Metal, on Apple silicon, which has no f64.
    OTHER: a value newer than this interface.
    """
    NONE = 0
    CUDA = 1
    HIP = 2
    CPU = 3
    METAL = 4
    OTHER = 5

    @property
    def has_f64(self):
        """Whether the runtime's GPUs compute in f64: every runtime but
        Metal. Without f64 an f64 solve that factorizes needs
        mixed_precision, and gpu_wide F64 fails the solve."""
        return self != GpuBackend.METAL


class GpuWide(enum.IntEnum):
    """The GPU's wide scalar (SparseOptions.gpu_wide): what the GPU
    computes in where the host computes in f64, such as an f64 model's
    values, the norms and the refinement's residual.

    F64: f64.
    DF32: two f32 whose sum is the value, about 48 bits of significand,
        in f32 arithmetic only. For GPUs whose f64 arithmetic is slow.
    DEFAULT: the GPU's default: DF32 on Metal, else F64.
    OTHER: a value newer than this interface.
    """
    F64 = 0
    DF32 = 1
    DEFAULT = 2
    OTHER = 3


class GpuStaging(enum.IntEnum):
    """Where the GPU assembly writes the model's data before copying it
    to the GPU (SparseOptions.gpu_staging).

    PINNED: pinned host memory, whose copies run while the host goes on.
    PAGEABLE: ordinary host memory, which the runtime copies itself. For
        a platform where copies from pinned memory are slow.
    """
    PINNED = 0
    PAGEABLE = 1


class SparseOptions(ctypes.Structure):
    """The sparse backend's options (arael's SparseFaerOptions). A model
    module's SparseOptions() holds the Rust defaults; edit fields and
    pass it to solve_sparse. An enum field rejects a value outside its
    enum with ValueError.

    Attributes:
        schur: SchurPolicy, whether and when to marginalize.
        schur_grouping: SchurGrouping, pairing of compatible kept blocks
            with forced Schur and automatic ordering. Off by default.
        schur_grouping_max_width: maximum combined live width, eight by default.
        schur_grouping_l2_factor: GPU L2 threshold multiplier, 1.0 by default.
            Zero skips just the cache check.
        schur_short_sums: sum the reduced system of an f32 reduction on
            the host in short runs, so that rounding does not leave it
            not positive definite. On by default; off is a little
            faster, for small well-conditioned solves.
        ordering: SolveOrdering, the elimination ordering of the
            factorized system.
        envelope: EnvelopeMode, whether the reduced system is factored
            under its envelope.
        envelope_panel_width: the envelope's panel width; 0 picks it.
        supernodal: factorize supernodally, in dense panels.
        narrow_band: factor a banded whole system in block form under
            its band.
        flop_margin: SchurPolicy.AUTO tuning: the factor by which the
            reduction must beat the whole system in flops to be taken.
        obvious_flop_ratio: SchurPolicy.AUTO tuning: below this cheap
            ratio the reduction is taken without the exact pricing.
        schur_solve: SchurMethod, how the reduced system is solved.
        cg_tol: the conjugate-gradient tolerance of the iterative
            routes.
        cg_max_iters: the conjugate-gradient iteration cap;
            0 = unlimited.
        cg_restart_every: the conjugate-gradient restart interval;
            0 = never.
        block_supernodal: BlockSupernodalMode, when the block
            supernodal Cholesky factorizes.
        block_supernodal_batch: that route's update-batching acceptance
            ratio; 0 disables batching.
        block_supernodal_memory_lean: memory-lean amalgamation on that
            route: a smaller factor, at some cost in speed.
        mixed_precision: factor in f32 on that route and refine each
            damped solve against the matrix (arael's MixedPrecision).
            On a GPU it also sets the precision of the system the GPU
            solves (docs/SOLVERS.md#precision). Off by default.
        max_refinements: refinement steps at most per damped solve,
            under mixed_precision.
        refine_tol: the relative residual at which refinement stops,
            under mixed_precision.
        gpu: GpuBackend, the GPU runtime to solve on; NONE, the
            default, solves on the host. The cdylib must be built with
            that runtime's feature, or the solve fails with
            SolveFailureKind.SOLVER_UNAVAILABLE.
        gpu_index: the GPU of that runtime, as the runtime numbers
            them; 0 by default.
        gpu_assembly: assemble on the GPU too and keep the LM
            (Levenberg-Marquardt) loop there, when the model has a
            device form; LmResult.gpu says whether it did. On by
            default; off, the host assembles.
        gpu_wide: GpuWide, the GPU's wide scalar; DEFAULT by default.
        gpu_staging: GpuStaging, where the GPU assembly writes the
            model's data; PINNED by default.
        gpu_memory_limit: the most bytes of its memory the GPU holds for
            the solves, in use or free; 0, the default, for no limit. A
            solve that would pass it eliminates the variables in batches,
            in less memory and more time.
    """
    _fields_ = [
        ("_schur", ctypes.c_uint32),
        ("_ordering", ctypes.c_uint32),
        ("_envelope", ctypes.c_uint32),
        ("envelope_panel_width", ctypes.c_uint32),
        ("supernodal", ctypes.c_bool),
        ("narrow_band", ctypes.c_bool),
        ("flop_margin", ctypes.c_double),
        ("obvious_flop_ratio", ctypes.c_double),
        ("cg_tol", ctypes.c_double),
        ("_schur_solve", ctypes.c_uint32),
        ("cg_max_iters", ctypes.c_uint32),
        ("cg_restart_every", ctypes.c_uint32),
        ("_block_supernodal", ctypes.c_uint32),
        ("block_supernodal_batch", ctypes.c_double),
        ("block_supernodal_memory_lean", ctypes.c_bool),
        ("mixed_precision", ctypes.c_bool),
        ("max_refinements", ctypes.c_uint32),
        ("refine_tol", ctypes.c_double),
        ("_gpu", ctypes.c_uint32),
        ("gpu_index", ctypes.c_uint32),
        ("gpu_assembly", ctypes.c_bool),
        ("_gpu_wide", ctypes.c_uint32),
        ("_gpu_staging", ctypes.c_uint32),
        ("gpu_memory_limit", ctypes.c_uint64),
        ("_schur_grouping", ctypes.c_uint32),
        ("schur_grouping_max_width", ctypes.c_uint32),
        ("schur_grouping_l2_factor", ctypes.c_double),
        ("schur_short_sums", ctypes.c_bool),
    ]

    schur = _enum_property("_schur", SchurPolicy)
    ordering = _enum_property("_ordering", SolveOrdering)
    envelope = _enum_property("_envelope", EnvelopeMode)
    schur_solve = _enum_property("_schur_solve", SchurMethod)
    schur_grouping = _enum_property("_schur_grouping", SchurGrouping)
    block_supernodal = _enum_property("_block_supernodal", BlockSupernodalMode)
    gpu = _enum_property("_gpu", GpuBackend)
    gpu_wide = _enum_property("_gpu_wide", GpuWide)
    gpu_staging = _enum_property("_gpu_staging", GpuStaging)


class _OptDouble(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", ctypes.c_double)]


class _OptU32(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", ctypes.c_uint32)]


class _OptI32(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", ctypes.c_int32)]


class _CandidateFlops(ctypes.Structure):
    _fields_ = [("amd", ctypes.c_double), ("nd", ctypes.c_double)]


class _OptCandidateFlops(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", _CandidateFlops)]


class _RouteFlops(ctypes.Structure):
    _fields_ = [("reduced", ctypes.c_double), ("full", ctypes.c_double)]


class _OptRouteFlops(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", _RouteFlops)]


def _plan_opt(field, shape):
    """Read-only property mapping an {has, v} field to a value or None."""

    def get(self):
        c = getattr(self, field)
        return shape(c.v) if c.has else None

    return property(get)


class SchurPlan(ctypes.Structure):
    """What the sparse backend decided (mirror of the Rust SchurPlan),
    read with LmResult.plan. Optional statistics read as None when
    absent.

    Attributes:
        reduced: whether the Schur reduction ran; False means the whole
            system was factorized.
        eliminated_blocks: the parameter blocks marginalized.
        eliminated_params: the parameters marginalized.
        kept_params: the parameters left in the reduced system.
        grouped_pairs: pairs of kept blocks combined for the reduction.
        grouping_status: SchurGroupingStatus, the outcome or reason for skipping.
        grouping_candidates: distinct live candidate pairs.
        grouping_width: widest proposal, zero without a complete matching.
        fill_ratio: fill(L_S) / fill(L_H), when the exact route
            comparison ran.
        route_flops: (reduced, full) flops per iteration down the two
            routes, when the exact comparison ran.
        cg_iterations: conjugate-gradient iterations, when the reduced
            system was solved iteratively.
        flop_ratio: the cheap statistic the AUTO policy screens with.
        ordering: ReducedOrdering, how the reduced system was ordered.
        kept_bandwidth: the reduced system's half-bandwidth in scalars;
            0 without a reduction.
        envelope: the system was factored in block form under its
            envelope.
        block_supernodal: the block supernodal Cholesky factorized it,
            rather than faer's scalar one.
        f32_factor: the factor was f32: an f32 solve's, or one under
            mixed_precision.
        refinements: refinement steps summed over the solve, under
            mixed_precision.
        refinement_shortfalls: damped solves that ended above the
            refinement tolerance, under mixed_precision.
    """
    _fields_ = [
        ("reduced", ctypes.c_bool),
        ("eliminated_blocks", ctypes.c_uint32),
        ("eliminated_params", ctypes.c_uint32),
        ("kept_params", ctypes.c_uint32),
        ("_fill_ratio", _OptDouble),
        ("_route_flops", _OptRouteFlops),
        ("_cg_iterations", _OptU32),
        ("_flop_ratio", _OptDouble),
        ("_ordering", _OptI32),
        ("kept_bandwidth", ctypes.c_uint32),
        ("envelope", ctypes.c_bool),
        ("block_supernodal", ctypes.c_bool),
        ("f32_factor", ctypes.c_bool),
        ("_refinements", _OptU32),
        ("_refinement_shortfalls", _OptU32),
        ("grouped_pairs", ctypes.c_uint32),
        ("_grouping_status", ctypes.c_uint32),
        ("grouping_candidates", ctypes.c_uint32),
        ("grouping_width", ctypes.c_uint32),
    ]

    grouping_status = _enum_property("_grouping_status", SchurGroupingStatus)
    fill_ratio = _plan_opt("_fill_ratio", float)
    route_flops = _plan_opt("_route_flops", lambda v: (v.reduced, v.full))
    cg_iterations = _plan_opt("_cg_iterations", int)
    flop_ratio = _plan_opt("_flop_ratio", float)
    ordering = _plan_opt("_ordering", ReducedOrdering)
    refinements = _plan_opt("_refinements", int)
    refinement_shortfalls = _plan_opt("_refinement_shortfalls", int)


class GpuSolve(enum.IntEnum):
    """How the GPU solved the system, the reduced one or the whole one
    (GpuReport.solve).

    NONE: not at all; the solve did not use the GPU.
    FACTOR: the block supernodal Cholesky, with an f64 factor.
    FACTOR_F32: the block supernodal Cholesky, with an f32 factor: an
        f32 solve, or mixed_precision.
    CONJUGATE_GRADIENTS: preconditioned conjugate gradients on the
        reduced system (SchurMethod.ITERATIVE).
    OTHER: a value newer than this interface.
    """
    NONE = 0
    FACTOR = 1
    FACTOR_F32 = 2
    CONJUGATE_GRADIENTS = 3
    OTHER = 4


class GpuElimination(enum.IntEnum):
    """How a GPU eliminated the variables of a Schur solve
    (GpuReport.elimination). The solver takes the first of these that the
    GPU has the memory for (SparseOptions.gpu_memory_limit); each takes
    less memory and more time than the one before.

    NONE: no variables were eliminated, or the solve did not use the GPU.
    AT_ONCE: all of them at once.
    BATCHES: in batches, one after another.
    HESSIAN_BATCHES: in batches, and the Hessian's tiles between the
        eliminated and the kept variables are formed for one batch at a
        time, again in each attempt. Only where the GPU assembles
        (GpuWork.LOOP).
    OTHER: a value newer than this interface.
    """
    NONE = 0
    AT_ONCE = 1
    BATCHES = 2
    HESSIAN_BATCHES = 3
    OTHER = 4


class GpuWork(enum.IntEnum):
    """How much of a solve ran on its GPU (GpuReport.work).

    UNUSED: nothing. The solve took a route that runs on the host (the
        envelope or narrow band factorization, faer's scalar Cholesky,
        SchurMethod.ITERATIVE_IMPLICIT) and logged a warning naming it.
    SOLVES: the damped solves. The host assembled (GpuReport.host_assembly
        says why) and uploaded the Hessian's values for each.
    LOOP: the assembly, the damped solves and the LM loop.
    OTHER: a value newer than this interface.
    """
    UNUSED = 0
    SOLVES = 1
    LOOP = 2
    OTHER = 3


class HostAssembly(enum.IntEnum):
    """Why a GPU solve assembled on the host (GpuReport.host_assembly).

    NONE: it did not: the GPU assembled, or was not used.
    ASKED: SparseOptions.gpu_assembly was off.
    NO_DEVICE_FORM: the model has no device form (GPU assembly
        kernels); GpuReport.no_device_form says why.
    NO_F64: an f64 model on a GPU without f64 (Metal).
    OTHER: a value newer than this interface.
    """
    NONE = 0
    ASKED = 1
    NO_DEVICE_FORM = 2
    NO_F64 = 3
    OTHER = 4


class GpuReportRaw(ctypes.Structure):
    """The C layout of a GpuReport, its strings pointing into the result."""
    _fields_ = [
        ("backend", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("target", ctypes.c_char_p),
        ("integrated", ctypes.c_bool),
        ("wide", ctypes.c_uint32),
        ("solve", ctypes.c_uint32),
        ("elimination", ctypes.c_uint32),
        ("f32_system", ctypes.c_bool),
        ("work", ctypes.c_uint32),
        ("host_assembly", ctypes.c_uint32),
        ("no_device_form", ctypes.c_char_p),
        ("reserved_bytes", ctypes.c_uint64),
        ("buffers_created", ctypes.c_uint64),
        ("peak_bytes", ctypes.c_uint64),
    ]


class GpuReport:
    """What a solve did on the GPU it was given, read with LmResult.gpu.

    Attributes:
        backend: GpuBackend, the runtime, as SparseOptions.gpu.
        index: the device, as SparseOptions.gpu_index.
        name: the device's name, as its driver reports it; empty when
            work is UNUSED.
        target: what the kernels were compiled for (sm_89, gfx1036);
            empty when work is UNUSED.
        integrated: whether the GPU shares the host's memory: an
            integrated GPU, or the CPU device. False when work is
            UNUSED.
        wide: GpuWide, the wide scalar: F64 or DF32.
        solve: GpuSolve, how the GPU solved the system.
        elimination: GpuElimination, how the GPU eliminated the variables
            of a Schur solve: at once, or in batches where its memory was
            short.
        f32_system: whether the system the GPU formed and solved is
            f32; otherwise it is in the wide scalar
            (docs/SOLVERS.md#precision).
        work: GpuWork, how much of the solve ran on the GPU.
        host_assembly: HostAssembly, why the host assembled when work
            is SOLVES; NONE otherwise.
        no_device_form: why the model has no device form, when
            host_assembly is NO_DEVICE_FORM; empty otherwise.
        reserved_bytes: the GPU memory its state holds after the solve,
            in use or free, in bytes.
        buffers_created: the GPU buffers its state has allocated over
            its life; unchanged across a solve that allocated nothing.
        peak_bytes: peak live bytes in the shared device pool, including
            buffers already held when the solve began.
    """

    __slots__ = ("backend", "index", "name", "target", "integrated", "wide",
                 "solve", "elimination", "f32_system", "work", "host_assembly",
                 "no_device_form", "reserved_bytes", "buffers_created",
                 "peak_bytes")

    def __init__(self, raw):
        self.backend = GpuBackend(raw.backend)
        self.index = raw.index
        self.name = (raw.name or b"").decode()
        self.target = (raw.target or b"").decode()
        self.integrated = raw.integrated
        self.wide = GpuWide(raw.wide)
        self.solve = GpuSolve(raw.solve)
        self.elimination = GpuElimination(raw.elimination)
        self.f32_system = raw.f32_system
        self.work = GpuWork(raw.work)
        self.host_assembly = HostAssembly(raw.host_assembly)
        self.no_device_form = (raw.no_device_form or b"").decode()
        self.reserved_bytes = raw.reserved_bytes
        self.buffers_created = raw.buffers_created
        self.peak_bytes = raw.peak_bytes

    def __repr__(self):
        return "GpuReport(" + ", ".join(
            "%s=%r" % (k, getattr(self, k)) for k in self.__slots__) + ")"


class GpuInfoRaw(ctypes.Structure):
    """The C layout of a GpuInfo."""
    _fields_ = [
        ("backend", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("integrated", ctypes.c_bool),
        ("name", ctypes.c_char * 128),
    ]


class GpuInfo:
    """A GPU of the machine, as a model module's available_gpus() and
    detect_gpu() give it. str() gives the form the log uses:
    "hip:0 AMD Radeon Graphics (integrated)".

    Attributes:
        backend: GpuBackend, the runtime.
        index: the device, as the runtime numbers them
            (SparseOptions.gpu_index).
        name: the device's name, as its driver reports it.
        integrated: whether it shares the host's memory: an integrated
            GPU.
    """

    __slots__ = ("backend", "index", "name", "integrated")

    def __init__(self, raw):
        self.backend = GpuBackend(raw.backend)
        self.index = raw.index
        self.name = raw.name.decode()
        self.integrated = raw.integrated

    def __str__(self):
        return "%s:%d %s%s" % (self.backend.name.lower(), self.index, self.name,
                               " (integrated)" if self.integrated else "")

    def __repr__(self):
        return "GpuInfo(" + ", ".join(
            "%s=%r" % (k, getattr(self, k)) for k in self.__slots__) + ")"


class FormTiming(ctypes.Structure):
    """One form's share of a sweep phase, summed over its calls (mirror
    of the Rust FormTiming). Seconds."""
    _fields_ = [
        ("calls", ctypes.c_uint32),
        ("region", ctypes.c_double),
        ("task_sum", ctypes.c_double),
        ("task_max", ctypes.c_double),
        ("task_min", ctypes.c_double),
    ]


class PhaseTiming(ctypes.Structure):
    """A sweep phase's clocks: the dispatched calls (`par`) and the ones
    run on the calling thread (`seq`)."""
    _fields_ = [("par", FormTiming), ("seq", FormTiming)]


class ParTiming(ctypes.Structure):
    """Where the sweeps' time went (mirror of the Rust ParTiming); all
    zero unless the solve gathered timing, and `on` says which."""
    _fields_ = [
        ("on", ctypes.c_bool),
        ("bind", ctypes.c_double),
        ("assembly_update", ctypes.c_double),
        ("assembly_zero", ctypes.c_double),
        ("assembly", PhaseTiming),
        ("gather_grad", ctypes.c_double),
        ("assembly_zero_vals", ctypes.c_double),
        ("scatter", ctypes.c_double),
        ("cost_update", ctypes.c_double),
        ("cost", PhaseTiming),
    ]


class StoreFootprint(ctypes.Structure):
    """What one store holds (mirror of the Rust StoreFootprint)."""
    _fields_ = [
        ("self_blocks", ctypes.c_uint64),
        ("cross_blocks", ctypes.c_uint64),
        ("coo_entries", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class PhaseChoice(ctypes.Structure):
    """What one phase's sweeps did over a solve: whether it was
    dispatched over the stores, and how many calls there were."""
    _fields_ = [("threaded", ctypes.c_bool), ("calls", ctypes.c_uint32)]


class SweepReport(ctypes.Structure):
    """What the sweeps did (mirror of the Rust SweepReport). `held` is
    the store count; LmResult.threads_held lists the footprints."""
    _fields_ = [
        ("threads", ctypes.c_uint32),
        ("assembly", PhaseChoice),
        ("cost", PhaseChoice),
        ("timing", ParTiming),
        ("whole", StoreFootprint),
        ("held", ctypes.c_uint32),
    ]


class _OptSweepReport(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", SweepReport)]


class ThreadReport(ctypes.Structure):
    """What a solve's threads did (mirror of the Rust ThreadReport): the
    counts the two halves were given, whether the sweeps fell back to
    one thread, and `sweeps`, None when the model has no threaded sweep
    path."""
    _fields_ = [
        ("sweeps_asked", ctypes.c_uint32),
        ("linear", ctypes.c_uint32),
        ("fell_back", ctypes.c_bool),
        ("_sweeps", _OptSweepReport),
    ]

    sweeps = _plan_opt("_sweeps", lambda v: v)


class AraelVersion(ctypes.Structure):
    """The arael version a shim was built with (mirror of the Rust
    Version): the three numbers and `pre`, the tag after the dash
    ("dev" in 0.9.0-dev, empty for a release). str() gives the
    Cargo.toml form."""
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("patch", ctypes.c_uint32),
        ("_pre", ctypes.c_char_p),
    ]

    @property
    def pre(self):
        return (self._pre or b"").decode()

    def __str__(self):
        s = "%d.%d.%d" % (self.major, self.minor, self.patch)
        return s + "-" + self.pre if self.pre else s


class CovPlan(ctypes.Structure):
    """What a covariance assembly decided (mirror of the Rust CovPlan):
    the `ordering` it kept, what the candidates priced at, how many
    symbolic analyses it built, and whether the block supernodal route
    ran. `candidate_flops` is an (amd, nd) pair, or None when the
    ordering was named outright."""
    _fields_ = [
        ("_ordering", ctypes.c_uint32),
        ("_candidate_flops", _OptCandidateFlops),
        ("symbolics_built", ctypes.c_uint32),
        ("block_route", ctypes.c_bool),
    ]

    candidate_flops = _plan_opt("_candidate_flops", lambda v: (v.amd, v.nd))

    @property
    def ordering(self):
        return CovOrdering(self._ordering)


class SetupTiming(ctypes.Structure):
    """Where a solve's one-time setup went: the parts of
    LmTiming.analysis the sparse backend times, in seconds. A part a
    route does not have is zero; the parts add up to at most the
    analysis.

    Attributes:
        blocks: finding the model's blocks and the ones to marginalize.
        structure: the Hessian's block pattern, the blocks' positions in
            it and, when reducing, the reduced system's pattern.
        gpu_open: on a GPU, opening it: the process's first solve on
            that GPU creates its state; later solves take nothing here.
        ordering: ordering the system that is factorized.
        weighing: pricing the reduced route against the whole system;
            zero when the comparison was skipped.
        factor: the symbolic factorization and the factor's buffers; on
            a GPU, the GPU factor's plan and kernels.
        gpu_plan: on a GPU, setting the reduction up there.
        gpu_layout: on a GPU that assembles, setting the GPU assembly
            up: the model's data written for the GPU, and its kernels.
    """
    _fields_ = [
        ("blocks", ctypes.c_double),
        ("structure", ctypes.c_double),
        ("gpu_open", ctypes.c_double),
        ("ordering", ctypes.c_double),
        ("weighing", ctypes.c_double),
        ("factor", ctypes.c_double),
        ("gpu_plan", ctypes.c_double),
        ("gpu_layout", ctypes.c_double),
    ]


class GpuTiming(ctypes.Structure):
    """The GPU's own time in a GPU solve, in seconds. The host's phases
    show waits, not the GPU's work: with the LM loop on the GPU,
    LmTiming's assembly and cost_eval read near zero and linear_solve
    holds the GPU's assembly and trial cost with its solve.

    Attributes:
        assembly: the linearizations on the GPU, summed; zero when the
            host assembles.
        attempts: the damped attempts on the GPU, summed; when the host
            assembles, from the upload of the Hessian's values.
        assembly_count: the linearizations timed.
        attempt_count: the attempts timed.
        cg: the part of attempts spent in conjugate gradients, the
            waits between their batches included; zero for a solve that
            factorizes.
        cg_rounds: the batches of conjugate-gradient iterations, each a
            wait for the GPU.
    """
    _fields_ = [
        ("assembly", ctypes.c_double),
        ("attempts", ctypes.c_double),
        ("assembly_count", ctypes.c_uint32),
        ("attempt_count", ctypes.c_uint32),
        ("cg", ctypes.c_double),
        ("cg_rounds", ctypes.c_uint32),
    ]


class _OptSetupTiming(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", SetupTiming)]


class _OptGpuTiming(ctypes.Structure):
    _fields_ = [("has", ctypes.c_bool), ("v", GpuTiming)]


class LmTiming(ctypes.Structure):
    """Per-phase wall-clock seconds plus call counts, gathered when
    config.gather_timing is set (LmResult.timing).

        t = result.timing
        if t.gpu is not None:
            print(1e3 * t.gpu.attempts / t.gpu.attempt_count, "ms an attempt")

    Attributes:
        total: the whole solve.
        assembly: the model's residual, Jacobian and Hessian work, over
            all iterations.
        first_assembly: the first of them.
        analysis: the backend's one-time work on the structure: the
            pattern, the ordering, the symbolic factorization.
        linear_solve: the damped numeric factorizations and solves, over
            all attempts.
        first_linear_solve: the first of them.
        cost_eval: the trial-point cost evaluations.
        first_cost_eval: the first of them.
        advance: the post-step re-centering.
        first_advance: the first of them.
        covariance: the covariance assembly the config asked for, after
            the solve and outside total; zero when none was asked.
        setup: SetupTiming, where analysis went; None from a backend
            that times no parts.
        gpu: GpuTiming, the GPU's own time; None without a GPU.
    """
    _fields_ = [
        ("total", ctypes.c_double),
        ("assembly", ctypes.c_double),
        ("first_assembly", ctypes.c_double),
        ("analysis", ctypes.c_double),
        ("linear_solve", ctypes.c_double),
        ("first_linear_solve", ctypes.c_double),
        ("cost_eval", ctypes.c_double),
        ("first_cost_eval", ctypes.c_double),
        ("advance", ctypes.c_double),
        ("first_advance", ctypes.c_double),
        ("assembly_count", ctypes.c_uint32),
        ("analysis_count", ctypes.c_uint32),
        ("linear_solve_count", ctypes.c_uint32),
        ("cost_eval_count", ctypes.c_uint32),
        ("advance_count", ctypes.c_uint32),
        ("covariance", ctypes.c_double),
        ("_setup", _OptSetupTiming),
        ("_gpu", _OptGpuTiming),
    ]

    setup = _plan_opt("_setup", lambda v: v)
    gpu = _plan_opt("_gpu", lambda v: v)


class LmStep(ctypes.Structure):
    """One attempted LM step: the per-attempt timeline behind
    LmResult.steps. A damping retry is its own record, so rejected
    steps and failed factorizations appear too. Durations are
    wall-clock seconds; assembly is charged to the first attempt at
    each linearization (inner == 0), zero on a retry."""
    _fields_ = [
        ("iter", ctypes.c_uint32),
        ("inner", ctypes.c_uint32),
        ("accepted", ctypes.c_bool),
        ("factorization_failed", ctypes.c_bool),
        ("lambda_", ctypes.c_double),
        ("cost", ctypes.c_double),
        ("new_cost", ctypes.c_double),
        ("step_norm", ctypes.c_double),
        ("grad_max", ctypes.c_double),
        ("time", ctypes.c_double),
        ("assembly", ctypes.c_double),
        ("analysis", ctypes.c_double),
        ("linear_solve", ctypes.c_double),
        ("cost_eval", ctypes.c_double),
        ("advance", ctypes.c_double),
    ]


def _opt_property(field):
    """Property mapping a COpt struct field to a float-or-None."""

    def get(self):
        c = getattr(self, field)
        return float(c.v) if c.has else None

    def set(self, value):
        c = getattr(self, field)
        if value is None:
            c.has = False
            c.v = 0.0
        else:
            c.has = True
            c.v = float(value)

    return property(get, set)


def _opt_int_property(field):
    """Property mapping a COpt struct field to an int-or-None."""

    def get(self):
        c = getattr(self, field)
        return int(c.v) if c.has else None

    def set(self, value):
        c = getattr(self, field)
        if value is None:
            c.has = False
            c.v = 0
        else:
            c.has = True
            c.v = int(value)

    return property(get, set)


def _opt_enum_property(field, enum):
    """Property mapping a COpt struct field to an enum member or None."""

    def get(self):
        c = getattr(self, field)
        return enum(c.v) if c.has else None

    def set(self, value):
        c = getattr(self, field)
        if value is None:
            c.has = False
            c.v = 0
        else:
            c.has = True
            c.v = int(value)

    return property(get, set)


def lm_types(fp):
    """The per-precision solver layouts as a dict: fp is
    ctypes.c_float or ctypes.c_double. Field order is the C ABI."""

    class COptF(ctypes.Structure):
        _fields_ = [("has", ctypes.c_bool), ("v", fp)]

    class COptSeconds(ctypes.Structure):
        _fields_ = [("has", ctypes.c_bool), ("v", ctypes.c_double)]

    class COptU32(ctypes.Structure):
        _fields_ = [("has", ctypes.c_bool), ("v", ctypes.c_uint32)]

    class LmIter(ctypes.Structure):
        """One damped attempt, as the observer callback sees it.
        `params`/`params_len` point at the CURRENT parameter vector;
        valid only during the callback."""
        _fields_ = [
            ("iter", ctypes.c_uint32),
            ("inner", ctypes.c_uint32),
            ("accepted", ctypes.c_bool),
            ("factorization_failed", ctypes.c_bool),
            ("cost", fp),
            ("new_cost", fp),
            ("lambda_", fp),
            ("accepted_total", ctypes.c_uint32),
            ("params", ctypes.POINTER(fp)),
            ("params_len", ctypes.c_uint32),
        ]

        def param(self, i):
            return float(self.params[i])

        def param_list(self):
            return [float(self.params[i]) for i in range(self.params_len)]

    observer_fn = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p,
                                   ctypes.POINTER(LmIter))

    class LmConfig(ctypes.Structure):
        """The solver configuration, holding a preset's Rust values: a
        model module's LmConfig() and its presets defaults(),
        conservative(), well_conditioned() and ill_conditioned() fetch
        them. The fields are those of Rust's LmConfig
        (docs/SOLVERS.md), but for the lambda driver, which the preset
        supplies. These differ from Rust's or are particular to it:

        Attributes:
            gradient_tolerance: a float, or None.
            parameter_tolerance: a float, or None.
            predicted_reduction_tolerance: a float, or None.
            min_diagonal: a float, or None.
            time_limit_seconds: Rust's time_limit in seconds, or None.
            assembly_threads: an int, or None.
            max_accepted_iters: an int, or None.
            covariance: a CovMode, the covariance to assemble at the
                solution, or None.
            covariance_ordering: the CovOrdering of that assembly.
            covariance_block_supernodal: the BlockSupernodalMode of
                that assembly.
            observer: a callable, called with an LmIter per damped
                attempt; returning False stops the solve.
            device_observer_params: with the LM loop on a GPU, read the
                parameters back after each accepted step, for the
                observer; off, LmIter.params_len is 0 there.
        """
        _fields_ = [
            ("preset", ctypes.c_uint32),
            ("max_iters", ctypes.c_uint32),
            ("min_iters", ctypes.c_uint32),
            ("patience", ctypes.c_uint32),
            ("num_threads", ctypes.c_uint32),
            ("verbose", ctypes.c_bool),
            ("gather_timing", ctypes.c_bool),
            ("abs_precision", fp),
            ("rel_precision", fp),
            ("initial_lambda", fp),
            ("cost_threshold", fp),
            ("lambda_floor", fp),
            ("_gradient_tolerance", COptF),
            ("_parameter_tolerance", COptF),
            ("_predicted_reduction_tolerance", COptF),
            ("_min_diagonal", COptF),
            ("_time_limit_seconds", COptSeconds),
            ("_observer", observer_fn),
            ("_observer_user", ctypes.c_void_p),
            ("_assembly_threads", COptU32),
            ("_max_accepted_iters", COptU32),
            ("_covariance", COptU32),
            ("covariance_ordering", ctypes.c_uint32),
            ("covariance_block_supernodal", ctypes.c_uint32),
            ("device_observer_params", ctypes.c_bool),
        ]

        gradient_tolerance = _opt_property("_gradient_tolerance")
        parameter_tolerance = _opt_property("_parameter_tolerance")
        predicted_reduction_tolerance = \
            _opt_property("_predicted_reduction_tolerance")
        min_diagonal = _opt_property("_min_diagonal")
        time_limit_seconds = _opt_property("_time_limit_seconds")
        assembly_threads = _opt_int_property("_assembly_threads")
        max_accepted_iters = _opt_int_property("_max_accepted_iters")
        covariance = _opt_enum_property("_covariance", CovMode)

        @property
        def observer(self):
            return getattr(self, "_observer_py", None)

        @observer.setter
        def observer(self, fn):
            # The CFUNCTYPE object must outlive the config (the
            # classic ctypes GC trap) -- kept as an attribute.
            if fn is None:
                self._observer_py = None
                self._observer_keep = None
                self._observer = observer_fn()
                return

            def trampoline(_user, it):
                r = fn(it.contents)
                return r is None or bool(r)

            self._observer_py = fn
            self._observer_keep = observer_fn(trampoline)
            self._observer = self._observer_keep

    class LmResult(ctypes.Structure):
        """A completed solve: costs, iterations, status, damping, and
        (when gathered) the timing breakdown. `_detail` owns the full
        Rust-side result; the generated module's LmResult subclass
        renders reports and the backend plan from it and frees it on
        garbage collection."""
        _fields_ = [
            ("start_cost", fp),
            ("end_cost", fp),
            ("iterations", ctypes.c_uint32),
            ("accepted_iterations", ctypes.c_uint32),
            ("_status", ctypes.c_int32),
            ("final_lambda", fp),
            ("_timing", LmTiming),
            ("has_timing", ctypes.c_bool),
            ("_detail", ctypes.c_void_p),
        ]

        @property
        def status(self):
            return LmStatus(self._status)

        @property
        def timing(self):
            return self._timing if self.has_timing else None

    return {
        "COptF": COptF,
        "COptSeconds": COptSeconds,
        "LmIter": LmIter,
        "LmConfig": LmConfig,
        "LmResult": LmResult,
        "observer_fn": observer_fn,
    }


# Former names, kept as deprecated aliases.
_RENAMED = {"FaerOrdering": "SolveOrdering", "SchurSolve": "SchurMethod"}


def __getattr__(name):
    """FaerOrdering and SchurSolve, the former names of SolveOrdering and
    SchurMethod: the new class, with a DeprecationWarning."""
    new = _RENAMED.get(name)
    if new is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(f"{name} is renamed to {new}", DeprecationWarning, stacklevel=2)
    return globals()[new]
