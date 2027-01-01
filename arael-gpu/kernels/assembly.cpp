// The pieces of a device assembly that every model shares: the kernels a
// constraint kernel reads from (the entities' parameter values and rotation
// caches) and the device functions the generated kernels write and sum with.
// The constraint kernels themselves are generated per model by arael's
// macros and compiled after this source, with wide.h in front of it.
//
// The parameters, H and the gradient are in V, the model's scalar (wide.h:
// f32 for an f32 model, as the host sums and keeps them), the cost's
// terms and sums in the model's CACC (V, or W with `cost_f64`), the cost
// itself in W, the solve's wide scalar, the references in V, or in W where
// the model keeps the parameter wide, and no write is atomic. A constraint's instance kernel writes, per instance, its
// residual rows and their derivative rows (a record of RECW values of F,
// row after row: the residual, then each of its entities' derivatives in
// side order), and per block of 256 instances its part of the cost. Then
// each side sums the records of each entity's instances into its tile and
// gradient, each pair of sides with a cross tile its instances'
// products, and one block the
// cost's parts: each output has one writer per launch, and the launches run
// one after another, so constraints that share an output add into it in turn.
//
// An entity's tile holds the upper block triangle, entry (i, j) of the
// entity's live parameters at base + (g_j - start) * stride + (g_i - start),
// g the global parameter indices and start the first live one; a cross tile
// holds the lower-numbered entity's span on its rows.
//
// A referenced parameter kind has three functions here, over T, its
// reference's scalar (V or W): <kind>_values, <kind>_derivs, which writes
// the derivatives in D (F or W), and <kind>_advance. The kernels calling
// them are compiled after this source, for the kinds and scalars a model
// has (ReferenceKind::kernels, src/device.rs).
//
// Defines: SCALAR (the model's scalar). Every kernel runs blocks of 256.

typedef SCALAR F;

// A fixed parameter's global index.
#define FIXED 0xffffffffu

// The bit of a tile record's stride word whose kernel stores its sums
// instead of adding them (its tile's only writer).
#define TILE_STORE 0x80000000u

// The entries a warp of reduce_entity_warp sums at once.
#define ENTRY_CHUNK 0x00000008u

// An index column: the values as the block holds them, or the rule they
// follow (src/device/index_form.rs, Form). Its word of the layout table
// says which in the two top bits: 0, the values at that byte offset of the
// block; 1, start + step k, the start in the low 32 bits and the step in
// the 30 above, nothing in the block; 2, sorted values, each the one before
// it or one more: at the offset, per 32 values the first and a bit for each
// that is one more.
#define INDEX_STORED 0u
#define INDEX_LINE 1u
#define INDEX_STEPS 2u
struct IndexCol {
    GLOBAL const u32* p;
    u32 form, start, step;
};
DEVICE IndexCol index_col(GLOBAL const u8* block, u64 word) {
    IndexCol c;
    c.form = (u32)(word >> 62);
    c.start = (u32)word;
    c.step = (u32)(word >> 32) & 0x3fffffffu;
    c.p = (GLOBAL const u32*)(block + (c.form == INDEX_LINE ? (u64)0 : (word & (((u64)1 << 62) - 1))));
    return c;
}
// Value k of a column that is stored or a line: every one but the sides'
// slots (slot_at).
DEVICE u32 index_at(IndexCol c, u32 k) { return c.form == INDEX_STORED ? c.p[k] : c.start + c.step * k; }
// Value k of a side's slots, of any form.
DEVICE u32 slot_at(IndexCol c, u32 k) {
    if (c.form != INDEX_STEPS) return index_at(c, k);
    const u32 b = 2u * (k / 32u);
    return c.p[b] + bits_set(c.p[b + 1] & ((2u << (k % 32u)) - 1u));
}

// The tiles of an entity table in H's values: where a slot's starts (base),
// its stride with TILE_STORE (sw), and its entity's first live index (at).
struct TileCols {
    IndexCol base, sw, at;
};
DEVICE TileCols tile_cols(GLOBAL const u8* block, u64 base, u64 sw, u64 at) {
    TileCols t;
    t.base = index_col(block, base);
    t.sw = index_col(block, sw);
    t.at = index_col(block, at);
    return t;
}

// The helpers of arael's external functions (arael-sym's EXTERN_CPP), as
// arael::utils computes them, for float, double and df32.

// An angle in [-pi, pi]: one turn per 2 pi taken off outside it.
template <typename T>
DEVICE T arael_rad2rad(T v) {
    const T pi = (T)3.14159265358979323846;
    const T two_pi = (T)6.28318530717958647692;
    if (v < -pi || v > pi) return v - two_pi * floor(v / two_pi + (T)0.5);
    return v;
}
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_rad2rad(df32 v) {
    const df32 pi = DF32_PI;
    const df32 two_pi = df32(2.0f) * pi;
    if (v < -pi || v > pi) return v - two_pi * floor(v / two_pi + df32(0.5f));
    return v;
}
#endif

// The difference of two angles in [-pi, pi].
DEVICE float arael_rad_diff(float a, float b) { return arael_rad2rad(a - b); }
#if HAS_F64
DEVICE double arael_rad_diff(double a, double b) { return arael_rad2rad(a - b); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_rad_diff(df32 a, df32 b) { return arael_rad2rad(a - b); }
#endif

// The sum of two angles in [-pi, pi].
DEVICE float arael_rad_sum(float a, float b) { return arael_rad2rad(a + b); }
#if HAS_F64
DEVICE double arael_rad_sum(double a, double b) { return arael_rad2rad(a + b); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_rad_sum(df32 a, df32 b) { return arael_rad2rad(a + b); }
#endif

// sqrt(v), 0 for v at or below 0.
DEVICE float arael_safe_sqrt(float v) { return v <= 0.0f ? 0.0f : sqrt(v); }
#if HAS_F64
DEVICE double arael_safe_sqrt(double v) { return v <= 0.0 ? 0.0 : sqrt(v); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_safe_sqrt(df32 v) { return v <= df32(0.0f) ? df32(0.0f) : sqrt(v); }
#endif

// The machine epsilon of the argument's type, its value ignored.
DEVICE float arael_epsilon_for(float) { return 1.1920928955078125e-7f; }
#if HAS_F64
DEVICE double arael_epsilon_for(double) { return 2.220446049250313e-16; }
#endif
#ifdef ARAEL_WIDE_DF32
// df32's relative precision of one operation, 2^-46.
DEVICE df32 arael_epsilon_for(df32) { return df32(1.421085472e-14f); }
#endif

// arael::utils' fast atan (max error < 1e-6 radians), with its folds, its
// constants and its operations in its order: the argument's magnitude
// folded below 1, then below tan(pi / 12) by the pi / 6 shift, a rational
// polynomial there. The constants in T, as the host converts them: each
// as ARAEL_FAST_ATAN_K(d, hi, lo), d the f64 value, hi and lo its df32
// split.
#define ARAEL_FAST_ATAN_CONSTANTS(K)                                                   \
    K(1.5707963267948966, 1.570796371e+00f, -4.371138829e-08f),        /* pi / 2 */    \
        K(5.235987755982988e-1, 5.235987902e-01f, -1.457046306e-08f),  /* pi / 6 */    \
        K(5.773502691896257e-1, 5.773502588e-01f, 1.036241670e-08f),   /* tan pi/6 */  \
        K(2.679491924311227e-1, 2.679491937e-01f, -1.284926499e-09f),  /* tan pi/12 */ \
        K(1.6867629106, 1.686762929e+00f, -1.836270691e-08f),                          \
        K(0.4378497304, 4.378497303e-01f, 1.467804212e-10f),                           \
        K(1.6867633134, 1.686763287e+00f, 2.680942401e-08f)
#define ARAEL_K_F32(d, hi, lo) ((float)(d))
#define ARAEL_K_F64(d, hi, lo) (d)
#define ARAEL_K_DF32(d, hi, lo) df32(hi, lo)
template <typename T>
DEVICE T arael_fast_atan_t(T v, T half_pi, T sixth_pi, T tan_sixth_pi, T tan_twelfth_pi, T c1, T c2, T c3) {
    const T one = (T)1.0f;
    const bool negative = v < (T)0.0f;
    T x = negative ? -v : v;
    const bool inverted = x > one;
    if (inverted) x = one / x;
    T y;
    if (x > tan_twelfth_pi) {
        x = (x - tan_sixth_pi) / (one + tan_sixth_pi * x);
        const T x2 = x * x;
        y = x * (c1 + x2 * c2) / (c3 + x2);
        y += sixth_pi;
    } else {
        const T x2 = x * x;
        y = x * (c1 + x2 * c2) / (c3 + x2);
    }
    if (inverted) y = half_pi - y;
    return negative ? -y : y;
}
DEVICE float arael_fast_atan(float v) { return arael_fast_atan_t(v, ARAEL_FAST_ATAN_CONSTANTS(ARAEL_K_F32)); }
#if HAS_F64
DEVICE double arael_fast_atan(double v) { return arael_fast_atan_t(v, ARAEL_FAST_ATAN_CONSTANTS(ARAEL_K_F64)); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_fast_atan(df32 v) { return arael_fast_atan_t(v, ARAEL_FAST_ATAN_CONSTANTS(ARAEL_K_DF32)); }
#endif
#undef ARAEL_FAST_ATAN_CONSTANTS
#undef ARAEL_K_F32
#undef ARAEL_K_F64
#undef ARAEL_K_DF32

// arael::utils' fast atan2 over its fast atan: 0 at the origin, +-pi / 2
// on the y axis, the quadrant by x's and y's signs.
template <typename T>
DEVICE T arael_fast_atan2_t(T y, T x, T pi) {
    const T zero = (T)0.0f;
    if (x > zero) return arael_fast_atan(y / x);
    if (x == zero) {
        if (y == zero) return zero;
        return copysign((T)0.5f * pi, y);
    }
    if (y >= zero) return arael_fast_atan(y / x) + pi;
    return arael_fast_atan(y / x) - pi;
}
DEVICE float arael_fast_atan2(float y, float x) { return arael_fast_atan2_t(y, x, (float)3.14159265358979323846); }
#if HAS_F64
DEVICE double arael_fast_atan2(double y, double x) { return arael_fast_atan2_t(y, x, 3.14159265358979323846); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_fast_atan2(df32 y, df32 x) { return arael_fast_atan2_t(y, x, DF32_PI); }
#endif

// The arm of n a select's index x picks (arael::utils::SelectIndex): the
// integer in [0, n) x is, -1 for an integer outside them (the default
// arm), -2 for a NaN, an infinity or a fraction (where the host panics).
template <typename T>
DEVICE int arael_select_index(T x, u32 n) {
    if (isnan(x) || isinf(x) || x != floor(x)) return -2;
    if (x < (T)0 || x >= (T)n) return -1;
    return (int)x;
}
#ifdef ARAEL_WIDE_DF32
// An integral df32 has integral parts, and hi + lo is exact.
DEVICE int arael_select_index(df32 x, u32 n) {
    if (!isfinite(x.hi) || floor(x.hi) != x.hi || floor(x.lo) != x.lo) return -2;
    if (x < df32(0.0f) || x >= wide_u32(n)) return -1;
    return (int)((i64)x.hi + (i64)x.lo);
}
#endif

// A quiet NaN of the argument's type, its value ignored: a select's value
// where the host's select panics.
DEVICE float arael_nan_of(float) { return __int_as_float(0x7fc00000); }
#if HAS_F64
DEVICE double arael_nan_of(double) { return __longlong_as_double(0x7ff8000000000000LL); }
#endif
#ifdef ARAEL_WIDE_DF32
DEVICE df32 arael_nan_of(df32) { return df32(arael_nan_of(0.0f)); }
#endif

// An entity's parameter values from x (V) in F, one thread per value:
// ev[i] = x[idx[i]], or fixed[i] for a fixed parameter.
KERNEL_THREADS(256) void k_gather_params(GLOBAL const V* RESTRICT x, GLOBAL const u32* RESTRICT idx,
                                         GLOBAL const F* RESTRICT fixed, GLOBAL F* RESTRICT ev, u32 n) {
    u32 i = global_x();
    if (i >= n) return;
    u32 g = idx[i];
    ev[i] = g == FIXED ? fixed[i] : (F)x[g];
}

// R(delta) of an Euler-angle step, row-major: roll, pitch, yaw, with
// R = rot(z) rot(y) rot(x).
template <typename T>
DEVICE void euler_matrix(T dx, T dy, T dz, THREAD T* d) {
    SinCos<T> ex = sin_cos(dx), ey = sin_cos(dy), ez = sin_cos(dz);
    T sx = ex.s, cx = ex.c, sy = ey.s, cy = ey.c, sz = ez.s, cz = ez.c;
    d[0] = cy * cz;
    d[1] = sx * sy * cz - cx * sz;
    d[2] = cx * sy * cz + sx * sz;
    d[3] = cy * sz;
    d[4] = cx * cz + sx * sy * sz;
    d[5] = cx * sy * sz - sx * cz;
    d[6] = -sy;
    d[7] = cy * sx;
    d[8] = cx * cy;
}

// dR/d roll, pitch, yaw of the same step, k-major (27 values).
template <typename T>
DEVICE void euler_derivatives(T dx, T dy, T dz, THREAD T* dd) {
    SinCos<T> ex = sin_cos(dx), ey = sin_cos(dy), ez = sin_cos(dz);
    T sx = ex.s, cx = ex.c, sy = ey.s, cy = ey.c, sz = ez.s, cz = ez.c;
    T zero = 0.0f;
    dd[0] = zero;
    dd[1] = sx * sz + cz * cx * sy;
    dd[2] = cx * sz - sx * cz * sy;
    dd[3] = zero;
    dd[4] = cx * sy * sz - sx * cz;
    dd[5] = -sx * sy * sz - cz * cx;
    dd[6] = zero;
    dd[7] = cy * cx;
    dd[8] = -sx * cy;
    dd[9] = -sy * cz;
    dd[10] = cz * sx * cy;
    dd[11] = cx * cz * cy;
    dd[12] = -sy * sz;
    dd[13] = sx * cy * sz;
    dd[14] = cx * cy * sz;
    dd[15] = -cy;
    dd[16] = -sy * sx;
    dd[17] = -cx * sy;
    dd[18] = -cy * sz;
    dd[19] = -cx * cz - sz * sx * sy;
    dd[20] = sx * cz - cx * sz * sy;
    dd[21] = cy * cz;
    dd[22] = sx * sy * cz - cx * sz;
    dd[23] = cx * sy * cz + sz * sx;
    dd[24] = zero;
    dd[25] = zero;
    dd[26] = zero;
}

// The composed rotation R_ref R(delta) of one entity, computed in T, the
// reference's scalar, into W (rot_wide) and F (rot), from its reference
// rotation refr (row-major) and its step (three values of ev at at[e]).
template <typename T>
DEVICE void euler_compose(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e,
                          GLOBAL W* RESTRICT rot_wide, GLOBAL F* RESTRICT rot) {
    T d[9];
    euler_matrix((T)ev[a], (T)ev[a + 1], (T)ev[a + 2], d);
    u32 r0 = e * 9;
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
#pragma unroll
        for (u32 j = 0; j < 3; j++) {
            T v = 0.0f;
#pragma unroll
            for (u32 k = 0; k < 3; k++) v += refr[r0 + i * 3 + k] * d[k * 3 + j];
            rot_wide[r0 + i * 3 + j] = W(v);
            rot[r0 + i * 3 + j] = (F)v;
        }
    }
}

// One Euler-angle rotation per thread, values only: what a cost evaluation
// reads. In T, the reference's scalar: V for an EulerAngleParam of the
// model's scalar, W for one of the wide scalar and a MixedEulerAngleParam;
// e the thread's entity.
template <typename T>
DEVICE void euler_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                         GLOBAL W* RESTRICT rot_wide, GLOBAL F* RESTRICT rot, u32 n, u32 e) {
    if (e >= n) return;
    euler_compose(refr, ev, at[e], e, rot_wide, rot);
}

// One Euler-angle rotation per thread with its three derivatives
// R_ref dR(delta)/d delta_k in D (drot, k-major): what a linearization
// reads; T as euler_values', D F or for a parameter of the wide scalar W.
template <typename T, typename D>
DEVICE void euler_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                         GLOBAL W* RESTRICT rot_wide, GLOBAL F* RESTRICT rot, GLOBAL D* RESTRICT drot, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    euler_compose(refr, ev, a, e, rot_wide, rot);
    T dd[27];
    euler_derivatives((T)ev[a], (T)ev[a + 1], (T)ev[a + 2], dd);
    u32 r0 = e * 9, q0 = e * 27;
#pragma unroll
    for (u32 m = 0; m < 3; m++) {
#pragma unroll
        for (u32 i = 0; i < 3; i++) {
#pragma unroll
            for (u32 j = 0; j < 3; j++) {
                T v = 0.0f;
#pragma unroll
                for (u32 k = 0; k < 3; k++) v += refr[r0 + i * 3 + k] * dd[m * 9 + k * 3 + j];
                drot[q0 + m * 9 + i * 3 + j] = (D)v;
            }
        }
    }
}

// The reference rotations moved by their steps, one thread per entity, as
// EulerAngleParam::advance does after an accepted step (compose_reference,
// src/model.rs): m = refr R(delta), then refr = m (3 I - m^T m) / 2, one
// Newton step towards the nearest rotation, so the composition's rounding
// does not build up; a zero step leaves the reference as it is. T as
// euler_values'.
template <typename T>
DEVICE void euler_advance(GLOBAL T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    if (ev[a] == 0.0f && ev[a + 1] == 0.0f && ev[a + 2] == 0.0f) return;
    T d[9];
    euler_matrix((T)ev[a], (T)ev[a + 1], (T)ev[a + 2], d);
    u32 r0 = e * 9;
    T m[9];
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
#pragma unroll
        for (u32 j = 0; j < 3; j++) {
            T v = 0.0f;
#pragma unroll
            for (u32 k = 0; k < 3; k++) v += refr[r0 + i * 3 + k] * d[k * 3 + j];
            m[i * 3 + j] = v;
        }
    }
    // q = 3 I - m^T m (not `half`: a type in Metal)
    T q[9];
    T zero = 0.0f, three = 3.0f, one_half = 0.5f;
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
#pragma unroll
        for (u32 j = 0; j < 3; j++) {
            T p = 0.0f;
#pragma unroll
            for (u32 k = 0; k < 3; k++) p += m[k * 3 + i] * m[k * 3 + j];
            q[i * 3 + j] = (i == j ? three : zero) - p;
        }
    }
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
#pragma unroll
        for (u32 j = 0; j < 3; j++) {
            T v = 0.0f;
#pragma unroll
            for (u32 k = 0; k < 3; k++) v += m[i * 3 + k] * q[k * 3 + j];
            refr[r0 + i * 3 + j] = v * one_half;
        }
    }
}

// A SimpleEulerAngleParam's angle k: its parameter, or with KEPT, of a wide
// one, its reference and its step.
template <bool KEPT, typename T>
DEVICE T simple_euler_angle(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e, u32 k) {
    return KEPT ? refr[e * 3 + k] + (T)ev[a + k] : (T)ev[a + k];
}

// A SimpleEulerAngleParam: its values R(angles) (9) and their derivatives by
// the angles (27, k-major), as the parameter's own precompute.
template <bool KEPT, bool DERIVS, typename T, typename D>
DEVICE void simple_euler_compose(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e,
                                 GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der) {
    T x = simple_euler_angle<KEPT>(refr, ev, a, e, 0), y = simple_euler_angle<KEPT>(refr, ev, a, e, 1),
      z = simple_euler_angle<KEPT>(refr, ev, a, e, 2);
    T d[9];
    euler_matrix(x, y, z, d);
#pragma unroll
    for (u32 i = 0; i < 9; i++) {
        wide[e * 9 + i] = W(d[i]);
        val[e * 9 + i] = (F)d[i];
    }
    if (!DERIVS) return;
    T dd[27];
    euler_derivatives(x, y, z, dd);
#pragma unroll
    for (u32 i = 0; i < 27; i++) der[e * 27 + i] = (D)dd[i];
}
template <typename T>
DEVICE void simple_euler_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                                GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n, u32 e) {
    if (e < n) simple_euler_compose<false, false>(refr, ev, at[e], e, wide, val, val);
}
template <typename T, typename D>
DEVICE void simple_euler_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                                GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der, u32 n, u32 e) {
    if (e < n) simple_euler_compose<false, true>(refr, ev, at[e], e, wide, val, der);
}
template <typename T>
DEVICE void kept_euler_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                              GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n, u32 e) {
    if (e < n) simple_euler_compose<true, false>(refr, ev, at[e], e, wide, val, val);
}
template <typename T, typename D>
DEVICE void kept_euler_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                              GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der, u32 n, u32 e) {
    if (e < n) simple_euler_compose<true, true>(refr, ev, at[e], e, wide, val, der);
}

// The rotation matrix of the unit quaternion q (w, x, y, z), row-major, as
// quatern::rotation_matrix.
template <typename T>
DEVICE void quat_matrix(GLOBAL const T* RESTRICT q, THREAD T* m) {
    T w = q[0], x = q[1], y = q[2], z = q[3];
    T one = 1.0f, two = 2.0f;
    m[0] = one - two * (y * y + z * z);
    m[1] = two * (x * y - z * w);
    m[2] = two * (x * z + y * w);
    m[3] = two * (x * y + z * w);
    m[4] = one - two * (x * x + z * z);
    m[5] = two * (y * z - x * w);
    m[6] = two * (x * z - y * w);
    m[7] = two * (y * z + x * w);
    m[8] = one - two * (x * x + y * y);
}

// m v, m row-major.
template <typename T>
DEVICE void mat_vec(THREAD const T* m, THREAD const T* v, THREAD T* out) {
#pragma unroll
    for (u32 i = 0; i < 3; i++) out[i] = m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2];
}

// a x b.
template <typename T>
DEVICE void cross3(THREAD const T* a, THREAD const T* b, THREAD T* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// m R(v), computed in T, into W (wide) and F (val), 9 values each, and with DERIVS
// m dR(v)/dv_k in D (der, 27 values, k-major). R(v) is
// matrix3::from_rotation_vector_small: with (x, y, z) = v / 2 and
// s = 2 / (1 + x^2 + y^2 + z^2), R(v) = I + s A and
// dR/dv_k = (s dA/dk - k s^2 A) / 2.
template <bool DERIVS, typename T, typename D>
DEVICE void rotvec_apply(THREAD const T* m, T vx, T vy, T vz, GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val,
                         GLOBAL D* RESTRICT der) {
    T one_half = 0.5f, one = 1.0f, two = 2.0f, zero = 0.0f;
    T x = vx * one_half, y = vy * one_half, z = vz * one_half;
    T s = two / (one + x * x + y * y + z * z);
    T A[9] = {-(y * y + z * z), x * y - z, x * z + y,
              x * y + z, -(x * x + z * z), y * z - x,
              x * z - y, y * z + x, -(x * x + y * y)};
    T d[9];
#pragma unroll
    for (u32 i = 0; i < 9; i++) d[i] = s * A[i];
    d[0] += one;
    d[4] += one;
    d[8] += one;
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
#pragma unroll
        for (u32 j = 0; j < 3; j++) {
            T v = 0.0f;
#pragma unroll
            for (u32 k = 0; k < 3; k++) v += m[i * 3 + k] * d[k * 3 + j];
            wide[i * 3 + j] = W(v);
            val[i * 3 + j] = (F)v;
        }
    }
    if (!DERIVS) return;
    T m2x = -(two * x), m2y = -(two * y), m2z = -(two * z), m1 = -one;
    // dA/dx, dA/dy, dA/dz
    T dA[27] = {zero, y, z, y, m2x, m1, z, one, m2x,
                m2y, x, one, x, zero, z, m1, z, m2y,
                m2z, m1, x, one, m2z, y, x, y, zero};
    T kv[3] = {x, y, z};
    T sh = s * one_half, s2h = s * s * one_half;
#pragma unroll
    for (u32 c = 0; c < 3; c++) {
        T dd[9];
#pragma unroll
        for (u32 i = 0; i < 9; i++) dd[i] = sh * dA[c * 9 + i] - kv[c] * s2h * A[i];
#pragma unroll
        for (u32 i = 0; i < 3; i++) {
#pragma unroll
            for (u32 j = 0; j < 3; j++) {
                T v = 0.0f;
#pragma unroll
                for (u32 k = 0; k < 3; k++) v += m[i * 3 + k] * dd[k * 3 + j];
                der[c * 9 + i * 3 + j] = (D)v;
            }
        }
    }
}

// q = unit(q unit(1, v / 2)), computed in T and stored in S: a reference
// quaternion moved by a rotation-vector step.
template <typename S, typename T>
DEVICE void quat_retract(GLOBAL S* RESTRICT q, T vx, T vy, T vz) {
    T one_half = 0.5f, one = 1.0f;
    T sx = vx * one_half, sy = vy * one_half, sz = vz * one_half;
    T inv = one / sqrt(one + sx * sx + sy * sy + sz * sz);
    T sw = inv;
    sx *= inv;
    sy *= inv;
    sz *= inv;
    T w = q[0], x = q[1], y = q[2], z = q[3];
    T nw = w * sw - (x * sx + y * sy + z * sz);
    T nx = sx * w + x * sw + (y * sz - z * sy);
    T ny = sy * w + y * sw + (z * sx - x * sz);
    T nz = sz * w + z * sw + (x * sy - y * sx);
    T r = one / sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
    q[0] = (S)(nw * r);
    q[1] = (S)(nx * r);
    q[2] = (S)(ny * r);
    q[3] = (S)(nz * r);
}

// A reference quaternion moved by an accepted rotation-vector step, as
// retract_quaternion does (src/model.rs) for QuaternionParam, the
// transforms and UnitVecParam: left as it is at a zero step, else composed
// and normalized in W and rounded once to T, the reference's scalar. A
// trial reads R(q) R(v); the product rounded and normalized again in f32 is
// a rotation far enough from it to move a cost when the step is accepted.
template <typename T>
DEVICE void reference_advance(GLOBAL T* RESTRICT q, F vx, F vy, F vz) {
    if (vx == 0.0f && vy == 0.0f && vz == 0.0f) return;
    quat_retract(q, (W)vx, (W)vy, (W)vz);
}

// A QuaternionParam: its reference a unit quaternion (4 values), its step
// a rotation vector, its values R(q_ref) R(v) (9) and their derivatives
// (27).
template <bool DERIVS, typename T, typename D>
DEVICE void quat_compose(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e,
                         GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der) {
    T m[9];
    quat_matrix(refr + e * 4, m);
    rotvec_apply<DERIVS>(m, (T)ev[a], (T)ev[a + 1], (T)ev[a + 2], wide + e * 9, val + e * 9, der + e * 27);
}
template <typename T>
DEVICE void quat_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                        GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n, u32 e) {
    if (e < n) quat_compose<false>(refr, ev, at[e], e, wide, val, val);
}
template <typename T, typename D>
DEVICE void quat_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                        GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der, u32 n, u32 e) {
    if (e < n) quat_compose<true>(refr, ev, at[e], e, wide, val, der);
}
template <typename T>
DEVICE void quat_advance(GLOBAL T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    reference_advance(refr + e * 4, ev[a], ev[a + 1], ev[a + 2]);
}

// carry(w, d) = d + (w x d) / 2 + (w x (w x d)) / 6, the translation of a
// twist step (crate::twist::carry).
template <typename T>
DEVICE void carry3(THREAD const T* w, THREAD const T* d, THREAD T* t) {
    T one_half = 0.5f, sixth = (T)1.0f / (T)6.0f;
    T wd[3], wwd[3];
    cross3(w, d, wd);
    cross3(w, wd, wwd);
#pragma unroll
    for (u32 i = 0; i < 3; i++) t[i] = d[i] + wd[i] * one_half + wwd[i] * sixth;
}

// A TransformParam, as TransformParam::__precompute_symbolic: its reference
// the rotation's unit quaternion and the translation (7 values), its step
// w (rotation vector) then d (translation rate); its values the rotation
// R(q_ref) R(w) and the translation t_ref + R(q_ref) carry(w, d) (12), its
// derivatives the rotation's by w (27), the translation's by d (9) and by
// w (9), k-major.
template <bool DERIVS, typename T, typename D>
DEVICE void transform_compose(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e,
                              GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der) {
    GLOBAL const T* r = refr + e * 7;
    T m[9];
    quat_matrix(r, m);
    T w[3] = {(T)ev[a], (T)ev[a + 1], (T)ev[a + 2]};
    T d[3] = {(T)ev[a + 3], (T)ev[a + 4], (T)ev[a + 5]};
    GLOBAL W* ow = wide + e * 12;
    GLOBAL F* ov = val + e * 12;
    GLOBAL D* od = der + e * 45;
    rotvec_apply<DERIVS>(m, w[0], w[1], w[2], ow, ov, od);
    T c[3], mc[3];
    carry3(w, d, c);
    mat_vec(m, c, mc);
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
        T t = r[4 + i] + mc[i];
        ow[9 + i] = W(t);
        ov[9 + i] = (F)t;
    }
    if (!DERIVS) return;
    T one_half = 0.5f, sixth = (T)1.0f / (T)6.0f, zero = 0.0f, one = 1.0f;
    T wd[3];
    cross3(w, d, wd);
#pragma unroll
    for (u32 k = 0; k < 3; k++) {
        T ek[3] = {k == 0 ? one : zero, k == 1 ? one : zero, k == 2 ? one : zero};
        // d(carry)/dd_k = carry(w, e_k)
        T t[3], mt[3];
        carry3(w, ek, t);
        mat_vec(m, t, mt);
#pragma unroll
        for (u32 i = 0; i < 3; i++) od[27 + k * 3 + i] = (D)mt[i];
        // d(carry)/dw_k = (e_k x d) / 2 + (e_k x (w x d) + w x (e_k x d)) / 6
        T ed[3], ewd[3], wed[3];
        cross3(ek, d, ed);
        cross3(ek, wd, ewd);
        cross3(w, ed, wed);
#pragma unroll
        for (u32 i = 0; i < 3; i++) t[i] = ed[i] * one_half + (ewd[i] + wed[i]) * sixth;
        mat_vec(m, t, mt);
#pragma unroll
        for (u32 i = 0; i < 3; i++) od[36 + k * 3 + i] = (D)mt[i];
    }
}

template <typename T>
DEVICE void transform_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                             GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n, u32 e) {
    if (e < n) transform_compose<false>(refr, ev, at[e], e, wide, val, val);
}
template <typename T, typename D>
DEVICE void transform_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                             GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der, u32 n, u32 e) {
    if (e < n) transform_compose<true>(refr, ev, at[e], e, wide, val, der);
}

// The reference moved by the step, as TransformParam's update: the
// translation by R(q_ref) carry(w, d) (the rotation before the move), as
// transform_compose computes it for a trial, then the rotation by w.
template <typename T>
DEVICE void transform_advance(GLOBAL T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    GLOBAL T* r = refr + e * 7;
    T m[9];
    quat_matrix(r, m);
    T w[3] = {(T)ev[a], (T)ev[a + 1], (T)ev[a + 2]};
    T d[3] = {(T)ev[a + 3], (T)ev[a + 4], (T)ev[a + 5]};
    T c[3], mc[3];
    carry3(w, d, c);
    mat_vec(m, c, mc);
#pragma unroll
    for (u32 i = 0; i < 3; i++) r[4 + i] += mc[i];
    reference_advance(r, ev[a], ev[a + 1], ev[a + 2]);
}

// A UnitVecParam, as UnitVecParam::__precompute_symbolic: its reference a
// unit quaternion (4 values), its step d (2), its value the direction
// R(q_ref) local(d) (3) with local(d) = (1 - u / (2 s2), d.y / s2,
// -d.x / s2), u = |d|^2 and s2 = 1 + u / 4, its derivatives by d.x and d.y
// (6).
template <bool DERIVS, typename T, typename D>
DEVICE void unitvec_compose(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, u32 a, u32 e,
                            GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der) {
    T m[9];
    quat_matrix(refr + e * 4, m);
    T dx = (T)ev[a], dy = (T)ev[a + 1];
    T one = 1.0f, two = 2.0f, quarter = 0.25f, one_half = 0.5f;
    T u = dx * dx + dy * dy;
    T s2 = one + u * quarter;
    T local[3] = {one - u / (two * s2), dy / s2, -dx / s2};
    T o[3];
    mat_vec(m, local, o);
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
        wide[e * 3 + i] = W(o[i]);
        val[e * 3 + i] = (F)o[i];
    }
    if (!DERIVS) return;
    T inv2 = one / (s2 * s2);
    T lx[3] = {-dx * inv2, -(dx * dy * one_half) * inv2, -(s2 - dx * dx * one_half) * inv2};
    T ly[3] = {-dy * inv2, (s2 - dy * dy * one_half) * inv2, (dx * dy * one_half) * inv2};
    T ox[3], oy[3];
    mat_vec(m, lx, ox);
    mat_vec(m, ly, oy);
#pragma unroll
    for (u32 i = 0; i < 3; i++) {
        der[e * 6 + i] = (D)ox[i];
        der[e * 6 + 3 + i] = (D)oy[i];
    }
}

template <typename T>
DEVICE void unitvec_values(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                           GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, u32 n, u32 e) {
    if (e < n) unitvec_compose<false>(refr, ev, at[e], e, wide, val, val);
}
template <typename T, typename D>
DEVICE void unitvec_derivs(GLOBAL const T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at,
                           GLOBAL W* RESTRICT wide, GLOBAL F* RESTRICT val, GLOBAL D* RESTRICT der, u32 n, u32 e) {
    if (e < n) unitvec_compose<true>(refr, ev, at[e], e, wide, val, der);
}

// The reference moved by the step, as UnitVecParam's update: q_ref by the
// rotation vector (0, d.x, d.y).
template <typename T>
DEVICE void unitvec_advance(GLOBAL T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    reference_advance(refr + e * 4, (F)0.0f, ev[a], ev[a + 1]);
}

// The references of a RecenteredParam moved by the steps, one thread per
// entity: its len values by the len steps at ev[at[e]..].
template <typename T>
DEVICE void value_advance(GLOBAL T* RESTRICT refr, GLOBAL const F* RESTRICT ev, GLOBAL const u32* RESTRICT at, u32 len, u32 n, u32 e) {
    if (e >= n) return;
    u32 a = at[e];
    for (u32 k = 0; k < len; k++) refr[e * len + k] += (T)ev[a + k];
}
KERNEL_THREADS(256) void k_value_advance(GLOBAL V* RESTRICT refr, GLOBAL const F* RESTRICT ev,
                                         GLOBAL const u32* RESTRICT at, u32 len, u32 n) {
    value_advance(refr, ev, at, len, n, global_x());
}
KERNEL_THREADS(256) void k_wide_value_advance(GLOBAL W* RESTRICT refr, GLOBAL const F* RESTRICT ev,
                                              GLOBAL const u32* RESTRICT at, u32 len, u32 n) {
    value_advance(refr, ev, at, len, n, global_x());
}

// n values of x zeroed: an assembly's targets before the sums add into them
// (the cost in W; H and the gradient in V). k_zero_values, for H's
// millions, takes 4 values a thread, i, i + m, i + 2m and i + 3m with
// m = ceil(n / 4) (launched over m): one a thread left an Apple GPU
// writing f32 at under half its bandwidth.
KERNEL_THREADS(256) void k_zero_wide(GLOBAL W* RESTRICT x, u32 n) {
    u32 i = global_x();
    if (i < n) x[i] = 0.0f;
}
KERNEL_THREADS(256) void k_zero_values(GLOBAL V* RESTRICT x, u32 n) {
    u32 m = (n + 3) / 4;
    u32 i = global_x();
    if (i >= m) return;
#pragma unroll
    for (u32 k = 0; k < 4; k++)
        if (i + k * m < n) x[i + k * m] = 0.0f;
}

// A tile's sum into H: stored when the tile's kernel is its only writer
// (TILE_STORE in its record's stride word), else added.
DEVICE void tile_put(GLOBAL V* RESTRICT h, u32 at, V acc, bool store) {
    if (store) {
        h[at] = acc;
    } else {
        h[at] += acc;
    }
}

// The steps of x zeroed, one thread per entity: the len global indices at
// idx[at[e]..], a fixed one left alone; what re-centring does to the
// parameters after an accepted step.
KERNEL_THREADS(256) void k_zero_steps(GLOBAL V* RESTRICT x, GLOBAL const u32* RESTRICT idx,
                                      GLOBAL const u32* RESTRICT at, u32 len, u32 n) {
    u32 e = global_x();
    if (e >= n) return;
    u32 a = at[e];
    for (u32 k = 0; k < len; k++) {
        u32 g = idx[a + k];
        if (g != FIXED) x[g] = 0.0f;
    }
}

// The block's sum of its threads' v into part[b], in C (the model's CACC):
// a shared-memory tree over a block of 256 threads, in `sh` (256 values of
// the kernel's shared memory); t is the thread, b the block. Every thread
// of the block calls it.
template <typename C> DEVICE void cost_partial(GLOBAL C* part, C v, SHARED_PTR C* sh, u32 t, u32 b) {
    sh[t] = v;
    BARRIER();
    for (u32 span = 128; span > 0; span >>= 1) {
        if (t < span) sh[t] += sh[t + span];
        BARRIER();
    }
    if (t == 0) part[b] = sh[0];
}

// cost[0] += the sum of part[0..m), in C, by one block of 256 threads,
// `sh` and t as cost_partial's: the cost (W) as C sums it, constraint after
// constraint.
template <typename C> DEVICE void cost_sum(GLOBAL const C* part, u32 m, GLOBAL W* cost, SHARED_PTR C* sh, u32 t) {
    C acc = 0.0f;
    for (u32 i = t; i < m; i += 256) acc += part[i];
    sh[t] = acc;
    BARRIER();
    for (u32 span = 128; span > 0; span >>= 1) {
        if (t < span) sh[t] += sh[t + span];
        BARRIER();
    }
    if (t == 0) cost[0] = W(C(cost[0]) + sh[0]);
}

// An entity's entry e of N parameters: (i, j), i <= j, of its tile's upper
// triangle (the first N (N + 1) / 2 entries, row by row), or i of its
// gradient (grad, the N after them).
struct EntityEntry {
    u32 i, j;
    bool grad;
};

DEVICE_INLINE EntityEntry entity_entry(u32 n, u32 e) {
    const u32 nt = n * (n + 1) / 2;
    EntityEntry x;
    x.i = 0;
    x.j = 0;
    x.grad = e >= nt;
    if (x.grad) {
        x.i = e - nt;
    } else {
        u32 left = e;
        while (left >= n - x.i) {
            left -= n - x.i;
            x.i++;
        }
        x.j = x.i + left;
    }
    return x;
}

// An entity's summed entry (entity_entry) into H or the gradient: gi and gj
// its parameters' global indices (gj unused for the gradient), tile the
// table's tiles, s the slot. A stored tile (TILE_STORE) gets zeros below
// its diagonal too.
DEVICE void entity_put(GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g, TileCols tile, u32 s, bool grad, u32 gi, u32 gj,
                       V acc) {
    if (grad) {
        g[gi] += acc;
    } else {
        u32 base = index_at(tile.base, s), sw = index_at(tile.sw, s), start = index_at(tile.at, s);
        u32 stride = sw & ~TILE_STORE;
        bool store = (sw & TILE_STORE) != 0;
        tile_put(h, base + (gj - start) * stride + (gi - start), acc, store);
        if (store && gi != gj) h[base + (gi - start) * stride + (gj - start)] = 0.0f;
    }
}

// One entity side's sums, one thread per (entity slot, listed entry) over
// `slots` slots: an entity of N parameters has N (N + 1) / 2 entries of its
// tile's upper triangle, then N of the gradient (entity_entry); the side
// lists in live[0..nlive] those whose parameters are live in some entity of
// its table (src/device.rs, side_entries), and a slot whose own parameter
// is fixed skips its entry. Entry (i, j) of the tile sums 2 d_i d_j, entry
// i of the gradient 2 r d_i, over the rows of the slot's instances
// inst[off[s]..off[s + 1]], its derivatives at roff in each row of rstride
// values of a record of R rows (the record's geometry, src/device.rs
// record_geometry: a side holds its derivatives up to its last parameter
// live in some entity). idx and tile are the entity array's global
// indices and tiles; t is the thread's global index. A slot without
// instances here writes nothing (its tile may be another side's to store).
// For entities of few instances; reduce_entity_block and
// reduce_entity_warp for many.
template <u32 N, u32 R>
DEVICE void reduce_entity(GLOBAL const F* RESTRICT rec, IndexCol off, IndexCol inst, GLOBAL const u32* RESTRICT idx,
                          TileCols tile, GLOBAL const u32* RESTRICT live, GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g,
                          u32 rstride, u32 roff, u32 slots, u32 nlive, u32 t) {
    if (t >= slots * nlive) return;
    u32 s = t / nlive;
    const EntityEntry x = entity_entry(N, live[t - s * nlive]);
    u32 q0 = index_at(off, s), q1 = index_at(off, s + 1);
    if (q0 == q1) return;
    u32 gi = idx[s * N + x.i];
    if (gi == FIXED) return;
    u32 gj = x.grad ? 0u : idx[s * N + x.j];
    if (!x.grad && gj == FIXED) return;
    // the entry's two values in a record row: dI dJ, or of the gradient dI
    // and the residual
    const u32 ci = roff + x.i, cj = x.grad ? 0u : roff + x.j;
    V acc = 0.0f;
    for (u32 q = q0; q < q1; q++) {
        // the instance's record at rec[at], its values read by 32-bit
        // indices (with a run-time stride, fewer instructions than a
        // pointer per row)
        const u32 at = index_at(inst, q) * (R * rstride);
#pragma unroll
        for (u32 row = 0; row < R; row++) acc = v_fma(acc, rec[at + row * rstride + ci], rec[at + row * rstride + cj]);
    }
    acc += acc;
    entity_put(h, g, tile, s, x.grad, gi, gj, acc);
}

// reduce_entity's sums for entities of many instances (a bundle
// adjustment's poses, each seen thousands of times), a block of bt threads
// per slot: block s sums slot s. Each thread sums every entry over the
// instances q0 + tid, q0 + tid + bt, ...; the warps' sums (warp_sum) meet
// in `sh` (bt / WARP times N (N + 1) / 2 + N values), and thread e of the
// block stores entry e as reduce_entity does. The serial chain of a slot is
// its instances over bt, not all its instances; each warp of the block
// sums all the entries once more, so a smaller block costs less a slot
// where the threads have few instances each (src/device.rs, side_sum).
// bt is a multiple of WARP, at most the block size `sh` was sized for. A
// side's record may hold fewer than N derivatives (up to its last
// parameter live in some entity): the loads of all N read on into the next
// values of the record, or into the slack past the record column's end
// (src/device.rs, REC's tail), for parameters fixed in every entity, whose
// entries are never stored. tid: the thread's index in its block.
template <u32 N, u32 R>
DEVICE void reduce_entity_block(GLOBAL const F* RESTRICT rec, IndexCol off, IndexCol inst,
                                GLOBAL const u32* RESTRICT idx, TileCols tile, GLOBAL V* RESTRICT h,
                                GLOBAL V* RESTRICT g, SHARED_PTR V* sh, u32 rstride, u32 roff, u32 slots, u32 s,
                                u32 tid, u32 bt) {
    const u32 nt = N * (N + 1) / 2;
    const u32 ne = nt + N;
    // uniform over the block: every thread returns, or none
    if (s >= slots) return;
    const u32 q0 = index_at(off, s), q1 = index_at(off, s + 1);
    if (q0 == q1) return;
    // an entity whose parameters are all fixed has nothing to sum
    bool live = false;
#pragma unroll
    for (u32 k = 0; k < N; k++) live = live || idx[s * N + k] != FIXED;
    if (!live) return;
    V acc[ne];
#pragma unroll
    for (u32 e = 0; e < ne; e++) acc[e] = 0.0f;
    for (u32 q = q0 + tid; q < q1; q += bt) {
        GLOBAL const F* r = rec + index_at(inst, q) * (R * rstride);
#pragma unroll
        for (u32 row = 0; row < R; row++) {
            GLOBAL const F* rr = r + row * rstride;
            GLOBAL const F* dd = rr + roff;
            F d[N];
#pragma unroll
            for (u32 k = 0; k < N; k++) d[k] = dd[k];
            const F res = rr[0];
#pragma unroll
            for (u32 i = 0; i < N; i++) {
#pragma unroll
                for (u32 j = i; j < N; j++) {
                    // entry (i, j): row i of the upper triangle starts at
                    // N + (N - 1) + ... over the rows before it
                    const u32 e = i * (2 * N - i + 1) / 2 + (j - i);
                    acc[e] = v_fma(acc[e], d[i], d[j]);
                }
                acc[nt + i] = v_fma(acc[nt + i], d[i], res);
            }
        }
    }
    const u32 warp = tid / WARP, lane = tid % WARP;
#pragma unroll
    for (u32 e = 0; e < ne; e++) {
        const V v = warp_sum(acc[e]);
        if (lane == 0) sh[warp * ne + e] = v;
    }
    BARRIER();
    for (u32 e = tid; e < ne; e += bt) {
        V sum = 0.0f;
        for (u32 w = 0; w < bt / WARP; w++) sum += sh[w * ne + e];
        sum += sum;
        const EntityEntry x = entity_entry(N, e);
        const u32 gi = idx[s * N + x.i];
        if (gi == FIXED) continue;
        const u32 gj = x.grad ? 0u : idx[s * N + x.j];
        if (!x.grad && gj == FIXED) continue;
        entity_put(h, g, tile, s, x.grad, gi, gj, sum);
    }
}

// reduce_entity's sums for wide entities of many instances (a camera of 16
// parameter slots seen thousands of times, of which its model refines a
// few), a warp per (slot, chunk of ENTRY_CHUNK listed entries): the side's
// live entries live[0..nlive], as reduce_entity takes them, a chunk of them
// a warp. The warp's lanes take the slot's instances in turn, each summing
// the chunk's entries; warp_sum adds up the lanes, and lane m stores the
// chunk's entry m as reduce_entity does. A thread holds ENTRY_CHUNK
// accumulators, where reduce_entity_block holds every entry of the entity.
// t is the thread's global index; a warp is uniform in its slot and chunk.
template <u32 N, u32 R>
DEVICE void reduce_entity_warp(GLOBAL const F* RESTRICT rec, IndexCol off, IndexCol inst,
                               GLOBAL const u32* RESTRICT idx, TileCols tile, GLOBAL const u32* RESTRICT live,
                               GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g, u32 rstride, u32 roff, u32 slots, u32 nlive,
                               u32 t) {
    const u32 chunks = (nlive + ENTRY_CHUNK - 1) / ENTRY_CHUNK;
    const u32 w = t / WARP;
    const u32 lane = t % WARP;
    // uniform over the warp: every lane returns, or none
    if (w >= slots * chunks) return;
    const u32 s = w / chunks;
    const u32 first = (w - s * chunks) * ENTRY_CHUNK;
    const u32 q0 = index_at(off, s), q1 = index_at(off, s + 1);
    if (q0 == q1) return;
    // the chunk's entries; past the list, entry (0, 0) summed and not stored
    u32 ei[ENTRY_CHUNK];
    u32 ej[ENTRY_CHUNK];
    bool eg[ENTRY_CHUNK];
    V acc[ENTRY_CHUNK];
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const EntityEntry x = entity_entry(N, first + m < nlive ? live[first + m] : 0u);
        ei[m] = x.i;
        ej[m] = x.j;
        eg[m] = x.grad;
        acc[m] = 0.0f;
    }
    for (u32 q = q0 + lane; q < q1; q += WARP) {
        const u32 at = index_at(inst, q) * (R * rstride);
#pragma unroll
        for (u32 row = 0; row < R; row++) {
            // the entry's two values in the row, as reduce_entity takes them
            const u32 rr = at + row * rstride;
#pragma unroll
            for (u32 m = 0; m < ENTRY_CHUNK; m++) acc[m] = v_fma(acc[m], rec[rr + roff + ei[m]], rec[rr + (eg[m] ? 0u : roff + ej[m])]);
        }
    }
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        V sum = warp_sum(acc[m]);
        if (lane != m || first + m >= nlive) continue;
        sum += sum;
        const u32 gi = idx[s * N + ei[m]];
        if (gi == FIXED) continue;
        const u32 gj = eg[m] ? 0u : idx[s * N + ej[m]];
        if (!eg[m] && gj == FIXED) continue;
        entity_put(h, g, tile, s, eg[m], gi, gj, sum);
    }
}

// Split long lists on a side with too few warps. Each stripe takes every
// parts-th group of 32 instances. One pair of kernels serves the whole
// model, with the geometry and stripe count passed at launch. Its registers
// are not capped: CUDA's compiler makes the loop over the instances, which
// reads an index column, much slower under the default cap.
KERNEL_THREADS_REGS(256) void k_entity_parts(GLOBAL const u8* B, GLOBAL const F* RESTRICT rec, u64 off_word,
                                             u64 inst_word, GLOBAL const u32* RESTRICT live, GLOBAL V* RESTRICT partial,
                                             u32 n, u32 rows, u32 rstride, u32 roff, u32 slots, u32 nlive, u32 parts) {
    const IndexCol off = index_col(B, off_word);
    const IndexCol inst = index_col(B, inst_word);
    const u32 chunks = (nlive + ENTRY_CHUNK - 1) / ENTRY_CHUNK;
    const u32 w = global_x() / WARP, lane = global_x() % WARP;
    const u32 chunk = w / parts, p = w % parts;
    const u32 s = chunk / chunks, first = (chunk % chunks) * ENTRY_CHUNK;
    if (s >= slots || index_at(off, s) == index_at(off, s + 1)) return;
    u32 ci[ENTRY_CHUNK], cj[ENTRY_CHUNK];
    V acc[ENTRY_CHUNK];
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const EntityEntry x = entity_entry(n, first + m < nlive ? live[first + m] : 0u);
        ci[m] = roff + x.i;
        cj[m] = x.grad ? 0u : roff + x.j;
        acc[m] = 0.0f;
    }
    // A wide index keeps the last stripe's increment from wrapping.
    for (u64 q = u64(index_at(off, s)) + p * WARP + lane; q < index_at(off, s + 1); q += parts * WARP) {
        const u64 at = u64(index_at(inst, q)) * rows * rstride;
        for (u32 row = 0; row < rows; row++) {
            const u64 rr = at + u64(row) * rstride;
#pragma unroll
            for (u32 m = 0; m < ENTRY_CHUNK; m++) acc[m] = v_fma(acc[m], rec[rr + ci[m]], rec[rr + cj[m]]);
        }
    }
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const V sum = warp_sum(acc[m]);
        if (lane == m && first + m < nlive) partial[(s * nlive + first + m) * parts + p] = sum;
    }
}

// One warp per output. Empty slots left no partials and must not write.
KERNEL_THREADS(256) void k_entity_finish(GLOBAL const u8* B, GLOBAL const V* RESTRICT partial, u64 off_word,
                                         GLOBAL const u32* RESTRICT idx, u64 tile_base, u64 tile_sw, u64 tile_at,
                                         GLOBAL const u32* RESTRICT live, GLOBAL V* RESTRICT h, GLOBAL V* RESTRICT g,
                                         u32 n, u32 slots, u32 nlive, u32 parts) {
    const IndexCol off = index_col(B, off_word);
    const TileCols tile = tile_cols(B, tile_base, tile_sw, tile_at);
    const u32 w = global_x() / WARP, lane = global_x() % WARP;
    if (w >= slots * nlive) return;
    const u32 s = w / nlive;
    if (index_at(off, s) == index_at(off, s + 1)) return;
    V v = 0.0f;
    for (u32 p = lane; p < parts; p += WARP) v += partial[w * parts + p];
    const V sum = warp_sum(v);
    if (lane != 0) return;
    const EntityEntry x = entity_entry(n, live[w % nlive]);
    const u32 gi = idx[s * n + x.i];
    if (gi == FIXED) return;
    const u32 gj = x.grad ? 0u : idx[s * n + x.j];
    if (gj == FIXED) return;
    entity_put(h, g, tile, s, x.grad, gi, gj, sum + sum);
}

// Entry (i, j)'s products in a record row, A's derivatives at da and B's at
// db, added to acc: dA_i dB_j; of an instance reversed (its A the slot's B)
// dA_j dB_i; of an aliased slot both.
DEVICE V cross_fma(V acc, GLOBAL const F* RESTRICT da, GLOBAL const F* RESTRICT db, u32 i, u32 j, bool alias,
                   bool reversed) {
    if (alias) {
        acc = v_fma(acc, da[i], db[j]);
        return v_fma(acc, da[j], db[i]);
    }
    const u32 ia = reversed ? j : i;
    const u32 jb = reversed ? i : j;
    return v_fma(acc, da[ia], db[jb]);
}

// Puts the sum of the entry of global parameters (gi, gj) into its cross
// slot's tile (base and sw: the slot's of tile_x and tile_x_sw): an aliased
// slot's into the entity's own tile, its upper triangle, added to; the
// others as tile_put puts them, the side of the lower first live index on
// the tile's rows. The sides are those of the instance the sum starts from:
// another constraint's, of the same slot, may have them the other way
// round.
DEVICE void cross_put(GLOBAL V* RESTRICT h, u32 base, u32 sw, u32 start_a, u32 start_b, bool alias, u32 gi, u32 gj,
                      V sum) {
    const u32 stride = sw & ~TILE_STORE;
    if (alias) {
        const u32 lo = (gi < gj ? gi : gj) - start_a, hi = (gi < gj ? gj : gi) - start_a;
        h[base + hi * stride + lo] += sum;
    } else {
        const u32 ra = gi - start_a;
        const u32 cb = gj - start_b;
        tile_put(h, start_a < start_b ? base + cb * stride + ra : base + ra * stride + cb, sum, (sw & TILE_STORE) != 0);
    }
}

// One cross array's sums, a thread per (cross slot, chunk of C listed
// entries) over `slots` slots, the slot's words loaded once for the chunk
// (C is the device's CROSS_CHUNK, src/device.rs cross_chunk_on): the
// entries live[0..nlive], i | j << 16, those whose parameters are live in
// some entity of each side (src/device.rs, cross_entries); a slot whose
// own parameter is fixed skips its entry.
// Entry (i, j): 2 dA_i dB_j summed over the rows of the slot's instances
// inst[off[x]..off[x + 1]] (one pair of entities, sa and sb those of the
// first, per slot), into the slot's cross tile (where it starts in tile_x,
// its stride with TILE_STORE in tile_x_sw), between the live parameters of
// the entities (global indices idx_a, idx_b; first live ones in first_a,
// first_b). A's derivatives sit at roffa in each row of rstride values, B's
// at roffb. An instance of the pair the other way round (its A the first's
// B: two entities of one array, NA = NB) adds dA_j dB_i.
// A slot whose two sides are one entity (aliased refs) sums into that
// entity's own tile, the upper triangle: (i, j) and (j, i) land in one
// cell, which the thread of i <= j sums, dA_i dB_j + dA_j dB_i (2 dA_i dB_i
// on the diagonal); that tile has the entity's sides as writers too, so it
// is added to. A cross tile with this kernel its only writer (TILE_STORE)
// is stored. t is the thread's global index.
template <u32 NA, u32 NB, u32 R, u32 C>
DEVICE void reduce_cross(GLOBAL const F* RESTRICT rec, IndexCol off, IndexCol inst, IndexCol slot_a, IndexCol slot_b,
                         GLOBAL const u32* RESTRICT idx_a, IndexCol first_a, GLOBAL const u32* RESTRICT idx_b,
                         IndexCol first_b, IndexCol tile_x, IndexCol tile_x_sw, GLOBAL const u32* RESTRICT live,
                         GLOBAL V* RESTRICT h, u32 rstride, u32 roffa, u32 roffb, u32 slots, u32 nlive, u32 t) {
    const u32 chunks = (nlive + C - 1) / C;
    if (t >= slots * chunks) return;
    const u32 x = t / chunks;
    const u32 first = (t - x * chunks) * C;
    const u32 q0 = index_at(off, x), q1 = index_at(off, x + 1);
    if (q0 == q1) return;
    const u32 o = index_at(inst, q0);
    const u32 sa = slot_at(slot_a, o), sb = slot_at(slot_b, o);
    const u32 start_a = index_at(first_a, sa), start_b = index_at(first_b, sb);
    const bool alias = NA == NB && start_a == start_b;
    // the chunk's entries (past the list, entry (0, 0), summed and not
    // stored) and, bit m of `keep`, whether the slot stores entry m: both
    // parameters live in its entities, i <= j in an aliased slot. A chunk
    // the slot stores nothing of returns before its sums.
    u32 ei[C];
    u32 ej[C];
    V acc[C];
    u32 keep = 0;
#pragma unroll
    for (u32 m = 0; m < C; m++) {
        const u32 entry = first + m < nlive ? live[first + m] : 0u;
        ei[m] = entry & 0xffffu;
        ej[m] = entry >> 16;
        acc[m] = 0.0f;
        const u32 gi = idx_a[sa * NA + ei[m]], gj = idx_b[sb * NB + ej[m]];
        if (first + m < nlive && gi != FIXED && gj != FIXED && !(alias && ei[m] > ej[m])) keep |= 1u << m;
    }
    if (keep == 0) return;
    const u32 base = index_at(tile_x, x), sw = index_at(tile_x_sw, x);
    // an aliased slot's loop and the others', each with its products fixed
    if (alias) {
        for (u32 q = q0; q < q1; q++) {
            GLOBAL const F* r = rec + index_at(inst, q) * (R * rstride);
#pragma unroll
            for (u32 row = 0; row < R; row++) {
                GLOBAL const F* rr = r + row * rstride;
#pragma unroll
                for (u32 m = 0; m < C; m++) acc[m] = cross_fma(acc[m], rr + roffa, rr + roffb, ei[m], ej[m], true, false);
            }
        }
    } else {
        for (u32 q = q0; q < q1; q++) {
            GLOBAL const F* r = rec + index_at(inst, q) * (R * rstride);
            const bool reversed = NA == NB && slot_at(slot_a, index_at(inst, q)) != sa;
#pragma unroll
            for (u32 row = 0; row < R; row++) {
                GLOBAL const F* rr = r + row * rstride;
#pragma unroll
                for (u32 m = 0; m < C; m++) acc[m] = cross_fma(acc[m], rr + roffa, rr + roffb, ei[m], ej[m], false, reversed);
            }
        }
    }
#pragma unroll
    for (u32 m = 0; m < C; m++) {
        if ((keep >> m & 1u) == 0) continue;
        cross_put(h, base, sw, start_a, start_b, alias, idx_a[sa * NA + ei[m]], idx_b[sb * NB + ej[m]], acc[m] + acc[m]);
    }
}

// reduce_cross's sums for cross slots of many instances (a pose and its
// camera, one pair per image, seen thousands of times), a warp per (cross
// slot, chunk of ENTRY_CHUNK listed entries), as reduce_entity_warp does for
// entities: the warp's lanes take the slot's instances in turn, each summing
// the chunk's entries, the reversed instances and an aliased slot as
// reduce_cross takes them; warp_sum adds up the lanes, and lane m stores
// the chunk's entry m as reduce_cross does. t is the thread's global index;
// a warp is uniform in its slot and chunk.
template <u32 NA, u32 NB, u32 R>
DEVICE void reduce_cross_warp(GLOBAL const F* RESTRICT rec, IndexCol off, IndexCol inst, IndexCol slot_a,
                              IndexCol slot_b, GLOBAL const u32* RESTRICT idx_a, IndexCol first_a,
                              GLOBAL const u32* RESTRICT idx_b, IndexCol first_b, IndexCol tile_x,
                              IndexCol tile_x_sw, GLOBAL const u32* RESTRICT live, GLOBAL V* RESTRICT h, u32 rstride,
                              u32 roffa, u32 roffb, u32 slots, u32 nlive, u32 t) {
    const u32 chunks = (nlive + ENTRY_CHUNK - 1) / ENTRY_CHUNK;
    const u32 w = t / WARP;
    const u32 lane = t % WARP;
    // uniform over the warp: every lane returns, or none
    if (w >= slots * chunks) return;
    const u32 x = w / chunks;
    const u32 first = (w - x * chunks) * ENTRY_CHUNK;
    const u32 q0 = index_at(off, x), q1 = index_at(off, x + 1);
    if (q0 == q1) return;
    const u32 o = index_at(inst, q0);
    const u32 sa = slot_at(slot_a, o), sb = slot_at(slot_b, o);
    const u32 start_a = index_at(first_a, sa), start_b = index_at(first_b, sb);
    const bool alias = NA == NB && start_a == start_b;
    // the chunk's entries; past the list, entry (0, 0) summed and not stored
    u32 ei[ENTRY_CHUNK];
    u32 ej[ENTRY_CHUNK];
    V acc[ENTRY_CHUNK];
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const u32 entry = first + m < nlive ? live[first + m] : 0u;
        ei[m] = entry & 0xffffu;
        ej[m] = entry >> 16;
        acc[m] = 0.0f;
    }
    for (u32 q = q0 + lane; q < q1; q += WARP) {
        GLOBAL const F* r = rec + index_at(inst, q) * (R * rstride);
        const bool reversed = !alias && NA == NB && slot_at(slot_a, index_at(inst, q)) != sa;
#pragma unroll
        for (u32 row = 0; row < R; row++) {
            GLOBAL const F* rr = r + row * rstride;
            GLOBAL const F* da = rr + roffa;
            GLOBAL const F* db = rr + roffb;
#pragma unroll
            for (u32 m = 0; m < ENTRY_CHUNK; m++) acc[m] = cross_fma(acc[m], da, db, ei[m], ej[m], alias, reversed);
        }
    }
    const u32 base = index_at(tile_x, x), sw = index_at(tile_x_sw, x);
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const V sum = warp_sum(acc[m]);
        if (lane != m || first + m >= nlive) continue;
        const u32 gi = idx_a[sa * NA + ei[m]];
        const u32 gj = idx_b[sb * NB + ej[m]];
        if (gi == FIXED || gj == FIXED) continue;
        if (alias && ei[m] > ej[m]) continue;
        cross_put(h, base, sw, start_a, start_b, alias, gi, gj, sum + sum);
    }
}

// Split long cross lists, as k_entity_parts splits a side's: a warp per
// (cross slot, chunk of ENTRY_CHUNK listed entries, stripe), stripe p
// taking every parts-th group of 32 of the slot's instances, the products
// as reduce_cross_warp takes them. na and nb are the sides' entity widths
// (reduce_cross_warp's NA and NB): when equal, an instance may be reversed
// and a slot aliased. One pair of kernels serves the whole model, with the
// geometry and stripe count passed at launch. Its registers are not capped,
// as k_entity_parts' are not.
KERNEL_THREADS_REGS(256) void k_cross_parts(GLOBAL const u8* B, GLOBAL const F* RESTRICT rec, u64 off_word,
                                            u64 inst_word, u64 slot_a_word, u64 slot_b_word, u64 first_a_word,
                                            u64 first_b_word, GLOBAL const u32* RESTRICT live,
                                            GLOBAL V* RESTRICT partial, u32 na, u32 nb, u32 rows, u32 rstride, u32 roffa,
                                            u32 roffb, u32 slots, u32 nlive, u32 parts) {
    const IndexCol off = index_col(B, off_word);
    const IndexCol inst = index_col(B, inst_word);
    const IndexCol slot_a = index_col(B, slot_a_word);
    const IndexCol slot_b = index_col(B, slot_b_word);
    const IndexCol first_a = index_col(B, first_a_word);
    const IndexCol first_b = index_col(B, first_b_word);
    const u32 chunks = (nlive + ENTRY_CHUNK - 1) / ENTRY_CHUNK;
    const u32 w = global_x() / WARP, lane = global_x() % WARP;
    const u32 chunk = w / parts, p = w % parts;
    const u32 x = chunk / chunks, first = (chunk % chunks) * ENTRY_CHUNK;
    if (x >= slots || index_at(off, x) == index_at(off, x + 1)) return;
    const u32 o = index_at(inst, index_at(off, x));
    const u32 sa = slot_at(slot_a, o), sb = slot_at(slot_b, o);
    const bool alias = na == nb && index_at(first_a, sa) == index_at(first_b, sb);
    // the chunk's entries; past the list, entry (0, 0) summed and not stored
    u32 ei[ENTRY_CHUNK], ej[ENTRY_CHUNK];
    V acc[ENTRY_CHUNK];
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const u32 entry = first + m < nlive ? live[first + m] : 0u;
        ei[m] = entry & 0xffffu;
        ej[m] = entry >> 16;
        acc[m] = 0.0f;
    }
    // A wide index keeps the last stripe's increment from wrapping.
    for (u64 q = u64(index_at(off, x)) + p * WARP + lane; q < index_at(off, x + 1); q += parts * WARP) {
        const u32 k = index_at(inst, q);
        const bool reversed = !alias && na == nb && slot_at(slot_a, k) != sa;
        const u64 at = u64(k) * rows * rstride;
        for (u32 row = 0; row < rows; row++) {
            GLOBAL const F* rr = rec + at + u64(row) * rstride;
#pragma unroll
            for (u32 m = 0; m < ENTRY_CHUNK; m++) acc[m] = cross_fma(acc[m], rr + roffa, rr + roffb, ei[m], ej[m], alias, reversed);
        }
    }
#pragma unroll
    for (u32 m = 0; m < ENTRY_CHUNK; m++) {
        const V sum = warp_sum(acc[m]);
        if (lane == m && first + m < nlive) partial[(x * nlive + first + m) * parts + p] = sum;
    }
}

// k_cross_parts' stripes summed, a warp per (cross slot, listed entry), and
// put as reduce_cross_warp puts them. Empty slots left no partials and must
// not write.
KERNEL_THREADS(256) void k_cross_finish(GLOBAL const u8* B, GLOBAL const V* RESTRICT partial, u64 off_word,
                                        u64 inst_word, u64 slot_a_word, u64 slot_b_word,
                                        GLOBAL const u32* RESTRICT idx_a, u64 first_a_word,
                                        GLOBAL const u32* RESTRICT idx_b, u64 first_b_word, u64 tile_x_word,
                                        u64 tile_x_sw_word, GLOBAL const u32* RESTRICT live, GLOBAL V* RESTRICT h,
                                        u32 na, u32 nb, u32 slots, u32 nlive, u32 parts) {
    const IndexCol off = index_col(B, off_word);
    const IndexCol inst = index_col(B, inst_word);
    const IndexCol slot_a = index_col(B, slot_a_word);
    const IndexCol slot_b = index_col(B, slot_b_word);
    const IndexCol first_a = index_col(B, first_a_word);
    const IndexCol first_b = index_col(B, first_b_word);
    const IndexCol tile_x = index_col(B, tile_x_word);
    const IndexCol tile_x_sw = index_col(B, tile_x_sw_word);
    const u32 w = global_x() / WARP, lane = global_x() % WARP;
    if (w >= slots * nlive) return;
    const u32 x = w / nlive;
    if (index_at(off, x) == index_at(off, x + 1)) return;
    V v = 0.0f;
    for (u32 p = lane; p < parts; p += WARP) v += partial[w * parts + p];
    const V sum = warp_sum(v);
    if (lane != 0) return;
    const u32 o = index_at(inst, index_at(off, x));
    const u32 sa = slot_at(slot_a, o), sb = slot_at(slot_b, o);
    const u32 start_a = index_at(first_a, sa), start_b = index_at(first_b, sb);
    const bool alias = na == nb && start_a == start_b;
    const u32 entry = live[w - x * nlive];
    const u32 ei = entry & 0xffffu, ej = entry >> 16;
    const u32 gi = idx_a[sa * na + ei], gj = idx_b[sb * nb + ej];
    if (gi == FIXED || gj == FIXED || (alias && ei > ej)) return;
    cross_put(h, index_at(tile_x, x), index_at(tile_x_sw, x), start_a, start_b, alias, gi, gj, sum + sum);
}

// The layout table: the byte offset of each of a model's ARAEL_COLS columns
// in its block, a launch's parameter (TABLE_PARAM(ArgLayout) L) in every
// generated constraint kernel.
#ifdef ARAEL_COLS
struct ArgLayout {
    u64 w[ARAEL_COLS];
};
#endif

// A column: block base plus the byte offset in slot k of the table L, as T
// (COL_MUT: writable). The generated constraint kernels read every column
// this way.
#define COL(base, T, k) ((GLOBAL const T*)((base) + L.w[ARAEL_COL_##k]))
#define COL_MUT(base, T, k) ((GLOBAL T*)((base) + L.w[ARAEL_COL_##k]))
// An index column (IndexCol) and an entity table's tiles (TileCols).
#define COL_INDEX(base, k) index_col(base, L.w[ARAEL_COL_##k])
#define COL_TILES(base, k) tile_cols(base, L.w[ARAEL_COL_##k], L.w[ARAEL_COL_##k##_SW], L.w[ARAEL_COL_##k##_AT])
