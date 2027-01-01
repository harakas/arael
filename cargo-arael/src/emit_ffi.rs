//! Rust FFI shim emitter: `#[no_mangle] extern "C"` functions over the
//! model, compiled in the generated capi crate (edition 2021, so no
//! inner unsafe blocks are needed). The surface is pure C ABI -- it
//! serves both the C++ header and the Python ctypes module.
//!
//! Field coverage: scalar and math-typed data and params, euler /
//! quaternion rotation params (typed `.value` access -- the documented
//! set-before / read-after fields), built-in components (TransformParam
//! translation+rotation, UnitVecParam unit), user components and nested
//! sub-models (pointer accessors + their own field surface), refs
//! (packed u32 transport), Option entities, and vec / deque / arena
//! collections at any depth.
//!
//! Every collection also carries the fast construction path: `push_n`
//! (`push_back_n` / `push_front_n` on a deque) appending elements from
//! slot records, and per-leaf `set_<leaf>_n` / `get_<leaf>_n` moving
//! one column of a contiguous index range through a strided pointer.
//! The leaf list comes from `crate::leaves`, shared with the Python
//! emitter.

use crate::ir::{Field, Model, Type, snake};
use crate::leaves::{Leaf, LeafTy, leaves, mask_words, record_slots};

/// The function that gives a SchurGroupingStatus its tag, pasted into the C
/// and the WebAssembly shim. tests/grouping_status.rs compiles the same file.
pub(crate) const GROUPING_STATUS_TAG: &str = include_str!("grouping_status_tag.rs");

fn scalar_c(of: &str) -> Option<&'static str> {
    Some(match of {
        "f64" => "f64",
        "f32" => "f32",
        "bool" => "bool",
        "u32" => "u32",
        "i32" => "i32",
        _ => return None,
    })
}

/// Math type -> its `#[repr(C)]` mirror in the shim.
fn math_mirror(of: &str) -> Option<String> {
    Some(match of {
        "vect2f" => "CVec2F32".to_string(),
        "vect2d" => "CVec2F64".to_string(),
        "vect3f" => "CVec3F32".to_string(),
        "vect3d" => "CVec3F64".to_string(),
        "matrix2f" => "CMat2F32".to_string(),
        "matrix2d" => "CMat2F64".to_string(),
        "matrix3f" => "CMat3F32".to_string(),
        "matrix3d" => "CMat3F64".to_string(),
        "quaternf" => "CQuatF32".to_string(),
        "quaternd" => "CQuatF64".to_string(),
        _ => return Some(ndim_mirror_name(&crate::ir::ndim_math(of)?)),
    })
}

/// Whether a `data` or `param` field of this type has accessors.
pub(crate) fn has_accessor(of: &str) -> bool {
    scalar_c(of).is_some() || math_mirror(of).is_some()
}

/// Mirror struct name of an N-dimensional math instantiation:
/// ("f64", [4]) -> CVecF64x4, ("f32", [2, 4]) -> CMatF32x2x4.
pub(crate) fn ndim_mirror_name((scalar, dims): &(String, Vec<usize>)) -> String {
    let sc = if scalar == "f32" { "F32" } else { "F64" };
    match dims.len() {
        1 => format!("CVec{}x{}", sc, dims[0]),
        _ => format!("CMat{}x{}x{}", sc, dims[0], dims[1]),
    }
}

/// Mirror definitions for every N-dimensional vect/matrix instantiation
/// the model's fields use, deduplicated. Appended after the fixed
/// MIRRORS block.
fn ndim_mirrors(model: &Model) -> String {
    let mut seen: std::collections::BTreeSet<(String, Vec<usize>)> =
        std::collections::BTreeSet::new();
    for ty in model.types.values() {
        for f in &ty.fields {
            if !matches!(f.kind.as_str(), "data" | "param") { continue; }
            if let Some(inst) = crate::ir::ndim_math(f.of.as_deref().unwrap_or("")) {
                seen.insert(inst);
            }
        }
    }
    let mut out = String::new();
    for inst in &seen {
        let name = ndim_mirror_name(inst);
        let (scalar, dims) = inst;
        if dims.len() == 1 {
            let n = dims[0];
            out.push_str(&format!(r#"#[repr(C)]
#[derive(Clone, Copy)]
pub struct {name} {{ pub e: [{scalar}; {n}] }}
impl From<arael::vect::vect<{scalar}, {n}>> for {name} {{
    fn from(v: arael::vect::vect<{scalar}, {n}>) -> Self {{ Self {{ e: v.e }} }}
}}
impl From<{name}> for arael::vect::vect<{scalar}, {n}> {{
    fn from(v: {name}) -> Self {{ arael::vect::vect {{ e: v.e }} }}
}}
"#));
        } else {
            let (r, c) = (dims[0], dims[1]);
            out.push_str(&format!(r#"#[repr(C)]
#[derive(Clone, Copy)]
pub struct {name} {{ pub m: [[{scalar}; {c}]; {r}] }}
impl From<arael::matrix::matrix<{scalar}, {r}, {c}>> for {name} {{
    fn from(v: arael::matrix::matrix<{scalar}, {r}, {c}>) -> Self {{
        Self {{ m: std::array::from_fn(|i| v.rows[i].e) }}
    }}
}}
impl From<{name}> for arael::matrix::matrix<{scalar}, {r}, {c}> {{
    fn from(v: {name}) -> Self {{
        arael::matrix::matrix {{ rows: std::array::from_fn(|i| arael::vect::vect {{ e: v.m[i] }}) }}
    }}
}}
"#));
        }
    }
    out
}

/// The repr(C) mirror types and their conversions, emitted once.
const MIRRORS: &str = r#"
macro_rules! c_vec2 {
    ($name:ident, $t:ty) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name { pub x: $t, pub y: $t }
        impl From<arael::vect::vect2<$t>> for $name {
            fn from(v: arael::vect::vect2<$t>) -> Self { Self { x: v.x, y: v.y } }
        }
        impl From<$name> for arael::vect::vect2<$t> {
            fn from(v: $name) -> Self { arael::vect::vect2::new(v.x, v.y) }
        }
    };
}
macro_rules! c_vec3 {
    ($name:ident, $t:ty) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name { pub x: $t, pub y: $t, pub z: $t }
        impl From<arael::vect::vect3<$t>> for $name {
            fn from(v: arael::vect::vect3<$t>) -> Self { Self { x: v.x, y: v.y, z: v.z } }
        }
        impl From<$name> for arael::vect::vect3<$t> {
            fn from(v: $name) -> Self { arael::vect::vect3::new(v.x, v.y, v.z) }
        }
    };
}
macro_rules! c_mat2 {
    ($name:ident, $t:ty) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name { pub m: [[$t; 2]; 2] }
        impl From<arael::matrix::matrix2<$t>> for $name {
            fn from(v: arael::matrix::matrix2<$t>) -> Self {
                Self { m: [[v.rows[0].x, v.rows[0].y], [v.rows[1].x, v.rows[1].y]] }
            }
        }
        impl From<$name> for arael::matrix::matrix2<$t> {
            fn from(v: $name) -> Self {
                arael::matrix::matrix2::from_elements(v.m[0][0], v.m[0][1], v.m[1][0], v.m[1][1])
            }
        }
    };
}
macro_rules! c_mat3 {
    ($name:ident, $t:ty) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name { pub m: [[$t; 3]; 3] }
        impl From<arael::matrix::matrix3<$t>> for $name {
            fn from(v: arael::matrix::matrix3<$t>) -> Self {
                Self { m: [
                    [v.rows[0].x, v.rows[0].y, v.rows[0].z],
                    [v.rows[1].x, v.rows[1].y, v.rows[1].z],
                    [v.rows[2].x, v.rows[2].y, v.rows[2].z],
                ] }
            }
        }
        impl From<$name> for arael::matrix::matrix3<$t> {
            fn from(v: $name) -> Self { arael::matrix::matrix3::from_array(v.m) }
        }
    };
}
macro_rules! c_quat {
    ($name:ident, $t:ty) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name { pub t: $t, pub x: $t, pub y: $t, pub z: $t }
        impl From<arael::quatern::quatern<$t>> for $name {
            fn from(q: arael::quatern::quatern<$t>) -> Self {
                Self { t: q.t, x: q.v.x, y: q.v.y, z: q.v.z }
            }
        }
        impl From<$name> for arael::quatern::quatern<$t> {
            fn from(q: $name) -> Self {
                arael::quatern::quatern::new(q.t, arael::vect::vect3::new(q.x, q.y, q.z))
            }
        }
    };
}
c_vec2!(CVec2F32, f32);
c_vec2!(CVec2F64, f64);
c_vec3!(CVec3F32, f32);
c_vec3!(CVec3F64, f64);
c_mat2!(CMat2F32, f32);
c_mat2!(CMat2F64, f64);
c_mat3!(CMat3F32, f32);
c_mat3!(CMat3F64, f64);
c_quat!(CQuatF32, f32);
c_quat!(CQuatF64, f64);
"#;

enum Flavor {
    Refs,
    Std,
}

fn vec_flavor(f: &Field) -> Result<Flavor, String> {
    let sp = f.spelled.as_deref().unwrap_or("");
    if sp.starts_with("refs::Vec<") || sp.contains("::refs::Vec<") {
        Ok(Flavor::Refs)
    } else if sp.starts_with("std::vec::Vec<") {
        Ok(Flavor::Std)
    } else {
        Err(format!(
            "collection `{}` spelled `{}`: spell it `refs::Vec<..>` or `std::vec::Vec<..>` \
             so the generator knows the container flavor",
            f.name, sp))
    }
}

fn unsupported(type_name: &str, f: &Field) -> String {
    format!("`{}.{}` kind `{}` (of {:?}) is not supported by cargo-arael yet",
        type_name, f.name, f.kind, f.of)
}

/// Simple get/set pair.
fn rw(out: &mut String, prefix: &str, name: &str, ptr_ty: &str, access: &str,
      c_ty: &str, get_expr: &str, set_stmt: &str) {
    out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {prefix}_{name}(p: *const {ptr_ty}) -> {c_ty} {{
    {get_expr}
}}
#[no_mangle]
pub unsafe extern \"C\" fn {prefix}_set_{name}(p: *mut {ptr_ty}, v: {c_ty}) {{
    {set_stmt}
}}
"));
    let _ = access;
}

/// Slot value `j` of a record read as `ty` (f64 bits, or the integer
/// in the low bytes).
fn slot_expr(ty: &LeafTy, j: usize) -> String {
    match ty {
        LeafTy::F64 => format!("f64::from_bits(*s.add({j}))"),
        LeafTy::F32 => format!("f64::from_bits(*s.add({j})) as f32"),
        LeafTy::U32 => format!("*s.add({j}) as u32"),
        LeafTy::I32 => format!("*s.add({j}) as i32"),
        LeafTy::Bool => format!("*s.add({j}) != 0"),
        LeafTy::Ref => format!("arael::refs::Ref::from_raw(*s.add({j}) as u32)"),
        LeafTy::Math { scalar, n, mirror, .. } => {
            let cast = if scalar == "f32" { " as f32" } else { "" };
            let comps: Vec<String> = (0..*n)
                .map(|k| format!("f64::from_bits(*s.add({})){cast}", j + k))
                .collect();
            format!("std::mem::transmute::<[{scalar}; {n}], {mirror}>([{}]).into()",
                comps.join(", "))
        }
    }
}

/// The slot-record assigner of one surfaced type: `push_n` calls it
/// per record over a `Default::default()` element, so an unmasked leaf
/// keeps the value the Rust type defines.
fn assign_slots_fn(out: &mut String, model: &Model, tn: &str, t: &Type) {
    let lv = leaves(model, t);
    let words = mask_words(lv.len());
    let mut body = String::new();
    let mut j = words;
    for (i, l) in lv.iter().enumerate() {
        body.push_str(&format!(
"    if *s.add({}) & (1u64 << {}) != 0 {{
        e.{} = {};
    }}
", i / 64, i % 64, l.access, slot_expr(&l.ty, j)));
        j += l.ty.slots();
    }
    if lv.is_empty() {
        body.push_str("    let _ = (e, s);\n");
    }
    out.push_str(&format!(
"
/// Assigns a slot record's masked leaves onto a `{tn}`: {words} mask
/// word(s), then {} slot(s), one per leaf in field order.
#[allow(dead_code)]
unsafe fn assign_slots_{}(e: &mut {tn}, s: *const u64) {{
{body}}}
", j - words, snake(tn)));
}

/// Column write of one leaf from `src: *const T`.
fn column_set_expr(ty: &LeafTy) -> String {
    match ty {
        LeafTy::F64 | LeafTy::F32 | LeafTy::U32 | LeafTy::I32 =>
            "std::ptr::read_unaligned(src)".to_string(),
        LeafTy::Bool => "std::ptr::read_unaligned(src) != 0".to_string(),
        LeafTy::Ref => "arael::refs::Ref::from_raw(std::ptr::read_unaligned(src))".to_string(),
        LeafTy::Math { scalar, n, mirror, .. } => format!(
            "std::mem::transmute::<[{scalar}; {n}], {mirror}>(\
             std::ptr::read_unaligned(src as *const [{scalar}; {n}])).into()"),
    }
}

/// Column read of one leaf (`value`) into `dst: *mut T`.
fn column_get_stmt(ty: &LeafTy, value: &str) -> String {
    match ty {
        LeafTy::F64 | LeafTy::F32 | LeafTy::U32 | LeafTy::I32 =>
            format!("std::ptr::write_unaligned(dst, {value});"),
        LeafTy::Bool => format!("std::ptr::write_unaligned(dst, {value} as u8);"),
        LeafTy::Ref => format!("std::ptr::write_unaligned(dst, {value}.to_raw());"),
        LeafTy::Math { scalar, n, mirror, .. } => format!(
            "let mv: {mirror} = {value}.into();
        std::ptr::write_unaligned(dst as *mut [{scalar}; {n}], \
             std::mem::transmute::<{mirror}, [{scalar}; {n}]>(mv));"),
    }
}

/// The per-leaf column functions of an index-addressable collection.
fn column_fns(out: &mut String, fn_prefix: &str, owner: &str, access: &str,
              field: &str, lv: &[Leaf]) {
    for l in lv {
        let t = l.ty.column_c();
        let leaf = &l.name;
        let value = format!("m[start + i].{}", l.access);
        out.push_str(&format!(
"/// Sets `{leaf}` on elements `start..start + n` from values `stride` bytes
/// apart (0 broadcasts one value); false when the range exceeds the collection.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_set_{leaf}_n(
    p: *mut {owner}, start: u32, v: *const {t}, n: u32, stride: i64) -> bool {{
    let m = &mut {access}.{field};
    let (start, n) = (start as usize, n as usize);
    if start + n > m.len() {{
        return false;
    }}
    for i in 0..n {{
        let src = (v as *const u8).offset((i as i64 * stride) as isize) as *const {t};
        m[start + i].{} = {};
    }}
    true
}}
/// Reads `{leaf}` of elements `start..start + n` into slots `stride` bytes
/// apart; false when the range exceeds the collection.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_get_{leaf}_n(
    p: *const {owner}, start: u32, out: *mut {t}, n: u32, stride: i64) -> bool {{
    let m = &{access}.{field};
    let (start, n) = (start as usize, n as usize);
    if start + n > m.len() {{
        return false;
    }}
    for i in 0..n {{
        let dst = (out as *mut u8).offset((i as i64 * stride) as isize) as *mut {t};
        {}
    }}
    true
}}
", l.access, column_set_expr(&l.ty), column_get_stmt(&l.ty, &value)));
    }
}

/// `get_refs_n` of a refs-flavoured, index-addressable collection: the
/// packed refs of an index range in one call.
fn refs_fn(out: &mut String, fn_prefix: &str, owner: &str, access: &str, field: &str) {
    out.push_str(&format!(
"/// Packed refs of elements `start..start + n`, in index order; false when
/// the range exceeds the collection.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_get_refs_n(
    p: *const {owner}, start: u32, out: *mut u32, n: u32) -> bool {{
    let m = &{access}.{field};
    let (start, n) = (start as usize, n as usize);
    if start + n > m.len() {{
        return false;
    }}
    for i in 0..n {{
        *out.add(i) = m.ref_at(start + i).to_raw();
    }}
    true
}}
"));
}

/// The fast construction path of one collection: the slot-record push
/// and, where elements are index-addressable, the column functions.
fn collection_fast_fns(
    out: &mut String,
    model: &Model,
    fn_prefix: &str,
    owner: &str,
    access: &str,
    f: &Field,
) -> Result<(), String> {
    let field = &f.name;
    let elem = f.of.as_deref().ok_or("collection without element")?;
    let elem_ty = model.types.get(elem)
        .ok_or_else(|| format!("collection `{field}`: element type `{elem}` not in sidecar"))?;
    let lv = leaves(model, elem_ty);
    let slots = record_slots(&lv);
    let assign = format!("assign_slots_{}", snake(elem));
    let container = f.container.as_deref().unwrap_or("vec");
    let build = format!(
"        let mut e: {elem} = Default::default();
        if !slots.is_null() {{
            {assign}(&mut e, slots.add(i * {slots}));
        }}");
    let doc = format!(
"/// Appends `n` elements built from `n` slot records of {slots} u64 each (mask
/// word(s), then one slot per leaf), or `n` defaults when `slots` is null.");
    match container {
        "vec" => {
            let key = match vec_flavor(f)? {
                Flavor::Refs => "if n == 0 { u32::MAX } else { m.ref_at(first).to_raw() }",
                Flavor::Std => "first as u32",
            };
            out.push_str(&format!(
"{doc}
/// Returns the first new element's key: its packed ref on a refs::Vec,
/// its index on a std::vec::Vec.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push_n(p: *mut {owner}, slots: *const u64, n: u32) -> u32 {{
    let m = &mut {access}.{field};
    let first = m.len();
    m.reserve(n as usize);
    for i in 0..n as usize {{
{build}
        m.push(e);
    }}
    {key}
}}
"));
            column_fns(out, fn_prefix, owner, access, field, &lv);
            if matches!(vec_flavor(f)?, Flavor::Refs) {
                refs_fn(out, fn_prefix, owner, access, field);
            }
        }
        "deque" => {
            out.push_str(&format!(
"{doc}
/// Returns the packed ref of the first new element, or u32::MAX for n = 0.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push_back_n(p: *mut {owner}, slots: *const u64, n: u32) -> u32 {{
    let m = &mut {access}.{field};
    let first = m.len();
    m.reserve(n as usize);
    for i in 0..n as usize {{
{build}
        m.push_back(e);
    }}
    if n == 0 {{ u32::MAX }} else {{ m.ref_at(first).to_raw() }}
}}
/// Like push_back_n at the front: record `i` ends up at index `n - 1 - i`.
/// Returns the packed ref of the first record's element, or u32::MAX for n = 0.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push_front_n(p: *mut {owner}, slots: *const u64, n: u32) -> u32 {{
    let m = &mut {access}.{field};
    m.reserve(n as usize);
    for i in 0..n as usize {{
{build}
        m.push_front(e);
    }}
    if n == 0 {{ u32::MAX }} else {{ m.ref_at(n as usize - 1).to_raw() }}
}}
"));
            column_fns(out, fn_prefix, owner, access, field, &lv);
            refs_fn(out, fn_prefix, owner, access, field);
        }
        "arena" => {
            out.push_str(&format!(
"{doc}
/// Returns the packed ref of the first new element, or u32::MAX for n = 0.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push_n(p: *mut {owner}, slots: *const u64, n: u32) -> u32 {{
    let m = &mut {access}.{field};
    m.reserve(n as usize);
    let mut first = u32::MAX;
    for i in 0..n as usize {{
{build}
        let r = m.push(e);
        if i == 0 {{
            first = r.to_raw();
        }}
    }}
    first
}}
"));
        }
        other => return Err(format!("`{field}`: unknown container `{other}`")),
    }
    Ok(())
}

/// One collection's function family; `owner` is the pointer type the
/// functions take, `access` the expression reaching the model struct.
fn collection_fns(
    out: &mut String,
    model: &Model,
    fn_prefix: &str,
    owner: &str,
    access: &str,
    type_name: &str,
    f: &Field,
) -> Result<(), String> {
    let field = &f.name;
    let elem = f.of.as_deref().ok_or("collection without element")?;
    let container = f.container.as_deref().unwrap_or("vec");
    out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_len(p: *const {owner}) -> u32 {{
    {access}.{field}.len() as u32
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_reserve(p: *mut {owner}, additional: u32) {{
    {access}.{field}.reserve(additional as usize);
}}
"));
    let ref_get = format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_get(p: *mut {owner}, r: u32) -> *mut {elem} {{
    let m = &mut {access}.{field};
    &mut m[arael::refs::Ref::from_raw(r)] as *mut {elem}
}}
/// True while `r` addresses a live element of this collection.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_contains(p: *const {owner}, r: u32) -> bool {{
    {access}.{field}.contains_ref(arael::refs::Ref::from_raw(r))
}}
/// Like get, but null for a stale or foreign ref instead of a panic.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_try_get(p: *mut {owner}, r: u32) -> *mut {elem} {{
    let m = &mut {access}.{field};
    match m.get_mut(arael::refs::Ref::from_raw(r)) {{
        Some(e) => e as *mut {elem},
        None => std::ptr::null_mut(),
    }}
}}
");
    let refs_extras = |out: &mut String, first_name: &str, last_name: &str| {
        out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_ref_at(p: *const {owner}, i: u32) -> u32 {{
    {access}.{field}.ref_at(i as usize).to_raw()
}}
/// Ref of the first/last element, or u32::MAX when empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{first_name}(p: *const {owner}) -> u32 {{
    match {access}.{field}.{first_name}() {{
        Some(r) => r.to_raw(),
        None => u32::MAX,
    }}
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{last_name}(p: *const {owner}) -> u32 {{
    match {access}.{field}.{last_name}() {{
        Some(r) => r.to_raw(),
        None => u32::MAX,
    }}
}}
"));
        out.push_str(&ref_get);
    };
    match container {
        "vec" => {
            let push_body = match vec_flavor(f)? {
                Flavor::Refs => format!(
"    let m = &mut {access}.{field};
    let r = m.push(Default::default());
    &mut m[r] as *mut {elem}"),
                Flavor::Std => format!(
"    let m = &mut {access}.{field};
    m.push(Default::default());
    m.last_mut().unwrap() as *mut {elem}"),
            };
            out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push(p: *mut {owner}) -> *mut {elem} {{
{push_body}
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_at(p: *mut {owner}, i: u32) -> *mut {elem} {{
    let m = &mut {access}.{field};
    &mut m[i as usize] as *mut {elem}
}}
/// Drops the last element; false when already empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_pop(p: *mut {owner}) -> bool {{
    {access}.{field}.pop().is_some()
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_clear(p: *mut {owner}) {{
    {access}.{field}.clear();
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_truncate(p: *mut {owner}, len: u32) {{
    {access}.{field}.truncate(len as usize);
}}
"));
            if matches!(vec_flavor(f)?, Flavor::Refs) {
                refs_extras(out, "first_ref", "last_ref");
            }
        }
        "deque" => {
            for method in ["push_back", "push_front"] {
                out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{method}(p: *mut {owner}) -> *mut {elem} {{
    let m = &mut {access}.{field};
    let r = m.{method}(Default::default());
    &mut m[r] as *mut {elem}
}}
"));
            }
            out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_at(p: *mut {owner}, i: u32) -> *mut {elem} {{
    let m = &mut {access}.{field};
    &mut m[i as usize] as *mut {elem}
}}
/// Drops the back element; false when already empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_pop_back(p: *mut {owner}) -> bool {{
    {access}.{field}.pop_back().is_some()
}}
/// Drops the front element; false when already empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_pop_front(p: *mut {owner}) -> bool {{
    {access}.{field}.pop_front().is_some()
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_clear(p: *mut {owner}) {{
    {access}.{field}.clear();
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_truncate(p: *mut {owner}, len: u32) {{
    {access}.{field}.truncate(len as usize);
}}
"));
            refs_extras(out, "front_ref", "back_ref");
        }
        "arena" => {
            out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_push(p: *mut {owner}) -> u32 {{
    let m = &mut {access}.{field};
    m.push(Default::default()).to_raw()
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_remove(p: *mut {owner}, r: u32) -> bool {{
    let m = &mut {access}.{field};
    m.remove(arael::refs::Ref::from_raw(r)).is_some()
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_clear(p: *mut {owner}) {{
    {access}.{field}.clear();
}}
"));
            // No ref_at: an arena has holes, so index-based refs are
            // meaningless -- refs come from push() or the cursor.
            out.push_str(&ref_get);
            out.push_str(&format!(
"/// First live element's packed ref, or u32::MAX when empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_first(p: *const {owner}) -> u32 {{
    match {access}.{field}.first_ref() {{
        Some(r) => r.to_raw(),
        None => u32::MAX,
    }}
}}
/// The next live element after `r`'s slot, or u32::MAX past the end.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_next(p: *const {owner}, r: u32) -> u32 {{
    match {access}.{field}.next_ref(arael::refs::Ref::from_raw(r)) {{
        Some(n) => n.to_raw(),
        None => u32::MAX,
    }}
}}
/// Last live element's packed ref, or u32::MAX when empty.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_last(p: *const {owner}) -> u32 {{
    match {access}.{field}.last_ref() {{
        Some(r) => r.to_raw(),
        None => u32::MAX,
    }}
}}
/// The previous live element before `r`'s slot, or u32::MAX past the front.
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_prev(p: *const {owner}, r: u32) -> u32 {{
    match {access}.{field}.prev_ref(arael::refs::Ref::from_raw(r)) {{
        Some(n) => n.to_raw(),
        None => u32::MAX,
    }}
}}
"));
        }
        other => return Err(format!("`{type_name}.{field}`: unknown container `{other}`")),
    }
    collection_fast_fns(out, model, fn_prefix, owner, access, f)
}

/// All accessor functions for one field, over `access` (an expression
/// reaching the OWNING struct from `p: *{const,mut} {ptr_ty}`).
fn field_accessors(
    out: &mut String,
    model: &Model,
    fn_prefix: &str,
    ptr_ty: &str,
    access: &str,
    type_name: &str,
    f: &Field,
) -> Result<(), String> {
    let name = &f.name;
    let of = f.of.as_deref().unwrap_or("");
    match f.kind.as_str() {
        "data" => {
            if let Some(c) = scalar_c(of) {
                rw(out, fn_prefix, name, ptr_ty, access, c,
                    &format!("{access}.{name}"),
                    &format!("{access}.{name} = v;"));
            } else if let Some(m) = math_mirror(of) {
                rw(out, fn_prefix, name, ptr_ty, access, &m,
                    &format!("{access}.{name}.into()"),
                    &format!("{access}.{name} = v.into();"));
            } else {
                return Err(unsupported(type_name, f));
            }
        }
        "param" => {
            if let Some(c) = scalar_c(of) {
                rw(out, fn_prefix, name, ptr_ty, access, c,
                    &format!("{access}.{name}.value"),
                    &format!("{access}.{name}.value = v;"));
            } else if let Some(m) = math_mirror(of) {
                rw(out, fn_prefix, name, ptr_ty, access, &m,
                    &format!("{access}.{name}.value.into()"),
                    &format!("{access}.{name}.value = v.into();"));
            } else {
                return Err(unsupported(type_name, f));
            }
            rw(out, &format!("{fn_prefix}_{name}"), "optimize", ptr_ty, access, "bool",
                &format!("{access}.{name}.optimize"),
                &format!("{access}.{name}.optimize = v;"));
        }
        "euler_param" => {
            let scalar = f.euler_value_scalar();
            let variant = f.variant.as_deref().unwrap_or("simple");
            let m = match (variant, scalar) {
                ("rotvec", "f32") => "CQuatF32",
                ("rotvec", _) => "CQuatF64",
                (_, "f32") => "CVec3F32",
                (_, _) => "CVec3F64",
            };
            // `.value` is the documented set-before / read-after field
            // on every rotation param.
            rw(out, fn_prefix, name, ptr_ty, access, m,
                &format!("{access}.{name}.value.into()"),
                &format!("{access}.{name}.value = v.into();"));
            rw(out, &format!("{fn_prefix}_{name}"), "optimize", ptr_ty, access, "bool",
                &format!("{access}.{name}.optimize"),
                &format!("{access}.{name}.optimize = v;"));
        }
        "component" => match of {
            "TransformParam" | "TransformParamF"
            | "ScaledTransformParam" | "ScaledTransformParamF" => {
                let f32 = f.component_is_f32();
                let scaled = of.starts_with("Scaled");
                let (v3, q, sc) = if f32 {
                    ("CVec3F32", "CQuatF32", "f32")
                } else {
                    ("CVec3F64", "CQuatF64", "f64")
                };
                rw(out, &format!("{fn_prefix}_{name}"), "translation", ptr_ty, access, v3,
                    &format!("{access}.{name}.translation.into()"),
                    &format!("{access}.{name}.translation = v.into();"));
                rw(out, &format!("{fn_prefix}_{name}"), "rotation", ptr_ty, access, q,
                    &format!("{access}.{name}.rotation.into()"),
                    &format!("{access}.{name}.rotation = v.into();"));
                if scaled {
                    rw(out, &format!("{fn_prefix}_{name}"), "scale", ptr_ty, access, sc,
                        &format!("{access}.{name}.scale"),
                        &format!("{access}.{name}.scale = v;"));
                }
                let flags: &[&str] = if scaled {
                    &["optimize_translation", "optimize_rotation", "optimize_scale"]
                } else {
                    &["optimize_translation", "optimize_rotation"]
                };
                for flag in flags {
                    rw(out, &format!("{fn_prefix}_{name}"), flag, ptr_ty, access, "bool",
                        &format!("{access}.{name}.{flag}"),
                        &format!("{access}.{name}.{flag} = v;"));
                }
            }
            "UnitVecParam" | "UnitVecParamF" => {
                let v3 = if f.component_is_f32() { "CVec3F32" } else { "CVec3F64" };
                rw(out, &format!("{fn_prefix}_{name}"), "unit", ptr_ty, access, v3,
                    &format!("{access}.{name}.unit.into()"),
                    &format!("{access}.{name}.unit = v.into();"));
                rw(out, &format!("{fn_prefix}_{name}"), "optimize", ptr_ty, access, "bool",
                    &format!("{access}.{name}.optimize"),
                    &format!("{access}.{name}.optimize = v;"));
                // The chart tangent basis (read-only): d unit / d chart,
                // one column per chart parameter.
                for i in 0..2 {
                    out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{name}_unit_d{i}(p: *const {ptr_ty}) -> {v3} {{
    {access}.{name}.unit_d[{i}].into()
}}
"));
                }
            }
            "AngleParam" | "AngleParamF" => {
                let (sc, m) = if f.component_is_f32() {
                    ("f32", "CMat2F32")
                } else {
                    ("f64", "CMat2F64")
                };
                // `angle` is the set-before / read-after scalar, plus its flag.
                rw(out, &format!("{fn_prefix}_{name}"), "angle", ptr_ty, access, sc,
                    &format!("{access}.{name}.angle.value"),
                    &format!("{access}.{name}.angle.value = v;"));
                rw(out, &format!("{fn_prefix}_{name}_angle"), "optimize", ptr_ty, access, "bool",
                    &format!("{access}.{name}.angle.optimize"),
                    &format!("{access}.{name}.angle.optimize = v;"));
                // Rotation matrix at the current angle (read-only, computed).
                out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{name}_rotation_matrix(p: *const {ptr_ty}) -> {m} {{
    {access}.{name}.rotation_matrix().into()
}}
"));
            }
            _ => {
                // A user component: expose a pointer, its own surface is
                // emitted like an entity's.
                if !model.types.contains_key(of) {
                    return Err(unsupported(type_name, f));
                }
                out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{name}_ptr(p: *mut {ptr_ty}) -> *mut {of} {{
    let a = &mut {access}.{name};
    a as *mut {of}
}}
"));
            }
        },
        "struct" => {
            if !model.types.contains_key(of) {
                return Err(unsupported(type_name, f));
            }
            out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{name}_ptr(p: *mut {ptr_ty}) -> *mut {of} {{
    let a = &mut {access}.{name};
    a as *mut {of}
}}
"));
        }
        "optional" => {
            if !model.types.contains_key(of) {
                return Err(unsupported(type_name, f));
            }
            out.push_str(&format!(
"#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_has_{name}(p: *const {ptr_ty}) -> bool {{
    {access}.{name}.is_some()
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_make_{name}(p: *mut {ptr_ty}) -> *mut {of} {{
    let a = &mut {access}.{name};
    *a = Some(Default::default());
    a.as_mut().unwrap() as *mut {of}
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_clear_{name}(p: *mut {ptr_ty}) {{
    {access}.{name} = None;
}}
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_{name}(p: *mut {ptr_ty}) -> *mut {of} {{
    match &mut {access}.{name} {{
        Some(e) => e as *mut {of},
        None => std::ptr::null_mut(),
    }}
}}
/// make_{name} from one slot record (mask word(s), then one slot per leaf;
/// null for the plain default).
#[no_mangle]
pub unsafe extern \"C\" fn {fn_prefix}_make_{name}_slots(p: *mut {ptr_ty}, slots: *const u64) -> *mut {of} {{
    let mut e: {of} = Default::default();
    if !slots.is_null() {{
        assign_slots_{}(&mut e, slots);
    }}
    let a = &mut {access}.{name};
    *a = Some(e);
    a.as_mut().unwrap() as *mut {of}
}}
", snake(of)));
        }
        "ref" => {
            rw(out, fn_prefix, name, ptr_ty, access, "u32",
                &format!("{access}.{name}.to_raw()"),
                &format!("{access}.{name} = arael::refs::Ref::from_raw(v);"));
        }
        "collection" => {
            collection_fns(out, model, &format!("{fn_prefix}_{name}"), ptr_ty, access,
                           type_name, f)?;
        }
        "self_block" | "cross_block" | "triplet_block" | "skip" | "opaque" => {}
        _ => return Err(unsupported(type_name, f)),
    }
    Ok(())
}

/// Non-root, non-builtin types whose field surface gets emitted
/// (entities, user components, nested sub-models).
pub fn surfaced_types(model: &Model) -> Vec<(&String, &Type)> {
    model.types.iter()
        .filter(|(tn, t)| *tn != &model.root && !t.builtin
            && matches!(t.role.as_str(), "entity" | "component"))
        .collect()
}

/// The whole single-root shim file: header + body.
pub fn emit(model: &Model, model_crate: &str) -> Result<String, String> {
    let root = &model.root;
    Ok(format!(
"// GENERATED by cargo-arael from the `{root}` model sidecar. Do not edit;
// regenerate with `cargo arael export` (check drift with `cargo arael check`).
#![allow(clippy::missing_safety_doc)]

{}", emit_body(model, model_crate)?))
}

/// One root's self-contained shim (use statements through accessors,
/// no file header) -- a multi-root capi wraps one per root in a
/// module; symbols carry the root prefix, so they coexist in one lib.
pub fn emit_body(model: &Model, model_crate: &str) -> Result<String, String> {
    let root = &model.root;
    let root_sn = snake(root);
    let abi = crate::abi::identifier(model)?;
    let fp = &model.precision;
    let handle = format!("{root}Handle");
    // The cost-table surface exists only for `#[arael(root, jacobian)]`
    // roots (the sidecar's `jacobian` flag).
    let ct_field = if model.jacobian {
        "\n    cost_table: Vec<(CString, f64)>,"
    } else {
        ""
    };
    let ct_init = if model.jacobian {
        "\n        cost_table: Vec::new(),"
    } else {
        ""
    };

    // Generic entities are imported as aliases instantiated at the
    // root's precision, so the shim names them bare like the rest.
    let mut used: Vec<&str> = vec![root.as_str()];
    let mut aliases: Vec<String> = Vec::new();
    for (tn, ty) in surfaced_types(model) {
        if ty.generic {
            aliases.push(format!("type {tn} = {model_crate}::{tn}<{fp}>;"));
        } else {
            used.push(tn.as_str());
        }
    }
    used.sort();
    used.dedup();
    aliases.sort();
    aliases.dedup();
    let aliases = if aliases.is_empty() {
        String::new()
    } else {
        format!("\n{}", aliases.join("\n"))
    };

    let mirrors_all = format!("{}{}", MIRRORS, ndim_mirrors(model));
    // Saving and loading the model as JSON, for a root deriving serde
    // (the sidecar's `serde` flag).
    let save_load = if model.serde {
        format!(
"
/// Write the model to `path` as JSON: every entity, its data, and its
/// parameters' values and optimize flags. Returns false on failure, the
/// reason in {root_sn}_last_error.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_save_json(h: *mut {handle}, path: *const c_char) -> bool {{
    let hh = &mut *h;
    let saved = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {{
        let path = std::ffi::CStr::from_ptr(path).to_str().map_err(|e| format!(\"the path: {{e}}\"))?;
        let file = std::fs::File::create(path).map_err(|e| format!(\"{{path}}: {{e}}\"))?;
        let mut w = std::io::BufWriter::new(file);
        arael::__serde_json::to_writer(&mut w, &hh.model).map_err(|e| format!(\"{{path}}: {{e}}\"))?;
        std::io::Write::flush(&mut w).map_err(|e| format!(\"{{path}}: {{e}}\"))
    }}));
    match saved {{
        Ok(Ok(())) => true,
        Ok(Err(e)) => {{ set_text(hh, &e); false }}
        Err(p) => {{ let t = panic_text(p); set_text(hh, &t); false }}
    }}
}}

/// Replace the model with the one {root_sn}_save_json wrote to `path`.
/// Entity handles and references into the old model are invalid after a
/// load. Returns false on failure, the model unchanged, the reason in
/// {root_sn}_last_error.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_load_json(h: *mut {handle}, path: *const c_char) -> bool {{
    let hh = &mut *h;
    let loaded = catch_unwind(AssertUnwindSafe(|| -> Result<{root}, String> {{
        let path = std::ffi::CStr::from_ptr(path).to_str().map_err(|e| format!(\"the path: {{e}}\"))?;
        let file = std::fs::File::open(path).map_err(|e| format!(\"{{path}}: {{e}}\"))?;
        arael::__serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| format!(\"{{path}}: {{e}}\"))
    }}));
    match loaded {{
        Ok(Ok(m)) => {{ hh.model = m; true }}
        Ok(Err(e)) => {{ set_text(hh, &e); false }}
        Err(p) => {{ let t = panic_text(p); set_text(hh, &t); false }}
    }}
}}
")
    } else {
        String::new()
    };
    let mut out = String::new();
    out.push_str(&format!(
"use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{{AssertUnwindSafe, catch_unwind}};
use arael::covariance::{{CovAssembly, CovError, CovMode, CovOptions, CovOrdering, Covariance}};
use arael::simple_lm::{{
    LmConfig, LmProblem, LmSession, LmStatus, RootProblem, SparseFaer,
    SparseFaerOptions,
}};
use {model_crate}::{{{}}};{aliases}

/// The opaque handle the C ABI hands out: the model, the error /
/// diagnostic text buffer `last_error` points into, and the
/// covariance assembly once requested.
pub struct {handle} {{
    model: {root},
    text: CString,{ct_field}
    failure: CSolveFailure,
}}

/// The Rust side of a solve result, boxed behind `CLmResult::detail`:
/// the full `LmResult` (report text, backend plan, per-step timing)
/// plus the buffer `{root_sn}_result_report` renders into. Owned by
/// the caller; released with `{root_sn}_result_free`.
pub struct ResultDetail {{
    result: arael::simple_lm::LmResult<{fp}>,
    buf: CString,
    // The GPU report's name, target and reason, for {root_sn}_result_gpu.
    gpu_text: [CString; 3],
    // Whether {root_sn}_result_covariance already moved the assembly out.
    cov_taken: bool,
}}
{mirrors_all}
fn status_code(s: &LmStatus) -> i32 {{
    match s {{
        LmStatus::Converged => 0,
        LmStatus::CostThreshold => 1,
        LmStatus::MaxIterations => 2,
        LmStatus::GradientTolerance => 3,
        LmStatus::ParameterTolerance => 4,
        LmStatus::PredictedReduction => 5,
        LmStatus::LambdaCeiling => 6,
        LmStatus::DriverTerminated => 7,
        LmStatus::ObserverTerminated => 8,
        LmStatus::TimeLimit => 9,
        LmStatus::RetryBudgetExhausted => 10,
        LmStatus::Aborted => 11,
        // A status newer than this interface; the report names it.
        _ => 12,
    }}
}}

fn set_text(h: &mut {handle}, msg: &str) {{
    h.text = CString::new(msg.replace('\\0', \" \")).unwrap();
}}

/// SolveFailureKind flattened for the FFI: what broke a solve, plus
/// the indices a caller can act on (-1 where not applicable).
/// Layout must match the C++ SolveFailure.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSolveFailure {{
    /// 0 none stored, 1 BandOverflow, 2 UnconstrainedParameter,
    /// 3 SymbolicFactorization, 4 CoupledMarginalization,
    /// 5 MarginalizeMissingDiagonal, 6 BadMarginalizeSet,
    /// 7 IterativeSchurWithoutReduction, 8 SolverUnavailable,
    /// 9 DegenerateDiagonal, 10 Device (the operation and the runtime's
    /// message in the last error's text), 11 NanCost, 12 CostJump,
    /// 13 Other (a kind newer than this interface; the last error's text
    /// describes it), 14 NonFiniteLambda (source and value in the text).
    pub kind: i32,
    /// DegenerateDiagonal: 0 Nan, 1 Negative, 2 Zero.
    pub fault: i32,
    /// Scalar parameter index (UnconstrainedParameter,
    /// DegenerateDiagonal).
    pub param: i64,
    /// Element row/col (BandOverflow) or block row/col
    /// (CoupledMarginalization).
    pub row: i64,
    pub col: i64,
    /// The declared half-bandwidth (BandOverflow).
    pub kd: i64,
    /// Block index (MarginalizeMissingDiagonal).
    pub block: i64,
    /// SymbolicFactorization: the reduced system, not the whole one.
    pub reduced: bool,
    /// NanCost and CostJump: the lowest cost before the NaN or the jump;
    /// CostJump: the cost it jumped to (NaN where not applicable).
    pub lowest: f64,
    pub cost: f64,
}}

impl Default for CSolveFailure {{
    fn default() -> Self {{
        CSolveFailure {{
            kind: 0, fault: -1, param: -1, row: -1, col: -1,
            kd: -1, block: -1, reduced: false, lowest: f64::NAN, cost: f64::NAN,
        }}
    }}
}}

fn failure_of(k: &arael::simple_lm::SolveFailureKind) -> CSolveFailure {{
    use arael::simple_lm::{{DiagonalFault as D, SetupError as E,
                          SolveFailureKind as K}};
    let mut c = CSolveFailure::default();
    match k {{
        K::Setup(e) => match e {{
            E::BandOverflow {{ row, col, kd }} => {{
                c.kind = 1;
                c.row = *row as i64;
                c.col = *col as i64;
                c.kd = *kd as i64;
            }}
            E::UnconstrainedParameter {{ param }} => {{
                c.kind = 2;
                c.param = *param as i64;
            }}
            E::SymbolicFactorization {{ reduced }} => {{
                c.kind = 3;
                c.reduced = *reduced;
            }}
            E::CoupledMarginalization {{ row, col }} => {{
                c.kind = 4;
                c.row = *row as i64;
                c.col = *col as i64;
            }}
            E::MarginalizeMissingDiagonal {{ block }} => {{
                c.kind = 5;
                c.block = *block as i64;
            }}
            E::BadMarginalizeSet => c.kind = 6,
            E::IterativeSchurWithoutReduction => c.kind = 7,
            E::SolverUnavailable {{ .. }} => c.kind = 8,
            // An error newer than this interface; the text describes it.
            _ => c.kind = 13,
        }},
        K::DegenerateDiagonal {{ param, fault }} => {{
            c.kind = 9;
            c.param = *param as i64;
            c.fault = match fault {{
                D::Nan => 0,
                D::Negative => 1,
                D::Zero => 2,
            }};
        }}
        K::Device(_) => c.kind = 10,
        K::NanCost {{ lowest }} => {{
            c.kind = 11;
            c.lowest = *lowest;
        }}
        K::CostJump {{ lowest, cost }} => {{
            c.kind = 12;
            c.lowest = *lowest;
            c.cost = *cost;
        }}
        K::NonFiniteLambda {{ .. }} => c.kind = 14,
        // A kind newer than this interface; the text describes it.
        _ => c.kind = 13,
    }}
    c
}}

/// The structured failure of the last solve that returned -1 on this
/// model (any entry point, sessions included). False with kind 0
/// when the last solve did not fail that way; the prose stays on
/// {root_sn}_last_error.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_last_failure(h: *const {handle}, out: *mut CSolveFailure) -> bool {{
    let hh = &*h;
    *out = hh.failure;
    hh.failure.kind != 0
}}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {{
    if let Some(s) = p.downcast_ref::<&str>() {{
        (*s).to_string()
    }} else if let Some(s) = p.downcast_ref::<String>() {{
        s.clone()
    }} else {{
        \"panic\".to_string()
    }}
}}

/// C mirror of `arael::option<T>` ({{has, value}}; layouts must match).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptF {{
    pub has: bool,
    pub v: {fp},
}}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptSeconds {{
    pub has: bool,
    pub v: f64,
}}

fn copt(o: Option<{fp}>) -> COptF {{
    match o {{
        Some(v) => COptF {{ has: true, v }},
        None => COptF {{ has: false, v: 0.0 }},
    }}
}}

fn opt_of(c: COptF) -> Option<{fp}> {{
    c.has.then_some(c.v)
}}

/// One damped attempt, as the observer callback sees it. Field order
/// is C ABI. `params` points at the CURRENT parameter vector for this
/// attempt; valid only during the callback.
#[repr(C)]
pub struct CLmIter {{
    pub iter: u32,
    pub inner: u32,
    pub accepted: bool,
    pub factorization_failed: bool,
    pub cost: {fp},
    pub new_cost: {fp},
    pub lambda: {fp},
    pub accepted_total: u32,
    pub params: *const {fp},
    pub params_len: u32,
}}

/// The C observer: called once per damped attempt; return false to
/// stop the solve (status ObserverTerminated).
type CObserverFn = extern \"C\" fn(*mut core::ffi::c_void, *const CLmIter) -> bool;

#[derive(Clone)]
struct CObserver {{
    f: CObserverFn,
    user: *mut core::ffi::c_void,
}}

impl arael::simple_lm::LmObserver<{fp}> for CObserver {{
    fn on_iteration(
        &mut self,
        it: &arael::simple_lm::LmIter<'_, {fp}>,
    ) -> std::ops::ControlFlow<()> {{
        let c = CLmIter {{
            iter: it.iter as u32,
            inner: it.inner as u32,
            accepted: it.accepted,
            factorization_failed: it.factorization_failed,
            cost: it.cost,
            new_cost: it.new_cost,
            lambda: it.lambda,
            accepted_total: it.accepted_total as u32,
            params: it.params.as_ptr(),
            params_len: it.params.len() as u32,
        }};
        if (self.f)(self.user, &c) {{
            std::ops::ControlFlow::Continue(())
        }} else {{
            std::ops::ControlFlow::Break(())
        }}
    }}
}}

/// The solver config as REAL values: constructed by
/// {root_sn}_lm_config (which copies them out of the actual Rust
/// LmConfig preset), edited freely, passed back whole. The preset tag
/// stays the base for the Rust fields this struct does not expose
/// (lambda driver). Field order is C ABI.
#[repr(C)]
pub struct CLmConfig {{
    pub preset: u32,
    pub max_iters: u32,
    pub min_iters: u32,
    pub patience: u32,
    pub num_threads: u32,
    pub verbose: bool,
    pub gather_timing: bool,
    pub abs_precision: {fp},
    pub rel_precision: {fp},
    pub initial_lambda: {fp},
    pub cost_threshold: {fp},
    pub lambda_floor: {fp},
    pub gradient_tolerance: COptF,
    pub parameter_tolerance: COptF,
    pub predicted_reduction_tolerance: COptF,
    pub min_diagonal: COptF,
    pub time_limit_seconds: COptSeconds,
    pub observer: Option<CObserverFn>,
    pub observer_user: *mut core::ffi::c_void,
    pub assembly_threads: COptU32,
    pub max_accepted_iters: COptU32,
    /// Assemble the parameter covariance at the solution and carry it
    /// in the result ({root_sn}_result_covariance): `has` asks, `v` is
    /// the CovMode tag (0 PerQuery, 1 AllMarginals, 2 TriDiagonal; 3 Other,
    /// a value newer than this interface).
    pub covariance: COptU32,
    /// How that covariance is assembled: the CovOrdering tag (0 Auto,
    /// 1 Amd, 2 NestedDissection, 3 Natural; 4 Other).
    pub covariance_ordering: u32,
    /// The BlockSupernodalMode tag (0 Auto, 1 Always, 2 Never).
    pub covariance_block_supernodal: u32,
    /// With the LM loop on a GPU, read the parameters back after each
    /// accepted step, for the observer; off, its params are empty there.
    pub device_observer_params: bool,
}}

fn cov_mode_of(tag: u32) -> CovMode {{
    match tag {{
        0 => CovMode::PerQuery,
        2 => CovMode::TriDiagonal,
        _ => CovMode::AllMarginals,
    }}
}}

fn cov_mode_tag(m: CovMode) -> u32 {{
    match m {{
        CovMode::PerQuery => 0,
        CovMode::AllMarginals => 1,
        CovMode::TriDiagonal => 2,
        // A value newer than this interface.
        _ => 3,
    }}
}}

fn cov_options_of(ordering: u32, block_supernodal: u32) -> CovOptions {{
    CovOptions {{
        ordering: match ordering {{
            1 => CovOrdering::Amd,
            2 => CovOrdering::NestedDissection,
            3 => CovOrdering::Natural,
            _ => CovOrdering::Auto,
        }},
        block_supernodal: match block_supernodal {{
            1 => arael::simple_lm::BlockSupernodalMode::Always,
            2 => arael::simple_lm::BlockSupernodalMode::Never,
            _ => arael::simple_lm::BlockSupernodalMode::Auto,
        }},
    }}
}}

fn cov_options_tags(o: &CovOptions) -> (u32, u32) {{
    let ordering = match o.ordering {{
        CovOrdering::Auto => 0,
        CovOrdering::Amd => 1,
        CovOrdering::NestedDissection => 2,
        CovOrdering::Natural => 3,
        _ => 4,
    }};
    let block_supernodal = match o.block_supernodal {{
        arael::simple_lm::BlockSupernodalMode::Auto => 0,
        arael::simple_lm::BlockSupernodalMode::Always => 1,
        arael::simple_lm::BlockSupernodalMode::Never => 2,
    }};
    (ordering, block_supernodal)
}}

/// The sparse backend's options as plain data: constructed by
/// {root_sn}_sparse_options (which copies the actual Rust defaults),
/// edited freely, passed to {root_sn}_solve_sparse (null there means
/// these defaults). Field order is C ABI. The marginalize range list
/// is not exposed: the model's marginalize hint covers it.
#[repr(C)]
pub struct CSparseOptions {{
    /// SchurPolicy: 0 Auto, 1 Force, 2 Never.
    pub schur: u32,
    /// SolveOrdering: 0 Auto, 1 Amd, 2 MarginalizeFirst, 3 Natural,
    /// 4 NestedDissection; 5 Other, a value newer than this interface.
    pub ordering: u32,
    /// EnvelopeMode: 0 Auto, 1 Always, 2 Never.
    pub envelope: u32,
    /// Envelope panel width; 0 picks it automatically.
    pub envelope_panel_width: u32,
    pub supernodal: bool,
    pub narrow_band: bool,
    /// SchurPolicy::Auto tuning: the reduction must beat the whole
    /// system by this flop factor to be taken...
    pub flop_margin: f64,
    /// ...and below this cheap ratio it is taken without the exact
    /// pricing.
    pub obvious_flop_ratio: f64,
    /// Conjugate-gradient tolerance for the iterative routes.
    pub cg_tol: f64,
    /// SchurMethod: 0 Factorize, 1 Iterative, 2 IterativeImplicit.
    /// The iterative routes solve the reduced system by preconditioned
    /// conjugate gradients, Iterative on the formed system (on a GPU
    /// too), IterativeImplicit without forming it (on the host only).
    /// Pair them with schur = Force: without a reduction the solve fails.
    pub schur_solve: u32,
    /// Conjugate-gradient iteration cap; 0 = unlimited.
    pub cg_max_iters: u32,
    /// Conjugate-gradient restart interval; 0 = never.
    pub cg_restart_every: u32,
    /// BlockSupernodalMode: 0 Auto, 1 Always, 2 Never. Auto takes the
    /// block supernodal Cholesky wherever the model has block structure.
    pub block_supernodal: u32,
    /// Update-batching acceptance ratio for the block supernodal route;
    /// 0 disables batching.
    pub block_supernodal_batch: f64,
    /// Memory-lean amalgamation for the block supernodal route.
    pub block_supernodal_memory_lean: bool,
    /// Factor in f32 on the block supernodal route and refine each damped
    /// solve against the matrix (MixedPrecision). On a GPU it also sets
    /// the precision of the system the GPU solves. Off by default.
    pub mixed_precision: bool,
    /// Refinement steps at most per damped solve, under mixed_precision.
    pub max_refinements: u32,
    /// Relative residual the refinement stops at, under mixed_precision.
    pub refine_tol: f64,
    /// The GPU runtime to solve on: 0 none (the default; the host),
    /// 1 CUDA, 2 HIP, 3 the CPU device, 4 Metal; 5 Other, a value newer
    /// than this interface, in the defaults only. A capi built without the
    /// matching `gpu-cuda` / `gpu-hip` / `gpu-cpu` / `gpu-metal` feature
    /// fails the solve with SolverUnavailable.
    pub gpu: u32,
    /// The GPU of that runtime, as the runtime numbers them.
    pub gpu_index: u32,
    /// Assemble on the GPU too and keep the LM loop there, when the model
    /// has a device form (on by default); off, the host assembles.
    pub gpu_assembly: bool,
    /// The GPU's wide scalar (GpuWide): 0 f64, 1 df32, 2 the GPU's
    /// default (df32 on Metal, else f64; the default).
    pub gpu_wide: u32,
    /// Where the GPU assembly writes the model's data (GpuStaging):
    /// 0 pinned host memory (the default), 1 ordinary host memory.
    pub gpu_staging: u32,
    /// The most bytes of its memory the GPU holds for the solves
    /// (GpuDevice::with_memory_limit); 0, the default, for no limit.
    pub gpu_memory_limit: u64,
    /// Pairing of kept blocks. Zero is Off and one is Auto.
    pub schur_grouping: u32,
    pub schur_grouping_max_width: u32,
    pub schur_grouping_l2_factor: f64,
    /// Whether an f32 reduction on the host sums the reduced system in
    /// short runs. On by default.
    pub schur_short_sums: bool,
}}

impl CSparseOptions {{
    /// An out-of-range enum tag panics; the callers catch it, so it
    /// surfaces as PanicError / AraelError with the tag in the
    /// message. Unreachable through the typed wrappers.
    fn to_options(&self) -> SparseFaerOptions {{
        use arael::simple_lm::{{
            BlockSupernodalMode, EnvelopeMode, SolveOrdering, SchurPolicy,
        }};
        let policy = match self.schur {{
            0 => SchurPolicy::Auto {{
                flop_margin: self.flop_margin,
                obvious_flop_ratio: self.obvious_flop_ratio,
            }},
            1 => SchurPolicy::Force,
            2 => SchurPolicy::Never,
            t => panic!(\"unknown schur policy tag {{t}}\"),
        }};
        let ordering = match self.ordering {{
            0 => SolveOrdering::Auto,
            1 => SolveOrdering::Amd,
            2 => SolveOrdering::MarginalizeFirst,
            3 => SolveOrdering::Natural,
            4 => SolveOrdering::NestedDissection,
            t => panic!(\"unknown ordering tag {{t}}\"),
        }};
        let envelope = match self.envelope {{
            0 => EnvelopeMode::Auto,
            1 => EnvelopeMode::Always,
            2 => EnvelopeMode::Never,
            t => panic!(\"unknown envelope mode tag {{t}}\"),
        }};
        let block_supernodal = match self.block_supernodal {{
            0 => BlockSupernodalMode::Auto,
            1 => BlockSupernodalMode::Always,
            2 => BlockSupernodalMode::Never,
            t => panic!(\"unknown block supernodal mode tag {{t}}\"),
        }};
        let batch = self.block_supernodal_batch;
        let width = self.envelope_panel_width;
        let opts = SparseFaerOptions::auto()
            .with_policy(policy)
            .with_schur_grouping_max_width(self.schur_grouping_max_width as usize)
            .with_schur_grouping_l2_factor(self.schur_grouping_l2_factor)
            .with_schur_short_sums(self.schur_short_sums)
            .with_schur_grouping(match self.schur_grouping {{
                0 => arael::simple_lm::SchurGrouping::Off,
                1 => arael::simple_lm::SchurGrouping::Auto,
                t => panic!(\"unknown schur grouping tag {{t}}\"),
            }})
            .with_ordering(ordering)
            .with_envelope_schur(envelope)
            .with_envelope_panel_width((width > 0).then_some(width as usize))
            .with_scalar_supernodal(self.supernodal)
            .with_narrow_band(self.narrow_band)
            .with_block_supernodal(block_supernodal)
            .with_block_supernodal_batching((batch > 0.0).then_some(batch))
            .with_block_supernodal_memory_lean(self.block_supernodal_memory_lean)
            .with_mixed_precision(self.mixed_precision.then(|| arael::simple_lm::MixedPrecision {{
                max_refinements: self.max_refinements as usize,
                tol: self.refine_tol,
            }}))
            .with_gpu(match self.gpu {{
                0 => None,
                1 => Some(arael::simple_lm::GpuDevice::shared(arael::simple_lm::GpuBackend::Cuda, self.gpu_index as usize)),
                2 => Some(arael::simple_lm::GpuDevice::shared(arael::simple_lm::GpuBackend::Hip, self.gpu_index as usize)),
                3 => Some(arael::simple_lm::GpuDevice::shared(arael::simple_lm::GpuBackend::Cpu, self.gpu_index as usize)),
                4 => Some(arael::simple_lm::GpuDevice::shared(arael::simple_lm::GpuBackend::Metal, self.gpu_index as usize)),
                t => panic!(\"unknown gpu tag {{t}}\"),
            }}.map(|g| match self.gpu_wide {{
                0 => g.with_wide(arael::simple_lm::GpuWide::F64),
                1 => g.with_wide(arael::simple_lm::GpuWide::Df32),
                2 => g,
                t => panic!(\"unknown gpu_wide tag {{t}}\"),
            }}.with_staging(match self.gpu_staging {{
                0 => arael::simple_lm::GpuStaging::Pinned,
                1 => arael::simple_lm::GpuStaging::Pageable,
                t => panic!(\"unknown gpu_staging tag {{t}}\"),
            }}).with_memory_limit((self.gpu_memory_limit > 0).then_some(self.gpu_memory_limit as usize))))
            .with_gpu_assembly(self.gpu_assembly);
        let cg = arael::simple_lm::CgParams {{
            tol: self.cg_tol,
            max_iters: self.cg_max_iters as usize,
            restart_every: self.cg_restart_every as usize,
        }};
        match self.schur_solve {{
            0 => opts,
            1 => opts.with_iterative_schur(cg),
            2 => opts.with_implicit_schur(cg),
            t => panic!(\"unknown schur solve tag {{t}}\"),
        }}
    }}
}}

/// Fill `out` with the sparse backend's actual Rust defaults.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_sparse_options(out: *mut CSparseOptions) {{
    use arael::simple_lm::{{
        BlockSupernodalMode, EnvelopeMode, SolveOrdering, SchurPolicy,
    }};
    let d = SparseFaerOptions::default();
    let (flop_margin, obvious_flop_ratio) = match d.policy {{
        SchurPolicy::Auto {{ flop_margin, obvious_flop_ratio }} => {{
            (flop_margin, obvious_flop_ratio)
        }}
        _ => (0.0, 0.0),
    }};
    *out = CSparseOptions {{
        schur: match d.policy {{
            SchurPolicy::Auto {{ .. }} => 0,
            SchurPolicy::Force => 1,
            SchurPolicy::Never => 2,
        }},
        ordering: match d.ordering {{
            SolveOrdering::Auto => 0,
            SolveOrdering::Amd => 1,
            SolveOrdering::MarginalizeFirst => 2,
            SolveOrdering::Natural => 3,
            SolveOrdering::NestedDissection => 4,
            _ => 5,
        }},
        envelope: match d.envelope {{
            EnvelopeMode::Auto => 0,
            EnvelopeMode::Always => 1,
            EnvelopeMode::Never => 2,
        }},
        envelope_panel_width: d.envelope_panel_width.unwrap_or(0) as u32,
        supernodal: d.scalar_supernodal,
        narrow_band: d.narrow_band,
        flop_margin,
        obvious_flop_ratio,
        cg_tol: arael::simple_lm::CgParams::default().tol,
        schur_solve: 0,
        cg_max_iters: 0,
        cg_restart_every: 0,
        block_supernodal: match d.block_supernodal {{
            BlockSupernodalMode::Auto => 0,
            BlockSupernodalMode::Always => 1,
            BlockSupernodalMode::Never => 2,
        }},
        block_supernodal_batch: d.block_supernodal_batch.unwrap_or(0.0),
        block_supernodal_memory_lean: d.block_supernodal_memory_lean,
        mixed_precision: d.mixed_precision.is_some(),
        max_refinements: d.mixed_precision.unwrap_or_default().max_refinements as u32,
        refine_tol: d.mixed_precision.unwrap_or_default().tol,
        gpu: match d.gpu.as_ref().map(|g| g.backend()) {{
            None => 0,
            Some(arael::simple_lm::GpuBackend::Cuda) => 1,
            Some(arael::simple_lm::GpuBackend::Hip) => 2,
            Some(arael::simple_lm::GpuBackend::Cpu) => 3,
            Some(arael::simple_lm::GpuBackend::Metal) => 4,
            Some(_) => 5,
        }},
        gpu_index: d.gpu.as_ref().map_or(0, |g| g.index() as u32),
        gpu_assembly: d.gpu_assembly,
        gpu_wide: match d.gpu.as_ref().map(|g| g.wide()) {{
            None => 2,
            Some(arael::simple_lm::GpuWide::F64) => 0,
            Some(arael::simple_lm::GpuWide::Df32) => 1,
            Some(_) => 3,
        }},
        gpu_staging: match d.gpu.as_ref().map(|g| g.staging()) {{
            None | Some(arael::simple_lm::GpuStaging::Pinned) => 0,
            Some(arael::simple_lm::GpuStaging::Pageable) => 1,
        }},
        gpu_memory_limit: d.gpu.as_ref().and_then(|g| g.memory_limit()).unwrap_or(0) as u64,
        schur_grouping: match d.schur_grouping {{
            arael::simple_lm::SchurGrouping::Off => 0,
            arael::simple_lm::SchurGrouping::Auto => 1,
        }},
        schur_grouping_max_width: d.schur_grouping_max_width as u32,
        schur_grouping_l2_factor: d.schur_grouping_l2_factor,
        schur_short_sums: d.schur_short_sums,
    }};
}}

fn preset_config(preset: u32) -> LmConfig<{fp}> {{
    match preset {{
        1 => LmConfig::conservative(),
        2 => LmConfig::well_conditioned(),
        3 => LmConfig::ill_conditioned(),
        _ => LmConfig::default(),
    }}
}}

/// Fill `out` with the preset's actual Rust values (0 = defaults,
/// 1 = conservative, 2 = well_conditioned, 3 = ill_conditioned).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_lm_config(preset: u32, out: *mut CLmConfig) {{
    let c = preset_config(preset);
    *out = CLmConfig {{
        preset,
        max_iters: c.max_iters as u32,
        min_iters: c.min_iters as u32,
        patience: c.patience as u32,
        num_threads: c.num_threads as u32,
        verbose: c.verbose,
        gather_timing: c.gather_timing,
        abs_precision: c.abs_precision,
        rel_precision: c.rel_precision,
        initial_lambda: c.initial_lambda,
        cost_threshold: c.cost_threshold,
        lambda_floor: c.lambda_floor,
        gradient_tolerance: copt(c.gradient_tolerance),
        parameter_tolerance: copt(c.parameter_tolerance),
        predicted_reduction_tolerance: copt(c.predicted_reduction_tolerance),
        min_diagonal: copt(c.min_diagonal),
        time_limit_seconds: match c.time_limit {{
            Some(d) => COptSeconds {{ has: true, v: d.as_secs_f64() }},
            None => COptSeconds {{ has: false, v: 0.0 }},
        }},
        observer: None,
        observer_user: std::ptr::null_mut(),
        assembly_threads: match c.assembly_threads {{
            Some(n) => COptU32 {{ has: true, v: n as u32 }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
        max_accepted_iters: match c.max_accepted_iters {{
            Some(n) => COptU32 {{ has: true, v: n as u32 }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
        covariance: match c.covariance {{
            Some(m) => COptU32 {{ has: true, v: cov_mode_tag(m) }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
        covariance_ordering: cov_options_tags(&c.covariance_options).0,
        covariance_block_supernodal: cov_options_tags(&c.covariance_options).1,
        device_observer_params: c.device_observer_params,
    }};
}}

impl CLmConfig {{
    fn to_config(&self) -> LmConfig<{fp}> {{
        let mut c = preset_config(self.preset);
        c.max_iters = self.max_iters as usize;
        c.min_iters = self.min_iters as usize;
        c.patience = self.patience as usize;
        c.num_threads = self.num_threads as usize;
        c.assembly_threads = self.assembly_threads.has.then(|| self.assembly_threads.v as usize);
        c.max_accepted_iters = self.max_accepted_iters.has.then(|| self.max_accepted_iters.v as usize);
        c.verbose = self.verbose;
        c.gather_timing = self.gather_timing;
        c.abs_precision = self.abs_precision;
        c.rel_precision = self.rel_precision;
        c.initial_lambda = self.initial_lambda;
        c.cost_threshold = self.cost_threshold;
        c.lambda_floor = self.lambda_floor;
        c.gradient_tolerance = opt_of(self.gradient_tolerance);
        c.parameter_tolerance = opt_of(self.parameter_tolerance);
        c.predicted_reduction_tolerance = opt_of(self.predicted_reduction_tolerance);
        c.min_diagonal = opt_of(self.min_diagonal);
        c.time_limit = self.time_limit_seconds.has.then(|| {{
            std::time::Duration::from_secs_f64(self.time_limit_seconds.v)
        }});
        c.covariance = self.covariance.has.then(|| cov_mode_of(self.covariance.v));
        c.covariance_options = cov_options_of(self.covariance_ordering, self.covariance_block_supernodal);
        c.device_observer_params = self.device_observer_params;
        if let Some(f) = self.observer {{
            c = c.with_observer(CObserver {{ f, user: self.observer_user }});
        }}
        c
    }}
}}

/// SetupTiming mirror: where the analysis went, in seconds; a part a
/// route does not have is zero.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct CSetupTiming {{
    pub blocks: f64,
    pub structure: f64,
    pub gpu_open: f64,
    pub ordering: f64,
    pub weighing: f64,
    pub factor: f64,
    pub gpu_plan: f64,
    pub gpu_layout: f64,
}}

/// GpuTiming mirror: the GPU's own time in a GPU solve, in seconds, the
/// linearizations and attempts timed, and within the attempts the
/// conjugate gradients' part and their batches.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct CGpuTiming {{
    pub assembly: f64,
    pub attempts: f64,
    pub assembly_count: u32,
    pub attempt_count: u32,
    pub cg: f64,
    pub cg_rounds: u32,
}}

/// {{has, v}} mirrors of `arael::option<T>` for the timing's optional
/// parts (layouts must match the C++ side).
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct COptSetupTiming {{
    pub has: bool,
    pub v: CSetupTiming,
}}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct COptGpuTiming {{
    pub has: bool,
    pub v: CGpuTiming,
}}

/// LmTiming mirror: per-phase wall-clock seconds plus call counts.
/// The per-step records are read with {root_sn}_result_steps.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct CLmTiming {{
    pub total: f64,
    pub assembly: f64,
    pub first_assembly: f64,
    pub analysis: f64,
    pub linear_solve: f64,
    pub first_linear_solve: f64,
    pub cost_eval: f64,
    pub first_cost_eval: f64,
    pub advance: f64,
    pub first_advance: f64,
    pub assembly_count: u32,
    pub analysis_count: u32,
    pub linear_solve_count: u32,
    pub cost_eval_count: u32,
    pub advance_count: u32,
    /// The covariance assembly the config asked for, after the solve
    /// and outside `total`; zero when none was asked.
    pub covariance: f64,
    /// Where `analysis` went, from the sparse backend.
    pub setup: COptSetupTiming,
    /// The GPU's own time, in a solve on a GPU.
    pub gpu: COptGpuTiming,
}}

/// LmStep mirror: one attempted step of the per-attempt timeline
/// (durations as seconds). Layout must match the C++ LmStep.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLmStep {{
    pub iter: u32,
    pub inner: u32,
    pub accepted: bool,
    pub factorization_failed: bool,
    pub lambda: f64,
    pub cost: f64,
    pub new_cost: f64,
    pub step_norm: f64,
    pub grad_max: f64,
    pub time: f64,
    pub assembly: f64,
    pub analysis: f64,
    pub linear_solve: f64,
    pub cost_eval: f64,
    pub advance: f64,
}}

#[repr(C)]
pub struct CLmResult {{
    pub start_cost: {fp},
    pub end_cost: {fp},
    pub iterations: u32,
    pub accepted_iterations: u32,
    pub status: i32,
    pub final_lambda: {fp},
    /// Valid iff has_timing (config.gather_timing was set).
    pub timing: CLmTiming,
    pub has_timing: bool,
    /// The full Rust result (render it with {root_sn}_result_report,
    /// read its plan with {root_sn}_result_plan). Owned by the caller:
    /// release with {root_sn}_result_free. On a failed solve it holds
    /// the partial result when the solver produced one, else null.
    pub detail: *mut ResultDetail,
}}

/// {{has, v}} mirrors of `arael::option<T>` for the plan's optional
/// statistics (layouts must match the C++ side).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptDouble {{
    pub has: bool,
    pub v: f64,
}}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptU32 {{
    pub has: bool,
    pub v: u32,
}}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptI32 {{
    pub has: bool,
    pub v: i32,
}}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRouteFlops {{
    pub reduced: f64,
    pub full: f64,
}}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COptRouteFlops {{
    pub has: bool,
    pub v: CRouteFlops,
}}

/// One form's share of a sweep phase, summed over its calls (mirrors
/// arael's FormTiming). Seconds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CFormTiming {{
    pub calls: u32,
    pub region: f64,
    pub task_sum: f64,
    pub task_max: f64,
    pub task_min: f64,
}}

/// A sweep phase's clocks: the dispatched calls and the ones run on the
/// calling thread (mirrors arael's PhaseTiming).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CPhaseTiming {{
    pub par: CFormTiming,
    pub seq: CFormTiming,
}}

/// Where the sweeps' time went (mirrors arael's ParTiming); all zero
/// unless the solve gathered timing, and `on` says which.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CParTiming {{
    pub on: bool,
    pub bind: f64,
    pub assembly_update: f64,
    pub assembly_zero: f64,
    pub assembly: CPhaseTiming,
    pub gather_grad: f64,
    pub assembly_zero_vals: f64,
    pub scatter: f64,
    pub cost_update: f64,
    pub cost: CPhaseTiming,
}}

/// What one store holds (mirrors arael's StoreFootprint).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CStoreFootprint {{
    pub self_blocks: u64,
    pub cross_blocks: u64,
    pub coo_entries: u64,
    pub bytes: u64,
}}

/// What one phase's sweeps did over a solve (mirrors arael's
/// PhaseChoice).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CPhaseChoice {{
    pub threaded: bool,
    pub calls: u32,
}}

/// What the sweeps did (mirrors arael's SweepReport). `held` is the
/// store count; {root_sn}_result_threads_held reads the footprints.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CSweepReport {{
    pub threads: u32,
    pub assembly: CPhaseChoice,
    pub cost: CPhaseChoice,
    pub timing: CParTiming,
    pub whole: CStoreFootprint,
    pub held: u32,
}}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct COptSweepReport {{
    pub has: bool,
    pub v: CSweepReport,
}}

/// What a solve's threads did (mirrors arael's ThreadReport). `sweeps`
/// is absent when the model has no threaded sweep path.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CThreadReport {{
    pub sweeps_asked: u32,
    pub linear: u32,
    pub fell_back: bool,
    pub sweeps: COptSweepReport,
}}

/// The arael version the shim was built with (mirrors arael's Version):
/// the three numbers and the tag after the dash, a static C string,
/// empty for a release.
#[repr(C)]
pub struct CAraelVersion {{
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub pre: *const c_char,
}}

#[repr(C)]
pub struct CCandidateFlops {{
    pub amd: f64,
    pub nd: f64,
}}

#[repr(C)]
pub struct COptCandidateFlops {{
    pub has: bool,
    pub v: CCandidateFlops,
}}

/// Mirror of arael's CovPlan: what a covariance assembly decided.
#[repr(C)]
pub struct CCovPlan {{
    /// CovOrdering: 0 Auto, 1 Amd, 2 NestedDissection, 3 Natural; 4 Other,
    /// a value newer than this interface. Auto resolves to the candidate
    /// it kept, so this never reads 0.
    pub ordering: u32,
    /// Factor flops down each candidate when Auto priced them.
    pub candidate_flops: COptCandidateFlops,
    /// Symbolic analyses built to reach the factor.
    pub symbolics_built: u32,
    /// Whether the block supernodal route ran.
    pub block_route: bool,
}}

/// Mirror of arael's SchurPlan: what the sparse backend decided.
/// Field order is C ABI and follows the Rust struct.
#[repr(C)]
pub struct CSchurPlan {{
    pub reduced: bool,
    pub eliminated_blocks: u32,
    pub eliminated_params: u32,
    pub kept_params: u32,
    pub fill_ratio: COptDouble,
    pub route_flops: COptRouteFlops,
    pub cg_iterations: COptU32,
    pub flop_ratio: COptDouble,
    /// ReducedOrdering: 0 NaturalBanded, 1 NaturalDense, 2 Amd, 3 Nd,
    /// 4 Natural; 5 Other, a value newer than this interface.
    pub ordering: COptI32,
    pub kept_bandwidth: u32,
    pub envelope: bool,
    /// Whether the block supernodal Cholesky factorized, rather than
    /// faer's scalar one.
    pub block_supernodal: bool,
    /// Whether the factor was f32: an f32 solve's, or one under
    /// mixed_precision.
    pub f32_factor: bool,
    /// Refinement steps summed over the solve, under mixed_precision.
    pub refinements: COptU32,
    /// Damped solves that ended above the refinement tolerance, under
    /// mixed_precision.
    pub refinement_shortfalls: COptU32,
    pub grouped_pairs: u32,
    /// SchurGroupingStatus; 20 Other, a value newer than this interface.
    pub grouping_status: u32,
    pub grouping_candidates: u32,
    pub grouping_width: u32,
}}

/// Mirror of arael's GpuReport: what a solve did on the GPU it was given.
/// The strings point into the result behind `detail` and live as long as
/// it does. Field order is C ABI.
#[repr(C)]
pub struct CGpuReport {{
    /// GpuBackend: 1 CUDA, 2 HIP, 3 the CPU device, 4 Metal. Here and in
    /// the other tags, the value after the last (here 5) is Other: a value
    /// newer than this interface.
    pub backend: u32,
    pub index: u32,
    /// The device's name and compile target; empty when the solve did not
    /// use the GPU (work 0).
    pub name: *const c_char,
    pub target: *const c_char,
    pub integrated: bool,
    /// GpuWide: 0 f64, 1 df32 (3 Other).
    pub wide: u32,
    /// GpuSolve, how the GPU solved the system: 0 not at all (work 0),
    /// 1 an f64 factor, 2 an f32 factor, 3 conjugate gradients.
    pub solve: u32,
    /// GpuElimination, how the GPU eliminated the variables of a Schur
    /// solve: 0 none were, 1 at once, 2 in batches, 3 in batches with
    /// their Hessian tiles.
    pub elimination: u32,
    pub f32_system: bool,
    /// GpuWork: 0 unused, 1 the damped solves, 2 the assembly, the damped
    /// solves and the LM loop.
    pub work: u32,
    /// HostAssembly, why the host assembled when work is 1: 1 asked,
    /// 2 no device form (the reason in no_device_form), 3 no f64; else 0.
    pub host_assembly: u32,
    pub no_device_form: *const c_char,
    pub reserved_bytes: u64,
    pub buffers_created: u64,
    pub peak_bytes: u64,
}}

/// A GPU of the machine (mirror of arael's GpuInfo). `name` is its
/// driver's name, NUL-terminated, cut to fit. Field order is C ABI.
#[repr(C)]
pub struct CGpuInfo {{
    /// GpuBackend: 1 CUDA, 2 HIP, 4 Metal; 5 Other, a value newer than
    /// this interface.
    pub backend: u32,
    pub index: u32,
    pub integrated: bool,
    pub name: [c_char; 128],
}}

fn c_gpu_info(g: &arael::simple_lm::GpuInfo) -> CGpuInfo {{
    use arael::simple_lm::GpuBackend;
    let mut name = [0 as c_char; 128];
    // whole characters of the name, the last element left for the NUL
    let mut len = g.name.len().min(name.len() - 1);
    while !g.name.is_char_boundary(len) {{
        len -= 1;
    }}
    for (c, b) in name.iter_mut().zip(&g.name.as_bytes()[..len]) {{
        *c = *b as c_char;
    }}
    CGpuInfo {{
        backend: match g.backend {{
            GpuBackend::Cuda => 1,
            GpuBackend::Hip => 2,
            GpuBackend::Cpu => 3,
            GpuBackend::Metal => 4,
            _ => 5,
        }},
        index: g.index as u32,
        integrated: g.integrated,
        name,
    }}
}}

{GROUPING_STATUS_TAG}
unsafe fn fill_plan(out: *mut CSchurPlan, p: &arael::simple_lm::SchurPlan) {{
    use arael::simple_lm::ReducedOrdering;
    let od = |o: Option<f64>| match o {{
        Some(v) => COptDouble {{ has: true, v }},
        None => COptDouble {{ has: false, v: 0.0 }},
    }};
    *out = CSchurPlan {{
        reduced: p.reduced,
        eliminated_blocks: p.eliminated_blocks as u32,
        eliminated_params: p.eliminated_params as u32,
        kept_params: p.kept_params as u32,
        grouped_pairs: p.grouped_pairs as u32,
        grouping_status: grouping_status_tag(p.grouping.status),
        grouping_candidates: p.grouping.candidates as u32,
        grouping_width: p.grouping.width as u32,
        fill_ratio: od(p.fill_ratio),
        route_flops: match p.route_flops {{
            Some((reduced, full)) => COptRouteFlops {{
                has: true,
                v: CRouteFlops {{ reduced, full }},
            }},
            None => COptRouteFlops {{
                has: false,
                v: CRouteFlops {{ reduced: 0.0, full: 0.0 }},
            }},
        }},
        cg_iterations: match p.cg_iterations {{
            Some(n) => COptU32 {{ has: true, v: n as u32 }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
        flop_ratio: od(p.flop_ratio),
        ordering: match p.ordering {{
            Some(o) => COptI32 {{
                has: true,
                v: match o {{
                    ReducedOrdering::NaturalBanded => 0,
                    ReducedOrdering::NaturalDense => 1,
                    ReducedOrdering::Amd => 2,
                    ReducedOrdering::NestedDissection => 3,
                    ReducedOrdering::Natural => 4,
                    _ => 5,
                }},
            }},
            None => COptI32 {{ has: false, v: 0 }},
        }},
        kept_bandwidth: p.kept_bandwidth as u32,
        envelope: p.envelope,
        block_supernodal: p.block_supernodal,
        f32_factor: p.f32_factor,
        refinements: match p.refinements {{
            Some(n) => COptU32 {{ has: true, v: n as u32 }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
        refinement_shortfalls: match p.refinement_shortfalls {{
            Some(n) => COptU32 {{ has: true, v: n as u32 }},
            None => COptU32 {{ has: false, v: 0 }},
        }},
    }};
}}

unsafe fn zero_result(out: *mut CLmResult) {{
    *out = CLmResult {{
        start_cost: 0.0, end_cost: 0.0, iterations: 0,
        accepted_iterations: 0, status: -1, final_lambda: 0.0,
        timing: CLmTiming::default(), has_timing: false,
        detail: std::ptr::null_mut(),
    }};
}}

unsafe fn fill_result(out: *mut CLmResult, r: &arael::simple_lm::LmResult<{fp}>) -> i32 {{
    let code = status_code(&r.status);
    let (timing, has_timing) = match &r.timing {{
        Some(t) => (CLmTiming {{
            total: t.total.as_secs_f64(),
            assembly: t.assembly.as_secs_f64(),
            first_assembly: t.first_assembly.as_secs_f64(),
            analysis: t.analysis.as_secs_f64(),
            linear_solve: t.linear_solve.as_secs_f64(),
            first_linear_solve: t.first_linear_solve.as_secs_f64(),
            cost_eval: t.cost_eval.as_secs_f64(),
            first_cost_eval: t.first_cost_eval.as_secs_f64(),
            advance: t.advance.as_secs_f64(),
            first_advance: t.first_advance.as_secs_f64(),
            assembly_count: t.assembly_count as u32,
            analysis_count: t.analysis_count as u32,
            linear_solve_count: t.linear_solve_count as u32,
            cost_eval_count: t.cost_eval_count as u32,
            advance_count: t.advance_count as u32,
            covariance: t.covariance.as_secs_f64(),
            setup: match &t.setup {{
                Some(s) => COptSetupTiming {{
                    has: true,
                    v: CSetupTiming {{
                        blocks: s.blocks.as_secs_f64(),
                        structure: s.structure.as_secs_f64(),
                        gpu_open: s.gpu_open.as_secs_f64(),
                        ordering: s.ordering.as_secs_f64(),
                        weighing: s.weighing.as_secs_f64(),
                        factor: s.factor.as_secs_f64(),
                        gpu_plan: s.gpu_plan.as_secs_f64(),
                        gpu_layout: s.gpu_layout.as_secs_f64(),
                    }},
                }},
                None => COptSetupTiming::default(),
            }},
            gpu: match &t.gpu {{
                Some(g) => COptGpuTiming {{
                    has: true,
                    v: CGpuTiming {{
                        assembly: g.assembly.as_secs_f64(),
                        attempts: g.attempts.as_secs_f64(),
                        assembly_count: g.assembly_count as u32,
                        attempt_count: g.attempt_count as u32,
                        cg: g.cg.as_secs_f64(),
                        cg_rounds: g.cg_rounds as u32,
                    }},
                }},
                None => COptGpuTiming::default(),
            }},
        }}, true),
        None => (CLmTiming::default(), false),
    }};
    *out = CLmResult {{
        start_cost: r.start_cost,
        end_cost: r.end_cost,
        iterations: r.iterations as u32,
        accepted_iterations: r.accepted_iterations as u32,
        status: code,
        final_lambda: r.final_lambda,
        timing,
        has_timing,
        detail: std::ptr::null_mut(),
    }};
    code
}}

fn boxed(r: arael::simple_lm::LmResult<{fp}>) -> *mut ResultDetail {{
    let text = |t: &str| CString::new(t.replace('\\0', \" \")).unwrap_or_default();
    let gpu_text = match &r.gpu {{
        Some(g) => [
            text(&g.name),
            text(&g.target),
            match &g.work {{
                arael::simple_lm::GpuWork::Solves(arael::simple_lm::HostAssembly::NoDeviceForm(why)) => text(why),
                _ => CString::default(),
            }},
        ],
        None => Default::default(),
    }};
    Box::into_raw(Box::new(ResultDetail {{ result: r, buf: CString::default(), gpu_text, cov_taken: false }}))
}}

#[no_mangle]
pub extern \"C\" fn {root_sn}_new() -> *mut {handle} {{
    Box::into_raw(Box::new({handle} {{
        model: Default::default(),
        text: CString::default(),{ct_init}
        failure: CSolveFailure::default(),
    }}))
}}

#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_free(h: *mut {handle}) {{
    if !h.is_null() {{
        drop(Box::from_raw(h));
    }}
}}

#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_last_error(h: *const {handle}) -> *const c_char {{
    (*h).text.as_ptr()
}}
{save_load}
/// Text report of the result behind `d` (status, cost, iterations,
/// damping, plus the timing breakdown and the backend's plan when it
/// has them). `pretty` adds colour and box-drawing glyphs. The
/// pointer is valid until the next report call on the same result or
/// {root_sn}_result_free.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_report(d: *mut ResultDetail, pretty: bool) -> *const c_char {{
    let dd = &mut *d;
    let text = if pretty {{ dd.result.pretty_report() }} else {{ dd.result.report() }};
    dd.buf = CString::new(text.replace('\\0', \" \")).unwrap_or_default();
    dd.buf.as_ptr()
}}

/// The sparse backend's plan for the result behind `d`. Returns false
/// with `out` untouched when the solve carried none (dense and band
/// solves).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_plan(d: *const ResultDetail, out: *mut CSchurPlan) -> bool {{
    match &(*d).result.solver {{
        Some(arael::simple_lm::SolverReport::Schur(p)) => {{
            fill_plan(out, p);
            true
        }}
        _ => false,
    }}
}}

/// What the solve behind `d` did on the GPU it was given. Returns false
/// with `out` untouched for a solve without a GPU.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_gpu(d: *const ResultDetail, out: *mut CGpuReport) -> bool {{
    use arael::simple_lm::{{HostAssembly, GpuBackend, GpuElimination, GpuSolve, GpuWide, GpuWork}};
    let dd = &*d;
    let Some(g) = &dd.result.gpu else {{ return false }};
    // `_` arms: a value newer than this interface, its tag Other.
    *out = CGpuReport {{
        backend: match g.backend {{
            GpuBackend::Cuda => 1,
            GpuBackend::Hip => 2,
            GpuBackend::Cpu => 3,
            GpuBackend::Metal => 4,
            _ => 5,
        }},
        index: g.index as u32,
        name: dd.gpu_text[0].as_ptr(),
        target: dd.gpu_text[1].as_ptr(),
        integrated: g.integrated,
        wide: match g.wide {{
            GpuWide::F64 => 0,
            GpuWide::Df32 => 1,
            _ => 3,
        }},
        solve: match g.solve {{
            None => 0,
            Some(GpuSolve::Factor {{ f32: false }}) => 1,
            Some(GpuSolve::Factor {{ f32: true }}) => 2,
            Some(GpuSolve::ConjugateGradients) => 3,
            Some(_) => 4,
        }},
        elimination: match g.elimination {{
            None => 0,
            Some(GpuElimination::AtOnce) => 1,
            Some(GpuElimination::Batches) => 2,
            Some(GpuElimination::HessianBatches) => 3,
            Some(_) => 4,
        }},
        f32_system: g.f32_system,
        work: match &g.work {{
            GpuWork::Unused => 0,
            GpuWork::Solves(_) => 1,
            GpuWork::Loop => 2,
            _ => 3,
        }},
        host_assembly: match &g.work {{
            GpuWork::Solves(HostAssembly::Asked) => 1,
            GpuWork::Solves(HostAssembly::NoDeviceForm(_)) => 2,
            GpuWork::Solves(HostAssembly::NoF64) => 3,
            GpuWork::Solves(_) => 4,
            _ => 0,
        }},
        no_device_form: dd.gpu_text[2].as_ptr(),
        reserved_bytes: g.reserved_bytes as u64,
        buffers_created: g.buffers_created as u64,
        peak_bytes: g.peak_bytes as u64,
    }};
    true
}}

fn c_form(f: &arael::threads::FormTiming) -> CFormTiming {{
    CFormTiming {{
        calls: f.calls as u32,
        region: f.region.as_secs_f64(),
        task_sum: f.task_sum.as_secs_f64(),
        task_max: f.task_max.as_secs_f64(),
        task_min: f.task_min.as_secs_f64(),
    }}
}}

fn c_phase(p: &arael::threads::PhaseTiming) -> CPhaseTiming {{
    CPhaseTiming {{ par: c_form(&p.par), seq: c_form(&p.seq) }}
}}

fn c_footprint(s: &arael::threads::StoreFootprint) -> CStoreFootprint {{
    CStoreFootprint {{
        self_blocks: s.self_blocks as u64,
        cross_blocks: s.cross_blocks as u64,
        coo_entries: s.coo_entries as u64,
        bytes: s.bytes as u64,
    }}
}}

fn c_choice(c: &arael::threads::PhaseChoice) -> CPhaseChoice {{
    CPhaseChoice {{ threaded: c.threaded, calls: c.calls as u32 }}
}}

/// What the solve's threads did, for the result behind `d`.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_threads(d: *const ResultDetail, out: *mut CThreadReport) {{
    let t = &(*d).result.threads;
    let sweeps = match &t.sweeps {{
        Some(s) => {{
            let g = &s.timing;
            COptSweepReport {{
                has: true,
                v: CSweepReport {{
                    threads: s.threads as u32,
                    assembly: c_choice(&s.assembly),
                    cost: c_choice(&s.cost),
                    timing: CParTiming {{
                        on: g.on,
                        bind: g.bind.as_secs_f64(),
                        assembly_update: g.assembly_update.as_secs_f64(),
                        assembly_zero: g.assembly_zero.as_secs_f64(),
                        assembly: c_phase(&g.assembly),
                        gather_grad: g.gather_grad.as_secs_f64(),
                        assembly_zero_vals: g.assembly_zero_vals.as_secs_f64(),
                        scatter: g.scatter.as_secs_f64(),
                        cost_update: g.cost_update.as_secs_f64(),
                        cost: c_phase(&g.cost),
                    }},
                    whole: c_footprint(&s.whole),
                    held: s.held.len() as u32,
                }},
            }}
        }}
        None => COptSweepReport::default(),
    }};
    *out = CThreadReport {{
        sweeps_asked: t.sweeps_asked as u32,
        linear: t.linear as u32,
        fell_back: t.fell_back(),
        sweeps,
    }};
}}

/// What each split store of the result behind `d` holds
/// (SweepReport::held). Copies up to `cap` records into `out` and
/// returns the total count -- call with cap 0 to size the buffer.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_threads_held(d: *const ResultDetail, out: *mut CStoreFootprint, cap: u64) -> u64 {{
    let held: &[arael::threads::StoreFootprint] = match &(*d).result.threads.sweeps {{
        Some(s) => &s.held,
        None => &[],
    }};
    for (i, s) in held.iter().take(cap as usize).enumerate() {{
        *out.add(i) = c_footprint(s);
    }}
    held.len() as u64
}}

/// The covariance the config asked for (CLmConfig::covariance),
/// assembled at the solution by the solve behind `d`. Moves it out of
/// the result: returns 0 and the owned handle in `out` (release with
/// {root_sn}_cov_free), 1 with `out` null when the config did not
/// ask, 2 when an earlier call already took it, -1 when the assembly
/// failed (text via {root_sn}_result_error).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_covariance(d: *mut ResultDetail, out: *mut *mut {root}Cov) -> i32 {{
    *out = std::ptr::null_mut();
    let dd = &mut *d;
    if dd.cov_taken {{
        return 2;
    }}
    match std::mem::replace(&mut dd.result.covariance, Err(CovError::NotRequested)) {{
        Ok(c) => {{
            dd.cov_taken = true;
            *out = Box::into_raw(Box::new({root}Cov {{ cov: c, text: CString::default() }}));
            0
        }}
        Err(CovError::NotRequested) => 1,
        Err(e) => {{
            dd.result.covariance = Err(e);
            dd.buf = CString::new(format!(\"{{}}\", e).replace('\\0', \" \")).unwrap_or_default();
            -1
        }}
    }}
}}

/// The text of the last failure reported by a call on the result
/// behind `d` ({root_sn}_result_covariance). Valid until the next
/// call on the same result or {root_sn}_result_free.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_error(d: *const ResultDetail) -> *const c_char {{
    (*d).buf.as_ptr()
}}

/// Per-attempt timeline of the result behind `d` (LmTiming::steps;
/// populated when the solve ran with gather_timing, empty
/// otherwise). Copies up to `cap` records into `out` and returns the
/// total count -- call with cap 0 to size the buffer.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_steps(d: *const ResultDetail, out: *mut CLmStep, cap: u64) -> u64 {{
    let steps: &[arael::simple_lm::LmStep] = match &(*d).result.timing {{
        Some(t) => &t.steps,
        None => &[],
    }};
    for (i, s) in steps.iter().take(cap as usize).enumerate() {{
        *out.add(i) = CLmStep {{
            iter: s.iter as u32,
            inner: s.inner as u32,
            accepted: s.accepted,
            factorization_failed: s.factorization_failed,
            lambda: s.lambda,
            cost: s.cost,
            new_cost: s.new_cost,
            step_norm: s.step_norm,
            grad_max: s.grad_max,
            time: s.time.as_secs_f64(),
            assembly: s.assembly.as_secs_f64(),
            analysis: s.analysis.as_secs_f64(),
            linear_solve: s.linear_solve.as_secs_f64(),
            cost_eval: s.cost_eval.as_secs_f64(),
            advance: s.advance.as_secs_f64(),
        }};
    }}
    steps.len() as u64
}}

/// Release the Rust result behind a CLmResult. Null is fine.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_result_free(d: *mut ResultDetail) {{
    if !d.is_null() {{
        drop(Box::from_raw(d));
    }}
}}

/// Drop arael log messages above `level` (0 Off, 1 Error, 2 Warn,
/// 3 Info; Info -- everything -- is the default). Process-wide: all
/// models and roots share it.
#[no_mangle]
pub extern \"C\" fn {root_sn}_set_log_level(level: u32) {{
    arael::log::set_level(match level {{
        0 => arael::log::Level::Off,
        1 => arael::log::Level::Error,
        2 => arael::log::Level::Warn,
        _ => arael::log::Level::Info,
    }});
}}

/// The C log sink: the user pointer given with it, the message's level
/// (1 Error, 2 Warn, 3 Info) and the message, NUL-terminated and valid
/// only during the call.
type CLogSinkFn = extern \"C\" fn(*mut core::ffi::c_void, u32, *const c_char);

struct CLogSink {{
    f: CLogSinkFn,
    user: *mut core::ffi::c_void,
}}

// The sink is called on whichever thread logs: the caller hands over a
// function and a pointer that may be used from any thread.
unsafe impl Send for CLogSink {{}}
unsafe impl Sync for CLogSink {{}}

impl CLogSink {{
    fn call(&self, level: arael::log::Level, msg: &str) {{
        let c = CString::new(msg.replace('\\0', \" \")).unwrap();
        (self.f)(self.user, level as u32, c.as_ptr());
    }}
}}

/// Send arael's log messages to `sink` instead of stderr; a null `sink`
/// puts stderr back. Process-wide: all models and roots share it. The
/// sink is called on whichever thread logs, several at once under
/// threads. Returns once no call of the previous sink is running; must
/// not be called from inside a sink.
#[no_mangle]
pub extern \"C\" fn {root_sn}_set_log_sink(sink: Option<CLogSinkFn>, user: *mut core::ffi::c_void) {{
    match sink {{
        Some(f) => {{
            let s = CLogSink {{ f, user }};
            arael::log::set_sink(move |level, msg| s.call(level, msg));
        }}
        None => arael::log::reset_sink(),
    }}
}}

/// Stop and join arael's sweep worker threads; the next threaded solve
/// spawns them again. Process-wide. Without the `threads` feature no
/// worker is ever spawned and it returns at once.
#[no_mangle]
pub extern \"C\" fn {root_sn}_pool_shutdown() {{
    arael::pool::shutdown();
}}

/// Clears cached modules and kernels on all devices of this library.
#[no_mangle]
pub extern \"C\" fn {root_sn}_gpu_flush() {{
    arael::simple_lm::GpuDevice::flush();
}}

/// The solver ABI revision and model ID. Returns a static C string.
#[no_mangle]
pub extern \"C\" fn {root_sn}_arael_abi() -> *const c_char {{
    c\"{abi}\".as_ptr()
}}

/// The arael version the shim was built with; `pre` points at a static
/// C string.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_arael_version(out: *mut CAraelVersion) {{
    static PRE: std::sync::OnceLock<CString> = std::sync::OnceLock::new();
    *out = CAraelVersion {{
        major: arael::VERSION.major,
        minor: arael::VERSION.minor,
        patch: arael::VERSION.patch,
        pre: PRE.get_or_init(|| CString::new(arael::VERSION.pre).unwrap()).as_ptr(),
    }};
}}

/// The machine's GPUs, the preferred first (arael's
/// GpuDevice::available): discrete before integrated, then CUDA, HIP,
/// Metal, of the runtimes the shim was built with. Copies up to `cap`
/// records into `out` and returns the total count -- call with cap 0 to
/// size the buffer.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_gpu_available(out: *mut CGpuInfo, cap: u64) -> u64 {{
    let gpus = arael::simple_lm::GpuDevice::available();
    for (i, g) in gpus.iter().take(cap as usize).enumerate() {{
        *out.add(i) = c_gpu_info(g);
    }}
    gpus.len() as u64
}}

/// Whether the shim was built with the runtime of `backend`, a GpuBackend
/// value (arael's GpuBackend::compiled_in); false for the values that name
/// no runtime.
#[no_mangle]
pub extern \"C\" fn {root_sn}_gpu_runtime(backend: u32) -> bool {{
    use arael::simple_lm::GpuBackend;
    match backend {{
        1 => GpuBackend::Cuda.compiled_in(),
        2 => GpuBackend::Hip.compiled_in(),
        3 => GpuBackend::Cpu.compiled_in(),
        4 => GpuBackend::Metal.compiled_in(),
        _ => false,
    }}
}}

/// The preferred GPU of the machine (arael's GpuDevice::detect, which
/// logs what it found): true and the GPU in `out`, false with `out`
/// untouched without one.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_gpu_detect(out: *mut CGpuInfo) -> bool {{
    let Some(gpu) = arael::simple_lm::GpuDevice::detect() else {{ return false }};
    // the listing's record of it has its name
    let gpus = arael::simple_lm::GpuDevice::available();
    let Some(g) = gpus.iter().find(|g| g.backend == gpu.backend() && g.index == gpu.index()) else {{ return false }};
    *out = c_gpu_info(g);
    true
}}

/// Empty string when the model is clean, the Diagnostic text otherwise.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_validate(h: *mut {handle}) -> *const c_char {{
    let hh = &mut *h;
    let text = match catch_unwind(AssertUnwindSafe(|| {{
        let d = hh.model.validate();
        if d.is_clean() {{ String::new() }} else {{ d.to_string() }}
    }})) {{
        Ok(t) => t,
        Err(p) => panic_text(p),
    }};
    set_text(hh, &text);
    hh.text.as_ptr()
}}
",
        used.join(", ")));

    out.push_str(&format!(
"
/// Returns the status code (>= 0: LmStatus; -1: solve failure; -2:
/// panic). Failure text via {root_sn}_last_error. On success (and on
/// a failure that got past its first assembly, where `out` carries
/// the partial result) `out.detail` owns the full Rust result --
/// release it with {root_sn}_result_free.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_solve_dense(
    h: *mut {handle},
    cfg: *const CLmConfig,
    out: *mut CLmResult,
) -> i32 {{
    let hh = &mut *h;
    let c = (*cfg).to_config();
    zero_result(out);
    match catch_unwind(AssertUnwindSafe(|| hh.model.solve_dense(&c))) {{
        Ok(Ok(r)) => {{
            let code = fill_result(out, &r);
            (*out).detail = boxed(r);
            set_text(hh, \"\");
            hh.failure = CSolveFailure::default();
            code
        }}
        Ok(Err(f)) => {{
            set_text(hh, &f.to_string());
            hh.failure = failure_of(&f.kind);
            if let Some(p) = f.partial {{
                fill_result(out, &p);
                (*out).status = -1;
                (*out).detail = boxed(*p);
            }}
            -1
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            hh.failure = CSolveFailure::default();
            (*out).status = -2;
            -2
        }}
    }}
}}

/// As {root_sn}_solve_dense, with the sparse backend. `opts` selects
/// its route (ordering, Schur policy, envelope); null means the
/// defaults ({root_sn}_sparse_options shows them).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_solve_sparse(
    h: *mut {handle},
    cfg: *const CLmConfig,
    opts: *const CSparseOptions,
    out: *mut CLmResult,
) -> i32 {{
    let hh = &mut *h;
    let c = (*cfg).to_config();
    zero_result(out);
    match catch_unwind(AssertUnwindSafe(|| {{
        if opts.is_null() {{
            hh.model.solve_sparse(&c)
        }} else {{
            let mut s = SparseFaer::<{fp}>::from_options(&(*opts).to_options());
            hh.model.solve_with(&mut s, &c)
        }}
    }})) {{
        Ok(Ok(r)) => {{
            let code = fill_result(out, &r);
            (*out).detail = boxed(r);
            set_text(hh, \"\");
            hh.failure = CSolveFailure::default();
            code
        }}
        Ok(Err(f)) => {{
            set_text(hh, &f.to_string());
            hh.failure = failure_of(&f.kind);
            if let Some(p) = f.partial {{
                fill_result(out, &p);
                (*out).status = -1;
                (*out).detail = boxed(*p);
            }}
            -1
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            hh.failure = CSolveFailure::default();
            (*out).status = -2;
            -2
        }}
    }}
}}

/// A warm-reuse session over the sparse backend (Rust's LmSession):
/// keeps the analysis -- pattern, ordering, symbolic factorization,
/// Schur plan -- across solves, so only the first pays for it. Warm
/// solves are bit-identical to cold ones. Call
/// {root_sn}_session_invalidate after any structural change: a
/// changed parameter or block count without it fails the solve, and a
/// change that keeps every count solves warm through stale analysis
/// (undefined).
pub struct {root}Session {{
    // Err carries a construction panic (a bad options tag), reported
    // by the first solve.
    session: Result<LmSession<{fp}, SparseFaer<{fp}>>, String>,
}}

/// New session; `opts` as in {root_sn}_solve_sparse (null =
/// defaults). Never fails: a bad options tag is reported by the
/// first solve (status -2 with the tag in the text).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_new(
    opts: *const CSparseOptions,
) -> *mut {root}Session {{
    let session = catch_unwind(AssertUnwindSafe(|| {{
        if opts.is_null() {{
            LmSession::new(SparseFaer::<{fp}>::new())
        }} else {{
            LmSession::new(SparseFaer::<{fp}>::from_options(&(*opts).to_options()))
        }}
    }})).map_err(panic_text);
    Box::into_raw(Box::new({root}Session {{ session }}))
}}

#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_free(s: *mut {root}Session) {{
    if !s.is_null() {{
        drop(Box::from_raw(s));
    }}
}}

/// Drop the learned structure; the next solve runs cold.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_invalidate(s: *mut {root}Session) {{
    if let Ok(sess) = &mut (*s).session {{
        sess.invalidate();
    }}
}}

/// As {root_sn}_solve_sparse, through the session's cached analysis.
/// Error text lands on the model handle ({root_sn}_last_error).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_solve(
    s: *mut {root}Session,
    h: *mut {handle},
    cfg: *const CLmConfig,
    out: *mut CLmResult,
) -> i32 {{
    let ss = &mut *s;
    let hh = &mut *h;
    let c = (*cfg).to_config();
    zero_result(out);
    let session = match &mut ss.session {{
        Ok(sess) => sess,
        Err(msg) => {{
            let msg = msg.clone();
            set_text(hh, &msg);
            (*out).status = -2;
            return -2;
        }}
    }};
    match catch_unwind(AssertUnwindSafe(|| session.solve(&mut hh.model, &c))) {{
        Ok(Ok(r)) => {{
            let code = fill_result(out, &r);
            (*out).detail = boxed(r);
            set_text(hh, \"\");
            hh.failure = CSolveFailure::default();
            code
        }}
        Ok(Err(f)) => {{
            set_text(hh, &f.to_string());
            hh.failure = failure_of(&f.kind);
            if let Some(p) = f.partial {{
                fill_result(out, &p);
                (*out).status = -1;
                (*out).detail = boxed(*p);
            }}
            -1
        }}
        Err(p) => {{
            // A panic mid-solve may leave the session's cached
            // analysis half-built; drop it so the next solve is cold.
            session.invalidate();
            let msg = panic_text(p);
            set_text(hh, &msg);
            hh.failure = CSolveFailure::default();
            (*out).status = -2;
            -2
        }}
    }}
}}
"));

    // Band solve, through solve_with like the sparse one with options.
    out.push_str(&format!(
"
/// Band Cholesky solve; `kd` is the Hessian half-bandwidth in scalar
/// parameters. Returns the status code (>= 0: LmStatus; -1: solve
/// failure; -2: panic). Failure text via {root_sn}_last_error;
/// `out.detail` as in the other solves.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_solve_band(
    h: *mut {handle},
    kd: u32,
    cfg: *const CLmConfig,
    out: *mut CLmResult,
) -> i32 {{
    let hh = &mut *h;
    let c = (*cfg).to_config();
    zero_result(out);
    match catch_unwind(AssertUnwindSafe(|| {{
        hh.model.solve_with(&mut arael::simple_lm::Band::new(kd as usize), &c)
    }})) {{
        Ok(Ok(r)) => {{
            let code = fill_result(out, &r);
            (*out).detail = boxed(r);
            set_text(hh, \"\");
            hh.failure = CSolveFailure::default();
            code
        }}
        Ok(Err(f)) => {{
            set_text(hh, &f.to_string());
            hh.failure = failure_of(&f.kind);
            if let Some(p) = f.partial {{
                fill_result(out, &p);
                (*out).status = -1;
                (*out).detail = boxed(*p);
            }}
            -1
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            hh.failure = CSolveFailure::default();
            (*out).status = -2;
            -2
        }}
    }}
}}
"));

    // Cost evaluation at the current parameter values.
    let cast = if fp == "f32" { " as f64" } else { "" };
    out.push_str(&format!(
"
/// Total cost at the current parameter values (evaluated at the
/// model's precision, returned as f64). NaN on a caught panic, with
/// the text via {root_sn}_last_error (a healthy cost can also be NaN
/// -- non-finite parameters -- so check last_error to distinguish).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cost(h: *mut {handle}) -> f64 {{
    let hh = &mut *h;
    match catch_unwind(AssertUnwindSafe(|| {{
        let mut params = Vec::new();
        hh.model.serialize(&mut params);
        hh.model.calc_cost(&params){cast}
    }})) {{
        Ok(c) => {{
            set_text(hh, \"\");
            c
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            f64::NAN
        }}
    }}
}}
"));

    // Per-constraint cost breakdown, only for `#[arael(root, jacobian)]`
    // roots (calc_cost_table lives on the JacobianModel trait the
    // attribute generates).
    if model.jacobian {
        out.push_str(&format!(
"
/// Per-constraint cost breakdown at the current parameters: each
/// block's robustified cost (a `loss` applied) grouped by constraint
/// label (`name = \"...\"` on the constraint attribute, else the
/// struct name); the table sums to {root_sn}_cost. Sorts the
/// table by label, stores it on the handle, and returns the row count
/// (-2: panic, text via {root_sn}_last_error). Read the rows with
/// {root_sn}_cost_table_name / _value.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cost_table(h: *mut {handle}) -> i32 {{
    let hh = &mut *h;
    match catch_unwind(AssertUnwindSafe(|| {{
        let mut params = Vec::new();
        hh.model.serialize(&mut params);
        arael::model::JacobianModel::calc_cost_table(&mut hh.model, &params)
    }})) {{
        Ok(t) => {{
            let mut rows: Vec<(&str, f64)> =
                t.into_iter().map(|(k, v)| (k, v{cast})).collect();
            rows.sort_by(|a, b| a.0.cmp(b.0));
            hh.cost_table = rows.into_iter()
                .map(|(k, v)| (CString::new(k).unwrap_or_default(), v))
                .collect();
            hh.cost_table.len() as i32
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            -2
        }}
    }}
}}

/// Label of cost-table row `i`; valid until the next
/// {root_sn}_cost_table call.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cost_table_name(h: *const {handle}, i: u32) -> *const c_char {{
    let hh = &*h;
    hh.cost_table[i as usize].0.as_ptr()
}}

/// Value of cost-table row `i`.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cost_table_value(h: *const {handle}, i: u32) -> f64 {{
    let hh = &*h;
    hh.cost_table[i as usize].1
}}

/// A computed Jacobian, owned by the caller (release with
/// {root_sn}_jac_free). A snapshot of the current parameters: later
/// solves or edits do not touch it.
pub struct {root}Jac {{
    jac: arael::model::Jacobian<{fp}>,
    text: CString,
}}

fn jac_text(j: &mut {root}Jac, msg: &str) {{
    j.text = CString::new(msg.replace('\\0', \" \")).unwrap_or_default();
}}

/// Error text of the last failed query on this Jacobian.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_error(j: *const {root}Jac) -> *const c_char {{
    (&*j).text.as_ptr()
}}

/// Release a Jacobian. Null is fine.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_free(j: *mut {root}Jac) {{
    if !j.is_null() {{
        drop(Box::from_raw(j));
    }}
}}

/// The sparse Jacobian at the current parameters. 0 with the owned
/// box in `out`; -2 (panic, text via {root_sn}_last_error).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_calc_jacobian(h: *mut {handle}, out: *mut *mut {root}Jac) -> i32 {{
    let hh = &mut *h;
    *out = std::ptr::null_mut();
    match catch_unwind(AssertUnwindSafe(|| {{
        let mut params = Vec::new();
        hh.model.serialize(&mut params);
        arael::model::JacobianModel::calc_jacobian(&mut hh.model, &params)
    }})) {{
        Ok(j) => {{
            *out = Box::into_raw(Box::new({root}Jac {{
                jac: j,
                text: CString::default(),
            }}));
            set_text(hh, \"\");
            0
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            -2
        }}
    }}
}}

/// Number of residual rows.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_num_residuals(j: *const {root}Jac) -> u64 {{
    (&*j).jac.num_residuals() as u64
}}

/// Number of parameter columns.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_num_params(j: *const {root}Jac) -> u64 {{
    (&*j).jac.num_params as u64
}}

/// Singular values, descending, always f64. `column_normalised`
/// scales each column to unit L2 norm first, so the spectrum
/// reflects rank alone (near-zero values count the free DOF). Copies
/// up to `cap` values into `out` and returns the total count (cap 0
/// sizes the buffer); -2 (panic, text via {root_sn}_jac_error).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_singular_values(j: *mut {root}Jac, column_normalised: bool, out: *mut f64, cap: u64) -> i64 {{
    let jj = &mut *j;
    match catch_unwind(AssertUnwindSafe(|| if column_normalised {{
        jj.jac.singular_values_column_normalized()
    }} else {{
        jj.jac.singular_values()
    }})) {{
        Ok(sv) => {{
            for (i, v) in sv.iter().take(cap as usize).enumerate() {{
                *out.add(i) = *v;
            }}
            sv.len() as i64
        }}
        Err(p) => {{
            let msg = panic_text(p);
            jac_text(jj, &msg);
            -2
        }}
    }}
}}

/// L2 norm of each Jacobian column, in parameter-index order. Copies
/// up to `cap` values into `out` and returns the total count (cap 0
/// sizes the buffer); -2 (panic, text via {root_sn}_jac_error).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_jac_column_l2_norms(j: *mut {root}Jac, out: *mut f64, cap: u64) -> i64 {{
    let jj = &mut *j;
    match catch_unwind(AssertUnwindSafe(|| jj.jac.column_l2_norms())) {{
        Ok(norms) => {{
            for (i, v) in norms.iter().take(cap as usize).enumerate() {{
                *out.add(i) = *v;
            }}
            norms.len() as i64
        }}
        Err(p) => {{
            let msg = panic_text(p);
            jac_text(jj, &msg);
            -2
        }}
    }}
}}
"));
    }

    // Covariance: an owned assembly per call; queries and their error
    // text live on it. The per-entity queries set the text, so a root with
    // no entity that has parameters gets no setter.
    let cov_text = if surfaced_types(model).iter().any(|(_, t)| t.role == "entity" && t.param_count > 0) {
        format!(
"
fn cov_text(c: &mut {root}Cov, msg: &str) {{
    c.text = CString::new(msg.replace('\\0', \" \")).unwrap_or_default();
}}
")
    } else {
        String::new()
    };
    out.push_str(&format!(
"
/// An assembled covariance, owned by the caller (release with
/// {root_sn}_cov_free). Independent of later assemblies; entity
/// arguments to its queries must come from the live model.
pub struct {root}Cov {{
    cov: CovAssembly,
    text: CString,
}}
{cov_text}
/// Error text of the last failed query on this assembly.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cov_error(c: *const {root}Cov) -> *const c_char {{
    (&*c).text.as_ptr()
}}

/// What the assembly decided. Always succeeds -- every assembly has a plan.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cov_plan(c: *const {root}Cov, out: *mut CCovPlan) {{
    let p = (&*c).cov.plan();
    *out = CCovPlan {{
        ordering: match p.ordering {{
            arael::covariance::CovOrdering::Auto => 0,
            arael::covariance::CovOrdering::Amd => 1,
            arael::covariance::CovOrdering::NestedDissection => 2,
            arael::covariance::CovOrdering::Natural => 3,
            _ => 4,
        }},
        candidate_flops: match p.candidate_flops {{
            Some((amd, nd)) => COptCandidateFlops {{
                has: true,
                v: CCandidateFlops {{ amd, nd }},
            }},
            None => COptCandidateFlops {{
                has: false,
                v: CCandidateFlops {{ amd: 0.0, nd: 0.0 }},
            }},
        }},
        symbolics_built: p.symbolics_built as u32,
        block_route: (&*c).cov.took_block_route(),
    }};
}}

/// Release an assembly. Null is fine.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_cov_free(c: *mut {root}Cov) {{
    if !c.is_null() {{
        drop(Box::from_raw(c));
    }}
}}

/// mode: 0 = PerQuery, 1 = AllMarginals, 2 = TriDiagonal. On 0 `out`
/// holds the owned assembly; -1 (error, text via
/// {root_sn}_last_error), -2 (panic).
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_assemble_covariance(h: *mut {handle}, mode: u32, out: *mut *mut {root}Cov) -> i32 {{
    {root_sn}_assemble_covariance_with(h, mode, 0, 0, out)
}}

/// {root_sn}_assemble_covariance with the assembly spelled out.
/// ordering: 0 = Auto, 1 = Amd, 2 = NestedDissection, 3 = Natural.
/// block_supernodal: 0 = Auto, 1 = Always, 2 = Never.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_assemble_covariance_with(
    h: *mut {handle}, mode: u32, ordering: u32, block_supernodal: u32,
    out: *mut *mut {root}Cov,
) -> i32 {{
    let mut ctx = arael::threads::Context::new();
    {root_sn}_cov_build(&mut *h, mode, ordering, block_supernodal, &mut ctx, out)
}}

/// {root_sn}_assemble_covariance reusing what the session's solves
/// built. Error text lands on the model handle.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_assemble_covariance(
    s: *mut {root}Session, h: *mut {handle}, mode: u32, out: *mut *mut {root}Cov,
) -> i32 {{
    {root_sn}_session_assemble_covariance_with(s, h, mode, 0, 0, out)
}}

/// {root_sn}_session_assemble_covariance with the assembly spelled out.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_session_assemble_covariance_with(
    s: *mut {root}Session, h: *mut {handle}, mode: u32, ordering: u32, block_supernodal: u32,
    out: *mut *mut {root}Cov,
) -> i32 {{
    let hh = &mut *h;
    *out = std::ptr::null_mut();
    match &mut (*s).session {{
        Ok(sess) => {root_sn}_cov_build(hh, mode, ordering, block_supernodal, sess.context_mut(), out),
        Err(msg) => {{
            let msg = msg.clone();
            set_text(hh, &msg);
            -2
        }}
    }}
}}

unsafe fn {root_sn}_cov_build(
    hh: &mut {handle}, mode: u32, ordering: u32, block_supernodal: u32,
    ctx: &mut arael::threads::Context, out: *mut *mut {root}Cov,
) -> i32 {{
    *out = std::ptr::null_mut();
    let m = cov_mode_of(mode);
    let opts = cov_options_of(ordering, block_supernodal);
    match catch_unwind(AssertUnwindSafe(|| hh.model.assemble_covariance_with(m, &opts, ctx))) {{
        Ok(Ok(c)) => {{
            *out = Box::into_raw(Box::new({root}Cov {{
                cov: c,
                text: CString::default(),
            }}));
            set_text(hh, \"\");
            0
        }}
        Ok(Err(e)) => {{
            set_text(hh, &format!(\"{{}}\", e));
            -1
        }}
        Err(p) => {{
            let msg = panic_text(p);
            set_text(hh, &msg);
            -2
        }}
    }}
}}
"));
    for (tn, t) in surfaced_types(model) {
        if t.role != "entity" || t.param_count == 0 {
            continue;
        }
        let sn = format!("{root_sn}_{}", snake(tn));
        out.push_str(&format!(
"
/// Row-major dim x dim marginal covariance (f64) of one `{tn}`; returns
/// dim, or -1 (error) / -2 (panic) / -3 (buffer too small), text via {root_sn}_cov_error.
#[no_mangle]
pub unsafe extern \"C\" fn {sn}_marginal_cov(
    c: *mut {root}Cov,
    p: *const {tn},
    out: *mut f64,
    cap: u32,
) -> i32 {{
    let cc = &mut *c;
    match catch_unwind(AssertUnwindSafe(|| cc.cov.marginal_cov(&*p))) {{
        Ok(Ok(m)) => {{
            let dim = m.nrows();
            if (dim * dim) as u32 > cap {{
                cov_text(cc, \"marginal_cov: buffer too small\");
                return -3;
            }}
            for r in 0..dim {{
                for c in 0..dim {{
                    *out.add(r * dim + c) = m[(r, c)];
                }}
            }}
            dim as i32
        }}
        Ok(Err(e)) => {{
            cov_text(cc, &format!(\"{{}}\", e));
            -1
        }}
        Err(p2) => {{
            let msg = panic_text(p2);
            cov_text(cc, &msg);
            -2
        }}
    }}
}}
/// Row-major dim x dim conditional covariance (f64) of one `{tn}`
/// (all other parameters held fixed); returns dim, or -1 (error) /
/// -2 (panic) / -3 (no assembly or buffer too small), text via
/// {root_sn}_last_error.
#[no_mangle]
pub unsafe extern \"C\" fn {sn}_conditional_cov(
    c: *mut {root}Cov,
    p: *const {tn},
    out: *mut f64,
    cap: u32,
) -> i32 {{
    let cc = &mut *c;
    match catch_unwind(AssertUnwindSafe(|| cc.cov.conditional_cov(&*p))) {{
        Ok(Ok(m)) => {{
            let dim = m.nrows();
            if (dim * dim) as u32 > cap {{
                cov_text(cc, \"conditional_cov: buffer too small\");
                return -3;
            }}
            for r in 0..dim {{
                for c in 0..dim {{
                    *out.add(r * dim + c) = m[(r, c)];
                }}
            }}
            dim as i32
        }}
        Ok(Err(e)) => {{
            cov_text(cc, &format!(\"{{}}\", e));
            -1
        }}
        Err(p2) => {{
            let msg = panic_text(p2);
            cov_text(cc, &msg);
            -2
        }}
    }}
}}
/// Per-parameter standard deviations (sqrt of the marginal diagonal)
/// of one `{tn}`; returns the count, or -1 (error) / -2 (panic) / -3
/// (no assembly or buffer too small), text via {root_sn}_cov_error.
/// Works on every CovMode, including TriDiagonal.
#[no_mangle]
pub unsafe extern \"C\" fn {sn}_std_dev(
    c: *mut {root}Cov,
    p: *const {tn},
    out: *mut f64,
    cap: u32,
) -> i32 {{
    let cc = &mut *c;
    match catch_unwind(AssertUnwindSafe(|| cc.cov.std_dev(&*p))) {{
        Ok(Ok(sd)) => {{
            if sd.len() as u32 > cap {{
                cov_text(cc, \"std_dev: buffer too small\");
                return -3;
            }}
            for (i, v) in sd.iter().enumerate() {{
                *out.add(i) = *v;
            }}
            sd.len() as i32
        }}
        Ok(Err(e)) => {{
            cov_text(cc, &format!(\"{{}}\", e));
            -1
        }}
        Err(p2) => {{
            let msg = panic_text(p2);
            cov_text(cc, &msg);
            -2
        }}
    }}
}}
"));
    }

    // Cross-covariance for every ordered pair of parameterized entities.
    let cov_entities: Vec<(&String, &crate::ir::Type)> = surfaced_types(model)
        .into_iter()
        .filter(|(_, t)| t.role == "entity" && t.param_count > 0)
        .collect();
    for (an, _) in &cov_entities {
        for (bn, _) in &cov_entities {
            let a_sn = snake(an);
            let b_sn = snake(bn);
            out.push_str(&format!(
"
/// Row-major pa x pb cross-covariance (f64) between a `{an}` and a
/// `{bn}`; returns the row count, or -1 (error) / -2 (panic) / -3 (buffer too small), text via {root_sn}_cov_error.
#[no_mangle]
pub unsafe extern \"C\" fn {root_sn}_{a_sn}_{b_sn}_cross_cov(
    c: *mut {root}Cov,
    a: *const {an},
    b: *const {bn},
    out: *mut f64,
    cap: u32,
) -> i32 {{
    let cc = &mut *c;
    match catch_unwind(AssertUnwindSafe(|| cc.cov.cross_cov(&*a, &*b))) {{
        Ok(Ok(m)) => {{
            let (rows, cols) = (m.nrows(), m.ncols());
            if (rows * cols) as u32 > cap {{
                cov_text(cc, \"cross_cov: buffer too small\");
                return -3;
            }}
            for r in 0..rows {{
                for c in 0..cols {{
                    *out.add(r * cols + c) = m[(r, c)];
                }}
            }}
            rows as i32
        }}
        Ok(Err(e)) => {{
            cov_text(cc, &format!(\"{{}}\", e));
            -1
        }}
        Err(p2) => {{
            let msg = panic_text(p2);
            cov_text(cc, &msg);
            -2
        }}
    }}
}}
"));
        }
    }

    // Root fields through the handle.
    let root_ty = model.types.get(root).ok_or("root type missing from sidecar")?;
    for f in &root_ty.fields {
        field_accessors(&mut out, model, &root_sn, &handle, "(*p).model", root, f)?;
    }

    // Every surfaced type's fields over raw pointers. Symbols carry
    // the root prefix so several generated models link into one binary
    // without collisions.
    for (tn, t) in surfaced_types(model) {
        let sn = format!("{root_sn}_{}", snake(tn));
        for f in &t.fields {
            field_accessors(&mut out, model, &sn, tn, "(*p)", tn, f)?;
        }
    }

    // The slot-record assigners behind every `push_n`, one per
    // surfaced type.
    for (tn, t) in surfaced_types(model) {
        assign_slots_fn(&mut out, model, tn, t);
    }

    Ok(out)
}
