//! C++ header emitter: thin inline wrapper classes over the shim's C
//! ABI, using the arael math headers for value types. Entity classes
//! hold raw pointers (stable for refs-flavored containers;
//! std::vec::Vec-backed ones invalidate on push -- each view's comment
//! says which). Classes are emitted children-first (containment is
//! cycle-free), so nested views can construct element wrappers inline.

use crate::emit_ffi::surfaced_types;
use crate::ir::{Field, Model, Type, snake};
use crate::leaves::{Leaf, LeafTy, leaves};

fn scalar_cpp(of: &str) -> Option<&'static str> {
    Some(match of {
        "f64" => "double",
        "f32" => "float",
        "bool" => "bool",
        "u32" => "uint32_t",
        "i32" => "int32_t",
        _ => return None,
    })
}

/// Math type -> the arael C++ math type (layout-matched to the shim's
/// repr(C) mirrors).
fn math_cpp(of: &str) -> Option<String> {
    Some(match of {
        "vect2f" => "vect2f".to_string(),
        "vect2d" => "vect2d".to_string(),
        "vect3f" => "vect3f".to_string(),
        "vect3d" => "vect3d".to_string(),
        "matrix2f" => "matrix2f".to_string(),
        "matrix2d" => "matrix2d".to_string(),
        "matrix3f" => "matrix3f".to_string(),
        "matrix3d" => "matrix3d".to_string(),
        "quaternf" => "quaternf".to_string(),
        "quaternd" => "quaternd".to_string(),
        _ => {
            // N-dimensional instantiations map to the C++ templates
            // (layout: T e[N] / vect<T, C> rows[R], matching the mirrors).
            let (scalar, dims) = crate::ir::ndim_math(of)?;
            let sc = if scalar == "f32" { "float" } else { "double" };
            return Some(match dims.len() {
                1 => format!("vect<{}, {}>", sc, dims[0]),
                _ => format!("matrix<{}, {}, {}>", sc, dims[0], dims[1]),
            });
        }
    })
}

fn float_cpp(precision: &str) -> &'static str {
    if precision == "f32" { "float" } else { "double" }
}

pub fn camel(field: &str) -> String {
    let mut out = String::new();
    let mut up = true;
    for c in field.chars() {
        if c == '_' {
            up = true;
        } else if up {
            out.push(c.to_ascii_uppercase());
            up = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// Value type of a get/set field as (C++ type, ffi decl type) --
/// identical strings here since the extern decls use the arael math
/// types directly.
fn value_type(f: &Field) -> Option<String> {
    let of = f.of.as_deref().unwrap_or("");
    match f.kind.as_str() {
        "data" | "param" => scalar_cpp(of).map(str::to_string).or_else(|| math_cpp(of)),
        "euler_param" => {
            let s = f.euler_value_scalar();
            Some(match (f.variant.as_deref().unwrap_or("simple"), s) {
                ("rotvec", "f32") => "quaternf",
                ("rotvec", _) => "quaternd",
                (_, "f32") => "vect3f",
                (_, _) => "vect3d",
            }.to_string())
        }
        _ => None,
    }
}

struct Cpp {
    ffi: String,
    body: String,
}

/// A leaf's element type in the batch calls, as (C++ type, the C
/// function's pointee): a ref is its typed handle, a math value its
/// struct, a bool one byte.
fn leaf_cpp(l: &Leaf, elem_ty: &Type) -> Result<(String, &'static str), String> {
    Ok(match &l.ty {
        LeafTy::F64 => ("double".into(), "double"),
        LeafTy::F32 => ("float".into(), "float"),
        LeafTy::U32 => ("uint32_t".into(), "uint32_t"),
        LeafTy::I32 => ("int32_t".into(), "int32_t"),
        LeafTy::Bool => ("bool".into(), "uint8_t"),
        LeafTy::Ref => {
            let target = elem_ty.fields.iter().find(|f| f.name == l.access && f.kind == "ref")
                .and_then(|f| f.of.as_deref())
                .ok_or_else(|| format!("ref leaf `{}`: no ref field of that name", l.name))?;
            (format!("{target}Ref"), "uint32_t")
        }
        LeafTy::Math { scalar, of, .. } => (
            math_cpp(of).ok_or_else(|| format!("leaf `{}`: no C++ type for `{of}`", l.name))?,
            if scalar == "f32" { "float" } else { "double" },
        ),
    })
}

/// One collection field's view class + the owner method line.
fn collection_cpp(
    cpp: &mut Cpp,
    model: &Model,
    owner: &str,
    sym_prefix: &str,
    owner_methods: &mut String,
    f: &Field,
) -> Result<(), String> {
    let field = &f.name;
    let elem = f.of.as_deref().ok_or("collection without element")?;
    let prefix = format!("{sym_prefix}_{field}");
    let container = f.container.as_deref().unwrap_or("vec");
    let refs_flavor = f.is_refs_collection();
    // The view class is named by the container's nature -- nothing else
    // about the wrapper says how it stores or behaves.
    let kind = match container { "deque" => "Deque", "arena" => "Arena", _ => "Vec" };
    let view = format!("{owner}{}{kind}", camel(field));

    cpp.ffi.push_str(&format!(
        "uint32_t {prefix}_len(const {owner}*);\n\
         void {prefix}_reserve({owner}*, uint32_t);\n"));
    let mut methods = format!(
        "    uint32_t size() const {{ return ffi::{prefix}_len(h_); }}\n\
         \x20   bool empty() const {{ return size() == 0; }}\n\
         \x20   void reserve(uint32_t additional) {{ ffi::{prefix}_reserve(h_, additional); }}\n");
    match container {
        "vec" => {
            cpp.ffi.push_str(&format!(
                "{elem}* {prefix}_push({owner}*);\n{elem}* {prefix}_at({owner}*, uint32_t);\n"));
            cpp.ffi.push_str(&format!(
                "bool {prefix}_pop({owner}*);\nvoid {prefix}_clear({owner}*);\n\
                 void {prefix}_truncate({owner}*, uint32_t);\n"));
            methods.push_str(&format!(
                "    /// Appends a default element and returns a wrapper for it.\n\
                 \x20   ///\n\
                 \x20   /// The wrapper holds a pointer INTO the collection, so it follows the\n\
                 \x20   /// std::vector rule: any later push may reallocate, and every wrapper\n\
                 \x20   /// taken before it -- including wrappers into collections nested inside\n\
                 \x20   /// these elements -- is then dangling. Either reserve() the count up\n\
                 \x20   /// front, or re-take the wrapper with operator[] after the growth.\n\
                 \x20   /// To hold on to an element across pushes, keep its Ref, not a wrapper.\n\
                 \x20   {elem} push() {{ return {elem}(ffi::{prefix}_push(h_)); }}\n\
                 \x20   /// Wrapper for element `i`; see push() on how long it stays valid.\n\
                 \x20   {elem} operator[](uint32_t i) {{ return {elem}(ffi::{prefix}_at(h_, i)); }}\n\
                 \x20   /// Front/back of a non-empty vec (empty = UB, like STL).\n\
                 \x20   {elem} front() {{ return (*this)[0]; }}\n\
                 \x20   {elem} back() {{ return (*this)[size() - 1]; }}\n\
                 \x20   /// Drops the last element; false when already empty.\n\
                 \x20   bool pop() {{ return ffi::{prefix}_pop(h_); }}\n\
                 \x20   void clear() {{ ffi::{prefix}_clear(h_); }}\n\
                 \x20   void truncate(uint32_t n) {{ ffi::{prefix}_truncate(h_, n); }}\n"));
        }
        "deque" => {
            cpp.ffi.push_str(&format!(
                "{elem}* {prefix}_push_back({owner}*);\n\
                 {elem}* {prefix}_push_front({owner}*);\n\
                 {elem}* {prefix}_at({owner}*, uint32_t);\n"));
            cpp.ffi.push_str(&format!(
                "bool {prefix}_pop_back({owner}*);\nbool {prefix}_pop_front({owner}*);\n\
                 void {prefix}_clear({owner}*);\nvoid {prefix}_truncate({owner}*, uint32_t);\n"));
            methods.push_str(&format!(
                "    /// Appends a default element and returns a wrapper for it.\n\
                 \x20   ///\n\
                 \x20   /// The wrapper holds a pointer INTO the collection, so it follows the\n\
                 \x20   /// std::deque rule: a later push may move the elements, and every\n\
                 \x20   /// wrapper taken before it -- including wrappers into collections\n\
                 \x20   /// nested inside these elements -- is then dangling. Either reserve()\n\
                 \x20   /// the count up front, or re-take the wrapper with operator[] after\n\
                 \x20   /// the growth. To hold on to an element across pushes, keep its Ref.\n\
                 \x20   {elem} push_back() {{ return {elem}(ffi::{prefix}_push_back(h_)); }}\n\
                 \x20   /// See push_back() on how long the wrapper stays valid.\n\
                 \x20   {elem} push_front() {{ return {elem}(ffi::{prefix}_push_front(h_)); }}\n\
                 \x20   /// Wrapper for element `i`; see push_back() on validity.\n\
                 \x20   {elem} operator[](uint32_t i) {{ return {elem}(ffi::{prefix}_at(h_, i)); }}\n\
                 \x20   /// Front/back of a non-empty deque (empty = UB, like STL).\n\
                 \x20   {elem} front() {{ return (*this)[0]; }}\n\
                 \x20   {elem} back() {{ return (*this)[size() - 1]; }}\n\
                 \x20   /// Drop one end; false when already empty.\n\
                 \x20   bool pop_back() {{ return ffi::{prefix}_pop_back(h_); }}\n\
                 \x20   bool pop_front() {{ return ffi::{prefix}_pop_front(h_); }}\n\
                 \x20   void clear() {{ ffi::{prefix}_clear(h_); }}\n\
                 \x20   void truncate(uint32_t n) {{ ffi::{prefix}_truncate(h_, n); }}\n"));
        }
        "arena" => {
            cpp.ffi.push_str(&format!(
                "uint32_t {prefix}_push({owner}*);\nbool {prefix}_remove({owner}*, uint32_t);\n"));
            cpp.ffi.push_str(&format!("void {prefix}_clear({owner}*);\n"));
            methods.push_str(&format!(
                "    {elem}Ref push() {{ return {elem}Ref{{ffi::{prefix}_push(h_)}}; }}\n\
                 \x20   bool remove({elem}Ref r) {{ return ffi::{prefix}_remove(h_, r.raw); }}\n\
                 \x20   void clear() {{ ffi::{prefix}_clear(h_); }}\n"));
        }
        other => return Err(format!("unknown container `{other}`")),
    }
    if refs_flavor {
        // An arena has holes, so index-based refs are meaningless there:
        // refs come from push().
        if container != "arena" {
            cpp.ffi.push_str(&format!(
                "uint32_t {prefix}_ref_at(const {owner}*, uint32_t);\n"));
            methods.push_str(&format!(
                "    {elem}Ref ref_at(uint32_t i) const {{ return {elem}Ref{{ffi::{prefix}_ref_at(h_, i)}}; }}\n"));
            let (first, last) = if container == "deque" {
                ("front_ref", "back_ref")
            } else {
                ("first_ref", "last_ref")
            };
            cpp.ffi.push_str(&format!(
                "uint32_t {prefix}_{first}(const {owner}*);\n\
                 uint32_t {prefix}_{last}(const {owner}*);\n"));
            methods.push_str(&format!(
                "    /// Ref of the first/last element; null when empty.\n\
                 \x20   {elem}Ref {first}() const {{ return {elem}Ref{{ffi::{prefix}_{first}(h_)}}; }}\n\
                 \x20   {elem}Ref {last}() const {{ return {elem}Ref{{ffi::{prefix}_{last}(h_)}}; }}\n"));
        }
        cpp.ffi.push_str(&format!(
            "{elem}* {prefix}_get({owner}*, uint32_t);\n\
             bool {prefix}_contains(const {owner}*, uint32_t);\n\
             {elem}* {prefix}_try_get({owner}*, uint32_t);\n"));
        methods.push_str(&format!(
            "    {elem} get({elem}Ref r) {{ return {elem}(ffi::{prefix}_get(h_, r.raw)); }}\n\
             \x20   /// True while r addresses a live element here.\n\
             \x20   bool contains({elem}Ref r) const {{ return ffi::{prefix}_contains(h_, r.raw); }}\n\
             \x20   /// Like get, but empty for a stale or foreign ref.\n\
             \x20   option<{elem}> try_get({elem}Ref r) {{\n\
             \x20       ffi::{elem}* p = ffi::{prefix}_try_get(h_, r.raw);\n\
             \x20       return p ? option<{elem}>({elem}(p)) : option<{elem}>();\n\
             \x20   }}\n"));
    }
    if container == "arena" {
        cpp.ffi.push_str(&format!(
            "uint32_t {prefix}_first(const {owner}*);\n\
             uint32_t {prefix}_next(const {owner}*, uint32_t);\n\
             uint32_t {prefix}_last(const {owner}*);\n\
             uint32_t {prefix}_prev(const {owner}*, uint32_t);\n"));
        methods.push_str(&format!(
"    /// Bidirectional iterator over the live slots. Standard C++
    /// contract: modifying the container while iterating is undefined
    /// behavior. Dereference yields a value wrapper ({elem}), like
    /// vector<bool> -- reference is a value type.
    class iterator {{
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = {elem};
        using difference_type = std::ptrdiff_t;
        using reference = {elem};
        struct arrow {{ {elem} v; {elem}* operator->() {{ return &v; }} }};
        using pointer = arrow;

        iterator() : h_(nullptr), r_(UINT32_MAX) {{}}
        iterator(ffi::{owner}* h, uint32_t r) : h_(h), r_(r) {{}}
        {elem} operator*() const {{ return {elem}(ffi::{prefix}_get(h_, r_)); }}
        arrow operator->() const {{ return arrow{{**this}}; }}
        {elem}Ref ref() const {{ return {elem}Ref{{r_}}; }}
        iterator& operator++() {{ r_ = ffi::{prefix}_next(h_, r_); return *this; }}
        iterator& operator--() {{
            r_ = r_ == UINT32_MAX ? ffi::{prefix}_last(h_)
                                  : ffi::{prefix}_prev(h_, r_);
            return *this;
        }}
        iterator operator++(int) {{ iterator t = *this; ++*this; return t; }}
        iterator operator--(int) {{ iterator t = *this; --*this; return t; }}
        bool operator==(const iterator& o) const {{ return r_ == o.r_; }}
        bool operator!=(const iterator& o) const {{ return r_ != o.r_; }}
    private:
        ffi::{owner}* h_;
        uint32_t r_;
    }};
    iterator begin() {{ return iterator(h_, ffi::{prefix}_first(h_)); }}
    iterator end() {{ return iterator(h_, UINT32_MAX); }}\n"));
    } else {
        methods.push_str(&format!(
"    /// Bidirectional iterator. Standard C++ contract: modifying the
    /// container while iterating is undefined behavior. Dereference
    /// yields a value wrapper ({elem}), like vector<bool> --
    /// reference is a value type.
    class iterator {{
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = {elem};
        using difference_type = std::ptrdiff_t;
        using reference = {elem};
        struct arrow {{ {elem} v; {elem}* operator->() {{ return &v; }} }};
        using pointer = arrow;

        iterator() : h_(nullptr), i_(0) {{}}
        iterator(ffi::{owner}* h, uint32_t i) : h_(h), i_(i) {{}}
        {elem} operator*() const {{ return {elem}(ffi::{prefix}_at(h_, i_)); }}
        arrow operator->() const {{ return arrow{{**this}}; }}
        iterator& operator++() {{ ++i_; return *this; }}
        iterator& operator--() {{ --i_; return *this; }}
        iterator operator++(int) {{ iterator t = *this; ++*this; return t; }}
        iterator operator--(int) {{ iterator t = *this; --*this; return t; }}
        bool operator==(const iterator& o) const {{ return i_ == o.i_; }}
        bool operator!=(const iterator& o) const {{ return i_ != o.i_; }}
    private:
        ffi::{owner}* h_;
        uint32_t i_;
    }};
    iterator begin() {{ return iterator(h_, 0); }}
    iterator end() {{ return iterator(h_, size()); }}\n"));
    }

    // Reverse iteration, shared by every container kind: hand-rolled
    // instead of std::reverse_iterator, whose C++17 operator-> takes
    // the address of a temporary for proxy (value-reference)
    // iterators.
    methods.push_str(&format!(
"    class reverse_iterator {{
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = {elem};
        using difference_type = std::ptrdiff_t;
        using reference = {elem};
        using pointer = iterator::arrow;

        reverse_iterator() {{}}
        explicit reverse_iterator(iterator base) : base_(base) {{}}
        iterator base() const {{ return base_; }}
        {elem} operator*() const {{ iterator t = base_; --t; return *t; }}
        pointer operator->() const {{ return pointer{{**this}}; }}
        reverse_iterator& operator++() {{ --base_; return *this; }}
        reverse_iterator& operator--() {{ ++base_; return *this; }}
        reverse_iterator operator++(int) {{ reverse_iterator t = *this; ++*this; return t; }}
        reverse_iterator operator--(int) {{ reverse_iterator t = *this; --*this; return t; }}
        bool operator==(const reverse_iterator& o) const {{ return base_ == o.base_; }}
        bool operator!=(const reverse_iterator& o) const {{ return base_ != o.base_; }}
    private:
        iterator base_;
    }};
    reverse_iterator rbegin() {{ return reverse_iterator(end()); }}
    reverse_iterator rend() {{ return reverse_iterator(begin()); }}\n"));

    // The batch path of an index-addressable collection: many default
    // elements per call, and one field of a range of elements per call
    // (the C interface's push_n and column functions).
    if container != "arena" {
        let elem_ty = model.types.get(elem)
            .ok_or_else(|| format!("collection `{field}`: element type `{elem}` not in sidecar"))?;
        let lv = leaves(model, elem_ty);
        let (push, push_c) = if container == "vec" { ("push_many", "push_n") } else { ("push_back_many", "push_back_n") };
        cpp.ffi.push_str(&format!("uint32_t {prefix}_{push_c}({owner}*, const uint64_t*, uint32_t);\n"));
        methods.push_str(&format!(
            "    /// Appends `n` default elements in one call and returns the index of\n\
             \x20   /// the first; the set_<field>() calls below fill them in.\n\
             \x20   uint32_t {push}(uint32_t n) {{\n\
             \x20       uint32_t first = size();\n\
             \x20       ffi::{prefix}_{push_c}(h_, nullptr, n);\n\
             \x20       return first;\n\
             \x20   }}\n"));
        if lv.iter().any(|l| l.ty == LeafTy::Bool) {
            methods.push_str("    static_assert(sizeof(bool) == 1, \"a bool column crosses as one byte per value\");\n");
        }
        for l in &lv {
            let (t, c) = leaf_cpp(l, elem_ty)?;
            let leaf = &l.name;
            cpp.ffi.push_str(&format!(
                "bool {prefix}_set_{leaf}_n({owner}*, uint32_t, const {c}*, uint32_t, int64_t);\n\
                 bool {prefix}_get_{leaf}_n(const {owner}*, uint32_t, {c}*, uint32_t, int64_t);\n"));
            methods.push_str(&format!(
                "    /// Sets `{leaf}` of elements `start..start + n` from `values`, `stride`\n\
                 \x20   /// bytes apart (0 sets every one to `values[0]`); false when the range\n\
                 \x20   /// exceeds the collection.\n\
                 \x20   bool set_{leaf}(uint32_t start, const {t}* values, uint32_t n, int64_t stride = sizeof({t})) {{\n\
                 \x20       return ffi::{prefix}_set_{leaf}_n(h_, start, reinterpret_cast<const {c}*>(values), n, stride);\n\
                 \x20   }}\n\
                 \x20   /// Reads `{leaf}` of elements `start..start + n` into `out`, `stride`\n\
                 \x20   /// bytes apart; false when the range exceeds the collection.\n\
                 \x20   bool get_{leaf}(uint32_t start, {t}* out, uint32_t n, int64_t stride = sizeof({t})) const {{\n\
                 \x20       return ffi::{prefix}_get_{leaf}_n(h_, start, reinterpret_cast<{c}*>(out), n, stride);\n\
                 \x20   }}\n"));
        }
        if refs_flavor || container == "deque" {
            cpp.ffi.push_str(&format!("bool {prefix}_get_refs_n(const {owner}*, uint32_t, uint32_t*, uint32_t);\n"));
            methods.push_str(&format!(
                "    /// The refs of elements `start..start + n` into `out`, in index order;\n\
                 \x20   /// false when the range exceeds the collection.\n\
                 \x20   bool get_refs(uint32_t start, {elem}Ref* out, uint32_t n) const {{\n\
                 \x20       return ffi::{prefix}_get_refs_n(h_, start, reinterpret_cast<uint32_t*>(out), n);\n\
                 \x20   }}\n"));
        }
    }

    let stability = if refs_flavor {
        "Element pointers are STABLE across pushes (chunked storage)."
    } else {
        "std::vec::Vec storage: pushes may MOVE elements -- re-fetch element refs after a push."
    };
    cpp.body.push_str(&format!(
"/// `{owner}.{field}`. {stability}
class {view} {{
public:
    explicit {view}(ffi::{owner}* h) : h_(h) {{}}
{methods}private:
    ffi::{owner}* h_;
}};

"));
    owner_methods.push_str(&format!(
        "    {view} {field}() {{ return {view}(h_); }}\n"));
    Ok(())
}

/// Owner-class methods (+ ffi decls, + any view classes) for one field.
/// `owner` names the opaque ffi pointer type the accessors take.
fn field_cpp(
    cpp: &mut Cpp,
    model: &Model,
    owner: &str,
    prefix: &str,
    owner_methods: &mut String,
    f: &Field,
) -> Result<(), String> {
    let name = &f.name;
    let of = f.of.as_deref().unwrap_or("");
    match f.kind.as_str() {
        "data" | "param" | "euler_param" => {
            if let Some(t) = value_type(f) {
                cpp.ffi.push_str(&format!(
                    "{t} {prefix}_{name}(const {owner}*);\nvoid {prefix}_set_{name}({owner}*, {t});\n"));
                owner_methods.push_str(&format!(
                    "    {t} {name}() const {{ return ffi::{prefix}_{name}(h_); }}\n\
                     \x20   void set_{name}({t} v) {{ ffi::{prefix}_set_{name}(h_, v); }}\n"));
            } else {
                return Err(format!("`{owner}.{name}`: unsupported {} of {of}", f.kind));
            }
            if f.kind != "data" {
                cpp.ffi.push_str(&format!(
                    "bool {prefix}_{name}_optimize(const {owner}*);\n\
                     void {prefix}_{name}_set_optimize({owner}*, bool);\n"));
                owner_methods.push_str(&format!(
                    "    bool {name}_optimize() const {{ return ffi::{prefix}_{name}_optimize(h_); }}\n\
                     \x20   void set_{name}_optimize(bool v) {{ ffi::{prefix}_{name}_set_optimize(h_, v); }}\n"));
            }
        }
        "component" => match of {
            "TransformParam" | "TransformParamF"
            | "ScaledTransformParam" | "ScaledTransformParamF" => {
                let f32 = f.component_is_f32();
                let scaled = of.starts_with("Scaled");
                let (v3, q, sc) = if f32 {
                    ("vect3f", "quaternf", "float")
                } else {
                    ("vect3d", "quaternd", "double")
                };
                let mut parts = vec![("translation", v3), ("rotation", q)];
                if scaled {
                    parts.push(("scale", sc));
                }
                for (part, t) in &parts {
                    cpp.ffi.push_str(&format!(
                        "{t} {prefix}_{name}_{part}(const {owner}*);\n\
                         void {prefix}_{name}_set_{part}({owner}*, {t});\n"));
                    owner_methods.push_str(&format!(
                        "    {t} {name}_{part}() const {{ return ffi::{prefix}_{name}_{part}(h_); }}\n\
                         \x20   void set_{name}_{part}({t} v) {{ ffi::{prefix}_{name}_set_{part}(h_, v); }}\n"));
                }
                let flags: &[&str] = if scaled {
                    &["optimize_translation", "optimize_rotation", "optimize_scale"]
                } else {
                    &["optimize_translation", "optimize_rotation"]
                };
                for flag in flags {
                    cpp.ffi.push_str(&format!(
                        "bool {prefix}_{name}_{flag}(const {owner}*);\n\
                         void {prefix}_{name}_set_{flag}({owner}*, bool);\n"));
                    owner_methods.push_str(&format!(
                        "    bool {name}_{flag}() const {{ return ffi::{prefix}_{name}_{flag}(h_); }}\n\
                         \x20   void set_{name}_{flag}(bool v) {{ ffi::{prefix}_{name}_set_{flag}(h_, v); }}\n"));
                }
                // The field as a live transform view: the parts read and
                // write through, and it acts like a transform (`*`, inv()).
                let view = if scaled { "ScaledTransformParamView" } else { "TransformParamView" };
                let mut fns: Vec<String> = Vec::new();
                for (part, _) in &parts {
                    fns.push(format!("ffi::{prefix}_{name}_{part}"));
                    fns.push(format!("ffi::{prefix}_{name}_set_{part}"));
                }
                for flag in flags {
                    fns.push(format!("ffi::{prefix}_{name}_{flag}"));
                    fns.push(format!("ffi::{prefix}_{name}_set_{flag}"));
                }
                owner_methods.push_str(&format!(
                    "    /// `{name}` as a live transform: `{name}().translation()`, \
                     `{name}().set_rotation(q)`, `{name}() * x`, `{name}().inv()`.\n\
                     \x20   arael::{view}<ffi::{owner}, {sc}> {name}() const {{\n\
                     \x20       return {{h_, {}}};\n\
                     \x20   }}\n", fns.join(", ")));
            }
            "UnitVecParam" | "UnitVecParamF" => {
                let v3 = if f.component_is_f32() { "vect3f" } else { "vect3d" };
                cpp.ffi.push_str(&format!(
                    "{v3} {prefix}_{name}_unit(const {owner}*);\n\
                     void {prefix}_{name}_set_unit({owner}*, {v3});\n\
                     bool {prefix}_{name}_optimize(const {owner}*);\n\
                     void {prefix}_{name}_set_optimize({owner}*, bool);\n\
                     {v3} {prefix}_{name}_unit_d0(const {owner}*);\n\
                     {v3} {prefix}_{name}_unit_d1(const {owner}*);\n"));
                owner_methods.push_str(&format!(
                    "    {v3} {name}_unit() const {{ return ffi::{prefix}_{name}_unit(h_); }}\n\
                     \x20   void set_{name}_unit({v3} v) {{ ffi::{prefix}_{name}_set_unit(h_, v); }}\n\
                     \x20   bool {name}_optimize() const {{ return ffi::{prefix}_{name}_optimize(h_); }}\n\
                     \x20   void set_{name}_optimize(bool v) {{ ffi::{prefix}_{name}_set_optimize(h_, v); }}\n\
                     \x20   /// Chart tangent basis: d unit / d chart, per chart param.\n\
                     \x20   {v3} {name}_unit_d0() const {{ return ffi::{prefix}_{name}_unit_d0(h_); }}\n\
                     \x20   {v3} {name}_unit_d1() const {{ return ffi::{prefix}_{name}_unit_d1(h_); }}\n"));
            }
            "AngleParam" | "AngleParamF" => {
                let (sc, m) = if f.component_is_f32() {
                    ("float", "matrix2f")
                } else {
                    ("double", "matrix2d")
                };
                cpp.ffi.push_str(&format!(
                    "{sc} {prefix}_{name}_angle(const {owner}*);\n\
                     void {prefix}_{name}_set_angle({owner}*, {sc});\n\
                     bool {prefix}_{name}_angle_optimize(const {owner}*);\n\
                     void {prefix}_{name}_angle_set_optimize({owner}*, bool);\n\
                     {m} {prefix}_{name}_rotation_matrix(const {owner}*);\n"));
                owner_methods.push_str(&format!(
                    "    {sc} {name}_angle() const {{ return ffi::{prefix}_{name}_angle(h_); }}\n\
                     \x20   void set_{name}_angle({sc} v) {{ ffi::{prefix}_{name}_set_angle(h_, v); }}\n\
                     \x20   bool {name}_angle_optimize() const {{ return ffi::{prefix}_{name}_angle_optimize(h_); }}\n\
                     \x20   void set_{name}_angle_optimize(bool v) {{ ffi::{prefix}_{name}_angle_set_optimize(h_, v); }}\n\
                     \x20   /// Rotation matrix at the current angle (read-only).\n\
                     \x20   {m} {name}_rotation_matrix() const {{ return ffi::{prefix}_{name}_rotation_matrix(h_); }}\n"));
            }
            _ => {
                cpp.ffi.push_str(&format!("{of}* {prefix}_{name}_ptr({owner}*);\n"));
                owner_methods.push_str(&format!(
                    "    {of} {name}() {{ return {of}(ffi::{prefix}_{name}_ptr(h_)); }}\n"));
            }
        },
        "struct" => {
            cpp.ffi.push_str(&format!("{of}* {prefix}_{name}_ptr({owner}*);\n"));
            owner_methods.push_str(&format!(
                "    {of} {name}() {{ return {of}(ffi::{prefix}_{name}_ptr(h_)); }}\n"));
        }
        "optional" => {
            cpp.ffi.push_str(&format!(
                "bool {prefix}_has_{name}(const {owner}*);\n\
                 {of}* {prefix}_make_{name}({owner}*);\n\
                 void {prefix}_clear_{name}({owner}*);\n\
                 {of}* {prefix}_{name}({owner}*);\n"));
            owner_methods.push_str(&format!(
                "    bool has_{name}() const {{ return ffi::{prefix}_has_{name}(h_); }}\n\
                 \x20   {of} make_{name}() {{ return {of}(ffi::{prefix}_make_{name}(h_)); }}\n\
                 \x20   void clear_{name}() {{ ffi::{prefix}_clear_{name}(h_); }}\n\
                 \x20   option<{of}> {name}() {{\n\
                 \x20       ffi::{of}* p = ffi::{prefix}_{name}(h_);\n\
                 \x20       return p ? option<{of}>({of}(p)) : option<{of}>();\n\
                 \x20   }}\n"));
        }
        "ref" => {
            cpp.ffi.push_str(&format!(
                "uint32_t {prefix}_{name}(const {owner}*);\n\
                 void {prefix}_set_{name}({owner}*, uint32_t);\n"));
            owner_methods.push_str(&format!(
                "    {of}Ref {name}() const {{ return {of}Ref{{ffi::{prefix}_{name}(h_)}}; }}\n\
                 \x20   void set_{name}({of}Ref r) {{ ffi::{prefix}_set_{name}(h_, r.raw); }}\n"));
        }
        "collection" => collection_cpp(cpp, model, owner, prefix, owner_methods, f)?,
        "self_block" | "cross_block" | "triplet_block" | "skip" => {}
        "opaque" => {
            owner_methods.push_str(&format!(
                "    // field `{name}`: {of} -- opaque, no accessor generated\n"));
        }
        other => return Err(format!("`{owner}.{name}`: unsupported kind `{other}`")),
    }
    Ok(())
}

/// Types this type's class depends on having been emitted first.
pub fn deps(t: &Type) -> Vec<&str> {
    t.fields.iter()
        .filter(|f| matches!(f.kind.as_str(),
            "struct" | "optional" | "collection" | "component"))
        .filter_map(|f| f.of.as_deref())
        .collect()
}

pub fn emit(model: &Model, ns: &str) -> Result<String, String> {
    let root = &model.root;
    let root_sn = snake(root);
    let abi = crate::abi::identifier(model)?;
    let revision = crate::abi::REVISION;
    let fp = float_cpp(&model.precision);
    let mut cpp = Cpp { ffi: String::new(), body: String::new() };

    let surfaced = surfaced_types(model);
    let mut opaque_decls: String = format!("struct {root};\n");
    let mut ref_decls = String::new();
    for (tn, _) in &surfaced {
        opaque_decls.push_str(&format!("struct {tn};\n"));
        ref_decls.push_str(&format!(
            "/// Typed handle into the collection that issued it -- the C++\n/// spelling of Rust's `Ref<{tn}>`. Default-constructed it is the\n/// null sentinel (same as Rust `Ref::default()`).\nstruct {tn}Ref {{\n    uint32_t raw = UINT32_MAX;\n    bool valid() const {{ return raw != UINT32_MAX; }}\n}};\n"));
    }

    // Children-first class order (containment is cycle-free). Only
    // types that get a class of their own gate the order -- builtin
    // components (TransformParam, UnitVecParam, ...) are inlined as
    // methods and never emitted.
    let emitted: Vec<&str> = surfaced.iter().map(|(tn, _)| tn.as_str()).collect();
    let mut remaining: Vec<(&String, &Type)> = surfaced.clone();
    let mut done: Vec<&str> = Vec::new();
    while !remaining.is_empty() {
        let Some(pos) = remaining.iter().position(|(_, t)| {
            deps(t).iter().all(|d| done.contains(d) || !emitted.contains(d))
        }) else {
            return Err(format!("containment cycle among: {}",
                remaining.iter().map(|(tn, _)| tn.as_str()).collect::<Vec<_>>().join(", ")));
        };
        let (tn, t) = remaining.remove(pos);
        let mut methods = String::new();
        let prefix = format!("{root_sn}_{}", snake(tn));
        for f in &t.fields {
            field_cpp(&mut cpp, model, tn, &prefix, &mut methods, f)?;
        }
        cpp.body.push_str(&format!(
"/// A `{tn}` in its owner's storage; a thin pointer wrapper (validity
/// follows the storage -- see the owning container).
class {tn} {{
public:
    /// Optimized parameters this entity contributes to the solve.
    static constexpr uint32_t param_count = {pc};
    {tn}() : h_(nullptr) {{}}
    explicit {tn}(ffi::{tn}* p) : h_(p) {{}}
    /// False when default-constructed (e.g. inside an empty option).
    bool valid() const {{ return h_ != nullptr; }}
    /// The underlying C pointer -- the relaxed escape hatch.
    ffi::{tn}* raw() const {{ return h_; }}
{methods}private:
    ffi::{tn}* h_;
}};

", pc = t.param_count));
        done.push(tn.as_str());
    }

    // Covariance view: typed per-entity marginals (2x2 / 3x3 blocks as
    // matrix2d / matrix3d, 1x1 as double, larger via a raw buffer).
    {
        let mut methods = String::new();
        cpp.ffi.push_str(&format!(
            "struct {root}Cov;\n\
     int32_t {root_sn}_assemble_covariance({root}*, uint32_t, {root}Cov**);\n\
     int32_t {root_sn}_assemble_covariance_with({root}*, uint32_t, uint32_t, uint32_t, {root}Cov**);\n\
     const char* {root_sn}_cov_error(const {root}Cov*);\n\
     void {root_sn}_cov_plan(const {root}Cov*, CovPlan*);\n\
     void {root_sn}_cov_free({root}Cov*);\n"));
        for (tn, t) in &surfaced {
            if t.role != "entity" || t.param_count == 0 {
                continue;
            }
            let sn = format!("{root_sn}_{}", snake(tn));
            cpp.ffi.push_str(&format!(
                "int32_t {sn}_marginal_cov({root}Cov*, const {tn}*, double*, uint32_t);\n\
                 int32_t {sn}_conditional_cov({root}Cov*, const {tn}*, double*, uint32_t);\n\
                 int32_t {sn}_std_dev({root}Cov*, const {tn}*, double*, uint32_t);\n"));
            methods.push_str(&format!(
"    /// Per-parameter standard deviations into out; returns the count
    /// or a negative code. Works on every CovMode incl. TriDiagonal.
    int32_t std_dev(const {tn}& e, double* out, uint32_t cap) {{
        return ck_(ffi::{sn}_std_dev(c_, e.raw(), out, cap));
    }}
    /// Row-major dim x dim conditional covariance (all other
    /// parameters held fixed) into out; returns dim or a negative code.
    int32_t conditional(const {tn}& e, double* out, uint32_t cap) {{
        return ck_(ffi::{sn}_conditional_cov(c_, e.raw(), out, cap));
    }}\n"));
            match t.param_count {
                1 => methods.push_str(&format!(
"    result<double, CovError> marginal(const {tn}& e) {{
        double b[1];
        if (ck_(ffi::{sn}_marginal_cov(c_, e.raw(), b, 1)) < 0) return fail<double>();
        return result<double, CovError>::ok(b[0]);
    }}\n")),
                2 => methods.push_str(&format!(
"    result<matrix2d, CovError> marginal(const {tn}& e) {{
        double b[4];
        if (ck_(ffi::{sn}_marginal_cov(c_, e.raw(), b, 4)) < 0) return fail<matrix2d>();
        return result<matrix2d, CovError>::ok(
            matrix2d::from_elements(b[0], b[1], b[2], b[3]));
    }}\n")),
                3 => methods.push_str(&format!(
"    result<matrix3d, CovError> marginal(const {tn}& e) {{
        double b[9];
        if (ck_(ffi::{sn}_marginal_cov(c_, e.raw(), b, 9)) < 0) return fail<matrix3d>();
        return result<matrix3d, CovError>::ok(matrix3d::from_elements(
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]));
    }}\n")),
                _ => methods.push_str(&format!(
"    /// Row-major dim x dim into out; returns dim or a negative code.
    int32_t marginal(const {tn}& e, double* out, uint32_t cap) {{
        return ck_(ffi::{sn}_marginal_cov(c_, e.raw(), out, cap));
    }}\n")),
            }
        }
        let cov_entities: Vec<&String> = surfaced.iter()
            .filter(|(_, t)| t.role == "entity" && t.param_count > 0)
            .map(|(tn, _)| *tn)
            .collect();
        for an in &cov_entities {
            for bn in &cov_entities {
                let a_sn = snake(an);
                let b_sn = snake(bn);
                cpp.ffi.push_str(&format!(
                    "int32_t {root_sn}_{a_sn}_{b_sn}_cross_cov({root}Cov*, const {an}*, const {bn}*, double*, uint32_t);\n"));
                methods.push_str(&format!(
"    /// Row-major {an}::param_count x {bn}::param_count cross-covariance
    /// into out; returns the row count or a negative code.
    int32_t cross(const {an}& a, const {bn}& b, double* out, uint32_t cap) {{
        return ck_(ffi::{root_sn}_{a_sn}_{b_sn}_cross_cov(c_, a.raw(), b.raw(), out, cap));
    }}\n"));
            }
        }
        cpp.body.push_str(&format!(
"/// An assembled covariance (root.assemble_covariance), OWNED: copies
/// share it, the last copy releases it, and later assemblies are
/// independent. Entity arguments must come from the live model.
class Covariance {{
public:
    Covariance() : c_(nullptr) {{}}
    explicit Covariance(ffi::{root}Cov* c)
        : c_(c), guard_(c, ffi::{root_sn}_cov_free) {{}}
    /// Error text of the last failed query on this assembly.
    const char* last_error() const {{ return ffi::{root_sn}_cov_error(c_); }}
    /// What the assembly decided -- the ordering it kept, what the
    /// candidates priced at, and how many symbolics it built.
    CovPlan plan() const {{
        CovPlan p;
        ffi::{root_sn}_cov_plan(c_, &p);
        return p;
    }}
{methods}private:
    /// A caught Rust panic (-2) throws; other codes pass through.
    int32_t ck_(int32_t n) const {{
        if (n == -2) throw PanicError(ffi::{root_sn}_cov_error(c_));
        return n;
    }}
    template<class T> result<T, CovError> fail() {{
        return result<T, CovError>::err({{ffi::{root_sn}_cov_error(c_)}});
    }}
    ffi::{root}Cov* c_;
    std::shared_ptr<void> guard_;
}};

inline result<Covariance, CovError> LmResult::covariance() const {{
    ffi::{root}Cov* c = nullptr;
    int32_t code = detail ? ffi::{root_sn}_result_covariance(detail, &c) : 1;
    if (code == 0)
        return result<Covariance, CovError>::ok(Covariance(c));
    if (code == 1)
        return result<Covariance, CovError>::err({{\"no covariance: the config did not ask for one\"}});
    if (code == 2)
        return result<Covariance, CovError>::err({{\"no covariance: an earlier covariance() call took it\"}});
    return result<Covariance, CovError>::err({{ffi::{root_sn}_result_error(detail)}});
}}

"));
    }

    // Root class: views + field methods + solve surface.
    let root_ty = model.types.get(root).ok_or("root type missing")?;
    let mut world_methods = String::new();
    for f in &root_ty.fields {
        field_cpp(&mut cpp, model, root, &root_sn, &mut world_methods, f)?;
    }
    // The cost-table surface exists only for `#[arael(root, jacobian)]`
    // roots (the sidecar's `jacobian` flag).
    if model.jacobian {
        cpp.ffi.push_str(&format!(
            "int32_t {root_sn}_cost_table({root}*);\n\
             const char* {root_sn}_cost_table_name(const {root}*, uint32_t);\n\
             double {root_sn}_cost_table_value(const {root}*, uint32_t);\n\
             struct {root}Jac;\n\
             int32_t {root_sn}_calc_jacobian({root}*, {root}Jac**);\n\
             const char* {root_sn}_jac_error(const {root}Jac*);\n\
             void {root_sn}_jac_free({root}Jac*);\n\
             uint64_t {root_sn}_jac_num_residuals(const {root}Jac*);\n\
             uint64_t {root_sn}_jac_num_params(const {root}Jac*);\n\
             int64_t {root_sn}_jac_singular_values({root}Jac*, bool, double*, uint64_t);\n\
             int64_t {root_sn}_jac_column_l2_norms({root}Jac*, double*, uint64_t);\n"));
        cpp.body.push_str(&format!(
"/// A computed Jacobian (root.calc_jacobian), OWNED: copies share
/// it, the last copy releases it. A snapshot of the parameters at
/// the call; later solves or edits do not touch it.
class Jacobian {{
public:
    Jacobian() : j_(nullptr) {{}}
    explicit Jacobian(ffi::{root}Jac* j)
        : j_(j), guard_(j, ffi::{root_sn}_jac_free) {{}}
    /// Error text of the last failed query on this Jacobian.
    const char* last_error() const {{ return ffi::{root_sn}_jac_error(j_); }}
    /// Number of residual rows.
    uint64_t num_residuals() const {{
        return ffi::{root_sn}_jac_num_residuals(j_);
    }}
    /// Number of parameter columns.
    uint64_t num_params() const {{
        return ffi::{root_sn}_jac_num_params(j_);
    }}
    /// Singular values, descending, always f64 (near-zero values
    /// count the free DOF). `column_normalised` scales each column
    /// to unit L2 norm first, so the spectrum reflects row-space
    /// rank alone, not per-parameter scale.
    std::vector<double> singular_values(bool column_normalised = false) const {{
        std::vector<double> out;
        out.resize(size_t(ck_(ffi::{root_sn}_jac_singular_values(
            j_, column_normalised, nullptr, 0))));
        if (!out.empty())
            ck_(ffi::{root_sn}_jac_singular_values(
                j_, column_normalised, out.data(), out.size()));
        return out;
    }}
    /// L2 norm of each Jacobian column, in parameter-index order.
    std::vector<double> column_l2_norms() const {{
        std::vector<double> out;
        out.resize(size_t(ck_(ffi::{root_sn}_jac_column_l2_norms(
            j_, nullptr, 0))));
        if (!out.empty())
            ck_(ffi::{root_sn}_jac_column_l2_norms(
                j_, out.data(), out.size()));
        return out;
    }}

private:
    /// A caught Rust panic (-2) throws.
    int64_t ck_(int64_t n) const {{
        if (n == -2) throw PanicError(ffi::{root_sn}_jac_error(j_));
        return n;
    }}
    ffi::{root}Jac* j_;
    std::shared_ptr<void> guard_;
}};

"));
    }
    // Saving and loading the model as JSON, for a root deriving serde.
    let save_load_method = if model.serde {
        "    /// Write the model to `path` as JSON: every entity, its data,
    /// and its parameters' values and optimize flags. False on
    /// failure, the reason in last_error().
    bool save_json(const char* path) { return ffi::ROOT_SN_save_json(h_, path); }
    /// Replace the model with the one save_json() wrote to `path`.
    /// Entity handles and references into the old model are invalid
    /// after a load. False on failure, the model unchanged, the reason
    /// in last_error().
    bool load_json(const char* path) { return ffi::ROOT_SN_load_json(h_, path); }
".replace("ROOT_SN", &root_sn)
    } else {
        String::new()
    };
    if model.serde {
        cpp.ffi.push_str(&format!(
            "bool {root_sn}_save_json({root}*, const char*);\n\
             bool {root_sn}_load_json({root}*, const char*);\n"));
    }
    let cost_table_method = if model.jacobian {
        format!(
"    /// Per-constraint cost breakdown at the current parameters:
    /// label -> that group's robustified cost (a `loss` applied),
    /// sorted by label (the label is `name = \"...\"` on the
    /// constraint attribute, else the struct name); the table sums to
    /// cost(). Empty on a panic (text via last_error()).
    std::vector<std::pair<const char*, double>> cost_table() {{
        int32_t n = ffi::{root_sn}_cost_table(h_);
        if (n < 0) throw PanicError(last_error());
        std::vector<std::pair<const char*, double>> out;
        for (int32_t i = 0; i < n; i++)
            out.emplace_back(ffi::{root_sn}_cost_table_name(h_, uint32_t(i)),
                             ffi::{root_sn}_cost_table_value(h_, uint32_t(i)));
        return out;
    }}
    /// The sparse Jacobian at the current parameters (a snapshot).
    /// Throws PanicError on a caught Rust panic.
    Jacobian calc_jacobian() {{
        ffi::{root}Jac* j = nullptr;
        if (ffi::{root_sn}_calc_jacobian(h_, &j) != 0)
            throw PanicError(last_error());
        return Jacobian(j);
    }}
")
    } else {
        String::new()
    };
    cpp.ffi.push_str(&format!(
        "double {root_sn}_cost({root}*);\n\
         int32_t {root_sn}_solve_band({root}*, uint32_t, const LmConfig*, LmResultT<{fp}>*);\n\
         void {root_sn}_lm_config(uint32_t, LmConfig*);\n\
         {root}* {root_sn}_new(void);\n\
         void {root_sn}_free({root}*);\n\
         const char* {root_sn}_last_error(const {root}*);\n\
         bool {root_sn}_last_failure(const {root}*, SolveFailure*);\n\
         const char* {root_sn}_validate({root}*);\n\
         void {root_sn}_set_log_level(uint32_t);\n\
         void {root_sn}_set_log_sink(void (*)(void*, uint32_t, const char*), void*);\n\
         void {root_sn}_pool_shutdown(void);\n\
         void {root_sn}_gpu_flush(void);\n\
         const char* {root_sn}_arael_abi(void);\n\
         void {root_sn}_arael_version(AraelVersion*);\n\
         uint64_t {root_sn}_gpu_available(GpuInfo*, uint64_t);\n\
         bool {root_sn}_gpu_detect(GpuInfo*);\n\
         bool {root_sn}_gpu_runtime(uint32_t);\n\
         void {root_sn}_sparse_options(SparseOptions*);\n\
         int32_t {root_sn}_solve_dense({root}*, const LmConfig*, LmResultT<{fp}>*);\n\
         int32_t {root_sn}_solve_sparse({root}*, const LmConfig*, const SparseOptions*, LmResultT<{fp}>*);\n\
         const char* {root_sn}_result_report(void*, bool);\n\
         bool {root_sn}_result_plan(const void*, SchurPlan*);\n\
         bool {root_sn}_result_gpu(const void*, GpuReport*);\n\
         uint64_t {root_sn}_result_steps(const void*, LmStep*, uint64_t);\n\
         void {root_sn}_result_threads(const void*, ThreadReport*);\n\
         uint64_t {root_sn}_result_threads_held(const void*, StoreFootprint*, uint64_t);\n\
         int32_t {root_sn}_result_covariance(void*, {root}Cov**);\n\
         const char* {root_sn}_result_error(const void*);\n\
         void {root_sn}_result_free(void*);\n\
         struct {root}Session;\n\
         {root}Session* {root_sn}_session_new(const SparseOptions*);\n\
         void {root_sn}_session_free({root}Session*);\n\
         void {root_sn}_session_invalidate({root}Session*);\n\
         int32_t {root_sn}_session_solve({root}Session*, {root}*, const LmConfig*, LmResultT<{fp}>*);\n\
         int32_t {root_sn}_session_assemble_covariance({root}Session*, {root}*, uint32_t, {root}Cov**);\n\
         int32_t {root_sn}_session_assemble_covariance_with({root}Session*, {root}*, uint32_t, uint32_t, uint32_t, {root}Cov**);\n"));

    let ffi_decls = &cpp.ffi;
    let body = &cpp.body;
    Ok(format!(
"// GENERATED by cargo-arael from the `{root}` model sidecar. Do not
// edit; regenerate with `cargo arael export`.
#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include \"arael/math.hpp\"
#include \"arael/result.hpp\"
#include \"arael/solver.hpp\"

namespace {ns} {{

static_assert(arael::solver_abi_revision == {revision},
              \"{root} and arael/solver.hpp have different ABIs. Regenerate the bindings.\");

/// The arael value vocabulary this interface uses, re-exported so a
/// single `using namespace {ns};` brings the model AND the math.
using arael::vect2;
using arael::vect3;
using arael::matrix2;
using arael::matrix3;
using arael::vect;
using arael::matrix;
using arael::quatern;
using arael::vect2f;
using arael::vect2d;
using arael::vect3f;
using arael::vect3d;
using arael::matrix2f;
using arael::matrix2d;
using arael::matrix3f;
using arael::matrix3d;
using arael::quaternf;
using arael::quaternd;
using arael::option;
using arael::result;
using arael::LmStatus;
using arael::LmPreset;
using arael::LmConfigT;
using arael::LmResultT;
using arael::LmIterT;
using arael::LmStep;
using arael::LmTiming;
using arael::SetupTiming;
using arael::GpuTiming;
using arael::SolveFailureKind;
using arael::DiagonalFault;
using arael::SolveFailure;
using arael::SchurPlan;
using arael::ReducedOrdering;
using arael::RouteFlops;
using arael::ThreadReport;
using arael::AraelVersion;
using arael::SweepReport;
using arael::PhaseChoice;
using arael::ParTiming;
using arael::PhaseTiming;
using arael::FormTiming;
using arael::StoreFootprint;
using arael::SchurPolicy;
using arael::SolveOrdering;
using FaerOrdering [[deprecated(\"renamed to SolveOrdering\")]] = arael::SolveOrdering;
using arael::EnvelopeMode;
using arael::BlockSupernodalMode;
using arael::SchurMethod;
using arael::SchurGrouping;
using arael::SchurGroupingStatus;
using SchurSolve [[deprecated(\"renamed to SchurMethod\")]] = arael::SchurMethod;
using arael::GpuBackend;
using arael::GpuWide;
using arael::GpuStaging;
using arael::GpuSolve;
using arael::GpuElimination;
using arael::GpuWork;
using arael::HostAssembly;
using arael::GpuReport;
using arael::GpuInfo;
using arael::SparseOptionsT;
using arael::LogLevel;
using arael::PanicError;
using arael::CovMode;
using arael::CovOrdering;
using arael::CovOptions;
using arael::CovPlan;
using arael::CovCandidateFlops;
using arael::CovError;

/// Instantiations of the shared solver surface (arael/solver.hpp) at
/// this model's precision, plus the config constructor that fetches
/// the preset's actual Rust values through this root's FFI.
using LmIter = LmIterT<{fp}>;

struct LmConfig : LmConfigT<{fp}> {{
    LmConfig(LmPreset p = LmPreset::Defaults);
    static LmConfig defaults() {{ return LmConfig(LmPreset::Defaults); }}
    static LmConfig conservative() {{ return LmConfig(LmPreset::Conservative); }}
    static LmConfig well_conditioned() {{ return LmConfig(LmPreset::WellConditioned); }}
    static LmConfig ill_conditioned() {{ return LmConfig(LmPreset::IllConditioned); }}
}};

/// The sparse backend's options, holding the actual Rust defaults
/// (fetched through the FFI at construction). Edit fields, pass to
/// solve_sparse.
struct SparseOptions : SparseOptionsT {{
    SparseOptions();
}};

{ref_decls}
namespace ffi {{
{opaque_decls}
extern \"C\" {{
{ffi_decls}}}

// Options, sessions and free functions can all be used before the root.
inline void require_abi() {{
    static const bool checked = [] {{
        const char* actual = {root_sn}_arael_abi();
        if (!actual || std::strcmp(actual, \"{abi}\") != 0)
            throw std::runtime_error(std::string(\"{root} ABI mismatch, expected {abi}, got \") +
                                     (actual ? actual : \"null\") +
                                     \". Regenerate the bindings and rebuild the library and client.\");
        return true;
    }}();
    (void)checked;
}}
}} // namespace ffi

inline LmConfig::LmConfig(LmPreset p) {{
    ffi::require_abi();
    ffi::{root_sn}_lm_config(uint32_t(p), this);
}}

inline SparseOptions::SparseOptions() {{
    ffi::require_abi();
    ffi::{root_sn}_sparse_options(this);
}}

/// Drop arael log messages above `level` (Info -- everything -- is
/// the default). Process-wide: all models and roots share it.
inline void set_log_level(LogLevel level) {{
    ffi::require_abi();
    ffi::{root_sn}_set_log_level(uint32_t(level));
}}

/// Send arael's log messages to `sink(level, message)` instead of
/// stderr; an empty `sink` puts stderr back. Process-wide: all models
/// and roots share it. `message` is valid only during the call. The sink
/// is called on whichever thread logs, several at once under threads, so
/// it must be safe to call from any thread; an exception it throws is
/// dropped. Must not be called from inside a sink.
inline void set_log_sink(std::function<void(LogLevel, const char*)> sink) {{
    ffi::require_abi();
    using Sink = std::function<void(LogLevel, const char*)>;
    static std::mutex installing;
    static std::unique_ptr<Sink> installed;
    std::lock_guard<std::mutex> lock(installing);
    if (!sink) {{
        ffi::{root_sn}_set_log_sink(nullptr, nullptr);
        installed.reset();
        return;
    }}
    auto next = std::make_unique<Sink>(std::move(sink));
    ffi::{root_sn}_set_log_sink(
        [](void* user, uint32_t level, const char* message) {{
            try {{
                (*static_cast<Sink*>(user))(LogLevel(level), message);
            }} catch (...) {{
            }}
        }},
        next.get());
    // the shim returned, so no call of the previous sink is running
    installed = std::move(next);
}}

/// Stop and join arael's sweep worker threads; the next threaded solve
/// spawns them again. Process-wide. Without the `threads` feature no
/// worker is ever spawned and it returns at once.
inline void pool_shutdown() {{
    ffi::require_abi();
    ffi::{root_sn}_pool_shutdown();
}}

/// The arael version the shim was built with (arael::AraelVersion).
inline AraelVersion arael_version() {{
    ffi::require_abi();
    AraelVersion v{{}};
    ffi::{root_sn}_arael_version(&v);
    return v;
}}

/// Clears cached modules and kernels on all devices of this model's
/// library; another library keeps its own. Active solvers and graphs
/// keep their kernels. Leaves the disk cache intact.
inline void flush_gpu_kernels() {{
    ffi::require_abi();
    ffi::{root_sn}_gpu_flush();
}}

/// Whether the interface was built with a GPU runtime (ARAEL_GPU). It does
/// not say whether the machine has such a GPU: available_gpus() does. A
/// solve given a runtime the interface lacks fails.
///
///     if (has_gpu_runtime(GpuBackend::Cuda))
///         opts.gpu = GpuBackend::Cuda;
inline bool has_gpu_runtime(GpuBackend backend) {{
    ffi::require_abi();
    return ffi::{root_sn}_gpu_runtime(static_cast<uint32_t>(backend));
}}

/// The machine's GPUs among the runtimes the interface was built with
/// (ARAEL_GPU), the preferred first: discrete before integrated, then
/// CUDA, HIP, Metal, then the lower index. No device is opened; the CPU
/// device is not listed.
///
///     for (const auto& gpu : available_gpus())
///         puts(gpu.name);
inline std::vector<GpuInfo> available_gpus() {{
    ffi::require_abi();
    std::vector<GpuInfo> out(ffi::{root_sn}_gpu_available(nullptr, 0));
    if (!out.empty()) {{
        // a device gone between the two calls leaves fewer
        uint64_t n = ffi::{root_sn}_gpu_available(out.data(), out.size());
        if (n < out.size())
            out.resize(n);
    }}
    return out;
}}

/// The preferred GPU of the machine, the first of available_gpus(),
/// logged; empty without one.
///
///     if (auto gpu = detect_gpu()) {{
///         opts.gpu = gpu->backend;
///         opts.gpu_index = gpu->index;
///         opts.mixed_precision = !arael::has_f64(gpu->backend);   // Metal: f64 solves factor in f32
///     }}
inline option<GpuInfo> detect_gpu() {{
    ffi::require_abi();
    GpuInfo gpu{{}};
    if (ffi::{root_sn}_gpu_detect(&gpu))
        return gpu;
    return {{}};
}}

class Covariance;

/// A completed solve: the plain result fields plus ownership of the
/// full Rust result behind them. report()/pretty_report() render the
/// Rust-side text (status, cost, the timing breakdown and the
/// backend's plan when gathered); plan() returns the sparse backend's
/// SchurPlan as data, gpu() what the solve did on its GPU, steps() the
/// per-attempt timeline, threads() what the threads did, covariance()
/// the covariance the config asked for.
/// Copies share ownership of the Rust result.
class LmResult : public LmResultT<{fp}> {{
public:
    LmResult() : LmResultT<{fp}>() {{}}
    explicit LmResult(const LmResultT<{fp}>& raw) : LmResultT<{fp}>(raw) {{
        if (detail)
            guard_ = std::shared_ptr<void>(detail, ffi::{root_sn}_result_free);
    }}
    /// Text report; the pointer is valid until the next report call
    /// on this result or the destruction of its last copy.
    const char* report() const {{
        return detail ? ffi::{root_sn}_result_report(detail, false) : \"\";
    }}
    /// report() with colour and box-drawing glyphs.
    const char* pretty_report() const {{
        return detail ? ffi::{root_sn}_result_report(detail, true) : \"\";
    }}
    /// The sparse backend's plan; empty for dense and band solves.
    option<SchurPlan> plan() const {{
        SchurPlan p;
        if (detail && ffi::{root_sn}_result_plan(detail, &p))
            return p;
        return {{}};
    }}
    /// What the solve did on the GPU it was given (SparseOptions::gpu);
    /// empty for a solve without one. Its strings are valid until the
    /// destruction of this result's last copy.
    option<GpuReport> gpu() const {{
        GpuReport g;
        if (detail && ffi::{root_sn}_result_gpu(detail, &g))
            return g;
        return {{}};
    }}
    /// The per-attempt timeline (Rust's LmTiming::steps); empty
    /// unless the solve ran with gather_timing.
    std::vector<LmStep> steps() const {{
        std::vector<LmStep> out;
        if (!detail)
            return out;
        out.resize(ffi::{root_sn}_result_steps(detail, nullptr, 0));
        if (!out.empty())
            ffi::{root_sn}_result_steps(detail, out.data(), out.size());
        return out;
    }}
    /// What the solve's threads did (Rust's ThreadReport).
    ThreadReport threads() const {{
        ThreadReport t{{}};
        if (detail)
            ffi::{root_sn}_result_threads(detail, &t);
        return t;
    }}
    /// What each split store held (Rust's SweepReport::held); empty
    /// without a threaded sweep.
    std::vector<StoreFootprint> threads_held() const {{
        std::vector<StoreFootprint> out;
        if (!detail)
            return out;
        out.resize(ffi::{root_sn}_result_threads_held(detail, nullptr, 0));
        if (!out.empty())
            ffi::{root_sn}_result_threads_held(detail, out.data(), out.size());
        return out;
    }}
    /// The covariance the config asked for (LmConfig::covariance),
    /// assembled at the solution, moved out of the result into the
    /// view; the error names why there is none (the config did not
    /// ask, an earlier call took it, or the assembly failed).
    result<Covariance, CovError> covariance() const;

private:
    std::shared_ptr<void> guard_;
}};

/// The Err side of a solve (Rust's SolveFailure): SolverFailed, the
/// text from last_error() (valid until the next call on the model),
/// the best accepted state before the break when the solve got that
/// far, and the structured failure (which kind, which parameter /
/// row / block index) in `failure`, Rust's SolveFailureKind with the
/// setup error's data flattened in.
struct SolveError {{
    LmStatus status;
    const char* message;
    option<LmResult> partial;
    SolveFailure failure;
}};

using SolveResult = result<LmResult, SolveError>;

{body}/// The `{root}` model. Owns the Rust-side object; move-only.
class {root} {{
public:
    {root}() {{
        ffi::require_abi();
        h_ = ffi::{root_sn}_new();
    }}
    ~{root}() {{ if (h_) ffi::{root_sn}_free(h_); }}
    {root}(const {root}&) = delete;
    {root}& operator=(const {root}&) = delete;
    {root}({root}&& o) noexcept : h_(o.h_) {{ o.h_ = nullptr; }}
    {root}& operator=({root}&& o) noexcept {{
        if (this != &o) {{
            if (h_) ffi::{root_sn}_free(h_);
            h_ = o.h_;
            o.h_ = nullptr;
        }}
        return *this;
    }}

{world_methods}
    /// Ok(LmResult) for every healthy termination, Err(SolveError) for
    /// a solve failure (-1); a caught Rust panic throws PanicError.
    /// The Ok/Err division is the same split
    /// Rust's SolveResult makes. The error carries the partial result
    /// when the solver got past its first assembly.
    SolveResult solve_dense(const LmConfig& cfg = LmConfig{{}}) {{
        LmResultT<{fp}> raw;
        return finish_(ffi::{root_sn}_solve_dense(h_, &cfg, &raw), raw);
    }}
    SolveResult solve_sparse(const LmConfig& cfg = LmConfig{{}}) {{
        LmResultT<{fp}> raw;
        return finish_(ffi::{root_sn}_solve_sparse(h_, &cfg, nullptr, &raw), raw);
    }}
    /// solve_sparse with explicit backend options: ordering, Schur
    /// policy, the envelope route.
    SolveResult solve_sparse(const LmConfig& cfg, const SparseOptions& opts) {{
        LmResultT<{fp}> raw;
        return finish_(ffi::{root_sn}_solve_sparse(h_, &cfg, &opts, &raw), raw);
    }}
    /// Band Cholesky solve for banded Hessians; kd is the half-bandwidth
    /// in scalar parameters.
    SolveResult solve_band(uint32_t kd, const LmConfig& cfg = LmConfig{{}}) {{
        LmResultT<{fp}> raw;
        return finish_(ffi::{root_sn}_solve_band(h_, kd, &cfg, &raw), raw);
    }}
    /// Total cost at the current parameter values (f64 evaluation).
    double cost() {{ return ffi::{root_sn}_cost(h_); }}
{cost_table_method}
    /// Prepare the covariance at the current (solved) parameters; query
    /// per-entity marginals on the returned view.
    result<Covariance, CovError> assemble_covariance(CovMode mode = CovMode::AllMarginals) {{
        return assemble_covariance(mode, CovOptions{{}});
    }}
    /// The same, with the assembly spelled out instead of left to the
    /// defaults. The covariance is the same either way; the options decide
    /// what producing it costs.
    result<Covariance, CovError> assemble_covariance(CovMode mode, const CovOptions& opts) {{
        ffi::{root}Cov* c = nullptr;
        int32_t code = ffi::{root_sn}_assemble_covariance_with(
            h_, uint32_t(mode), uint32_t(opts.ordering),
            uint32_t(opts.block_supernodal), &c);
        if (code == -2) throw PanicError(last_error());
        if (code != 0)
            return result<Covariance, CovError>::err({{last_error()}});
        return result<Covariance, CovError>::ok(Covariance(c));
    }}
    /// Empty string when the model is clean, the Diagnostic text
    /// otherwise. The returned pointer is valid until the next call on
    /// this model.
    const char* validate() {{ return ffi::{root_sn}_validate(h_); }}
    const char* last_error() const {{ return ffi::{root_sn}_last_error(h_); }}
{save_load_method}
private:
    friend class LmSession;

    SolveResult finish_(int32_t code, const LmResultT<{fp}>& raw) {{
        if (code == -2) throw PanicError(last_error());
        if (code >= 0) return SolveResult::ok(LmResult(raw));
        SolveError e{{static_cast<LmStatus>(code), last_error(), {{}}, {{}}}};
        ffi::{root_sn}_last_failure(h_, &e.failure);
        if (raw.detail) e.partial = LmResult(raw);
        return SolveResult::err(e);
    }}

    ffi::{root}* h_;
}};

/// Warm reuse over repeated sparse solves (Rust's LmSession): keeps
/// the analysis -- pattern, ordering, symbolic factorization, Schur
/// plan -- across solves, so only the first pays for it. Warm solves
/// are bit-identical to cold ones. Call invalidate() after any
/// structural change: a changed parameter or block count without it
/// fails the solve, and a change that keeps every count solves warm
/// through stale analysis (undefined).
/// Move-only.
class LmSession {{
public:
    LmSession() {{
        ffi::require_abi();
        s_ = ffi::{root_sn}_session_new(nullptr);
    }}
    /// Session over explicit backend options (see SparseOptions).
    explicit LmSession(const SparseOptions& opts) {{
        ffi::require_abi();
        s_ = ffi::{root_sn}_session_new(&opts);
    }}
    ~LmSession() {{ if (s_) ffi::{root_sn}_session_free(s_); }}
    LmSession(const LmSession&) = delete;
    LmSession& operator=(const LmSession&) = delete;
    LmSession(LmSession&& o) noexcept : s_(o.s_) {{ o.s_ = nullptr; }}
    LmSession& operator=(LmSession&& o) noexcept {{
        if (this != &o) {{
            if (s_) ffi::{root_sn}_session_free(s_);
            s_ = o.s_;
            o.s_ = nullptr;
        }}
        return *this;
    }}
    /// Solve through the session; contract as {root}::solve_sparse.
    SolveResult solve({root}& m, const LmConfig& cfg = LmConfig{{}}) {{
        LmResultT<{fp}> raw;
        return m.finish_(ffi::{root_sn}_session_solve(s_, m.h_, &cfg, &raw), raw);
    }}
    /// Drop the learned structure; the next solve runs cold.
    void invalidate() {{ ffi::{root_sn}_session_invalidate(s_); }}
    /// The covariance at the model's current parameters, reusing what
    /// this session's solves built. Contract as
    /// {root}::assemble_covariance.
    result<Covariance, CovError> assemble_covariance({root}& m, CovMode mode = CovMode::AllMarginals,
                                                     const CovOptions& opts = CovOptions{{}}) {{
        ffi::{root}Cov* c = nullptr;
        int32_t code = ffi::{root_sn}_session_assemble_covariance_with(
            s_, m.h_, uint32_t(mode), uint32_t(opts.ordering),
            uint32_t(opts.block_supernodal), &c);
        if (code == -2) throw PanicError(m.last_error());
        if (code != 0)
            return result<Covariance, CovError>::err({{m.last_error()}});
        return result<Covariance, CovError>::ok(Covariance(c));
    }}

private:
    ffi::{root}Session* s_;
}};

}} // namespace {ns}
"))
}
