//! Scratch used by a host linearization of the built-in parameters.
//! Generated model code is the only consumer of the cached rows.

use crate::matrix::matrix3;
use crate::utils::Float;
use crate::vect::vect3;
use std::any::Any;

type Rotation<T> = [matrix3<T>; 3];
type Translation<T> = [vect3<T>; 3];
type Direction<T> = [vect3<T>; 2];

#[inline]
pub(crate) fn zero<T: Float>(v: vect3<T>) -> bool {
    v.x == T::zero() && v.y == T::zero() && v.z == T::zero()
}

/// At the step origin each derivative is R times the cross product
/// matrix of a basis vector. Its columns are signed columns of R.
#[inline]
pub(crate) fn rotation<T: Float>(r: matrix3<T>, w: vect3<T>) -> Rotation<T> {
    if zero(w) {
        let [x, y, z] = r.transpose().rows;
        let o = vect3::default();
        [matrix3::from_cols(o, z, -y),
         matrix3::from_cols(-z, o, x),
         matrix3::from_cols(y, -x, o)]
    } else {
        matrix3::from_rotation_vector_small_deriv(w).map(|dr| r * dr)
    }
}

/// A row in the current linearization. Every fixed parameter of the same
/// kind can use one zero row when an expression reads it before masking.
#[derive(Clone, Copy)]
pub(crate) struct Slot(u32);

impl Default for Slot {
    fn default() -> Self { Self(u32::MAX) }
}

#[derive(Default)]
pub(crate) struct Rows<D> {
    rows: Vec<D>,
    count: usize,
    fixed: Option<Slot>,
}

impl<D: Default> Rows<D> {
    pub(crate) fn count(&mut self, live: bool) {
        if live {
            self.count += 1;
        } else if self.fixed.is_none() {
            self.fixed = Some(Slot(0));
            self.count += 1;
        }
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.count = 0;
        self.fixed = None;
    }

    fn reserve(&mut self) {
        self.rows.reserve_exact(self.count);
        self.fixed = None;
    }

    #[inline]
    pub(crate) fn push(&mut self, live: bool, compute: impl FnOnce() -> D) -> Slot {
        if !live && let Some(slot) = self.fixed { return slot; }
        let slot = Slot(u32::try_from(self.rows.len()).expect("too many derivative rows"));
        if live {
            self.rows.push(compute());
        } else {
            self.rows.push(D::default());
            self.fixed = Some(slot);
        }
        slot
    }

    #[inline]
    pub(crate) fn get(&self, slot: Slot) -> &D {
        &self.rows[slot.0 as usize]
    }

    fn bytes(&self) -> usize {
        self.rows.capacity() * size_of::<D>()
    }
}

#[derive(Default)]
pub(crate) struct Columns<T: Float> {
    pub(crate) rotation: Rows<Rotation<T>>,
    pub(crate) translation: Rows<Translation<T>>,
    pub(crate) direction: Rows<Direction<T>>,
}

impl<T: Float> Columns<T> {
    fn clear(&mut self) {
        self.rotation.clear();
        self.translation.clear();
        self.direction.clear();
    }

    fn reserve(&mut self) {
        self.rotation.reserve();
        self.translation.reserve();
        self.direction.reserve();
    }

    fn bytes(&self) -> usize {
        self.rotation.bytes() + self.translation.bytes() + self.direction.bytes()
    }
}

/// Typed derivative rows shared by the sweeps of one host assembly.
/// The parameter's scalar can differ from the root and from its wide
/// scalar. The concrete types are known at monomorphization.
#[derive(Default)]
pub struct Derivatives {
    single: Columns<f32>,
    double: Columns<f64>,
    extended: Columns<crate::df32>,
    sized: bool,
}

impl Derivatives {
    #[inline]
    pub(crate) fn columns<T: Float>(&self) -> &Columns<T> {
        (&self.single as &dyn Any).downcast_ref()
            .or_else(|| (&self.double as &dyn Any).downcast_ref())
            .or_else(|| (&self.extended as &dyn Any).downcast_ref())
            .expect("unsupported built-in derivative precision")
    }

    #[inline]
    pub(crate) fn columns_mut<T: Float>(&mut self) -> &mut Columns<T> {
        (&mut self.single as &mut dyn Any).downcast_mut()
            .or_else(|| (&mut self.double as &mut dyn Any).downcast_mut())
            .or_else(|| (&mut self.extended as &mut dyn Any).downcast_mut())
            .expect("unsupported built-in derivative precision")
    }

    /// A new block structure can have different active fields at the same width.
    pub(crate) fn reset_shape(&mut self) { self.sized = false; }

    /// Refresh values and rows together. Count once per block structure to
    /// avoid geometric growth. Each assembly assigns fresh slots.
    pub fn linearize<M: super::Model, F: Float>(&mut self, model: &mut M, data: &[F]) {
        self.single.clear();
        self.double.clear();
        self.extended.clear();
        if !self.sized {
            model.__count_derivatives(data, self);
            self.single.reserve();
            self.double.reserve();
            self.extended.reserve();
            self.sized = true;
        }
        model.__linearize(data, self);
    }

    /// Allocated bytes in the derivative arrays, including unused capacity.
    pub fn bytes(&self) -> usize {
        self.single.bytes() + self.double.bytes() + self.extended.bytes()
    }
}
