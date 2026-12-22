//! variable-block sparse column-major matrix storage ("block CSC").
//!
//! the scalar matrix is partitioned into rectangular tiles by two
//! partition arrays (variable block widths). each STORED block is a
//! dense column-major tile, viewable as a [`MatRef`] at zero cost.
//!
//! layout, mirroring scalar CSC one level up:
//! - `row_part`/`col_part` hold SCALAR OFFSETS: block-row r spans
//!   scalar rows `row_part[r]..row_part[r+1]` (variable widths).
//! - `blk_col_ptr` holds INDICES INTO `blk_row_idx` AND `val_ptr`:
//!   those are all block-columns concatenated, and `blk_col_ptr[j]` is
//!   where block-column j's segment begins in both.
//! - `blk_row_idx[b]` and `vals[val_ptr[b]..val_ptr[b + 1]]` are a
//!   pair: "there is a dense tile at block-row `blk_row_idx[b]` of
//!   this block-column, with these column-major values".
//!
//! Symmetric matrices store the upper block triangle by convention
//! (like faer's `Side::Upper` elsewhere); the type itself is a
//! general rectangular matrix.
//!
//! Uses only faer's public API; written as an upstream candidate for
//! a future `faer::sparse::bsc` module.

use crate::{value_index, ValueIndex};
use core::iter;
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMat};
use faer::traits::ComplexField;
use faer::traits::math_utils::zero;
use faer::{Index, Mat, MatMut, MatRef};

/// structure (pattern + partitions) of a variable-block sparse
/// column-major matrix. see the [module docs](self) for the layout.
#[derive(Clone, Debug)]
pub struct SymbolicSparseBlockColMat<I> {
    row_part: Vec<I>,
    col_part: Vec<I>,
    blk_col_ptr: Vec<I>,
    blk_row_idx: Vec<I>,
    val_ptr: Vec<I>,
}

/// variable-block sparse column-major matrix: structure + one
/// contiguous value buffer holding every tile's column-major payload.
#[derive(Clone, Debug)]
pub struct SparseBlockColMat<I, T> {
    symbolic: SymbolicSparseBlockColMat<I>,
    vals: Vec<T>,
}

/// Panics unless `p` starts at 0 and never decreases.
#[track_caller]
pub(crate) fn monotone_from_zero<I: Index>(p: &[I]) {
    assert!(!p.is_empty());
    assert!(p[0].zx() == 0);
    for w in p.windows(2) {
        assert!(w[0].zx() <= w[1].zx());
    }
}

impl<I: Index> SymbolicSparseBlockColMat<I> {
    /// creates the symbolic structure after checking every invariant:
    /// partitions monotone starting at 0; `blk_col_ptr` monotone
    /// covering `blk_row_idx`; block rows in range, strictly ascending
    /// within each block-column; `val_ptr` gaps equal to each stored
    /// tile's `row_width * col_width`, with nonzero dimensions.
    ///
    /// # Panics
    ///
    /// When the structure breaks any of those rules.
    #[track_caller]
    pub fn new_checked(
        row_part: Vec<I>,
        col_part: Vec<I>,
        blk_col_ptr: Vec<I>,
        blk_row_idx: Vec<I>,
        val_ptr: Vec<I>,
    ) -> Self {
        monotone_from_zero(&row_part);
        monotone_from_zero(&col_part);
        monotone_from_zero(&blk_col_ptr);
        monotone_from_zero(&val_ptr);

        let nblk_rows = row_part.len() - 1;
        let nblk_cols = col_part.len() - 1;
        let nblocks = blk_row_idx.len();
        assert!(blk_col_ptr.len() == nblk_cols + 1);
        assert!(blk_col_ptr[nblk_cols].zx() == nblocks);
        assert!(val_ptr.len() == nblocks + 1);

        for j in 0..nblk_cols {
            let col_width = col_part[j + 1].zx() - col_part[j].zx();
            let begin = blk_col_ptr[j].zx();
            let end = blk_col_ptr[j + 1].zx();
            for b in begin..end {
                let r = blk_row_idx[b].zx();
                assert!(r < nblk_rows);
                if b > begin {
                    // strictly ascending: sorted, no duplicate tiles
                    assert!(blk_row_idx[b - 1].zx() < r);
                }
                let row_width = row_part[r + 1].zx() - row_part[r].zx();
                assert!(row_width > 0);
                assert!(col_width > 0);
                let len = val_ptr[b + 1].zx() - val_ptr[b].zx();
                assert!(len == row_width * col_width);
            }
        }

        Self {
            row_part,
            col_part,
            blk_col_ptr,
            blk_row_idx,
            val_ptr,
        }
    }

    /// The structure from parts a constructor here built to hold every
    /// invariant of [`new_checked`](Self::new_checked): checked in debug
    /// builds only. The caller checks the partitions it was handed with
    /// [`monotone_from_zero`].
    #[track_caller]
    pub(crate) fn new_built(
        row_part: Vec<I>,
        col_part: Vec<I>,
        blk_col_ptr: Vec<I>,
        blk_row_idx: Vec<I>,
        val_ptr: Vec<I>,
    ) -> Self {
        if cfg!(debug_assertions) {
            return Self::new_checked(row_part, col_part, blk_col_ptr, blk_row_idx, val_ptr);
        }
        Self {
            row_part,
            col_part,
            blk_col_ptr,
            blk_row_idx,
            val_ptr,
        }
    }

    /// number of block-rows
    #[inline]
    pub fn nblk_rows(&self) -> usize {
        self.row_part.len() - 1
    }
    /// number of block-columns
    #[inline]
    pub fn nblk_cols(&self) -> usize {
        self.col_part.len() - 1
    }
    /// number of stored blocks
    #[inline]
    pub fn nblocks(&self) -> usize {
        self.blk_row_idx.len()
    }
    /// number of scalar rows
    #[inline]
    pub fn nrows(&self) -> usize {
        self.row_part[self.nblk_rows()].zx()
    }
    /// number of scalar columns
    #[inline]
    pub fn ncols(&self) -> usize {
        self.col_part[self.nblk_cols()].zx()
    }
    /// total number of stored scalar values
    #[inline]
    pub fn val_count(&self) -> usize {
        self.val_ptr[self.nblocks()].zx()
    }

    /// The stored block holding scalar `(i, j)`; `None` when no stored
    /// block covers it or it lies outside the matrix.
    ///
    /// ```
    /// use arael_faer::bsc::SymbolicSparseBlockColMat;
    /// // blocks of widths 2 and 3; the diagonal blocks and (0, 1)
    /// let s = SymbolicSparseBlockColMat::<usize>::covering(vec![0, 2, 5], vec![0, 2, 5], 3, |k| [(0, 0), (2, 2), (0, 2)][k]);
    /// assert!(s.block_of_scalar(1, 4).is_some());
    /// assert_eq!(s.block_of_scalar(4, 1), None);
    /// ```
    pub fn block_of_scalar(&self, i: usize, j: usize) -> Option<usize> {
        if i >= self.nrows() || j >= self.ncols() {
            return None;
        }
        let br = self.row_part.partition_point(|p| p.zx() <= i) - 1;
        let bc = self.col_part.partition_point(|p| p.zx() <= j) - 1;
        let range = self.col_range(bc);
        self.blk_row_idx[range.clone()].binary_search_by_key(&br, |r| r.zx()).ok().map(|k| range.start + k)
    }

    /// scalar row range of block-row `r`
    #[inline]
    pub fn row_span(&self, r: usize) -> core::ops::Range<usize> {
        self.row_part[r].zx()..self.row_part[r + 1].zx()
    }
    /// scalar column range of block-column `j`
    #[inline]
    pub fn col_span(&self, j: usize) -> core::ops::Range<usize> {
        self.col_part[j].zx()..self.col_part[j + 1].zx()
    }
    /// indices (into `blk_row_idx`/`val_ptr`/payloads) of the blocks
    /// stored in block-column `j`
    #[inline]
    pub fn col_range(&self, j: usize) -> core::ops::Range<usize> {
        self.blk_col_ptr[j].zx()..self.blk_col_ptr[j + 1].zx()
    }
    /// block-row of stored block `b`
    #[inline]
    pub fn blk_row(&self, b: usize) -> usize {
        self.blk_row_idx[b].zx()
    }
    /// (row_width, col_width) of stored block `b`. the column width is
    /// recovered from the payload length, so no column lookup is needed.
    #[inline]
    pub fn block_dims(&self, b: usize) -> (usize, usize) {
        let r = self.blk_row(b);
        let row_width = self.row_part[r + 1].zx() - self.row_part[r].zx();
        let len = self.val_ptr[b + 1].zx() - self.val_ptr[b].zx();
        (row_width, len / row_width)
    }
    /// payload range of stored block `b` in the value buffer
    #[inline]
    pub fn val_range(&self, b: usize) -> core::ops::Range<usize> {
        self.val_ptr[b].zx()..self.val_ptr[b + 1].zx()
    }

    /// Builds the block structure covering a stream of scalar
    /// coordinates, plus each coordinate's scatter POSITION into the
    /// value buffer -- the block-level analog of a COO -> CSC
    /// conversion with a position map. A tile is stored iff any
    /// coordinate falls inside it.
    ///
    /// `coord(k)` returns the k-th scalar `(row, col)`; it is called
    /// twice per coordinate (structure pass, then position pass), so it
    /// must be pure and cheap (e.g. an indexed read of COO arrays).
    /// Duplicate coordinates are fine and map to the same position
    /// (accumulation semantics are the caller's).
    ///
    /// Positions follow the tile layout: `val_ptr[b] + local_col *
    /// row_width + local_row` (column-major within the tile), matching
    /// [`SparseBlockColMat::block`].
    pub fn from_scalar_coords(
        row_part: Vec<I>,
        col_part: Vec<I>,
        n_coords: usize,
        coord: impl Fn(usize) -> (usize, usize),
    ) -> (Self, Vec<ValueIndex>) {
        let (this, cells, tables) =
            Self::covering_with_cells(row_part, col_part, n_coords, &coord);
        let (blk_row_of, blk_col_of) = (tables.row(), tables.col());
        let key = |i: usize, j: usize| {
            ((blk_col_of[j] as u64) << 32) | blk_row_of[i] as u64
        };

        // position pass: block index recovered by binary search in the
        // sorted cell keys (block numbering == sorted order), memoized
        // per run of same-cell coordinates -- one search per block
        // object, arithmetic only for the scalars inside it
        let mut positions = Vec::with_capacity(n_coords);
        let mut last = u64::MAX;
        let (mut base, mut row_w, mut row_start, mut col_start) = (0usize, 0usize, 0usize, 0usize);
        for k in 0..n_coords {
            let (i, j) = coord(k);
            let c = key(i, j);
            if c != last {
                last = c;
                let b = cells.binary_search(&c).unwrap();
                let br = this.blk_row(b);
                let bc = blk_col_of[j] as usize;
                base = this.val_ptr[b].zx();
                row_w = this.row_span(br).len();
                row_start = this.row_span(br).start;
                col_start = this.col_span(bc).start;
            }
            positions.push(value_index(base + (j - col_start) * row_w + (i - row_start)));
        }

        (this, positions)
    }

    /// The block structure covering a stream of scalar coordinates, as
    /// [`from_scalar_coords`](Self::from_scalar_coords) builds it,
    /// without the coordinates' positions: for a caller that binds its
    /// values through a [`PositionResolver`] and has no use for the map.
    /// `coord(k)` is called once per coordinate.
    pub fn covering(
        row_part: Vec<I>,
        col_part: Vec<I>,
        n_coords: usize,
        coord: impl Fn(usize) -> (usize, usize),
    ) -> Self {
        Self::covering_with_cells(row_part, col_part, n_coords, &coord).0
    }

    /// [`covering`](Self::covering) on up to `threads` threads of the
    /// worker pool ([`crate::pool`]), each taking at least [`COVER_MIN`]
    /// coordinates: the cells' keys are formed by ranges of coordinates and
    /// sorted by [`sort_keys_threaded`](crate::sort_keys_threaded), and the
    /// blocks are built by ranges of cells. The structure is the one
    /// `covering` builds.
    pub fn covering_threaded(
        row_part: Vec<I>,
        col_part: Vec<I>,
        n_coords: usize,
        coord: impl Fn(usize) -> (usize, usize) + Sync,
        threads: usize,
    ) -> Self {
        let keys = Self::sorted_cell_keys(&row_part, &col_part, n_coords, coord, threads);
        Self::from_sorted_keys(row_part, col_part, &keys, threads)
    }

    /// Unique block cells, in column order. A Schur layout can inspect
    /// these and still build the ordinary pattern without another sort.
    pub(crate) fn sorted_cell_keys(
        row_part: &[I],
        col_part: &[I],
        n_coords: usize,
        coord: impl Fn(usize) -> (usize, usize) + Sync,
        threads: usize,
    ) -> Vec<u64> {
        let parts = threads.min(n_coords / COVER_MIN).max(1);
        let threads = if parts == 1 { 1 } else { threads };
        let tables = block_tables(row_part, col_part, threads);
        let mut keys = if parts == 1 {
            cell_keys(0..n_coords, &coord, &tables)
        } else {
            Self::parallel_keys(n_coords, &coord, &tables, parts)
        };
        drop(tables);
        crate::sort_keys_threaded(&mut keys, 0..64, threads);
        let parts = cell_parts(keys.len(), threads);
        dedup_sorted(keys, parts)
    }

    fn parallel_keys(
        n_coords: usize,
        coord: &(impl Fn(usize) -> (usize, usize) + Sync),
        tables: &BlockTables,
        parts: usize,
    ) -> Vec<u64> {
        // per range of coordinates its run-compressed keys, in range order
        let step = n_coords.div_ceil(parts);
        let mut keys: Vec<Vec<u64>> = vec![Vec::new(); parts];
        crate::pool::run_over(&mut keys, |p, out| {
            *out = cell_keys(p * step..((p + 1) * step).min(n_coords), coord, tables);
        });
        // the ranges' keys into one list, each range copied by a thread
        let mut cuts = Vec::with_capacity(parts + 1);
        cuts.push(0usize);
        for k in &keys {
            cuts.push(cuts[cuts.len() - 1] + k.len());
        }
        let total = cuts[parts];
        let mut cells: Vec<u64> = Vec::with_capacity(total);
        {
            let mut tasks: Vec<(&mut [core::mem::MaybeUninit<u64>], &[u64])> =
                crate::cut_slices(&mut cells.spare_capacity_mut()[..total], &cuts).into_iter().zip(keys.iter().map(|k| &k[..])).collect();
            crate::pool::run_over(&mut tasks, |_, (dst, src)| {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    d.write(s);
                }
            });
        }
        // the tasks wrote every one of the first `total` keys
        unsafe { cells.set_len(total) };
        drop(keys);
        cells
    }

    /// The structure, the sorted keys of its cells (block column over
    /// block row) and the scalar-to-block tables.
    fn covering_with_cells(
        row_part: Vec<I>,
        col_part: Vec<I>,
        n_coords: usize,
        coord: &impl Fn(usize) -> (usize, usize),
    ) -> (Self, Vec<u64>, BlockTables) {
        let tables = block_tables(&row_part, &col_part, 1);
        let mut cells = cell_keys(0..n_coords, coord, &tables);
        crate::sort_keys_threaded(&mut cells, 0..64, 1);
        cells.dedup();
        let this = Self::from_sorted_keys(row_part, col_part, &cells, 1);
        (this, cells, tables)
    }

    /// Build from the unique cells in block storage order, on up to
    /// `threads` threads of the worker pool, each taking at least
    /// [`CELLS_MIN`] cells.
    pub(crate) fn from_sorted_keys(row_part: Vec<I>, col_part: Vec<I>, cells: &[u64], threads: usize) -> Self {
        Self::from_sorted_keys_in(row_part, col_part, cells, cell_parts(cells.len(), threads))
    }

    /// [`from_sorted_keys`](Self::from_sorted_keys) by `parts` ranges of
    /// cells, a thread each.
    fn from_sorted_keys_in(row_part: Vec<I>, col_part: Vec<I>, cells: &[u64], parts: usize) -> Self {
        let (nblk_cols, nblocks) = (col_part.len() - 1, cells.len());
        let step = nblocks.div_ceil(parts);
        let cuts: Vec<usize> = (0..=parts).map(|p| (p * step).min(nblocks)).collect();
        let values = |cell: u64| {
            let (bc, br) = ((cell >> 32) as usize, cell as u32 as usize);
            (row_part[br + 1].zx() - row_part[br].zx()) * (col_part[bc + 1].zx() - col_part[bc].zx())
        };
        // each range's first value; one range starts at 0 and counts none
        let mut first = vec![0usize; parts];
        if parts > 1 {
            crate::pool::run_over(&mut first, |p, n| *n = cells[cuts[p]..cuts[p + 1]].iter().map(|&c| values(c)).sum());
            let mut at = 0;
            for n in &mut first {
                at += core::mem::replace(n, at);
            }
        }
        // a range sets the starts of the columns after the last one of the
        // cells before it, up to its own last; the columns after the last
        // cell start at the end
        let mut col_cuts = vec![1usize; parts + 1];
        for p in 0..parts {
            col_cuts[p + 1] = if cuts[p + 1] == 0 { 1 } else { (cells[cuts[p + 1] - 1] >> 32) as usize + 1 };
        }

        let mut blk_col_ptr: Vec<I> = Vec::with_capacity(nblk_cols + 1);
        let mut blk_row_idx: Vec<I> = Vec::with_capacity(nblocks);
        let mut val_ptr: Vec<I> = Vec::with_capacity(nblocks + 1);
        blk_col_ptr.push(I::truncate(0));
        val_ptr.push(I::truncate(0));
        /// A range's cells, the value it is at, and its slices of the three
        /// arrays.
        struct Part<'a, I> {
            cells: &'a [u64],
            at: usize,
            starts: &'a mut [core::mem::MaybeUninit<I>],
            rows: &'a mut [core::mem::MaybeUninit<I>],
            ends: &'a mut [core::mem::MaybeUninit<I>],
        }
        let (starts, tail) = blk_col_ptr.spare_capacity_mut()[..nblk_cols].split_at_mut(col_cuts[parts] - 1);
        let mut tasks: Vec<Part<'_, I>> = crate::cut_slices(starts, &col_cuts)
            .into_iter()
            .zip(crate::cut_slices(&mut blk_row_idx.spare_capacity_mut()[..nblocks], &cuts))
            .zip(crate::cut_slices(&mut val_ptr.spare_capacity_mut()[..nblocks], &cuts))
            .enumerate()
            .map(|(p, ((starts, rows), ends))| Part { cells: &cells[cuts[p]..cuts[p + 1]], at: first[p], starts, rows, ends })
            .collect();
        crate::pool::run_over(&mut tasks, |p, t| {
            let mut col = 0;
            for (k, &cell) in t.cells.iter().enumerate() {
                let upto = (cell >> 32) as usize + 1 - col_cuts[p];
                while col < upto {
                    t.starts[col].write(I::truncate(cuts[p] + k));
                    col += 1;
                }
                t.rows[k].write(I::truncate(cell as u32 as usize));
                t.at += values(cell);
                t.ends[k].write(I::truncate(t.at));
            }
            debug_assert_eq!(col, t.starts.len());
        });
        // `I::truncate` wraps silently, so the one count everything else is
        // derived from is checked here: every offset the structure and the
        // Schur analysis keep is bounded by it.
        let val_total = tasks[parts - 1].at;
        assert!(
            val_total <= I::MAX.zx(),
            "matrix holds {} values; the index type addresses at most {}",
            val_total,
            I::MAX.zx(),
        );
        drop(tasks);
        for s in tail {
            s.write(I::truncate(nblocks));
        }
        // the tasks and the tail wrote every one of them
        unsafe {
            blk_col_ptr.set_len(nblk_cols + 1);
            blk_row_idx.set_len(nblocks);
            val_ptr.set_len(nblocks + 1);
        }

        Self::new_built(
            row_part, col_part, blk_col_ptr, blk_row_idx, val_ptr,
        )
    }

    /// row partition: block-row `r` spans scalar rows
    /// `row_part()[r]..row_part()[r + 1]`
    #[inline]
    pub fn row_part(&self) -> &[I] {
        &self.row_part
    }

    /// column partition: block-column `j` spans scalar columns
    /// `col_part()[j]..col_part()[j + 1]`
    #[inline]
    pub fn col_part(&self) -> &[I] {
        &self.col_part
    }

    /// scalar nonzeros of the tile expansion's upper triangle: the stored
    /// slots minus the strictly-lower half of each stored diagonal block.
    /// Diagonal tiles are stored square, so [`Self::val_count`] (and the
    /// [`Self::csc_pattern`] length) overcount the triangle by exactly
    /// those halves.
    pub fn scalar_upper_nnz(&self) -> usize {
        let mut extra = 0usize;
        for j in 0..self.nblk_cols() {
            if self.col_range(j).any(|b| self.blk_row(b) == j) {
                let w = self.col_span(j).len();
                extra += w * (w - 1) / 2;
            }
        }
        self.val_count() - extra
    }

    /// scalar-CSC pattern of the tile expansion (the structure half of
    /// [`SparseBlockColMat::to_csc`]): `(col_ptr, row_idx)`, rows
    /// sorted within each column. blocks are sorted by block-row and
    /// their scalar rows are contiguous, so sortedness comes free.
    /// pair with [`SparseBlockColMat::csc_vals_into`] to refill values
    /// each iteration without rebuilding the pattern.
    pub fn csc_pattern(&self) -> (Vec<I>, Vec<I>) {
        let mut col_ptr = Vec::with_capacity(self.ncols() + 1);
        let mut row_idx = Vec::with_capacity(self.val_count());
        col_ptr.push(I::truncate(0));
        for j in 0..self.nblk_cols() {
            for _ in 0..self.col_span(j).len() {
                for b in self.col_range(j) {
                    for i in self.row_span(self.blk_row(b)) {
                        row_idx.push(I::truncate(i));
                    }
                }
                col_ptr.push(I::truncate(row_idx.len()));
            }
        }
        (col_ptr, row_idx)
    }

    /// partition and pattern arrays: `(row_part, col_part, blk_col_ptr,
    /// blk_row_idx, val_ptr)`
    #[inline]
    pub fn parts(&self) -> (&[I], &[I], &[I], &[I], &[I]) {
        (
            &self.row_part,
            &self.col_part,
            &self.blk_col_ptr,
            &self.blk_row_idx,
            &self.val_ptr,
        )
    }
}

impl<I: Index, T> SparseBlockColMat<I, T> {
    /// wraps a value buffer (length [`val_count`](SymbolicSparseBlockColMat::val_count))
    /// around a symbolic structure
    ///
    /// # Panics
    ///
    /// When `vals` is not `val_count` long.
    #[track_caller]
    pub fn new(symbolic: SymbolicSparseBlockColMat<I>, vals: Vec<T>) -> Self {
        assert!(vals.len() == symbolic.val_count());
        Self { symbolic, vals }
    }

    /// the symbolic structure
    #[inline]
    pub fn symbolic(&self) -> &SymbolicSparseBlockColMat<I> {
        &self.symbolic
    }
    /// the raw value buffer
    #[inline]
    pub fn vals(&self) -> &[T] {
        &self.vals
    }
    /// the raw value buffer, mutable (numeric refill between solves)
    #[inline]
    pub fn vals_mut(&mut self) -> &mut [T] {
        &mut self.vals
    }

    /// stored block `b` as a dense column-major view. O(1).
    #[inline]
    pub fn block(&self, b: usize) -> MatRef<'_, T> {
        let (nrows, ncols) = self.symbolic.block_dims(b);
        MatRef::from_column_major_slice(
            &self.vals[self.symbolic.val_range(b)],
            nrows,
            ncols,
        )
    }

    /// stored block `b` as a mutable dense column-major view. O(1).
    #[inline]
    pub fn block_mut(&mut self, b: usize) -> MatMut<'_, T> {
        let (nrows, ncols) = self.symbolic.block_dims(b);
        let range = self.symbolic.val_range(b);
        MatMut::from_column_major_slice_mut(
            &mut self.vals[range],
            nrows,
            ncols,
        )
    }

    /// iterates block-column `j`'s stored blocks as
    /// `(block_index, block_row, tile)`
    pub fn col_blocks(
        &self,
        j: usize,
    ) -> impl Iterator<Item = (usize, usize, MatRef<'_, T>)> {
        self.symbolic
            .col_range(j)
            .map(move |b| (b, self.symbolic.blk_row(b), self.block(b)))
    }

    /// tile at (block-row `r`, block-column `j`), if stored.
    /// O(log of the column's block count).
    pub fn get_block(&self, r: usize, j: usize) -> Option<MatRef<'_, T>> {
        let range = self.symbolic.col_range(j);
        let idx = &self.symbolic.blk_row_idx[range.clone()];
        idx.binary_search_by_key(&r, |i| i.zx())
            .ok()
            .map(|k| self.block(range.start + k))
    }
}

impl<I: Index, T: ComplexField> SparseBlockColMat<I, T> {
    /// a zero-filled matrix over the given structure (the target of an
    /// indexed scatter fill)
    pub fn zeroed(symbolic: SymbolicSparseBlockColMat<I>) -> Self {
        let n = symbolic.val_count();
        Self::new(symbolic, vec![zero::<T>(); n])
    }


    /// expands to a scalar CSC matrix with the same values (rows sorted
    /// within each column; only stored tiles contribute entries)
    pub fn to_csc(&self) -> SparseColMat<I, T> {
        let sym = &self.symbolic;
        let (col_ptr, row_idx) = sym.csc_pattern();
        let mut vals = vec![zero::<T>(); sym.val_count()];
        self.csc_vals_into(&mut vals);
        SparseColMat::new(
            SymbolicSparseColMat::new_checked(
                sym.nrows(), sym.ncols(), col_ptr, None, row_idx,
            ),
            vals,
        )
    }

    /// refills a scalar-CSC value buffer laid out exactly as
    /// [`to_csc`](Self::to_csc) produces (`out.len()` must equal
    /// [`val_count`](SymbolicSparseBlockColMat::val_count)). the
    /// per-iteration companion to a one-time `to_csc`: the pattern is
    /// fixed, so later iterations only need the values re-gathered.
    ///
    /// # Panics
    ///
    /// When `out` is not `val_count` long.
    pub fn csc_vals_into(&self, out: &mut [T]) {
        let sym = &self.symbolic;
        assert_eq!(out.len(), sym.val_count());
        let mut k = 0;
        for j in 0..sym.nblk_cols() {
            let col_width = sym.col_span(j).len();
            for local_col in 0..col_width {
                for b in sym.col_range(j) {
                    let rows = sym.row_span(sym.blk_row(b)).len();
                    let payload = &self.vals[sym.val_range(b)];
                    let col_slice = &payload[local_col * rows..][..rows];
                    out[k..k + rows].clone_from_slice(col_slice);
                    k += rows;
                }
            }
        }
    }

    /// expands to a dense matrix (missing tiles stay zero). literal
    /// expansion of the storage: upper-only symmetric storage is NOT
    /// mirrored -- callers mirror themselves if they need the full
    /// matrix.
    pub fn to_dense(&self) -> Mat<T> {
        let sym = &self.symbolic;
        let mut out = Mat::<T>::zeros(sym.nrows(), sym.ncols());
        for j in 0..sym.nblk_cols() {
            let cols = sym.col_span(j);
            for b in sym.col_range(j) {
                let rows = sym.row_span(sym.blk_row(b));
                let blk = self.block(b);
                for (jj, cj) in cols.clone().enumerate() {
                    for (ii, ri) in rows.clone().enumerate() {
                        out[(ri, cj)] = blk[(ii, jj)].clone();
                    }
                }
            }
        }
        out
    }

    /// gathers a scalar CSC matrix into block form under the given
    /// partitions. a tile is stored iff any scalar entry falls inside
    /// it; unset scalars within a stored tile are zero.
    ///
    /// # Panics
    ///
    /// When a partition does not end at the matrix's dimension.
    #[track_caller]
    pub fn from_csc(
        csc: SparseColMatRef<'_, I, T>,
        row_part: Vec<I>,
        col_part: Vec<I>,
    ) -> Self {
        let nrows = csc.nrows();
        let ncols = csc.ncols();
        assert!(row_part[row_part.len() - 1].zx() == nrows);
        assert!(col_part[col_part.len() - 1].zx() == ncols);
        let nblk_rows = row_part.len() - 1;
        let nblk_cols = col_part.len() - 1;

        // scalar index -> block index maps (both directions cheap;
        // build once, O(n))
        let row_of = |part: &[I], nblk: usize| {
            let mut of = vec![0usize; part[nblk].zx()];
            for r in 0..nblk {
                for i in part[r].zx()..part[r + 1].zx() {
                    of[i] = r;
                }
            }
            of
        };
        let blk_row_of = row_of(&row_part, nblk_rows);

        // pass 1: which tiles exist in each block-column
        let mut blk_col_ptr = Vec::with_capacity(nblk_cols + 1);
        let mut blk_row_idx = Vec::new();
        let mut val_ptr = Vec::new();
        let mut seen = vec![usize::MAX; nblk_rows];
        blk_col_ptr.push(I::truncate(0));
        val_ptr.push(I::truncate(0));
        let mut val_total = 0usize;
        for jb in 0..nblk_cols {
            let begin = blk_row_idx.len();
            for j in col_part[jb].zx()..col_part[jb + 1].zx() {
                for i in csc.row_idx_of_col(j) {
                    let rb = blk_row_of[i];
                    if seen[rb] != jb {
                        seen[rb] = jb;
                        blk_row_idx.push(I::truncate(rb));
                    }
                }
            }
            blk_row_idx[begin..].sort_unstable_by_key(|i: &I| i.zx());
            let col_width = col_part[jb + 1].zx() - col_part[jb].zx();
            for k in begin..blk_row_idx.len() {
                let rb = blk_row_idx[k].zx();
                let row_width = row_part[rb + 1].zx() - row_part[rb].zx();
                val_total += row_width * col_width;
                val_ptr.push(I::truncate(val_total));
            }
            blk_col_ptr.push(I::truncate(blk_row_idx.len()));
        }

        let symbolic = SymbolicSparseBlockColMat::new_checked(
            row_part,
            col_part,
            blk_col_ptr,
            blk_row_idx,
            val_ptr,
        );

        // pass 2: scatter values into zero-filled payloads
        let mut this = SparseBlockColMat::new(
            symbolic,
            vec![zero::<T>(); val_total],
        );
        for jb in 0..this.symbolic.nblk_cols() {
            let col_start = this.symbolic.col_span(jb).start;
            for j in this.symbolic.col_span(jb) {
                for (i, v) in
                    iter::zip(csc.row_idx_of_col(j), csc.val_of_col(j))
                {
                    let rb = blk_row_of[i];
                    let range = this.symbolic.col_range(jb);
                    let idx = &this.symbolic.blk_row_idx[range.clone()];
                    let k = idx
                        .binary_search_by_key(&rb, |x| x.zx())
                        .unwrap();
                    let b = range.start + k;
                    let rows = this.symbolic.row_span(rb);
                    let row_width = rows.len();
                    let local_row = i - rows.start;
                    let local_col = j - col_start;
                    let at = this.symbolic.val_range(b).start
                        + local_col * row_width
                        + local_row;
                    this.vals[at] = v.clone();
                }
            }
        }
        this
    }
}

/// One off-diagonal tile applied both ways: `y_rows += A x_cols` and
/// `y_cols += A^T x_rows`, in a single pass so the tile is read once.
///
/// The row width is a const parameter AND the row-spanning slices arrive as
/// arrays. Both matter: a constant trip count over a runtime-length slice
/// still bounds-checks every element, because nothing tells the compiler the
/// slice is `NR` long. Converting once per tile moves that check out of the
/// inner loop, which is the whole point of specializing.
///
/// The arithmetic runs in `A`, the vectors' scalar: the matrix's `T`
/// itself, or a wider one its entries are converted to as they are read
/// ([`WidenTo`]), which costs no extra pass over the matrix.
#[inline(always)]
fn tile_both_ways<T, A, const NR: usize>(
    payload: &[T],
    xr: &[A; NR],
    yr: &mut [A; NR],
    xc: &[A],
    yc: &mut [A],
    ncols: usize,
) where
    T: WidenTo<A>,
    A: ComplexField + Copy + core::ops::Add<Output = A> + core::ops::Mul<Output = A>,
{
    for lc in 0..ncols {
        let xcj = xc[lc];
        let col: &[T; NR] = payload[lc * NR..lc * NR + NR].try_into().unwrap();
        let mut acc = zero::<A>();
        for lr in 0..NR {
            let a = col[lr].widen();
            yr[lr] = yr[lr] + a * xcj;
            acc = acc + a * xr[lr];
        }
        yc[lc] = yc[lc] + acc;
    }
}

/// [`tile_both_ways`] for a width with no specialization.
#[inline]
fn tile_both_ways_dyn<T, A>(
    payload: &[T],
    xr: &[A],
    yr: &mut [A],
    xc: &[A],
    yc: &mut [A],
    ncols: usize,
    nr: usize,
) where
    T: WidenTo<A>,
    A: ComplexField + Copy + core::ops::Add<Output = A> + core::ops::Mul<Output = A>,
{
    for lc in 0..ncols {
        let xcj = xc[lc];
        let col = &payload[lc * nr..lc * nr + nr];
        let mut acc = zero::<A>();
        for lr in 0..nr {
            let a = col[lr].widen();
            yr[lr] = yr[lr] + a * xcj;
            acc = acc + a * xr[lr];
        }
        yc[lc] = yc[lc] + acc;
    }
}

/// A scalar a matrix entry can be read as: itself, or a wider type. The
/// symmetric products take their vectors in the wider scalar and convert
/// each entry as they read it, so an `f32` matrix times an `f64` vector
/// accumulates in `f64` -- what the refinement of an `f32` system needs
/// for a residual accurate beyond `f32`.
pub trait WidenTo<A>: Copy {
    fn widen(self) -> A;
}

impl<T: Copy> WidenTo<T> for T {
    #[inline(always)]
    fn widen(self) -> T {
        self
    }
}

impl WidenTo<f64> for f32 {
    #[inline(always)]
    fn widen(self) -> f64 {
        self as f64
    }
}

impl<I: Index, T> SparseBlockColMat<I, T>
where
    T: ComplexField + Copy + core::ops::Add<Output = T> + core::ops::Mul<Output = T>,
{
    /// `y = A * x` for a symmetric matrix held as the upper block triangle.
    ///
    /// Each stored off-diagonal tile is applied twice, once as itself and
    /// once transposed, since its mirror is not stored. A DIAGONAL tile is
    /// read as its upper scalar triangle only, and mirrored the same way:
    /// producers fill the upper triangle (the scalar CSC this expands to
    /// goes to faer as `Side::Upper`), so the strictly-lower half of a
    /// diagonal tile is the zero it was allocated with, not the transpose.
    /// Reading the whole tile there would silently drop half of every
    /// diagonal block's contribution.
    ///
    /// Requires the symmetric convention: square, with equal row and column
    /// partitions. `y` is overwritten, not accumulated into.
    ///
    /// # Panics
    ///
    /// When `x` is not `ncols` long or `y` not `nrows` long.
    pub fn mul_symmetric_upper(&self, x: &[T], y: &mut [T]) {
        let sym = &self.symbolic;
        assert_eq!(x.len(), sym.ncols(), "x length must match the column count");
        assert_eq!(y.len(), sym.nrows(), "y length must match the row count");
        debug_assert_eq!(sym.row_part(), sym.col_part(), "not a symmetric partition");
        for v in y.iter_mut() {
            *v = zero();
        }
        self.mul_symmetric_upper_cols(0..sym.nblk_cols(), x, y);
    }

    /// [`mul_symmetric_upper`](Self::mul_symmetric_upper) on `threads`
    /// threads of [`crate::pool`]: the block columns go in runs of about
    /// equal value count, one per thread, each accumulated into a copy of
    /// `y` of its own (`scratch`, grown to `(threads - 1) * nrows`), and
    /// the copies are summed into `y`, the rows split between the threads.
    /// No two threads write one entry. 0 and 1 are the sequential product;
    /// the result matches it to rounding.
    ///
    /// The arithmetic runs in `A`, the vectors' scalar: `T` itself, or a
    /// wider one the entries are converted to as they are read
    /// ([`WidenTo`]); an `f32` matrix times `f64` vectors accumulates in
    /// `f64`.
    ///
    /// # Panics
    ///
    /// As [`mul_symmetric_upper`](Self::mul_symmetric_upper).
    pub fn mul_symmetric_upper_threaded<A>(
        &self,
        x: &[A],
        y: &mut [A],
        threads: usize,
        scratch: &mut Vec<A>,
    ) where
        T: WidenTo<A> + Sync,
        A: ComplexField + Copy + core::ops::Add<Output = A> + core::ops::Mul<Output = A> + Send + Sync,
    {
        let sym = &self.symbolic;
        let nt = threads.max(1).min(sym.nblk_cols());
        if nt <= 1 {
            assert_eq!(x.len(), sym.ncols(), "x length must match the column count");
            assert_eq!(y.len(), sym.nrows(), "y length must match the row count");
            for v in y.iter_mut() {
                *v = zero();
            }
            return self.mul_symmetric_upper_cols(0..sym.nblk_cols(), x, y);
        }
        assert_eq!(x.len(), sym.ncols(), "x length must match the column count");
        assert_eq!(y.len(), sym.nrows(), "y length must match the row count");
        debug_assert_eq!(sym.row_part(), sym.col_part(), "not a symmetric partition");
        let n = y.len();
        // Runs of block columns of about equal value count. A run may be
        // empty when a few columns hold most of the values.
        let total = sym.val_count();
        let mut bounds = vec![0usize];
        let mut seen = 0usize;
        for j in 0..sym.nblk_cols() {
            let r = sym.col_range(j);
            if !r.is_empty() {
                seen += sym.val_range(r.end - 1).end - sym.val_range(r.start).start;
            }
            if bounds.len() < nt && seen * nt >= total * bounds.len() {
                bounds.push(j + 1);
            }
        }
        bounds.resize(nt + 1, sym.nblk_cols());
        bounds[nt] = sym.nblk_cols();

        scratch.resize((nt - 1) * n, zero());
        let yp = crate::pool::SharedMut(y.as_mut_ptr());
        let sp = crate::pool::SharedMut(scratch.as_mut_ptr());
        crate::pool::run(nt, &|t| {
            // SAFETY: run 0 owns y, run t > 0 its own copy in scratch; no two
            // runs share one, and the call does not return before every run
            // has finished.
            let out = unsafe {
                if t == 0 {
                    core::slice::from_raw_parts_mut(yp.ptr(), n)
                } else {
                    core::slice::from_raw_parts_mut(sp.ptr().add((t - 1) * n), n)
                }
            };
            for v in out.iter_mut() {
                *v = zero();
            }
            self.mul_symmetric_upper_cols(bounds[t]..bounds[t + 1], x, out);
        });
        let copies: &[A] = scratch;
        crate::pool::run(nt, &|t| {
            let (r0, r1) = (n * t / nt, n * (t + 1) / nt);
            // SAFETY: rows r0..r1 of y, disjoint between the runs; the copies
            // are only read.
            let out = unsafe { core::slice::from_raw_parts_mut(yp.ptr().add(r0), r1 - r0) };
            for p in 0..nt - 1 {
                for (o, v) in out.iter_mut().zip(&copies[p * n + r0..p * n + r1]) {
                    *o = *o + *v;
                }
            }
        });
    }

    /// The product of block columns `cols`, accumulated into `y`, in the
    /// vectors' scalar `A`.
    fn mul_symmetric_upper_cols<A>(&self, cols: core::ops::Range<usize>, x: &[A], y: &mut [A])
    where
        T: WidenTo<A>,
        A: ComplexField + Copy + core::ops::Add<Output = A> + core::ops::Mul<Output = A>,
    {
        let sym = &self.symbolic;
        for j in cols {
            let cols = sym.col_span(j);
            for b in sym.col_range(j) {
                let r = sym.blk_row(b);
                let rows = sym.row_span(r);
                let nr = rows.len();
                let payload = &self.vals[sym.val_range(b)];
                if r == j {
                    for (lc, cj) in cols.clone().enumerate() {
                        for lr in 0..=lc {
                            let a = payload[lc * nr + lr].widen();
                            let ri = rows.start + lr;
                            y[ri] = y[ri] + a * x[cj];
                            if lr != lc {
                                y[cj] = y[cj] + a * x[ri];
                            }
                        }
                    }
                } else {
                    // Both directions in one pass over the tile. The column's
                    // x entry is loop-invariant and its y entry is a pure
                    // reduction, so both stay in registers and the inner loop
                    // is a straight walk of three contiguous slices -- which
                    // is what lets it vectorize and drops the bounds checks
                    // an indexed form pays twice per element.
                    //
                    // r < j for a stored tile, so the row span ends at or
                    // before the column span starts and the two output slices
                    // can be split apart.
                    let ncols = cols.len();
                    let (head, tail) = y.split_at_mut(cols.start);
                    let yr = &mut head[rows.clone()];
                    let yc = &mut tail[..ncols];
                    let xr = &x[rows.clone()];
                    let xc = &x[cols.clone()];
                    macro_rules! fixed {
                        ($w:expr) => {
                            tile_both_ways::<T, A, $w>(
                                payload,
                                xr.try_into().unwrap(),
                                (&mut yr[..]).try_into().unwrap(),
                                xc,
                                yc,
                                ncols,
                            )
                        };
                    }
                    match nr {
                        3 => fixed!(3),
                        6 => fixed!(6),
                        9 => fixed!(9),
                        _ => tile_both_ways_dyn(payload, xr, yr, xc, yc, ncols, nr),
                    }
                }
            }
        }
    }
}

/// Memoized scalar-coordinate -> value-buffer position resolver over a
/// built structure: one block lookup per RUN of same-cell coordinates
/// (contributions arrive block-object by block-object), arithmetic only
/// inside a run. The consumer for building indexed position maps
/// without a COO pass. A clone shares the scalar-to-block tables and has a
/// memo of its own, for resolving on several threads.
#[derive(Clone)]
pub struct PositionResolver<'a, I: Index> {
    sym: &'a SymbolicSparseBlockColMat<I>,
    blk_row_of: std::sync::Arc<[u32]>,
    blk_col_of: std::sync::Arc<[u32]>,
    last_key: u64,
    base: usize,
    row_w: usize,
    row_start: usize,
    col_start: usize,
    /// The stored block of the last lookup.
    block: usize,
}

impl<'a, I: Index> PositionResolver<'a, I> {
    pub fn new(sym: &'a SymbolicSparseBlockColMat<I>) -> Self {
        let of = |part: &[I]| -> std::sync::Arc<[u32]> {
            let nblk = part.len() - 1;
            let mut of = vec![0u32; part[nblk].zx()];
            for b in 0..nblk {
                for i in part[b].zx()..part[b + 1].zx() {
                    of[i] = b as u32;
                }
            }
            of.into()
        };
        let (row_part, col_part, _, _, _) = sym.parts();
        // one table for both when the partitions are the same (a Hessian's)
        let blk_row_of = of(row_part);
        let blk_col_of = if row_part == col_part { blk_row_of.clone() } else { of(col_part) };
        Self {
            blk_row_of,
            blk_col_of,
            sym,
            last_key: u64::MAX,
            base: 0,
            row_w: 0,
            row_start: 0,
            col_start: 0,
            block: 0,
        }
    }

    /// The structure it resolves against.
    pub fn symbolic(&self) -> &'a SymbolicSparseBlockColMat<I> {
        self.sym
    }

    /// Position of scalar (i, j) in the value buffer. Panics if the
    /// coordinate's cell is not part of the structure.
    #[inline]
    pub fn resolve(&mut self, i: usize, j: usize) -> usize {
        let bc = self.blk_col_of[j] as usize;
        let br = self.blk_row_of[i] as usize;
        let key = ((bc as u64) << 32) | br as u64;
        if key != self.last_key {
            self.last_key = key;
            let range = self.sym.col_range(bc);
            let idx = &self.sym.parts().3[range.clone()];
            let k = idx
                .binary_search_by_key(&br, |x| x.zx())
                .expect("coordinate outside the built block structure");
            let b = range.start + k;
            self.block = b;
            self.base = self.sym.val_range(b).start;
            self.row_w = self.sym.row_span(br).len();
            self.row_start = self.sym.row_span(br).start;
            self.col_start = self.sym.col_span(bc).start;
        }
        self.base + (j - self.col_start) * self.row_w + (i - self.row_start)
    }

    /// Position of scalar (i, j), the column stride of its tile and the
    /// first position of the stored block holding it: a caller holding
    /// the tile origin derives every other position in the tile as
    /// `origin + (c - col_start) * stride + (r - row_start)`, and every
    /// stored block is one range of the buffer.
    #[inline]
    pub fn resolve_tile(&mut self, i: usize, j: usize) -> (usize, usize, usize) {
        let pos = self.resolve(i, j);
        (pos, self.row_w, self.base)
    }

    /// Position of scalar (i, j), the column stride of its tile and the
    /// stored block holding it (its index, as [`val_range`] and
    /// [`block_dims`] take it).
    ///
    /// [`val_range`]: SymbolicSparseBlockColMat::val_range
    /// [`block_dims`]: SymbolicSparseBlockColMat::block_dims
    #[inline]
    pub fn resolve_tile_block(&mut self, i: usize, j: usize) -> (usize, usize, usize) {
        let pos = self.resolve(i, j);
        (pos, self.row_w, self.block)
    }
}

/// Coordinates a thread of [`SymbolicSparseBlockColMat::covering_threaded`]
/// takes at least.
pub const COVER_MIN: usize = 64 * 1024;

/// The scalar-to-block lookup tables of the two partitions: per scalar row
/// its block row, per scalar column its block column; one table for both
/// when the partitions are the same (a Hessian's).
struct BlockTables {
    row: Vec<u32>,
    col: Option<Vec<u32>>,
}

impl BlockTables {
    fn row(&self) -> &[u32] {
        &self.row
    }
    fn col(&self) -> &[u32] {
        self.col.as_deref().unwrap_or(&self.row)
    }
}

/// [`BlockTables`] of the partitions `row_part` and `col_part`, on up to
/// `threads` threads, each taking at least [`CELLS_MIN`] blocks.
fn block_tables<I: Index>(row_part: &[I], col_part: &[I], threads: usize) -> BlockTables {
    // the partitions are the caller's; the rest is built to hold
    // new_checked's rules
    monotone_from_zero(row_part);
    let same = row_part == col_part;
    if !same {
        monotone_from_zero(col_part);
    }
    let of = |part: &[I]| {
        let nblk = part.len() - 1;
        let parts = cell_parts(nblk, threads);
        let step = nblk.div_ceil(parts);
        let blocks = |p: usize| (p * step).min(nblk)..((p + 1) * step).min(nblk);
        let cuts: Vec<usize> = (0..=parts).map(|p| part[(p * step).min(nblk)].zx()).collect();
        let n = cuts[parts];
        let mut of: Vec<u32> = Vec::with_capacity(n);
        let mut tasks = crate::cut_slices(&mut of.spare_capacity_mut()[..n], &cuts);
        crate::pool::run_over(&mut tasks, |p, of| {
            for b in blocks(p) {
                for s in &mut of[part[b].zx() - cuts[p]..part[b + 1].zx() - cuts[p]] {
                    s.write(b as u32);
                }
            }
        });
        // the partition's blocks cover 0..n
        unsafe { of.set_len(n) };
        of
    };
    BlockTables { row: of(row_part), col: (!same).then(|| of(col_part)) }
}

/// Block cells (and blocks of a partition) a thread takes at least when
/// a structure is built.
const CELLS_MIN: usize = 64 * 1024;

/// The ranges `n` cells are cut into on up to `threads` threads.
pub(crate) fn cell_parts(n: usize, threads: usize) -> usize {
    threads.min(n / CELLS_MIN).max(1)
}

/// `Vec::dedup` of the sorted `keys` by `parts` ranges, a thread each. A
/// key belongs to the range its first copy is in.
fn dedup_sorted(mut keys: Vec<u64>, parts: usize) -> Vec<u64> {
    if parts == 1 {
        keys.dedup();
        return keys;
    }
    let step = keys.len().div_ceil(parts);
    let cut = |p: usize| (p * step).min(keys.len());
    // the range's keys, and the key before it
    let range = |p: usize| (&keys[cut(p)..cut(p + 1)], cut(p).checked_sub(1).map(|k| keys[k]));
    let mut counts = vec![0usize; parts];
    crate::pool::run_over(&mut counts, |p, n| {
        let (keys, mut last) = range(p);
        for &k in keys {
            *n += (last != Some(k)) as usize;
            last = Some(k);
        }
    });
    let mut cuts = vec![0usize; parts + 1];
    for p in 0..parts {
        cuts[p + 1] = cuts[p] + counts[p];
    }
    let total = cuts[parts];
    if total == keys.len() {
        return keys;
    }
    let mut unique: Vec<u64> = Vec::with_capacity(total);
    let mut tasks = crate::cut_slices(&mut unique.spare_capacity_mut()[..total], &cuts);
    crate::pool::run_over(&mut tasks, |p, out| {
        let (keys, mut last) = range(p);
        let mut at = 0;
        for &k in keys {
            if last != Some(k) {
                out[at].write(k);
                at += 1;
                last = Some(k);
            }
        }
        assert_eq!(at, out.len());
    });
    // the tasks wrote every one of the first `total` keys
    unsafe { unique.set_len(total) };
    unique
}

/// The cells the coordinates `range` touch, as (block column, block row)
/// keys packed for one sort: sorted and unique they are the blocks in
/// storage order (columns ascending, rows ascending within a column).
/// Contributions arrive block object by block object, so consecutive
/// coordinates usually share a cell: run-compressing here shrinks the keys
/// from one per scalar to about one per contributing block object.
fn cell_keys(range: core::ops::Range<usize>, coord: &impl Fn(usize) -> (usize, usize), tables: &BlockTables) -> Vec<u64> {
    let (blk_row_of, blk_col_of) = (tables.row(), tables.col());
    let mut cells: Vec<u64> = Vec::with_capacity(1024);
    let mut last = u64::MAX;
    for k in range {
        let (i, j) = coord(k);
        let c = ((blk_col_of[j] as u64) << 32) | blk_row_of[i] as u64;
        if c != last {
            cells.push(c);
            last = c;
        }
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `covering` builds a structure `new_checked` accepts, from coordinates
    /// in no order with repeats, in a build that skips the checks.
    #[test]
    fn covering_builds_what_new_checked_accepts() {
        let part: Vec<usize> = (0..=60).map(|b| 2 * b + b / 4).collect();
        let n = part[60];
        let mut x = 99u64;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        let coords: Vec<(usize, usize)> = (0..2000).map(|_| (next(), next())).collect();
        let s = SymbolicSparseBlockColMat::covering(part.clone(), part, coords.len(), |k| coords[k]);
        assert!(s.nblocks() > 500, "blocks: {}", s.nblocks());
        let checked = SymbolicSparseBlockColMat::new_checked(s.row_part.clone(), s.col_part.clone(), s.blk_col_ptr.clone(), s.blk_row_idx.clone(), s.val_ptr.clone());
        assert_eq!(checked.nblocks(), s.nblocks());
    }

    /// On threads `covering` builds the structure it builds on one: the
    /// coordinates in runs of one cell, in no order, with repeats, cut
    /// into ranges whose runs straddle the cuts.
    #[test]
    fn covering_on_threads_is_covering_on_one() {
        let part: Vec<usize> = (0..=3000).map(|b| 2 * b + b / 4).collect();
        let n = part[3000];
        let mut x = 7u64;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        // runs of three coordinates in one scalar cell
        let coords: Vec<(usize, usize)> = (0..(5 * COVER_MIN / 3)).flat_map(|_| {
            let c = (next(), next());
            [c, c, c]
        }).collect();
        let one = SymbolicSparseBlockColMat::covering(part.clone(), part.clone(), coords.len(), |k| coords[k]);
        for threads in [2, 3, 8] {
            let many = SymbolicSparseBlockColMat::covering_threaded(part.clone(), part.clone(), coords.len(), |k| coords[k], threads);
            let parts = |s: &SymbolicSparseBlockColMat<usize>| (s.row_part.clone(), s.col_part.clone(), s.blk_col_ptr.clone(), s.blk_row_idx.clone(), s.val_ptr.clone());
            assert_eq!(parts(&many), parts(&one), "{threads} threads");
        }
    }

    /// By ranges of cells the structure is the one built in one range:
    /// columns without a cell at the start, at the ranges' cuts and at the
    /// end, blocks of no width (which have no cell), and more ranges than
    /// cells.
    #[test]
    fn a_structure_built_by_ranges_of_cells_is_the_one_built_in_one() {
        let part = |n: usize, w: usize| (0..=n).scan(0, |at, b| Some(core::mem::replace(at, *at + (b * 7 + w) % 4))).collect::<Vec<usize>>();
        let (rows, cols) = (part(40, 1), part(90, 2));
        let wide = |part: &[usize], b: u64| part[b as usize + 1] > part[b as usize];
        let mut cells: Vec<u64> = Vec::new();
        for c in (3..80u64).filter(|&c| wide(&cols, c) && !(30..44).contains(&c)) {
            cells.extend((0..40u64).filter(|&r| wide(&rows, r) && (r * 3 + c) % 7 == 0).map(|r| c << 32 | r));
        }
        assert!(cells.len() > 200, "cells: {}", cells.len());
        for n in [0, 1, 2, 7, cells.len()] {
            let of = |parts: usize| {
                let s = SymbolicSparseBlockColMat::from_sorted_keys_in(rows.clone(), cols.clone(), &cells[..n], parts);
                (s.blk_col_ptr.clone(), s.blk_row_idx.clone(), s.val_ptr.clone())
            };
            let (starts, blk_rows, ends) = of(1);
            assert_eq!((starts.len(), blk_rows.len(), ends.len()), (91, n, n + 1));
            for (k, &cell) in cells[..n].iter().enumerate() {
                let (c, r) = ((cell >> 32) as usize, cell as u32 as usize);
                assert!((starts[c]..starts[c + 1]).contains(&k) && blk_rows[k] == r);
                assert_eq!(ends[k + 1] - ends[k], (rows[r + 1] - rows[r]) * (cols[c + 1] - cols[c]));
            }
            for parts in [2, 3, 8, 64] {
                assert_eq!(of(parts), (starts.clone(), blk_rows.clone(), ends.clone()), "{n} cells, {parts} ranges");
            }
        }
    }

    /// On threads the scalar-to-block tables are the ones built on one,
    /// blocks of no width included.
    #[test]
    fn block_tables_on_threads_are_the_ones_on_one() {
        let n = 3 * CELLS_MIN + 5;
        let part = |w: usize| (0..=n).scan(0, |at, b| Some(core::mem::replace(at, *at + (b + w) % 3))).collect::<Vec<usize>>();
        let (rows, cols) = (part(0), part(1));
        for (rows, cols) in [(&rows, &rows), (&rows, &cols)] {
            let one = block_tables(rows, cols, 1);
            assert_eq!(one.row().len(), rows[n]);
            assert!((0..n).all(|b| one.row()[rows[b]..rows[b + 1]].iter().all(|&x| x == b as u32)));
            assert!((0..n).all(|b| one.col()[cols[b]..cols[b + 1]].iter().all(|&x| x == b as u32)));
            for threads in [2, 3] {
                let many = block_tables(rows, cols, threads);
                assert!(many.row() == one.row() && many.col() == one.col(), "{threads} threads");
            }
        }
    }

    /// The total number of values is checked by ranges as in one.
    #[test]
    fn a_structure_of_more_values_than_the_index_addresses_is_refused() {
        let part: Vec<u32> = vec![0, 1 << 16, 1 << 17];
        for parts in [1, 2] {
            let refused = std::panic::catch_unwind(|| SymbolicSparseBlockColMat::from_sorted_keys_in(part.clone(), part.clone(), &[0, 1 << 32], parts));
            let why = *refused.err().expect("2^33 values").downcast::<String>().unwrap();
            assert!(why.contains("matrix holds 8589934592 values"), "{why}");
        }
    }

    /// By ranges the unique keys are `Vec::dedup`'s: runs over the ranges'
    /// cuts, one key alone, none repeated, fewer keys than ranges.
    #[test]
    fn keys_are_unique_by_ranges_as_in_one() {
        for keys in [vec![], vec![5], vec![7; 100], (0..100).collect(), (0..1000).map(|k| k / 9).collect(), (0..1000u64).map(|k| k.isqrt()).collect::<Vec<u64>>()] {
            let mut want = keys.clone();
            want.dedup();
            for parts in [1, 2, 3, 8, 64] {
                assert_eq!(dedup_sorted(keys.clone(), parts), want, "{} keys, {parts} ranges", keys.len());
            }
        }
    }

    /// `covering` refuses a partition that decreases.
    #[test]
    #[should_panic]
    fn covering_refuses_a_decreasing_partition() {
        let part = vec![0usize, 3, 2, 6];
        SymbolicSparseBlockColMat::covering(part.clone(), part, 1, |_| (0, 0));
    }

    // the SCHUR.md doodle: poses P1, P2 (width 2), landmarks L1, L2,
    // L3 (width 1); upper block triangle of
    //     [ P1  .   A  C  .  ]
    //     [ .   P2  B  .  D  ]
    //     [         L1       ]
    //     [            L2    ]
    //     [               L3 ]
    // block-rows/cols: [P1, P2, L1, L2, L3] -> partitions [0,2,4,5,6,7]
    fn doodle() -> SparseBlockColMat<usize, f64> {
        let part = vec![0usize, 2, 4, 5, 6, 7];
        // per block-column (sorted block rows):
        //   col0: {0: P1}          col1: {1: P2}
        //   col2: {0: A, 2: L1}    col3: {0: C, 3: L2}
        //   col4: {1: D, 4: L3}
        let blk_col_ptr = vec![0usize, 1, 2, 4, 6, 8];
        let blk_row_idx = vec![0usize, 1, 0, 2, 0, 3, 1, 4];
        // payload sizes: P1 2x2=4, P2 2x2=4, A 2x1=2, L1 1, C 2, L2 1,
        // D 2, L3 1
        let val_ptr = vec![0usize, 4, 8, 10, 11, 13, 14, 16, 17];
        let symbolic = SymbolicSparseBlockColMat::new_checked(
            part.clone(),
            part,
            blk_col_ptr,
            blk_row_idx,
            val_ptr,
        );
        // values chosen so every scalar cell is identifiable:
        // column-major within each tile
        let vals = vec![
            11., 21., 12., 22., // P1
            33., 43., 34., 44., // P2
            15., 25., // A
            55., // L1
            16., 26., // C
            66., // L2
            37., 47., // D
            77., // L3
        ];
        SparseBlockColMat::new(symbolic, vals)
    }

    #[test]
    fn block_access() {
        let m = doodle();
        assert_eq!(m.symbolic().nrows(), 7);
        assert_eq!(m.symbolic().ncols(), 7);
        assert_eq!(m.symbolic().nblocks(), 8);

        // A = block at (blk_row 0, blk_col 2), 2x1
        let a = m.get_block(0, 2).unwrap();
        assert_eq!(a.nrows(), 2);
        assert_eq!(a.ncols(), 1);
        assert_eq!(a[(0, 0)], 15.);
        assert_eq!(a[(1, 0)], 25.);

        // P2 diagonal tile, column-major
        let p2 = m.get_block(1, 1).unwrap();
        assert_eq!(p2[(0, 1)], 34.);
        assert_eq!(p2[(1, 0)], 43.);

        // absent tile
        assert!(m.get_block(1, 2).is_none());

        // iteration order within a block-column
        let got: Vec<usize> =
            m.col_blocks(3).map(|(_, r, _)| r).collect();
        assert_eq!(got, vec![0, 3]);
    }

    /// Rows and columns cut differently have a scalar-to-block table each:
    /// the structure, the positions and the resolver agree on a rectangular
    /// matrix of three block rows (widths 2, 3, 1) and two block columns
    /// (widths 1, 3).
    #[test]
    fn a_rectangular_structure_resolves_through_two_tables() {
        let (rows, cols) = (vec![0usize, 2, 5, 6], vec![0usize, 1, 4]);
        let coords = [(0usize, 0usize), (1, 0), (5, 1), (5, 3), (2, 2), (4, 3)];
        let (s, positions) = SymbolicSparseBlockColMat::<usize>::from_scalar_coords(rows, cols, coords.len(), |k| coords[k]);
        // the blocks (0, 0), (1, 1), (2, 1) hold 2, 9 and 3 values
        assert_eq!((s.nblocks(), s.val_count()), (3, 14));
        assert_eq!(positions, [0, 1, 11, 13, 5, 10]);
        let mut r = PositionResolver::new(&s);
        for (&(i, j), &p) in coords.iter().zip(&positions) {
            assert_eq!(r.resolve(i, j), p as usize, "({i}, {j})");
        }
    }

    /// A scalar resolves to its position, its tile's stride and its stored
    /// block: every cell of every block of the doodle, in an order that
    /// changes block at every step.
    #[test]
    fn a_scalar_resolves_to_its_block() {
        let m = doodle();
        let s = m.symbolic();
        let mut r = PositionResolver::new(s);
        assert!(core::ptr::eq(r.symbolic(), s));
        let (rp, cp, _, _, _) = s.parts();
        let mut cells = Vec::new();
        for bc in 0..s.nblk_cols() {
            for b in s.col_range(bc) {
                let br = s.blk_row(b);
                for j in cp[bc]..cp[bc + 1] {
                    for i in rp[br]..rp[br + 1] {
                        cells.push((i, j, b, br, bc));
                    }
                }
            }
        }
        cells.reverse();
        for &(i, j, b, br, bc) in &cells {
            let (pos, stride, block) = r.resolve_tile_block(i, j);
            assert_eq!((stride, block), (rp[br + 1] - rp[br], b), "({i}, {j})");
            assert!(s.val_range(b).contains(&pos));
            assert_eq!(m.vals()[pos], m.get_block(br, bc).unwrap()[(i - rp[br], j - cp[bc])], "({i}, {j})");
        }
    }

    #[test]
    fn csc_vals_refill_matches_to_csc() {
        let mut m = doodle();
        let csc0 = m.to_csc();
        // perturb the values, refill, and compare against a fresh to_csc
        for (k, v) in m.vals_mut().iter_mut().enumerate() {
            *v += k as f64;
        }
        let mut vals = vec![0.0; csc0.val().len()];
        m.csc_vals_into(&mut vals);
        assert_eq!(vals, m.to_csc().val());
        assert_ne!(vals, csc0.val());
    }

    #[test]
    fn to_dense_matches_csc_expansion() {
        let m = doodle();
        let dense = m.to_dense();
        assert_eq!(dense.nrows(), m.symbolic().nrows());
        assert_eq!(dense.ncols(), m.symbolic().ncols());
        // reference: expand through the scalar CSC
        let csc = m.to_csc();
        let mut full = Mat::<f64>::zeros(csc.nrows(), csc.ncols());
        for j in 0..csc.ncols() {
            for (i, v) in iter::zip(csc.row_idx_of_col(j), csc.val_of_col(j)) {
                full[(i, j)] = *v;
            }
        }
        assert_eq!(dense, full);
        // a coordinate inside a stored tile and one outside any tile
        assert_eq!(dense[(0, 4)], 15.);
        assert_eq!(dense[(4, 0)], 0.);
    }

    #[test]
    fn scalar_coords_builder() {
        // rebuild the doodle's structure from its scalar coordinates
        // and scatter the same values through the position map
        let m = doodle();
        let csc = m.to_csc();
        let mut coords = Vec::new();
        for j in 0..csc.ncols() {
            for i in csc.row_idx_of_col(j) {
                coords.push((i, j));
            }
        }
        let part = vec![0usize, 2, 4, 5, 6, 7];
        let (sym, positions) = SymbolicSparseBlockColMat::from_scalar_coords(
            part.clone(),
            part,
            coords.len(),
            |k| coords[k],
        );
        assert_eq!(sym.nblocks(), m.symbolic().nblocks());
        assert_eq!(sym.parts().2, m.symbolic().parts().2);
        assert_eq!(sym.parts().3, m.symbolic().parts().3);
        assert_eq!(sym.parts().4, m.symbolic().parts().4);

        let mut rebuilt = SparseBlockColMat::<usize, f64>::zeroed(sym);
        let mut k = 0;
        for j in 0..csc.ncols() {
            for (_, v) in
                iter::zip(csc.row_idx_of_col(j), csc.val_of_col(j))
            {
                rebuilt.vals_mut()[positions[k] as usize] += *v;
                k += 1;
            }
        }
        assert_eq!(rebuilt.vals(), m.vals());
    }

    #[test]
    fn csc_roundtrip() {
        let m = doodle();
        let csc = m.to_csc();
        assert_eq!(csc.nrows(), 7);
        assert_eq!(csc.ncols(), 7);
        // scalar column 2 (P2's first column): rows 2,3 from P2
        assert_eq!(csc.row_idx_of_col(2).collect::<Vec<_>>(), vec![2, 3]);
        // scalar column 4 (the L1 block-column): A's rows then L1's diagonal
        assert_eq!(csc.row_idx_of_col(4).collect::<Vec<_>>(), vec![0, 1, 4]);

        // value spot checks against the dense picture
        let dense = |csc: &SparseColMat<usize, f64>, i: usize, j: usize| {
            let mut out = 0.0;
            for (r, v) in iter::zip(csc.row_idx_of_col(j), csc.val_of_col(j)) {
                if r == i {
                    out = *v;
                }
            }
            out
        };
        assert_eq!(dense(&csc, 0, 4), 15.); // A[0,0]
        assert_eq!(dense(&csc, 1, 4), 25.); // A[1,0]
        assert_eq!(dense(&csc, 4, 4), 55.); // L1
        assert_eq!(dense(&csc, 3, 6), 47.); // D[1,0] -> scalar (3, 6)
        assert_eq!(dense(&csc, 2, 4), 0.0); // structural zero

        // roundtrip: from_csc under the same partitions reproduces
        // the block matrix exactly
        let part = vec![0usize, 2, 4, 5, 6, 7];
        let back = SparseBlockColMat::from_csc(
            csc.as_ref(),
            part.clone(),
            part,
        );
        assert_eq!(back.symbolic().nblocks(), m.symbolic().nblocks());
        assert_eq!(back.vals(), m.vals());
    }

    /// `covering` builds the structure `from_scalar_coords` builds, from
    /// coordinates in any order and with repeats, and it is the doodle's.
    #[test]
    fn covering_is_the_structure_of_from_scalar_coords() {
        let part = vec![0usize, 2, 4, 5, 6, 7];
        // One coordinate or more per doodle tile: D, L3, A twice, P2,
        // C, L1, L2, P1.
        let coords = [(3, 6), (6, 6), (1, 4), (2, 3), (0, 5), (4, 4), (5, 5), (0, 4), (1, 0)];
        let (with, positions) = SymbolicSparseBlockColMat::<usize>::from_scalar_coords(
            part.clone(), part.clone(), coords.len(), |k| coords[k]);
        let alone = SymbolicSparseBlockColMat::<usize>::covering(
            part.clone(), part, coords.len(), |k| coords[k]);
        assert_eq!(alone.parts(), with.parts());
        assert_eq!(alone.parts(), doodle().symbolic().parts());
        assert_eq!(positions.len(), coords.len());
    }

    // The doodle's structure under the SYMMETRIC convention: producers write
    // the upper triangle only, so the strictly-lower half of each diagonal
    // tile stays zero (P1's 21. and P2's 43. become 0.).
    fn doodle_symmetric() -> SparseBlockColMat<usize, f64> {
        let mut m = doodle();
        let p1 = m.symbolic().val_range(0);
        m.vals_mut()[p1.start + 1] = 0.;
        let p2 = m.symbolic().val_range(1);
        m.vals_mut()[p2.start + 1] = 0.;
        m
    }

    /// The full symmetric matrix the storage stands for: every stored tile
    /// mirrored, diagonal tiles mirrored from their upper triangle.
    fn mirrored_dense(m: &SparseBlockColMat<usize, f64>) -> Vec<Vec<f64>> {
        let sym = m.symbolic();
        let n = sym.nrows();
        let mut out = vec![vec![0.0; n]; n];
        for j in 0..sym.nblk_cols() {
            let cols = sym.col_span(j);
            for b in sym.col_range(j) {
                let rows = sym.row_span(sym.blk_row(b));
                let nr = rows.len();
                let payload = &m.vals()[sym.val_range(b)];
                for (lc, cj) in cols.clone().enumerate() {
                    for (lr, ri) in rows.clone().enumerate() {
                        if sym.blk_row(b) == j && lr > lc {
                            continue; // not written by the convention
                        }
                        let v = payload[lc * nr + lr];
                        out[ri][cj] = v;
                        out[cj][ri] = v;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn symmetric_matvec_matches_dense() {
        let m = doodle_symmetric();
        let dense = mirrored_dense(&m);
        let n = m.symbolic().nrows();
        // a vector with no zeros or repeats, so a dropped term shows up
        let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.5).collect();

        let mut want = vec![0.0; n];
        for i in 0..n {
            for k in 0..n {
                want[i] += dense[i][k] * x[k];
            }
        }
        let mut got = vec![0.0; n];
        m.mul_symmetric_upper(&x, &mut got);
        for i in 0..n {
            assert!((got[i] - want[i]).abs() < 1e-12,
                "row {}: got {}, want {}", i, got[i], want[i]);
        }
    }

    /// Widths 9, 3 and 5: the first two take a specialized inner loop, the
    /// last the dynamic fallback, and the off-diagonal tiles cover every
    /// dispatch arm. Guards the specializations against disagreeing with the
    /// dense reference or with each other.
    #[test]
    fn symmetric_matvec_over_specialized_widths() {
        let part = vec![0usize, 9, 12, 17];
        // col 0: {0}; col 1: {0,1}; col 2: {0,1,2}
        let blk_col_ptr = vec![0usize, 1, 3, 6];
        let blk_row_idx = vec![0usize, 0, 1, 0, 1, 2];
        let val_ptr = vec![0usize, 81, 108, 117, 162, 177, 202];
        let symbolic = SymbolicSparseBlockColMat::new_checked(
            part.clone(), part, blk_col_ptr, blk_row_idx, val_ptr,
        );
        // Distinct, non-zero, non-repeating values so a dropped or
        // double-counted term cannot cancel.
        let vals: Vec<f64> = (0..202).map(|k| 1.0 + (k % 37) as f64 * 0.25).collect();
        let mut m = SparseBlockColMat::new(symbolic, vals);
        // Apply the storage convention: diagonal tiles keep only their upper
        // triangle, the rest is the zero it was allocated with.
        for (b, w) in [(0usize, 9usize), (2, 3), (5, 5)] {
            let r = m.symbolic().val_range(b);
            for lc in 0..w {
                for lr in (lc + 1)..w {
                    m.vals_mut()[r.start + lc * w + lr] = 0.0;
                }
            }
        }

        let dense = mirrored_dense(&m);
        let n = m.symbolic().nrows();
        let x: Vec<f64> = (0..n).map(|i| 0.5 + i as f64 * 0.125).collect();
        let mut want = vec![0.0; n];
        for i in 0..n {
            for k in 0..n {
                want[i] += dense[i][k] * x[k];
            }
        }
        let mut got = vec![0.0; n];
        m.mul_symmetric_upper(&x, &mut got);
        for i in 0..n {
            assert!((got[i] - want[i]).abs() < 1e-9,
                "row {}: got {}, want {}", i, got[i], want[i]);
        }
    }

    // A diagonal tile's strictly-lower half is allocated zero and never
    // written, so reading the whole tile there loses the off-diagonal
    // coupling. Guards against a "simplification" back to a full-tile read.
    /// An f32 matrix times f64 vectors accumulates in f64: the result is
    /// the f64 product of the matrix's (f32-valued) entries, where the f32
    /// product of the same matrix loses digits.
    #[test]
    fn the_widened_symmetric_matvec_accumulates_in_f64() {
        let m = doodle_symmetric();
        let n = m.symbolic().nrows();
        // Entries far apart in magnitude, so the f32 sums cancel badly.
        let scaled: Vec<f64> = m.vals().iter().enumerate()
            .map(|(i, &v)| if i % 3 == 0 { v * 1e4 } else { v + 0.1 })
            .collect();
        let as_f32: Vec<f32> = scaled.iter().map(|&v| v as f32).collect();
        let m32 = SparseBlockColMat::<usize, f32>::new(m.symbolic().clone(), as_f32.clone());
        let rounded = SparseBlockColMat::<usize, f64>::new(
            m.symbolic().clone(), as_f32.iter().map(|&v| v as f64).collect());
        let x: Vec<f64> = (0..n).map(|i| 1.0 - 0.37 * i as f64).collect();
        let mut want = vec![0.0; n];
        rounded.mul_symmetric_upper(&x, &mut want);

        let mut scratch = Vec::new();
        for threads in [1usize, 3] {
            let mut got = vec![f64::NAN; n];
            m32.mul_symmetric_upper_threaded::<f64>(&x, &mut got, threads, &mut scratch);
            for i in 0..n {
                assert!((got[i] - want[i]).abs() <= 1e-12 * (1.0 + want[i].abs()),
                    "threads {} row {}: got {}, want {}", threads, i, got[i], want[i]);
            }
        }
        // The same product in f32 does not reach that.
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut got32 = vec![0.0f32; n];
        m32.mul_symmetric_upper(&x32, &mut got32);
        let worst = (0..n).map(|i| ((got32[i] as f64 - want[i]) / (1.0 + want[i].abs())).abs())
            .fold(0.0, f64::max);
        assert!(worst > 1e-9, "the f32 product was expected to lose digits, worst {:e}", worst);
    }

    /// The threaded product matches the sequential one, with more threads
    /// than block columns too.
    #[test]
    fn the_threaded_symmetric_matvec_matches_the_sequential_one() {
        let m = doodle_symmetric();
        let n = m.symbolic().nrows();
        let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.5).collect();
        let mut want = vec![0.0; n];
        m.mul_symmetric_upper(&x, &mut want);
        let mut scratch = Vec::new();
        for threads in [0usize, 1, 2, 3, 8, 64] {
            let mut got = vec![f64::NAN; n];
            m.mul_symmetric_upper_threaded(&x, &mut got, threads, &mut scratch);
            for i in 0..n {
                assert!((got[i] - want[i]).abs() < 1e-12,
                    "threads {} row {}: got {}, want {}", threads, i, got[i], want[i]);
            }
        }
    }

    #[test]
    fn symmetric_matvec_mirrors_diagonal_tiles() {
        let m = doodle_symmetric();
        let n = m.symbolic().nrows();
        // e1 hits P1's (0,1) entry, whose mirror at (1,0) is only reachable
        // by mirroring the upper triangle.
        let mut x = vec![0.0; n];
        x[1] = 1.0;
        let mut got = vec![0.0; n];
        m.mul_symmetric_upper(&x, &mut got);
        assert_eq!(got[0], 12.); // P1[0,1]
        assert_eq!(got[1], 22.); // P1[1,1]

        let mut x = vec![0.0; n];
        x[0] = 1.0;
        let mut got = vec![0.0; n];
        m.mul_symmetric_upper(&x, &mut got);
        assert_eq!(got[0], 11.); // P1[0,0]
        assert_eq!(got[1], 12.); // the mirror, NOT the stored zero
    }
}
