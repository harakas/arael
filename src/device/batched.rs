//! The assembly of a solve that eliminates its blocks in batches and has
//! H's coupling tiles (between a kept and an eliminated block) formed for
//! one batch at a time.
//!
//! H without its couplings is assembled once per linearization, as at once.
//! An attempt then forms each batch's couplings from the instances that
//! refer to its blocks, in a place the batches take in turn, and takes them
//! away again ([`DeviceAssembly::form_couplings`]). The block holds the
//! records of one batch's instances, not of all.
//!
//! The instances are in the order of the batches, those of no eliminated
//! block last, and the eliminated entities too. So a batch's instances, and
//! the entities they refer to, are a stretch of every column, and a batch's
//! kernels read it as they read a whole assembly: through a layout table of
//! its own ([`View`]) that starts where the batch does.

use super::*;
use arael_faer::pool;
use arael_gpu::schur::SplitH;

type Pattern = arael_faer::bsc::SymbolicSparseBlockColMat<arael_faer::SparseIndex>;

/// An instance or an entity of no batch.
const NONE: u32 = u32::MAX;
/// A view's instances start at a multiple of this many, so its columns at
/// one of 256 bytes.
const VIEW_ALIGN: usize = 64;
/// What [`Moved::class`] holds of a cross slot: a tile of H kept for the
/// whole solve, or one of a batch's couplings ([`NO_BLOCK`]: no tile).
const KEPT: u32 = 0;
const COUPLING: u32 = 1;

/// What forms H's coupling tiles.
pub(super) struct Couplings {
    /// Per batch the view of its instances whose cross tiles are its
    /// couplings, and the values they take.
    batches: Vec<(View, usize)>,
    /// Byte offset of their place in the block, and whether it is zeroed
    /// before the sums: not where every tile is stored.
    at: usize,
    zero: bool,
}

/// `f(k)` for `k` below `n`, on up to `threads` threads of the worker pool.
fn map(n: usize, threads: usize, f: impl Fn(usize) -> u32 + Sync) -> Vec<u32> {
    let mut v = vec![0u32; n];
    let step = n.div_ceil(threads.min(n / PAR_MIN).max(1)).max(1);
    let mut chunks: Vec<&mut [u32]> = v.chunks_mut(step).collect();
    pool::run_over(&mut chunks, |p, out| out.iter_mut().enumerate().for_each(|(k, o)| *o = f(p * step + k)));
    v
}

/// The cross tiles' places in the split H.
struct Moved {
    /// Per cross array, per slot: where its tile starts, and [`KEPT`],
    /// [`COUPLING`] or [`NO_BLOCK`].
    base: Vec<Vec<u32>>,
    class: Vec<Vec<u32>>,
    /// The blocks of the batches' couplings.
    couplings: usize,
}

impl Moved {
    fn of(t: &Tiles, split: &SplitH, sym: &Pattern, threads: usize) -> Moved {
        // per block of H how far its values move, and whether it is a
        // coupling
        let mut shift = vec![(0u32, false); sym.nblocks()];
        let mut couplings = 0;
        for c in 0..sym.nblk_cols() {
            for b in sym.col_range(c) {
                let coupling = split.batch[sym.blk_row(b)] != split.batch[c];
                shift[b] = (split.at[b].wrapping_sub(sym.val_range(b).start as u32), coupling);
                couplings += coupling as usize;
            }
        }
        let of = |(tiles, blocks): (&Vec<u32>, &Vec<u32>)| {
            let base = map(blocks.len(), threads, |q| if blocks[q] == NO_BLOCK { 0 } else { tiles[CROSS_WORDS * q].wrapping_add(shift[blocks[q] as usize].0) });
            let class = map(blocks.len(), threads, |q| match blocks[q] {
                NO_BLOCK => NO_BLOCK,
                b if shift[b as usize].1 => COUPLING,
                _ => KEPT,
            });
            (base, class)
        };
        let (base, class) = t.cross.iter().zip(&t.cross_block).map(of).unzip();
        Moved { base, class, couplings }
    }
}

/// The entity tables in the order of an assembly in batches: a table's kept
/// entities as they come, then its eliminated ones batch after batch, by
/// where their tiles lie in the split H.
struct Entities {
    /// Per table, per place the entity's slot in the walk; empty, as
    /// `places` is, for a table with no eliminated entity, which is as it
    /// comes.
    slots: Vec<Vec<u32>>,
    places: Vec<Vec<u32>>,
    /// Per table where each batch's entities start, then the end.
    cuts: Vec<Vec<usize>>,
    /// Per table, per slot of the walk, the entity's number among the
    /// eliminated ones of every table, which count batch after batch;
    /// [`NONE`] for a kept one. Empty as `places`.
    ranks: Vec<Vec<u32>>,
    /// Where each batch's numbers start, then the end.
    rank_cuts: Vec<usize>,
    /// Per table, the tiles' records ([`TILE_WORDS`]) by place.
    tiles: Vec<Vec<u32>>,
}

impl Entities {
    fn of(s: &Setup, t: &Tiles, split: &SplitH, r: &Resolver<'_>, threads: usize) -> Entities {
        let (sym, batches) = (r.symbolic(), split.couplings.len());
        let mut out = Entities { slots: Vec::new(), places: Vec::new(), cuts: Vec::new(), ranks: Vec::new(), rank_cuts: Vec::new(), tiles: Vec::new() };
        for (&ns, records) in s.slots.iter().zip(&t.entity) {
            // per slot its batch and where its tile goes
            let moved = par_ranges(ns, threads, TILES_MIN.entity, r, |range, r| {
                let of = |k: usize| {
                    let (base, stride, start) = (records[TILE_WORDS * k], records[TILE_WORDS * k + 1], records[TILE_WORDS * k + 2] as usize);
                    if stride == 0 {
                        return (SplitH::KEPT, 0);
                    }
                    let b = r.resolve_tile_block(start, start).2;
                    (split.batch[sym.blk_row(b)], split.moved(sym, b, base as usize) as u32)
                };
                range.map(of).collect::<Vec<_>>()
            })
            .concat();
            let mut cuts = vec![0usize; batches + 1];
            let mut keys = Vec::new();
            for (k, &(b, base)) in moved.iter().enumerate() {
                if b != SplitH::KEPT {
                    cuts[b as usize + 1] += 1;
                    keys.push((base as u64) << 32 | k as u64);
                }
            }
            cuts[0] = ns - keys.len();
            (0..batches).for_each(|b| cuts[b + 1] += cuts[b]);
            arael_faer::sort_keys_threaded(&mut keys, 32..64, threads);
            let (mut slots, mut places) = (Vec::new(), Vec::new());
            if !keys.is_empty() {
                slots.extend(moved.iter().enumerate().filter(|(_, m)| m.0 == SplitH::KEPT).map(|(k, _)| k as u32));
                slots.extend(keys.iter().map(|&k| k as u32));
                places.resize(ns, 0);
                slots.iter().enumerate().for_each(|(p, &k)| places[k as usize] = p as u32);
            }
            let slot = |p: usize| slots.get(p).map_or(p, |&k| k as usize);
            let word = |w: usize| {
                let (p, w) = (w / TILE_WORDS, w % TILE_WORDS);
                if w == 0 { moved[slot(p)].1 } else { records[TILE_WORDS * slot(p) + w] }
            };
            out.tiles.push(map(TILE_WORDS * ns, threads, word));
            out.slots.push(slots);
            out.places.push(places);
            out.cuts.push(cuts);
        }
        // a batch's eliminated entities one table after another
        let mut next = 0;
        let mut first: Vec<Vec<usize>> = Vec::with_capacity(batches);
        for b in 0..batches {
            out.rank_cuts.push(next);
            first.push(out.cuts.iter().map(|cuts| (next, next += cuts[b + 1] - cuts[b]).0).collect());
        }
        out.rank_cuts.push(next);
        for (e, places) in out.places.iter().enumerate() {
            let mut ranks = vec![NONE; places.len()];
            for b in 0..batches * !places.is_empty() as usize {
                for p in out.cuts[e][b]..out.cuts[e][b + 1] {
                    ranks[out.slots[e][p] as usize] = (first[b][e] + p - out.cuts[e][b]) as u32;
                }
            }
            out.ranks.push(ranks);
        }
        out
    }

    /// The batch of the eliminated entity of number `rank`.
    fn batch(&self, rank: u32) -> usize {
        self.rank_cuts.partition_point(|&c| c <= rank as usize) - 1
    }
}

/// A constraint's instances in the order of an assembly in batches: a batch's
/// together, by its eliminated entity, then by where their first coupling
/// tile lies in the batch's; those without an eliminated entity at the end.
struct Instances {
    /// Per row of the walk its place.
    places: Vec<u32>,
    /// The rows by place, without the gaps between the views.
    rows: Vec<u32>,
    /// Per view, then the end: its first in `rows`, and its first place.
    cuts: Vec<usize>,
    starts: Vec<usize>,
}

impl Instances {
    /// Those of constraint `c`, or an error where one refers to two
    /// eliminated blocks of different batches.
    fn of(c: usize, s: &Setup, en: &Entities, moved: &Moved, threads: usize) -> Result<Instances, GpuError> {
        let (k, all, n) = (&s.shape.constraints[c], &s.st.rows[c][..], s.counts[c]);
        let (w, sides) = (k.words(), k.sides.len());
        let (batches, eliminated) = (en.rank_cuts.len() - 1, en.rank_cuts[en.rank_cuts.len() - 1]);
        let apart = AtomicBool::new(false);
        let ranks = map(n, threads, |o| {
            let mut rank = NONE;
            for (i, &e) in k.sides.iter().enumerate() {
                match en.ranks[e].get(all[o * w + i] as usize) {
                    None | Some(&NONE) => {}
                    Some(&r) if rank == NONE => rank = r,
                    Some(&r) => {
                        if en.batch(r) != en.batch(rank) {
                            apart.store(true, Relaxed);
                        }
                    }
                }
            }
            rank.min(eliminated as u32)
        });
        if apart.into_inner() {
            return Err(GpuError::Limit(format!("the memory left asks for H's couplings in batches, and an instance of constraint {c} refers to eliminated blocks of two batches")));
        }
        let (mut ptr, mut rows) = (vec![0u32; eliminated + 2], vec![0u32; n]);
        let of = SlotOf { rows: &ranks, width: 1, word: 0, owners: None };
        if threads > 1 && n >= 2 * PAR_MIN {
            by_slots_on(threads, &mut [Pass { of, ptr: &mut ptr, inst: &mut rows }], &mut Vec::new());
        } else {
            by_slot(of, &mut ptr, &mut rows);
        }
        // an eliminated entity's instances by their first coupling tile
        let tile = |o: u32| {
            let slots = k.pairs.iter().enumerate().map(|(p, &(_, _, x))| (x, all[o as usize * w + sides + p] as usize));
            slots.into_iter().find(|&(x, q)| moved.class[x][q] == COUPLING).map_or(NONE, |(x, q)| moved.base[x][q])
        };
        let parts = threads.min(n / PAR_MIN).max(1);
        let at: Vec<usize> = (0..=parts).map(|t| if t == parts { eliminated } else { ptr[..=eliminated].partition_point(|&p| (p as usize) < n * t / parts).min(eliminated) }).collect();
        let bounds: Vec<usize> = at.iter().map(|&r| ptr[r] as usize).collect();
        let mut tasks = arael_faer::cut_slices(&mut rows[..ptr[eliminated] as usize], &bounds);
        pool::run_over(&mut tasks, |t, rows| {
            let mut keys: Vec<u64> = Vec::new();
            for r in at[t]..at[t + 1] {
                let group = &mut rows[ptr[r] as usize - bounds[t]..ptr[r + 1] as usize - bounds[t]];
                keys.clear();
                keys.extend(group.iter().map(|&o| (tile(o) as u64) << 32 | o as u64));
                if !keys.is_sorted() {
                    keys.sort_unstable();
                    group.iter_mut().zip(&keys).for_each(|(o, &key)| *o = key as u32);
                }
            }
        });
        // the batches' views, then the rest's
        let mut cuts: Vec<usize> = en.rank_cuts.iter().map(|&r| ptr[r] as usize).collect();
        cuts.push(n);
        let mut starts = vec![0];
        for v in 0..=batches {
            starts.push((starts[v] + cuts[v + 1] - cuts[v]).next_multiple_of(VIEW_ALIGN));
        }
        let mut places = vec![0u32; n];
        for v in 0..=batches {
            for (o, &row) in rows[cuts[v]..cuts[v + 1]].iter().enumerate() {
                places[row as usize] = (starts[v] + o) as u32;
            }
        }
        Ok(Instances { places, rows, cuts, starts })
    }
}

/// An index column of a view: as the block holds it.
struct IndexValues {
    /// Its name among the kernels' columns.
    name: String,
    /// Whether it is the view's with the kept tiles, and the one's with the
    /// couplings.
    of: [bool; 2],
    len: usize,
    form: Form,
    /// What the block holds of it.
    words: Vec<u32>,
}

impl IndexValues {
    fn new(name: String, of: [bool; 2], values: Vec<u32>) -> Self {
        let (len, form) = (values.len(), Form::of(&values, index_column(&name) == Some(true), 1));
        let words = match form {
            Form::Stored => values,
            Form::Steps => index_form::steps(&values, 1),
            Form::Line { .. } => Vec::new(),
        };
        IndexValues { name, of, len, form, words }
    }
}

/// The structure of a view, on the host.
#[derive(Default)]
struct ViewStructure {
    columns: Vec<IndexValues>,
    /// Per entity table the first entity of the view and how many it has.
    entities: Vec<(usize, usize)>,
    /// Per cross array the kept tiles and the couplings its instances sum
    /// into.
    cross_slots: [Vec<usize>; 2],
    counts: Vec<usize>,
    /// The couplings that their kernel stores.
    stored: usize,
}

/// What the views are made of.
struct Views<'a> {
    s: &'a Setup,
    t: &'a Tiles,
    en: &'a Entities,
    moved: &'a Moved,
    instances: &'a [Instances],
    /// Per cross array whether its tiles have one writer ([`sole_writers`]).
    sole: Vec<bool>,
}

impl Views<'_> {
    /// View `v`: a batch's, or the last, of the instances without an
    /// eliminated entity.
    fn view(&self, v: usize) -> ViewStructure {
        let (shape, batches) = (&self.s.shape, self.en.rank_cuts.len() - 1);
        let rows = |c: usize| &self.instances[c].rows[self.instances[c].cuts[v]..self.instances[c].cuts[v + 1]];
        let mut out = ViewStructure { counts: (0..shape.constraints.len()).map(|c| rows(c).len()).collect(), ..Default::default() };
        // per constraint and side its instances' entities, by place
        let mut slots: Vec<Vec<Vec<u32>>> = Vec::new();
        for (c, k) in shape.constraints.iter().enumerate() {
            let (w, all) = (k.words(), &self.s.st.rows[c]);
            let of = |(i, &e): (usize, &usize)| rows(c).iter().map(|&o| Places::of(&self.en.places, e, all[o as usize * w + i] as usize) as u32).collect();
            slots.push(k.sides.iter().enumerate().map(of).collect());
        }
        // a table's entities are the batch's where its instances refer to no
        // other, else all
        for (e, cuts) in self.en.cuts.iter().enumerate() {
            let range = if v < batches { cuts[v]..cuts[v + 1] } else { 0..cuts[0] };
            let named = shape.constraints.iter().zip(&slots).flat_map(|(k, slots)| k.sides.iter().zip(slots).filter(|(s, _)| **s == e).flat_map(|(_, slots)| slots));
            let whole = named.into_iter().any(|&p| !range.contains(&(p as usize)));
            out.entities.push(if whole { (0, self.s.slots[e]) } else { (range.start, range.len()) });
        }
        // the cross tiles of each kind: per array its users' instances by
        // tile, tile over instance
        let mut users: Vec<[Vec<(usize, usize, Vec<u64>)>; 2]> = (0..shape.crosses).map(|_| Default::default()).collect();
        for (c, k) in shape.constraints.iter().enumerate() {
            let (w, all) = (k.words(), &self.s.st.rows[c]);
            for (i, (&e, mut values)) in k.sides.iter().zip(std::mem::take(&mut slots[c])).enumerate() {
                let (first, n) = out.entities[e];
                values.iter_mut().for_each(|p| *p -= first as u32);
                if !values.is_empty() {
                    let (mut ptr, mut inst) = (vec![0u32; n + 1], vec![0u32; values.len()]);
                    by_slot(SlotOf { rows: &values, width: 1, word: 0, owners: None }, &mut ptr, &mut inst);
                    for (name, values) in [("S", values), ("OFF", ptr), ("INST", inst)] {
                        out.columns.push(IndexValues::new(format!("C{c}_{name}{i}"), [true; 2], values));
                    }
                }
            }
            for (p, &(_, _, x)) in k.pairs.iter().enumerate() {
                let slot = |o: u32| all[o as usize * w + k.sides.len() + p] as usize;
                for (kind, class) in [KEPT, COUPLING].into_iter().enumerate() {
                    let of = rows(c).iter().enumerate().filter(|&(_, &o)| self.moved.class[x][slot(o)] == class);
                    let mut keys: Vec<u64> = of.map(|(at, &o)| (self.moved.base[x][slot(o)] as u64) << 32 | at as u64).collect();
                    if !keys.is_sorted() {
                        arael_faer::sort_keys_threaded(&mut keys, 32..64, 1);
                    }
                    if !keys.is_empty() {
                        users[x][kind].push((c, p, keys));
                    }
                }
            }
        }
        out.cross_slots = [vec![0; shape.crosses], vec![0; shape.crosses]];
        for (x, kinds) in users.into_iter().enumerate() {
            for (kind, users) in kinds.into_iter().enumerate() {
                // the array's tiles: where each starts, and its stride
                let mut tiles: Vec<(u32, u32)> = Vec::new();
                for (c, p, keys) in &users {
                    let (k, rows) = (&shape.constraints[*c], rows(*c));
                    let stride = |key: u64| {
                        let q = self.s.st.rows[*c][rows[key as u32 as usize] as usize * k.words() + k.sides.len() + p];
                        self.t.cross[x][CROSS_WORDS * q as usize + 1]
                    };
                    tiles.extend(keys.chunk_by(|a, b| a >> 32 == b >> 32).map(|run| ((run[0] >> 32) as u32, stride(run[0]))));
                }
                if tiles.is_empty() {
                    continue;
                }
                if users.len() > 1 {
                    tiles.sort_unstable();
                    tiles.dedup();
                }
                let of = [kind == 0, kind == 1];
                out.cross_slots[kind][x] = tiles.len();
                for (c, p, keys) in users {
                    let mut at = 0;
                    let mut ptr = Vec::with_capacity(tiles.len() + 1);
                    ptr.push(0);
                    for &(base, _) in &tiles {
                        at += keys[at..].iter().take_while(|&&key| (key >> 32) as u32 == base).count();
                        ptr.push(at as u32);
                    }
                    assert_eq!(at, keys.len(), "every instance at a tile of its array");
                    out.columns.push(IndexValues::new(format!("C{c}_XOFF{p}"), of, ptr));
                    out.columns.push(IndexValues::new(format!("C{c}_XINST{p}"), of, keys.iter().map(|&key| key as u32).collect()));
                }
                let store = kind == 1 && self.sole[x];
                if store {
                    out.stored += tiles.len();
                }
                let stride = |sw: u32| if store { sw | TILE_STORE } else { sw };
                out.columns.push(IndexValues::new(format!("X{x}_TILE"), of, tiles.iter().map(|t| t.0).collect()));
                out.columns.push(IndexValues::new(format!("X{x}_TILE_SW"), of, tiles.iter().map(|t| stride(t.1)).collect()));
            }
        }
        out
    }
}

/// An assembly in batches as the block has it.
struct Plan {
    layout: Layout,
    /// What the structure columns hold, by column.
    words: Vec<Vec<u32>>,
    /// Per view its index columns: the name among the kernels' columns, the
    /// tables that have it ([`IndexValues::of`]), and the block's column.
    views: Vec<Vec<(String, [bool; 2], usize)>>,
}

/// Lays out the columns `all` of the kernels ([`columns`]) for the views:
/// the structure columns `shared` by every view with their values, a view's
/// index columns one view after another, equal ones once, and the records
/// and the parts of the cost, of `records` values.
fn place(
    (all, structure, values, scratch): (Vec<Column>, usize, usize, usize),
    mut shared: HashMap<String, Vec<u32>>,
    views: &mut [ViewStructure],
    records: [usize; 2],
    ts: usize,
) -> Plan {
    let col = |name: String, elem: usize, len: usize| Column { name, elem, len };
    let (mut columns, mut forms, mut words) = (Vec::new(), Vec::new(), Vec::new());
    for c in &all[..structure] {
        let Some(v) = shared.remove(&c.name) else { continue };
        assert!(v.len() <= c.len, "column {} of {} values", c.name, v.len());
        let form = index_column(&c.name).map_or(Form::Stored, |_| Form::of(&v, false, 1));
        columns.push(c.clone());
        forms.push(form);
        words.push(if form == Form::Stored { v } else { Vec::new() });
    }
    assert!(shared.is_empty(), "a column for {:?}", shared.keys());
    let mut of_views = Vec::with_capacity(views.len());
    for (v, view) in views.iter_mut().enumerate() {
        let mut own = Vec::with_capacity(view.columns.len());
        for c in std::mem::take(&mut view.columns) {
            own.push((c.name.clone(), c.of, columns.len()));
            columns.push(col(format!("{}.{v}{}", c.name, if c.of[0] { "" } else { "c" }), 4, c.len));
            forms.push(c.form);
            words.push(c.words);
        }
        of_views.push(own);
    }
    let first = columns.len();
    // equal index columns once, found by length first
    let index = |k: usize| index_column(&columns[k].name).is_some() && forms[k] == Form::Stored;
    let mut by_len: HashMap<usize, Vec<usize>> = HashMap::new();
    let twins: Vec<usize> = (0..first)
        .map(|k| {
            if !index(k) {
                return k;
            }
            let same = by_len.entry(columns[k].len).or_default();
            let twin = same.iter().copied().find(|&j| index_form::same(&words[j], &words[k], 1));
            twin.unwrap_or_else(|| {
                same.push(k);
                k
            })
        })
        .collect();
    let mut forms: Vec<(Form, usize)> = forms.into_iter().zip(twins).collect();
    columns.extend_from_slice(&all[structure..scratch]);
    let (values, scratch) = (first + values - structure, first + scratch - structure);
    columns.extend([col("C_REC".into(), ts, records[0]), col("C_PART".into(), 8, records[1])]);
    forms.extend((first..columns.len()).map(|k| (Form::Stored, k)));
    Plan { layout: Layout::with_forms(columns, forms, [first, values, scratch]), words, views: of_views }
}

impl<T: crate::utils::Float + 'static, D: Device> DeviceAssembly<T, D> {
    /// [`new`](Self::new) for a reduction in batches that has H's couplings
    /// formed by the assembly (`GpuSchur::with_formed_couplings`, whose
    /// `split` of H it takes): [`assemble_at`](Self::assemble_at) writes the
    /// values kept, [`form_couplings`](Self::form_couplings) a batch's
    /// others. The records' place has room for what it is `lent` to.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn in_batches(
        dev: &Arc<D>,
        root: &dyn DeviceRoot<T>,
        pattern: &Pattern,
        split: &SplitH,
        threads: usize,
        wide: Wide,
        staging: Staging,
        structure: &mut Option<DeviceStructure>,
        forms: AssemblyForms,
        lent: LentRecords,
    ) -> Result<Self, GpuError> {
        let s = Setup::new(dev.arch(), root, threads, wide, structure.take(), forms);
        let (shape, resolver) = (&s.shape, Resolver::new(pattern));
        let t = tiles(shape, &s.st, &s.slots, &s.cross_slots, &resolver, (threads, TILES_MIN));
        let moved = Moved::of(&t, split, pattern, threads);
        let en = Entities::of(&s, &t, split, &resolver, threads);
        let instances = (0..shape.constraints.len()).map(|c| Instances::of(c, &s, &en, &moved, threads)).collect::<Result<Vec<_>, _>>()?;
        let sole = sole_writers(shape).1.iter().map(|s| s.is_some()).collect();
        let of = Views { s: &s, t: &t, en: &en, moved: &moved, instances: &instances, sole };
        let mut views: Vec<ViewStructure> = (0..=split.couplings.len()).map(|_| ViewStructure::default()).collect();
        pack_columns(views.iter_mut().enumerate().collect(), threads, |_| 1, |_, (v, view)| **view = of.view(*v));
        // every coupling stored by its one writer, each all of its block: no
        // zeros first
        let whole = shape.constraints.iter().all(|k| k.pairs.iter().all(|&(i, j, _)| t.whole[k.sides[i]] && t.whole[k.sides[j]]));
        let zero = !whole || views.iter().map(|v| v.stored).sum::<usize>() != moved.couplings;

        // the columns every view shares
        let by_place = |e: usize, n: usize, from: &[u32]| match &en.slots[e][..] {
            [] => from.to_vec(),
            slots => map(from.len(), threads, |k| from[slots[k / n] as usize * n + k % n]),
        };
        let idx: Vec<Vec<u32>> = s.st.idx.iter().enumerate().map(|(e, idx)| by_place(e, shape.entities[e].max(1), idx)).collect();
        let (ats, ref_index) = reference_steps(shape, &idx, &s.slots);
        let mut shared = HashMap::new();
        for (e, tiles) in en.tiles.iter().enumerate() {
            for (w, name) in TILE_COLUMNS.iter().enumerate() {
                shared.insert(format!("E{e}_{name}"), map(tiles.len() / TILE_WORDS, threads, |p| tiles[TILE_WORDS * p + w]));
            }
        }
        shared.extend(idx.into_iter().enumerate().map(|(e, idx)| (format!("E{e}_IDX"), idx)));
        shared.extend(ats.into_iter().enumerate().map(|(r, at)| (format!("R{r}_AT"), at)));
        for c in 0..shape.constraints.len() {
            shared.extend(s.elive[c].iter().enumerate().map(|(i, live)| (format!("C{c}_ELIVE{i}"), live.clone())));
            shared.extend(s.xlive[c].iter().enumerate().map(|(p, live)| (format!("C{c}_XLIVE{p}"), live.clone())));
            shared.insert(format!("C{c}_RGEO"), s.geometry[c].clone());
        }
        let rows: Vec<usize> = instances.iter().map(|i| i.starts[i.starts.len() - 1]).collect();
        let all = columns(shape, &s.slots, &vec![0; shape.crosses], &rows, &s.geometry, s.ts, s.route);
        let named = Layout::new(all.clone());
        // one view's records of one constraint at a time, and its cost's
        // parts
        let widest = |of: &dyn Fn(usize, usize) -> usize| views.iter().flat_map(|v| v.counts.iter().enumerate().map(|(c, &n)| of(c, n))).max().unwrap_or(0);
        let records = [
            widest(&|c, n| record_values(shape, c, &s.geometry[c], n)),
            widest(&|_, n| parts(n)),
        ];
        let mut plan = place(all, shared, &mut views, records, s.ts);
        let (layout, words) = (&mut plan.layout, std::mem::take(&mut plan.words));

        // per view its tables: with the kept tiles and with the couplings
        let column: HashMap<&str, usize> = layout.columns.iter().enumerate().map(|(k, c)| (c.name.as_str(), k)).collect();
        let table = |v: usize, kind: usize| -> Vec<u64> {
            let own: HashMap<&str, usize> = plan.views[v].iter().filter(|c| c.1[kind]).map(|(name, _, k)| (name.as_str(), *k)).collect();
            // the word of a column of the table's entities or the
            // constraint's instances, from the view's first on
            let word = |c: &Column| {
                let (name, entities) = (c.name.as_str(), |e: usize| views[v].entities[e].0 * (c.len / s.slots[e].max(1)));
                let (name, at) = match (table_of(name), super::kind(name)) {
                    _ if own.contains_key(name) => return layout.table[own[name]],
                    (Some((b'E', e)), _) => (name, entities(e)),
                    // a step's place counts from the view's first entity
                    (Some((b'R', _)), "AT") => (name, 0),
                    (Some((b'R', r)), _) => (name, entities(shape.references[r].entity)),
                    (Some((b'C', _)), "REC") => ("C_REC", 0),
                    (Some((b'C', _)), "PART") => ("C_PART", 0),
                    (Some((b'C', c)), "D" | "DW") => (name, instances[c].starts[v]),
                    _ => (name, 0),
                };
                // none: an index column of tiles the view has none of
                column.get(name).map_or(0, |&k| layout.word_from(k, at))
            };
            named.columns.iter().map(word).collect()
        };
        let view = |v: usize, kind: usize| {
            let (w, slots) = (&views[v], views[v].entities.iter().map(|e| e.1).collect());
            View::new(table(v, kind), shape, slots, w.cross_slots[kind].clone(), w.counts.clone(), (&s.elive, &s.xlive), (s.heavy, s.at_once))
        };
        let linear: Vec<View> = (0..views.len()).map(|v| view(v, 0)).collect();
        let batches: Vec<(View, usize)> = split.couplings.iter().enumerate().map(|(b, &n)| (view(b, 1), n)).collect();
        let splits = linear.iter().chain(batches.iter().map(|b| &b.0)).map(|v| v.split(shape)).fold((false, false, 0), |a, b| (a.0 | b.0, a.1 | b.1, a.2.max(b.2)));
        let kernels = Self::kernels(dev, root, &s, &named.defines(), splits)?;
        drop(column);

        // the couplings after the records and W, the split sums' scratch
        // after them; the factor over all of it
        let size = |n: usize, bytes: usize| n.checked_mul(bytes).and_then(|n| n.checked_next_multiple_of(256)).ok_or_else(|| GpuError::Limit("assembly size overflow".into()));
        let at = size((layout.bytes - layout.records_at).max(lent.w), 1)? + layout.records_at;
        let scratch_at = at + size(split.couplings.iter().copied().max().unwrap_or(0), s.route.bytes())?;
        let end = (scratch_at + size(splits.2, s.route.bytes())?).max(layout.records_at + size(lent.factor, 1)?);
        layout.bytes = end;
        let mut block = dev.alloc(end)?;
        let mut host = HostBuf::new(&**dev, staging, layout.structure_bytes)?;
        let image = pool::SharedMut(host.bytes_mut(&**dev)?[..layout.structure_bytes].as_mut_ptr());
        let stored = (0..words.len()).filter(|&k| layout.stored_bytes(k) > 0).collect();
        pack_columns(stored, packing_threads(threads, layout.structure_bytes), |&k| layout.stored_bytes(k), |_, &mut k| {
            let bytes: &[u8] = arael_gpu::bytemuck::cast_slice(&words[k]);
            // SAFETY: the column's own bytes of the structure, which its
            // layout holds apart from the others'.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), image.ptr().add(layout.offsets[k]), bytes.len()) };
        });
        host.upload(&**dev, &mut block, 0, 0..layout.structure_bytes)?;
        drop(host);
        let staged = HostBuf::new(&**dev, staging, layout.host_bytes - layout.structure_bytes)?;
        let places = Places { slots: en.places, rows: instances.into_iter().map(|i| i.places).collect() };
        arael_faer::pool::drop_later((words, views, en.slots, en.ranks, en.tiles, moved.base, moved.class, t));
        let layout = plan.layout;
        let asm = DeviceAssembly {
            dev: dev.clone(),
            wide,
            route: s.route,
            shape: s.shape,
            slots: s.slots,
            rows,
            places,
            views: linear,
            couplings: Some(Couplings { batches, at, zero }),
            cross_chunk: s.cross_chunk,
            geometry: s.geometry,
            nh: split.kept,
            zero_h: true,
            ref_index,
            keep: s.st.keep,
            parts: s.st.parts,
            offset: layout.index(),
            slot: named.slots(),
            scratch_at,
            layout,
            block,
            staged,
            kernels,
            generation: 0,
            leaf_bits: 53,
            _t: core::marker::PhantomData,
        };
        asm.ready(root, lent)
    }

    /// Whether H's couplings are formed by batches
    /// ([`in_batches`](Self::in_batches)).
    pub(crate) fn forms_couplings(&self) -> bool {
        self.couplings.is_some()
    }

    /// The entities' values and derivatives at the parameters `x`, which
    /// [`form_couplings`](Self::form_couplings) reads.
    pub(crate) fn gather_at(&self, x: Target<'_, D::Block>) -> Result<(), GpuError> {
        self.gather(x, true)
    }

    /// The coupling tiles of batch `b` at the last gathered parameters, over
    /// those of the batch before, and where they are.
    pub(crate) fn form_couplings(&self, b: usize) -> Result<(&D::Block, usize), GpuError> {
        let Couplings { batches, at, zero } = self.couplings.as_ref().expect("an assembly in batches forms its couplings");
        let (view, values) = &batches[b];
        let (h, _scope) = ((&self.block, *at), Scope::new(&*self.dev, "couplings"));
        if *zero {
            self.zero_values(h, *values)?;
        }
        for (c, k) in self.shape.constraints.iter().enumerate() {
            if view.counts[c] > 0 && k.pairs.iter().any(|&(_, _, x)| view.cross_slots[x] > 0) {
                self.records(view, c)?;
                self.pair_sums(view, c, h)?;
            }
        }
        Ok(h)
    }

    /// The couplings of batch `b` as [`form_couplings`](Self::form_couplings)
    /// leaves them, NaN where it writes none (for tests).
    pub(super) fn fill_couplings(&mut self, b: usize) -> Result<Vec<f64>, GpuError> {
        let c = self.couplings.as_ref().expect("an assembly in batches forms its couplings");
        let (at, values) = (c.at, c.batches[b].1);
        let mut bytes = vec![0xffu8; values * self.route.bytes()];
        self.dev.clone().write(&mut self.block, at, &bytes)?;
        self.form_couplings(b)?;
        self.dev.read(&self.block, at, &mut bytes)?;
        let mut v = vec![0f64; values];
        self.route.decode(&bytes, &mut v);
        Ok(v)
    }

    /// The sections of the couplings' place and of what follows it.
    pub(super) fn coupling_sections(&self, lent: LentRecords) -> Vec<Section> {
        let Some(c) = &self.couplings else { return Vec::new() };
        let values = c.batches.iter().map(|b| b.1).max().unwrap_or(0);
        let bytes = values * self.route.bytes();
        let end = self.scratch_at + self.kernels.split.as_ref().map_or(0, |s| s.bytes);
        let mut v = vec![Section::new("couplings", c.at, bytes, self.route.bytes(), self.route.ty()).role("V").group("computed").doc("H's coupling tiles, one batch's at a time")];
        let records = self.layout.columns.len() - 2;
        let written = self.layout.offsets[records] + self.layout.stored_bytes(records);
        for (name, from, to) in [("lent_w", written, (self.layout.records_at + lent.w).min(c.at)), ("lent_tail", end, self.layout.bytes)] {
            if to > from {
                v.push(Section::new(name, from, to - from, 1, "bytes").group("computed").doc("extra space for Schur W or the factor beyond the records"));
            }
        }
        v
    }
}
