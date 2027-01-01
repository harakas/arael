//! The forms of the device image's index columns: as they are, or by the
//! rule they follow.
//!
//! Many index columns follow a rule: instances that are in order already
//! (0, 1, 2, ...), the stride of tiles all alike, one camera shared by
//! every observation. [`Form::of`] finds it, [`Form::word`] puts it into the
//! column's word of the layout table, and the kernels compute the values
//! from there (`IndexCol`, `arael-gpu/kernels/assembly.cpp`).

use arael_faer::pool::{self, SharedMut};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// How the block holds an index column.
///
/// ```ignore
/// assert_eq!(Form::of(&[7, 7, 7, 7], false, 1), Form::Line { start: 7, step: 0 });
/// assert_eq!(Form::of(&[0, 1, 2, 3], false, 1), Form::Line { start: 0, step: 1 });
/// assert_eq!(Form::of(&[0, 0, 1, 1, 1, 2], true, 1), Form::Steps);
/// assert_eq!(Form::of(&[3, 0, 2, 1], true, 1), Form::Stored);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// The values as they are.
    Stored,
    /// `start + step * k`: nothing in the block.
    Line { start: u32, step: u32 },
    /// Each value the one before it or one more: per 32 values two words
    /// ([`steps`]).
    Steps,
}

/// The values a range is checked by before it asks whether another range
/// has failed.
const CHUNK: usize = 1 << 14;
/// The values that are worth a thread of their own.
const PER_THREAD: usize = 1 << 18;
/// A line's step takes the table word's 30 bits above its start.
const STEP_BITS: u32 = 30;

/// `f` over ranges of `0..len` whose bounds are multiples of `unit`, on up
/// to `threads` threads of the worker pool.
fn over(len: usize, unit: usize, threads: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
    let parts = threads.min(len / PER_THREAD).max(1);
    let step = len.div_ceil(parts).next_multiple_of(unit).max(1);
    if parts == 1 {
        f(0..len);
    } else {
        pool::run(parts, &|p| f((p * step).min(len)..((p + 1) * step).min(len)));
    }
}

/// Whether `holds` of every range of `0..len`, left at the first that does
/// not.
fn all(len: usize, threads: usize, holds: impl Fn(Range<usize>) -> bool + Sync) -> bool {
    let failed = AtomicBool::new(false);
    over(len, 1, threads, &|range| {
        let mut at = range.start;
        while at < range.end && !failed.load(Relaxed) {
            let end = (at + CHUNK).min(range.end);
            if !holds(at..end) {
                failed.store(true, Relaxed);
            }
            at = end;
        }
    });
    !failed.into_inner()
}

/// Whether two columns hold the same values.
pub(super) fn same(a: &[u32], b: &[u32], threads: usize) -> bool {
    a.len() == b.len() && all(a.len(), threads, |r| a[r.clone()] == b[r])
}

impl Form {
    /// The form of `values`, [`Steps`](Form::Steps) only where the kernels
    /// take it (`steps`).
    pub(super) fn of(values: &[u32], steps: bool, threads: usize) -> Form {
        let Some(&start) = values.first() else { return Form::Stored };
        let step = values.get(1).map_or(0, |v| v.wrapping_sub(start));
        // the ranges are checked without an exit of their own, as vectors
        if step >> STEP_BITS == 0
            && all(values.len(), threads, |r| {
                let first = start.wrapping_add(step.wrapping_mul(r.start as u32));
                values[r].iter().zip(0u32..).fold(0, |bad, (&v, k)| bad | (v ^ first.wrapping_add(step.wrapping_mul(k)))) == 0
            })
        {
            return Form::Line { start, step };
        }
        if steps
            && Form::Steps.bytes(values.len()) < Form::Stored.bytes(values.len())
            && all(values.len() - 1, threads, |r| {
                let (a, b) = (&values[r.clone()], &values[r.start + 1..r.end + 1]);
                a.iter().zip(b).fold(0, |bad, (&a, &b)| bad | (b.wrapping_sub(a) >> 1)) == 0
            })
        {
            return Form::Steps;
        }
        Form::Stored
    }

    /// The bytes of `len` values in the block.
    pub(super) fn bytes(self, len: usize) -> usize {
        match self {
            Form::Stored => 4 * len,
            Form::Line { .. } => 0,
            Form::Steps => 8 * len.div_ceil(32),
        }
    }

    /// The column's word of the layout table, what it stores at byte
    /// `offset` of the block: the form in the two top bits, then the
    /// offset, or a line's step over its start.
    pub(super) fn word(self, offset: usize) -> u64 {
        match self {
            Form::Stored => offset as u64,
            Form::Line { start, step } => 1 << 62 | (step as u64) << 32 | start as u64,
            Form::Steps => 2 << 62 | offset as u64,
        }
    }
}

/// A column of form [`Form::Steps`] as the block holds it: per 32 values the
/// first, then a bit for each that is one more than the value before it
/// (bit 0, the first's, is 0). Value `k` is the first of its 32 plus the
/// bits set up to its own.
///
/// ```ignore
/// assert_eq!(steps(&[5, 5, 6, 7, 7], 1), [5, 0b01100]);
/// ```
pub(super) fn steps(values: &[u32], threads: usize) -> Vec<u32> {
    let mut out = vec![0u32; Form::Steps.bytes(values.len()) / 4];
    let to = SharedMut(out.as_mut_ptr());
    over(values.len(), 32, threads, &|range| {
        for (block, v) in values[range.clone()].chunks(32).zip(range.start / 32..).map(|(v, b)| (b, v)) {
            let bits = v.windows(2).zip(1..).fold(0u32, |bits, (w, k)| bits | (w[1] - w[0]) << k);
            // SAFETY: a range starts at a multiple of 32, so each block of
            // 32 values has one writer.
            unsafe {
                *to.ptr().add(2 * block) = v[0];
                *to.ptr().add(2 * block + 1) = bits;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Value `k` from a table word and the block, as `index_at` and
    /// `slot_at` of assembly.cpp read it.
    fn read(word: u64, block: &[u32], k: usize) -> u32 {
        let stored = &block[if word >> 62 == 1 { 0 } else { (word << 2 >> 2) as usize / 4 }..];
        match word >> 62 {
            0 => stored[k],
            1 => (word as u32).wrapping_add(((word >> 32) as u32 & 0x3fff_ffff).wrapping_mul(k as u32)),
            _ => stored[k / 32 * 2] + (stored[k / 32 * 2 + 1] & (2u32 << (k % 32)).wrapping_sub(1)).count_ones(),
        }
    }

    fn check(name: &str, values: &[u32], allow: bool, want: Form) {
        for threads in [1, 3, 8] {
            let form = Form::of(values, allow, threads);
            assert_eq!(form, want, "{name}, {} values, {threads} threads", values.len());
            // what is stored, behind 64 words of something else
            let mut block = vec![0xdead_beef; 64];
            match form {
                Form::Stored => block.extend(values),
                Form::Line { .. } => {}
                Form::Steps => block.extend(steps(values, threads)),
            }
            assert_eq!(4 * (block.len() - 64), form.bytes(values.len()), "{name}");
            let word = form.word(256);
            for (k, &v) in values.iter().enumerate() {
                assert_eq!(read(word, &block, k), v, "{name}, value {k} of {}", values.len());
            }
        }
    }

    /// Lines, sorted columns and the rest, at the lengths around a block of
    /// 32 and past what one thread takes.
    #[test]
    fn a_column_reads_back_in_the_form_found() {
        for n in [3usize, 31, 32, 33, 64, 65, 1000, 3 * PER_THREAD + 77] {
            let of = |f: &dyn Fn(u32) -> u32| (0..n as u32).map(f).collect::<Vec<u32>>();
            check("in order", &of(&|k| k), true, Form::Line { start: 0, step: 1 });
            check("all alike", &of(&|_| 0x8000_0009), true, Form::Line { start: 0x8000_0009, step: 0 });
            check("a stride", &of(&|k| 11 + 9 * k), false, Form::Line { start: 11, step: 9 });
            check("down", &of(&|k| n as u32 - k), true, Form::Stored);
            let sorted = of(&|k| 7 + k / 3);
            check("sorted", &sorted, n > 3, if n == 3 { Form::Line { start: 7, step: 0 } } else { Form::Steps });
            if n > 3 {
                check("sorted, where not taken", &sorted, false, Form::Stored);
                check("a gap", &of(&|k| k / 3 + (k as usize == n - 1) as u32 * 2), true, Form::Stored);
            }
        }
        check("none", &[], true, Form::Stored);
        check("one", &[42], true, Form::Line { start: 42, step: 0 });
        check("a wide step", &[0, 1 << 30], true, Form::Stored);
        check("two in two words", &[3, 2], true, Form::Stored);
    }

    /// One value off the rule, wherever it is, keeps the column as it is.
    #[test]
    fn one_value_off_the_rule_is_seen() {
        let n = 2 * PER_THREAD + 5;
        for at in [2, CHUNK - 1, CHUNK, PER_THREAD + 1, n - 1] {
            let mut line: Vec<u32> = (0..n as u32).collect();
            line[at] += 5;
            let mut alike = vec![1u32; n];
            let twin = alike.clone();
            alike[at] = 0;
            for threads in [1, 2, 8] {
                assert_eq!(Form::of(&line, true, threads), Form::Stored, "{at}");
                assert_eq!(Form::of(&alike, true, threads), Form::Stored, "{at}");
                assert!(!same(&alike, &twin, threads) && same(&twin, &twin.clone(), threads));
            }
        }
        assert!(!same(&[1, 2], &[1, 2, 3], 1));
    }
}
