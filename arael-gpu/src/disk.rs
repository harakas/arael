//! [`DiskCache`]: a runtime's compiled kernels kept on disk, in the
//! process's kernel cache ([`crate::KernelCache`]).
//!
//! An entry is one file per kernel source, named by a hash of its key (the
//! source, the target, the options and the compiler's version). It holds
//! the key, then the binary's length and checksum, then the binary: a
//! different key under the same name, or a damaged binary, is a miss, never
//! a wrong kernel.
//!
//! ```ignore
//! let cache = DiskCache::open("cuda");
//! let key = format!("sm_89\nnvrtc 12.9\n{source}");
//! let binary = match cache.as_ref().and_then(|c| c.load(key.as_bytes())) {
//!     Some(b) => b,
//!     None => compile(source)?, // then cache.store(key.as_bytes(), &binary)
//! };
//! ```

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cache::{KernelCache, chosen};

/// A directory of compiled kernels.
pub(crate) struct DiskCache {
    dir: PathBuf,
}

/// The first failure to write the cache, once per process, for the caller
/// to report ([`take_cache_failure`]).
static FAILURE: Mutex<Option<(bool, String)>> = Mutex::new(None);

/// Sequence numbers for the names of the entries' temporary files.
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Temporary file names a write tries before it gives up. A name is taken
/// when a stale file or a symlink is there, or a process of another
/// container sharing the cache, with the same pid, uses it.
const TMP_TRIES: usize = 16;

/// The process's first failure to write a kernel cache entry, as a
/// message, on the first call after it; `None` before a failure and on
/// every later call. A failed write leaves the kernel working; it is
/// compiled again in the next process.
pub fn take_cache_failure() -> Option<String> {
    let mut f = FAILURE.lock().unwrap_or_else(|e| e.into_inner());
    match f.as_mut() {
        Some((taken, msg)) if !*taken => {
            *taken = true;
            Some(msg.clone())
        }
        _ => None,
    }
}

/// 64-bit FNV-1a from `seed`.
fn fnv1a(seed: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(seed, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// A binary's checksum in its entry.
fn checksum(binary: &[u8]) -> u64 {
    fnv1a(0xcbf2_9ce4_8422_2325, binary)
}

impl DiskCache {
    /// `runtime`'s part of the process's kernel cache; `None` when the
    /// cache is off.
    pub fn open(runtime: &str) -> Option<DiskCache> {
        match chosen() {
            KernelCache::Off => None,
            KernelCache::Dir(dir) => Some(DiskCache { dir: dir.join(runtime) }),
        }
    }

    /// A cache in `dir`, for tests.
    #[cfg(test)]
    pub fn at(dir: PathBuf) -> DiskCache {
        DiskCache { dir }
    }

    fn path(&self, key: &[u8]) -> PathBuf {
        let (a, b) = (fnv1a(0xcbf2_9ce4_8422_2325, key), fnv1a(0x6c62_272e_07bb_0142, key));
        self.dir.join(format!("{a:016x}{b:016x}.bin"))
    }

    /// The binary compiled from `key`, when it is on disk whole.
    pub fn load(&self, key: &[u8]) -> Option<Vec<u8>> {
        let bytes = std::fs::read(self.path(key)).ok()?;
        let take = |at: &mut usize, n: usize| -> Option<&[u8]> {
            let s = bytes.get(*at..at.checked_add(n)?)?;
            *at += n;
            Some(s)
        };
        let word = |at: &mut usize| -> Option<u64> { Some(u64::from_le_bytes(take(at, 8)?.try_into().ok()?)) };
        let mut at = 0;
        let key_len = usize::try_from(word(&mut at)?).ok()?;
        if take(&mut at, key_len)? != key {
            return None;
        }
        let len = usize::try_from(word(&mut at)?).ok()?;
        let sum = word(&mut at)?;
        let binary = take(&mut at, len)?;
        (at == bytes.len() && checksum(binary) == sum).then(|| binary.to_vec())
    }

    /// Keep `binary`, compiled from `key` ([`write`](Self::write)). A
    /// failure is kept for [`take_cache_failure`]; the kernel works either
    /// way.
    pub fn store(&self, key: &[u8], binary: &[u8]) {
        if let Err(e) = self.write(key, binary) {
            let mut f = FAILURE.lock().unwrap_or_else(|e| e.into_inner());
            if f.is_none() {
                *f = Some((false, format!("the kernel cache entry {} could not be written ({e}); kernels compile again in every process", self.path(key).display())));
            }
        }
    }

    /// Writes the entry to a new file of this write alone and renames it
    /// into place, so a reader sees all of it or none, and writers of the
    /// same entry do not write into each other's file. A failed write
    /// removes its file.
    fn write(&self, key: &[u8], binary: &[u8]) -> std::io::Result<()> {
        self.write_with(key, binary, &TMP_SEQ)
    }

    /// [`write`](Self::write) with the temporary names numbered from `seq`.
    fn write_with(&self, key: &[u8], binary: &[u8], seq: &AtomicU64) -> std::io::Result<()> {
        let path = self.path(key);
        std::fs::create_dir_all(&self.dir)?;
        let (tmp, mut f) = create_tmp(&path, seq)?;
        let written = (|| -> std::io::Result<()> {
            f.write_all(&(key.len() as u64).to_le_bytes())?;
            f.write_all(key)?;
            f.write_all(&(binary.len() as u64).to_le_bytes())?;
            f.write_all(&checksum(binary).to_le_bytes())?;
            f.write_all(binary)
        })();
        // closed before the rename, which some systems refuse on an open file
        drop(f);
        let result = written.and_then(|()| std::fs::rename(&tmp, &path));
        if result.is_err() {
            // the write's error is the one reported; the file goes either way
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }
}

/// A new temporary file beside `path`, `<entry>.<pid>-<seq>.tmp`. It is
/// created only where nothing is (`create_new`, O_EXCL on POSIX), so an
/// existing file or symlink under the name is skipped, never written to or
/// through.
fn create_tmp(path: &Path, seq: &AtomicU64) -> std::io::Result<(PathBuf, std::fs::File)> {
    let mut taken = None;
    for _ in 0..TMP_TRIES {
        let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), seq.fetch_add(1, Ordering::Relaxed)));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => taken = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(taken.expect("TMP_TRIES is not zero"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> (DiskCache, PathBuf) {
        let dir = std::env::temp_dir().join(format!("arael-disk-cache-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        (DiskCache { dir: dir.join("cuda") }, dir)
    }

    #[test]
    fn an_entry_comes_back_under_its_key_only() {
        let (c, dir) = cache();
        assert_eq!(c.load(b"k1"), None);
        c.store(b"k1", b"binary one");
        c.store(b"k2", b"binary two");
        assert_eq!(c.load(b"k1").as_deref(), Some(&b"binary one"[..]));
        assert_eq!(c.load(b"k2").as_deref(), Some(&b"binary two"[..]));
        // a file under k1's name holding another key is a miss
        std::fs::copy(c.path(b"k2"), c.path(b"k1")).unwrap();
        assert_eq!(c.load(b"k1"), None);
        // as is one cut short anywhere, one with a byte more, one with a binary byte changed
        let whole = std::fs::read(c.path(b"k2")).unwrap();
        for cut in [9, whole.len() - 1] {
            std::fs::write(c.path(b"k2"), &whole[..cut]).unwrap();
            assert_eq!(c.load(b"k2"), None, "cut at {cut}");
        }
        std::fs::write(c.path(b"k2"), [&whole[..], b"x"].concat()).unwrap();
        assert_eq!(c.load(b"k2"), None);
        let mut changed = whole.clone();
        *changed.last_mut().unwrap() ^= 1;
        std::fs::write(c.path(b"k2"), changed).unwrap();
        assert_eq!(c.load(b"k2"), None);
        std::fs::write(c.path(b"k2"), whole).unwrap();
        assert_eq!(c.load(b"k2").as_deref(), Some(&b"binary two"[..]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Threads writing the same entry at once all succeed, and the entry
    /// is whole.
    #[test]
    fn writers_of_one_entry_at_once_all_succeed() {
        let (c, dir) = cache();
        let binary = vec![7u8; 1 << 20];
        for _ in 0..20 {
            std::thread::scope(|s| {
                let writers: Vec<_> = (0..8).map(|_| s.spawn(|| c.write(b"k", &binary))).collect();
                for w in writers {
                    w.join().unwrap().expect("the write");
                }
            });
            assert_eq!(c.load(b"k").as_deref(), Some(&binary[..]));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The temporary files in `c`'s directory.
    fn temporaries(c: &DiskCache) -> Vec<PathBuf> {
        std::fs::read_dir(&c.dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tmp")).collect()
    }

    /// A taken temporary name, here a symlink to another file, is skipped,
    /// and the file it points to is left alone; with every name taken the
    /// write fails.
    #[cfg(unix)]
    #[test]
    fn a_taken_temporary_name_is_skipped_not_written_through() {
        let (c, dir) = cache();
        std::fs::create_dir_all(&c.dir).unwrap();
        let victim = dir.join("victim");
        std::fs::write(&victim, b"victim").unwrap();
        let name = |n: u64| c.path(b"k").with_extension(format!("{}-{n}.tmp", std::process::id()));
        for n in 0..4 {
            std::os::unix::fs::symlink(&victim, name(n)).unwrap();
        }
        let seq = AtomicU64::new(0);
        c.write_with(b"k", b"binary", &seq).expect("a free name after the taken ones");
        assert_eq!(c.load(b"k").as_deref(), Some(&b"binary"[..]));
        assert_eq!(std::fs::read(&victim).unwrap(), b"victim");
        assert_eq!(seq.load(Ordering::Relaxed), 5);
        for n in 5..5 + TMP_TRIES as u64 {
            std::os::unix::fs::symlink(&victim, name(n)).unwrap();
        }
        let e = c.write_with(b"k", b"other", &seq).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&victim).unwrap(), b"victim");
        assert_eq!(c.load(b"k").as_deref(), Some(&b"binary"[..]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A write that fails after creating its temporary file removes it.
    #[test]
    fn a_failed_write_leaves_no_temporary_file() {
        let (c, dir) = cache();
        // a directory that is not empty where the entry goes: the rename fails
        std::fs::create_dir_all(c.path(b"k").join("x")).unwrap();
        assert!(c.write(b"k", b"binary").is_err());
        assert_eq!(temporaries(&c), Vec::<PathBuf>::new());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_write_is_reported_once() {
        // a file where the directory should be
        let (_, dir) = cache();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("cuda"), b"").unwrap();
        let c = DiskCache { dir: dir.join("cuda").join("x") };
        c.store(b"k", b"b");
        let msg = take_cache_failure().expect("a failure");
        assert!(msg.contains("could not be written"), "{msg}");
        c.store(b"k", b"b");
        assert_eq!(take_cache_failure(), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
