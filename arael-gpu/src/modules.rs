//! Loaded modules and their entry points, one cache per device.

use crate::GpuError;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

/// One translation unit. The requested functions and their order can
/// change between solves, so each name is resolved independently.
struct Module<M, K> {
    code: Arc<M>,
    functions: HashMap<String, K>,
}

/// An index into the loaded modules for a sequence of static fragments.
struct StaticUnit {
    sources: Box<[&'static str]>,
    index: usize,
}

/// A module being compiled: the first thread to need it runs the compile,
/// the others wait for its result.
type Compiling<M> = Arc<OnceLock<Result<Arc<M>, GpuError>>>;

/// The full source names one module, including when both compile_many
/// and compile_static request it. The second index avoids joining and
/// hashing a large model again. Both indexes are cleared together.
struct Modules<M, K> {
    loaded: Vec<Module<M, K>>,
    by_source: HashMap<String, usize>,
    by_defines: HashMap<String, Vec<StaticUnit>>,
    /// Compiles in flight, by full source.
    compiling: HashMap<String, Compiling<M>>,
}

impl<M, K> Modules<M, K> {
    fn empty() -> Self {
        Self { loaded: Vec::new(), by_source: HashMap::new(), by_defines: HashMap::new(), compiling: HashMap::new() }
    }

    /// The module of the static fragments `parts` under `defines`.
    fn static_unit(&self, parts: &[&'static str], defines: &str) -> Option<usize> {
        self.by_defines
            .get(defines)?
            .iter()
            .find(|u| u.sources.len() == parts.len() && u.sources.iter().zip(parts).all(|(&a, &b)| core::ptr::eq(a, b)))
            .map(|u| u.index)
    }

    /// The module at `index` if it still holds `code`; a flush since the
    /// index was read empties the list.
    fn module_mut(&mut self, index: usize, code: &Arc<M>) -> Option<&mut Module<M, K>> {
        self.loaded.get_mut(index).filter(|m| Arc::ptr_eq(&m.code, code))
    }
}

/// The modules of one device. The lock is held only to read and update
/// the indexes: building the source, compiling and resolving run outside
/// it, so a warm lookup does not wait for another thread's compile and a
/// panic in a compiler does not poison the cache.
pub(crate) struct ModuleCache<M, K>(Mutex<Modules<M, K>>);

/// The lock of `m`, also after a panic in another thread: every update
/// under it is a single push or insert, which leaves the indexes valid.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

trait Clear: Send + Sync {
    fn clear(&self);
}

impl<M: Send + Sync, K: Send> Clear for ModuleCache<M, K> {
    fn clear(&self) {
        // Release the lock before unloading any driver modules.
        let old = core::mem::replace(&mut *lock(&self.0), Modules::empty());
        drop(old);
    }
}

// The registry must not keep an independently created device alive.
static CACHES: Mutex<Vec<Weak<dyn Clear>>> = Mutex::new(Vec::new());

/// Clears the in-memory module and kernel caches of all devices made by
/// this copy of arael-gpu. A model library built as its own shared
/// library links its own copy, with its own devices, so this does not
/// reach them. Live kernels and captured graphs keep their code. A later
/// lookup loads the module again, using the disk cache if available.
/// Device buffers, streams and files on disk are unchanged.
pub fn flush() {
    let caches: Vec<_> = lock(&CACHES).iter().filter_map(Weak::upgrade).collect();
    for cache in caches {
        cache.clear();
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Text(&'a str),
    Parts(&'a [&'static str]),
}

impl<M: Send + Sync + 'static, K: Send + Clone + 'static> ModuleCache<M, K> {
    pub(crate) fn new() -> Arc<Self> {
        let cache = Arc::new(Self(Mutex::new(Modules::empty())));
        let mut caches = lock(&CACHES);
        caches.retain(|c| c.strong_count() != 0);
        caches.push(Arc::downgrade(&(cache.clone() as Arc<dyn Clear>)));
        cache
    }

    /// Gets the requested functions, building the source only on a miss.
    /// Fragment addresses and lengths are stable for static strings.
    /// Different addresses fall back to the full source lookup. A module
    /// compiles once: threads that miss it during its compile wait for it,
    /// while lookups of other modules go on.
    pub(crate) fn kernels(
        &self,
        source: Source<'_>,
        defines: &str,
        entries: &[&str],
        unit: impl FnOnce(&str) -> String,
        load: impl FnOnce(&str, &str) -> Result<Arc<M>, GpuError>,
        resolve: impl Fn(&Arc<M>, &str) -> Result<K, GpuError>,
    ) -> Result<Vec<K>, GpuError> {
        let (index, code) = match self.find(source, defines) {
            Some(found) => found,
            None => self.load(source, defines, entries, unit, load)?,
        };
        let mut kernels: Vec<Option<K>> = match lock(&self.0).module_mut(index, &code) {
            Some(module) => entries.iter().map(|&e| module.functions.get(e).cloned()).collect(),
            None => vec![None; entries.len()],
        };
        let mut resolved: Vec<(&str, K)> = Vec::new();
        let mut failed = None;
        for (k, &entry) in kernels.iter_mut().zip(entries) {
            if k.is_some() {
                continue;
            }
            if let Some((_, r)) = resolved.iter().find(|(name, _)| *name == entry) {
                *k = Some(r.clone());
                continue;
            }
            match resolve(&code, entry) {
                Ok(r) => {
                    *k = Some(r.clone());
                    resolved.push((entry, r));
                }
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        // The names resolved before a failure are kept; the failed one is
        // retried by the next lookup.
        if !resolved.is_empty()
            && let Some(module) = lock(&self.0).module_mut(index, &code)
        {
            for (name, k) in resolved {
                module.functions.entry(name.to_owned()).or_insert(k);
            }
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(kernels.into_iter().map(|k| k.expect("each entry resolved")).collect()),
        }
    }

    /// The module of `source` if it is loaded, without building the source.
    fn find(&self, source: Source<'_>, defines: &str) -> Option<(usize, Arc<M>)> {
        let Source::Parts(parts) = source else { return None };
        let cache = lock(&self.0);
        let index = cache.static_unit(parts, defines)?;
        Some((index, cache.loaded[index].code.clone()))
    }

    /// Builds the source, then finds its module by the full source or loads
    /// it, and indexes the static fragments. A failed compile is not kept:
    /// the threads waiting for it get its error, and a later lookup
    /// compiles again.
    fn load(
        &self,
        source: Source<'_>,
        defines: &str,
        entries: &[&str],
        unit: impl FnOnce(&str) -> String,
        load: impl FnOnce(&str, &str) -> Result<Arc<M>, GpuError>,
    ) -> Result<(usize, Arc<M>), GpuError> {
        let full = match source {
            Source::Text(text) => unit(text),
            Source::Parts(parts) => unit(&parts.join("\n")),
        };
        let known = {
            let mut cache = lock(&self.0);
            match cache.by_source.get(&full) {
                Some(&i) => Ok(cache.loaded[i].code.clone()),
                None => Err(cache.compiling.entry(full.clone()).or_default().clone()),
            }
        };
        let (code, compiled) = match known {
            Ok(code) => (Ok(code), None),
            Err(slot) => (slot.get_or_init(|| load(entries.first().copied().unwrap_or("module"), &full)).clone(), Some(slot)),
        };
        let mut cache = lock(&self.0);
        if let Some(slot) = compiled
            && cache.compiling.get(&full).is_some_and(|s| Arc::ptr_eq(s, &slot))
        {
            cache.compiling.remove(&full);
        }
        let code = code?;
        // A flush during the compile may have let another thread load the
        // same source; the module indexed first is kept.
        let (index, spare) = match cache.by_source.get(&full) {
            Some(&index) => (index, Some(code)),
            None => {
                let index = cache.loaded.len();
                cache.loaded.push(Module { code, functions: HashMap::new() });
                cache.by_source.insert(full, index);
                (index, None)
            }
        };
        if let Source::Parts(parts) = source
            && cache.static_unit(parts, defines).is_none()
        {
            cache.by_defines.entry(defines.to_owned()).or_default().push(StaticUnit { sources: parts.into(), index });
        }
        let code = cache.loaded[index].code.clone();
        drop(cache);
        // A module not kept unloads outside the lock.
        drop(spare);
        Ok((index, code))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_warm_lookup_only_resolves_new_names_and_retries_failed_names() {
        let cache = ModuleCache::new();
        let parts = ["header", "body"];
        let (built, loaded, resolved) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let get = |source, names: &[&str]| {
            cache.kernels(
                source,
                "",
                names,
                |s| {
                    built.set(built.get() + 1);
                    s.to_owned()
                },
                |_, source| {
                    assert_eq!(source, "header\nbody");
                    loaded.set(loaded.get() + 1);
                    Ok(Arc::new(()))
                },
                |_, name| {
                    resolved.set(resolved.get() + 1);
                    if name == "b" && resolved.get() == 2 {
                        return Err(GpuError::Driver("failed lookup".into()));
                    }
                    Ok(name.to_owned())
                },
            )
        };
        assert_eq!(get(Source::Parts(&parts), &["a"]).unwrap(), ["a"]);
        assert!(get(Source::Parts(&parts), &["a", "b"]).is_err());
        assert_eq!(get(Source::Parts(&parts), &["b", "a", "b"]).unwrap(), ["b", "a", "b"]);
        assert_eq!((built.get(), loaded.get(), resolved.get()), (1, 1, 3));
        assert_eq!(get(Source::Text("header\nbody"), &["b"]).unwrap(), ["b"]);
        assert_eq!((built.get(), loaded.get(), resolved.get()), (2, 1, 3));
        cache.clear();
        assert_eq!(get(Source::Parts(&parts), &["b"]).unwrap(), ["b"]);
        assert_eq!((built.get(), loaded.get(), resolved.get()), (3, 2, 4));
        let weak = Arc::downgrade(&cache);
        drop(cache);
        assert!(weak.upgrade().is_none());
    }

    type Cache = Arc<ModuleCache<(), String>>;

    /// A lookup of `names` in the static fragments `parts`; `load` runs on a miss.
    fn lookup(cache: &Cache, parts: &[&'static str], names: &[&str], load: impl FnOnce()) -> Result<Vec<String>, GpuError> {
        cache.kernels(Source::Parts(parts), "", names, str::to_owned, |_, _| {
            load();
            Ok(Arc::new(()))
        }, |_, name| Ok(name.to_owned()))
    }

    #[test]
    fn the_lock_is_free_while_building_compiling_and_resolving() {
        let cache: Cache = ModuleCache::new();
        let free = || assert!(cache.0.try_lock().is_ok(), "the cache is locked");
        let got = cache.kernels(
            Source::Parts(&["a"]),
            "",
            &["f"],
            |s| {
                free();
                s.to_owned()
            },
            |_, _| {
                free();
                Ok(Arc::new(()))
            },
            |_, name| {
                free();
                Ok(name.to_owned())
            },
        );
        assert_eq!(got.unwrap(), ["f"]);
    }

    #[test]
    fn a_panic_in_a_compile_or_under_the_lock_leaves_the_cache_usable() {
        let cache: Cache = ModuleCache::new();
        let parts = ["a"];
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lookup(&cache, &parts, &["f"], || panic!("compiler"))));
        assert!(panicked.is_err());
        assert!(!cache.0.is_poisoned());
        assert_eq!(lookup(&cache, &parts, &["f"], || ()).unwrap(), ["f"]);
        // a poisoned lock is taken over
        let _ = std::thread::scope(|s| s.spawn(|| {
            let _held = cache.0.lock();
            panic!("under the lock");
        }).join());
        assert!(cache.0.is_poisoned());
        assert_eq!(lookup(&cache, &parts, &["f", "g"], || panic!("a hit loads nothing")).unwrap(), ["f", "g"]);
        cache.clear();
        assert_eq!(lookup(&cache, &parts, &["g"], || ()).unwrap(), ["g"]);
    }

    /// Threads that miss a module during its compile wait for it and get
    /// its result, a failure included; another module loads meanwhile; a
    /// failed compile is tried again by a later lookup.
    #[test]
    fn a_module_compiles_once_for_threads_that_miss_it_together() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let cache: Cache = ModuleCache::new();
        let (a, b) = (["a"], ["b"]);
        for fails in [false, true] {
            cache.clear();
            let loads = AtomicUsize::new(0);
            let (started, wait_started) = channel();
            let (release, wait_release) = channel::<()>();
            let results = std::thread::scope(|s| {
                let (cache, loads) = (&cache, &loads);
                let first = s.spawn(move || {
                    cache.kernels(Source::Parts(&a), "", &["f"], str::to_owned, |_, _| {
                        loads.fetch_add(1, SeqCst);
                        started.send(()).unwrap();
                        wait_release.recv_timeout(Duration::from_secs(20)).expect("released");
                        if fails { Err(GpuError::Compile { entry: "f".into(), log: "no".into() }) } else { Ok(Arc::new(())) }
                    }, |_, name| Ok(name.to_owned()))
                });
                wait_started.recv_timeout(Duration::from_secs(20)).expect("the first compile started");
                let others: Vec<_> = (0..3).map(|_| s.spawn(move || lookup(cache, &a, &["f"], || {
                    loads.fetch_add(1, SeqCst);
                }))).collect();
                // another module is not held up by the compile in flight
                assert_eq!(lookup(cache, &b, &["g"], || ()).unwrap(), ["g"]);
                // release once the map, the compiling thread and the three others hold the slot
                let holders = || lock(&cache.0).compiling.get("a").map_or(0, Arc::strong_count);
                let t = std::time::Instant::now();
                while holders() < 5 {
                    assert!(t.elapsed() < Duration::from_secs(20), "the other lookups never waited");
                    std::thread::yield_now();
                }
                release.send(()).unwrap();
                let mut results = vec![first.join().unwrap()];
                results.extend(others.into_iter().map(|t| t.join().unwrap()));
                results
            });
            assert_eq!(loads.load(SeqCst), 1, "fails {fails}");
            for r in &results {
                assert_eq!(r.is_err(), fails, "{r:?}");
            }
            let again = Cell::new(0);
            assert_eq!(lookup(&cache, &a, &["f"], || again.set(again.get() + 1)).unwrap(), ["f"]);
            assert_eq!(again.get(), usize::from(fails));
        }
    }

    #[test]
    fn a_flush_during_a_compile_or_a_resolve_leaves_consistent_indexes() {
        let cache: Cache = ModuleCache::new();
        let (a, b) = (["a"], ["b"]);
        let loads = Cell::new(0);
        let count = || loads.set(loads.get() + 1);
        // flushed while compiling: the new module goes into the emptied cache
        lookup(&cache, &a, &["f"], || {
            count();
            cache.clear();
        })
        .unwrap();
        assert_eq!(lookup(&cache, &a, &["f"], count).unwrap(), ["f"]);
        assert_eq!(loads.get(), 1);
        // flushed while resolving: the handles are returned, not cached
        let resolved = cache.kernels(Source::Parts(&b), "", &["g", "h"], str::to_owned, |_, _| {
            count();
            Ok(Arc::new(()))
        }, |_, name| {
            cache.clear();
            Ok(name.to_owned())
        });
        assert_eq!(resolved.unwrap(), ["g", "h"]);
        assert_eq!(loads.get(), 2);
        assert_eq!(lookup(&cache, &b, &["g"], count).unwrap(), ["g"]);
        assert_eq!(loads.get(), 3);
        assert_eq!(lookup(&cache, &a, &["f"], count).unwrap(), ["f"]);
        assert_eq!(loads.get(), 4);
    }
}
