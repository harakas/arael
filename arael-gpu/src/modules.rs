//! Loaded modules and their entry points, one cache per device.

use crate::GpuError;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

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

/// The full source names one module, including when both compile_many
/// and compile_static request it. The second index avoids joining and
/// hashing a large model again. Both indexes are cleared together.
struct Modules<M, K> {
    loaded: Vec<Module<M, K>>,
    by_source: HashMap<String, usize>,
    by_defines: HashMap<String, Vec<StaticUnit>>,
}

impl<M, K> Modules<M, K> {
    fn empty() -> Self {
        Self { loaded: Vec::new(), by_source: HashMap::new(), by_defines: HashMap::new() }
    }
}

pub(crate) struct ModuleCache<M, K>(Mutex<Modules<M, K>>);

trait Clear: Send + Sync {
    fn clear(&self);
}

impl<M: Send + Sync, K: Send> Clear for ModuleCache<M, K> {
    fn clear(&self) {
        // Release the lock before unloading any driver modules.
        let old = core::mem::replace(&mut *self.0.lock().unwrap(), Modules::empty());
        drop(old);
    }
}

// The registry must not keep an independently created device alive.
static CACHES: Mutex<Vec<Weak<dyn Clear>>> = Mutex::new(Vec::new());

/// Clears the in-memory module and kernel caches of all devices.
/// Live kernels and captured graphs keep their code. A later lookup
/// loads the module again, using the disk cache if available. Device
/// buffers, streams and files on disk are unchanged.
pub fn flush() {
    let caches: Vec<_> = CACHES.lock().unwrap().iter().filter_map(Weak::upgrade).collect();
    for cache in caches {
        cache.clear();
    }
}

pub(crate) enum Source<'a> {
    Text(&'a str),
    Parts(&'a [&'static str]),
}

impl<M: Send + Sync + 'static, K: Send + Clone + 'static> ModuleCache<M, K> {
    pub(crate) fn new() -> Arc<Self> {
        let cache = Arc::new(Self(Mutex::new(Modules::empty())));
        let mut caches = CACHES.lock().unwrap();
        caches.retain(|c| c.strong_count() != 0);
        caches.push(Arc::downgrade(&(cache.clone() as Arc<dyn Clear>)));
        cache
    }

    /// Gets the requested functions, building the source only on a miss.
    /// Fragment addresses and lengths are stable for static strings.
    /// Different addresses fall back to the full source lookup.
    pub(crate) fn kernels(
        &self,
        source: Source<'_>,
        defines: &str,
        entries: &[&str],
        unit: impl FnOnce(&str) -> String,
        load: impl FnOnce(&str, &str) -> Result<Arc<M>, GpuError>,
        resolve: impl Fn(&Arc<M>, &str) -> Result<K, GpuError>,
    ) -> Result<Vec<K>, GpuError> {
        let mut cache = self.0.lock().unwrap();
        let hit = match source {
            Source::Text(_) => None,
            Source::Parts(parts) => cache
                .by_defines
                .get(defines)
                .and_then(|units| units.iter().find(|u| u.sources.len() == parts.len() && u.sources.iter().zip(parts).all(|(&a, &b)| core::ptr::eq(a, b)))),
        };
        let index = if let Some(unit) = hit {
            unit.index
        } else {
            let full = match source {
                Source::Text(text) => unit(text),
                Source::Parts(parts) => unit(&parts.join("\n")),
            };
            let index = if let Some(&index) = cache.by_source.get(&full) {
                index
            } else {
                let code = load(entries.first().copied().unwrap_or("module"), &full)?;
                let index = cache.loaded.len();
                cache.loaded.push(Module { code, functions: HashMap::new() });
                cache.by_source.insert(full, index);
                index
            };
            if let Source::Parts(parts) = source {
                cache.by_defines.entry(defines.to_owned()).or_default().push(StaticUnit { sources: parts.into(), index });
            }
            index
        };
        let Module { code, functions } = &mut cache.loaded[index];
        entries
            .iter()
            .map(|&entry| {
                if let Some(k) = functions.get(entry) {
                    return Ok(k.clone());
                }
                let k = resolve(code, entry)?;
                functions.insert(entry.to_owned(), k.clone());
                Ok(k)
            })
            .collect()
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
}
