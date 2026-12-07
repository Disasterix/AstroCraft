//! Parallel loops for the astro code: rayon on native builds, plain loops on WebAssembly, which
//! stays single-threaded.

/// `f(k, chunk)` for every `size`-sample chunk of `data`, in parallel where threads exist.
pub(crate) fn for_chunks<T: Send>(data: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(size.max(1)).enumerate().for_each(|(k, c)| f(k, c));
    }
    #[cfg(target_arch = "wasm32")]
    data.chunks_mut(size.max(1)).enumerate().for_each(|(k, c)| f(k, c));
}

/// `f` of every item, in order, in parallel where threads exist.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        items.par_iter().map(f).collect()
    }
    #[cfg(target_arch = "wasm32")]
    items.iter().map(f).collect()
}
