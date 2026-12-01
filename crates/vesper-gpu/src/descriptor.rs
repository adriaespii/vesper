//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
mod bits;
#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    /// Unique identifier for this heap instance so deferred dynamic slot
    /// releases and card-step updates cannot touch a newer heap allocated at
    /// the same pointer address.
    pub(crate) id: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes.
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct ShaderHeap {
    start: u64,
    end: u64,
    ptr: usize,
    id: u64,
}

#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<ShaderHeap>> = std::sync::RwLock::new(Vec::new());

/// Sentinel API key stored when our own descriptor API mirrored a non-view record
/// (kind bits `11` never occur in valid view records, which use kinds `0`, `1`, `2`,
/// and `0` is reserved for unset).
#[cfg(windows)]
const API_KEY_NON_VIEW: u64 = 3u64 << 62;

/// Packs a written `[tag, i, generation]` descriptor record into a non-zero 64-bit
/// key that preserves all 64 bits of valid view records (including `PLACED`, whose
/// `generation` has bit 31 set) while staying distinct from `0` (unset).
#[cfg(windows)]
#[inline]
fn api_record_key(tag: u32, i: u32, generation: u32) -> u64 {
    if tag == VIEW_TAG {
        let raw = (u64::from(generation) << 32) | u64::from(i);
        if raw != 0 && (generation >> KIND_SHIFT) != 3 {
            return raw;
        }
    }
    API_KEY_NON_VIEW
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = heaps
        .iter()
        .find(|h| (h.start..h.end).contains(&handle))
    else {
        return;
    };
    let at = entry.ptr;
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let samplers = heap.samplers();
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            // Read the record before `host.mirror` so a concurrent title overwrite after
            // mirroring can never be stamped into `api_key` and skipped by `sync_heaps_marked`.
            let key = (!samplers).then(|| {
                // SAFETY: `handle` lies inside `heap` (validated by `heap.index` above).
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                api_record_key(tag, i, generation)
            });
            host.mirror(index, handle, false);
            if let Some(key) = key {
                host.note_api_key(index, key);
                crate::port_descriptors::mark(handle);
            }
        }
        return;
    }
    // Renderer port #2: pending slots are also marked for when the host heap is attached.
    if !samplers {
        crate::port_descriptors::mark(handle);
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                let key = (!samplers).then(|| {
                    // SAFETY: `handle` lies inside `heap` (validated by `heap.index` above).
                    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    api_record_key(tag, i, generation)
                });
                host.mirror(index, handle, false);
                if let Some(key) = key {
                    host.note_api_key(index, key);
                    crate::port_descriptors::mark(handle);
                }
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VESPER_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VESPER_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VESPER_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VESPER_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VESPER_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// Lock-free mirror of `(rounds.0, rounds.1)` so [`sync_heaps_maintenance_step`]
/// can yield immediately when a new round is asked for without locking `SYNC_ROUNDS`.
#[cfg(windows)]
static SYNC_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static SYNC_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the heaps' records round a submission waits for is asked for
/// when the title submits it, not when our thread prepares it
/// (`VESPER_SYNC_AT_SUBMIT=0` disables; live toggleable via [`crate::toggled!`]).
#[cfg(windows)]
#[allow(dead_code)]
fn sync_at_submit() -> bool {
    crate::toggled!("VESPER_SYNC_AT_SUBMIT")
}

#[cfg(windows)]
thread_local! {
    /// The round asked for when the title submitted what this thread
    /// prepares now (0: none, ask one).
    static ROUND_FOR_THIS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Since the last line: submissions whose round was asked for when the
/// title submitted them ([`sync_at_submit`]).
#[cfg(windows)]
pub(crate) static SYNC_ASKED_AT_SUBMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What this thread prepares next was submitted with heaps' records round
/// `round` ([`ask_sync_round`]; 0: none).
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn sync_round_for_this(round: u64) {
    ROUND_FOR_THIS.set(round);
}

/// A heaps' records round asked for now, for a submission the title makes
/// now ([`sync_at_submit`]); 0 if not.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn ask_sync_round() -> u64 {
    if !sync_at_submit() || !sync_aside() || !sync_thread() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    SYNC_ASKED.store(mine, std::sync::atomic::Ordering::Release);
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    mine
}

/// Starts the background `vesper-heap-sync` thread once: whether it is alive.
#[cfg(windows)]
fn sync_thread() -> bool {
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("vesper-heap-sync".into()).spawn(|| {
            use std::sync::atomic::Ordering::{Acquire, Release};
            crate::cores::keep_on_fast_cores("vesper-heap-sync");
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over(u64);
            impl Drop for Over {
                fn drop(&mut self) {
                    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    r.1 = r.1.max(self.0);
                    SYNC_DONE.store(r.1, Release);
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            let mut last = std::time::Instant::now();
            let mut last_maint_frame: u64 = 0;
            let mut maint_pending: Vec<(usize, Vec<u32>)> = Vec::new();
            loop {
                let target = if !maint_pending.is_empty() && SYNC_ASKED.load(Acquire) <= SYNC_DONE.load(Acquire) {
                    let _maint = crate::timeline::span("the heaps' records, maintenance chunk");
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sync_heaps_maintenance_step(&mut maint_pending, true);
                    }));
                    continue;
                } else {
                    let mut r = rounds();
                    let mut target = (r.0 > r.1).then_some(r.0);
                    while target.is_none() {
                        let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                            r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                            target = (r.0 > r.1).then_some(r.0);
                            continue;
                        };
                        let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                        r = back;
                        target = (r.0 > r.1).then_some(r.0);
                        if over.timed_out() {
                            break;
                        }
                    }
                    drop(r);
                    target
                };
                {
                    let _round = crate::timeline::span(if target.is_some() {
                        "the heaps' records, for a submission"
                    } else {
                        "the heaps' records, early"
                    });
                    let _over = target.map(|t| {
                        last = std::time::Instant::now();
                        Over(t)
                    });
                    let _ = std::panic::catch_unwind(sync_heaps_marked);
                    // Signal `SYNC_DONE` before aged-slot maintenance so `vesper-submit`
                    // leaves immediately; `_over` drops before `_round`.
                }
                let frame = crate::frame::current();
                if SYNC_ASKED.load(Acquire) <= SYNC_DONE.load(Acquire)
                    && (frame != last_maint_frame || !maint_pending.is_empty())
                {
                    last_maint_frame = frame;
                    let _maint = crate::timeline::span("the heaps' records, maintenance");
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sync_heaps_maintenance_step(&mut maint_pending, true);
                    }));
                }
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    THREAD.load(std::sync::atomic::Ordering::Acquire)
}

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() || !sync_thread() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let asked = ROUND_FOR_THIS.get();
    if asked != 0 {
        SYNC_ASKED_AT_SUBMIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return SyncedHeaps(Some(asked));
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    SYNC_ASKED.store(mine, std::sync::atomic::Ordering::Release);
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    SYNC_ASKED.fetch_max(rounds.0, std::sync::atomic::Ordering::Release);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        SYNC_ASKED.fetch_max(round, std::sync::atomic::Ordering::Release);
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| from < h.end && h.start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream Vesper 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VESPER_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_marked();
    sync_heaps_maintenance_step(&mut Vec::new(), false);
    maybe_sweep_idle_views();
}

#[cfg(windows)]
fn sync_heaps_marked() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for entry in heaps.iter() {
        let (start, end, at) = (entry.start, entry.end, entry.ptr);
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        let (pages_a_job, records_a_job) = sync_jobs();
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let mut taken_in_check: Vec<(u32, u32)> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let samplers = heap.samplers();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            let mut runs = crate::port_descriptors::take(start).unwrap_or_default();
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            let pages = crate::port_descriptors::to_check(frame);
            // Filter out `copied_tabled` slots (that have no pending API key and do not
            // lie inside a fallback check page) BEFORE `plan_parts` and `changes_in_place`
            // so we skip reading/diffing 71k-90k draw-owned table slots every frame.
            if !samplers && host.copied_waits() && !runs.is_empty() {
                let start_usize = start as usize;
                let end_usize = end as usize;
                let mut check_slot_ranges: Vec<(u32, u32)> = Vec::with_capacity(pages.len());
                for &page in &pages {
                    let p_from = page.max(start_usize);
                    let p_to = page.saturating_add(crate::watch::PAGE).min(end_usize);
                    if p_from >= p_to {
                        continue;
                    }
                    let c_first = ((p_from - start_usize) as u64).div_ceil(step) as u32;
                    let c_end = (((p_to - start_usize) as u64 / step).min(u64::from(mirrored_count))) as u32;
                    if c_first < c_end {
                        check_slot_ranges.push((c_first, c_end));
                    }
                }
                let mut filtered: Vec<(u32, u32)> = Vec::with_capacity(runs.len());
                for (first, n) in runs {
                    let r_end = first.saturating_add(n).min(mirrored_count);
                    let mut s = first;
                    while s < r_end {
                        let in_check = check_slot_ranges.iter().any(|&(cf, ce)| s >= cf && s < ce);
                        if !in_check && host.copied_tabled(s, frame) && host.peek_api_key(s) == 0 {
                            host.note_tabled_skipped(s);
                            tabled += 1;
                            s += 1;
                            continue;
                        }
                        let run_start = s;
                        s += 1;
                        while s < r_end {
                            let in_check = check_slot_ranges.iter().any(|&(cf, ce)| s >= cf && s < ce);
                            if !in_check && host.copied_tabled(s, frame) && host.peek_api_key(s) == 0 {
                                break;
                            }
                            s += 1;
                        }
                        match filtered.last_mut() {
                            Some((at, len)) if *at + *len == run_start => *len += s - run_start,
                            _ => filtered.push((run_start, s - run_start)),
                        }
                    }
                }
                runs = filtered;
            }
            (parts, taken_in_check) = crate::port_descriptors::plan_parts(start, end, step, mirrored_count, &runs, &pages, crate::watch::PAGE);
        } else {
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        if parts.is_empty() {
            continue;
        }
        // The marks' runs are short: more of them a job.
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to, check) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let checking = check.then(std::time::Instant::now);
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let (records, count): (&[u8], u64) = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let at = std::time::Instant::now();
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.ns[1] += since(at);
                    // (A run of marked slots is no page; nor does it ask the guards.)
                    if !port || check {
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                    }
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    (unsafe { copied.seen(first as u32, count as usize) }, count)
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    let at = std::time::Instant::now();
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.ns[0] += since(at);
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    let at = std::time::Instant::now();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    out.ns[1] += since(at);
                    (records, count)
                };
                let at = std::time::Instant::now();
                let word_at = |slot: u32, n: usize| {
                    let off = (u64::from(slot) - first) as usize * step as usize;
                    records
                        .get(off + 4 * n..off + 4 * n + 4)
                        .and_then(|b| b.try_into().ok())
                        .map_or(0, u32::from_le_bytes)
                };
                for &index in &changed {
                    let was_tabled_skipped = !samplers && host.take_tabled_skipped(index);
                    let w0 = word_at(index, 0);
                    let w1 = word_at(index, 1);
                    let w2 = word_at(index, 2);
                    if !samplers {
                        let api = if host.peek_api_key(index) != 0 { host.take_api_key(index) } else { 0 };
                        if api != 0 && api == api_record_key(w0, w1, w2) {
                            // Our own API call just mirrored this exact record (`copied` is now updated).
                            continue;
                        }
                    }
                    if check && !was_tabled_skipped && !crate::port_descriptors::was_taken_in_check(&taken_in_check, index) {
                        // Renderer port #2's fallback: what no mark told of.
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && w0 == VIEW_TAG, host.copied_tabled(index, frame));
                    }
                    if !samplers && w0 == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(w2 >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none (or is owned by a draw's table):
                    // nothing to make or unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if w0 != VIEW_TAG && (host.shows_none(index) || host.copied_tabled(index, frame)) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if w0 != VIEW_TAG {
                        0
                    } else if w2 >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
                // Handle ABA overwrites: our API wrote a new record (setting `api_key` and
                // updating `host`), then the title overwrote the slot back to the bytes
                // already in `copied`, so `changes_in_place` did not report it as changed.
                if !samplers {
                    let first32 = first as u32;
                    let end32 = (first + count) as u32;
                    if !check {
                        let mut ci = 0usize;
                        for slot in first32..end32 {
                            while ci < changed.len() && changed[ci] < slot {
                                ci += 1;
                            }
                            if ci < changed.len() && changed[ci] == slot {
                                continue;
                            }
                            if host.peek_api_key(slot) != 0 {
                                let api = host.take_api_key(slot);
                                if api != 0 && api != api_record_key(word_at(slot, 0), word_at(slot, 1), word_at(slot, 2)) {
                                    out.make.push(slot);
                                }
                            }
                        }
                    } else if !taken_in_check.is_empty() {
                        let start_run = taken_in_check.partition_point(|&(rf, rn)| rf.saturating_add(rn) <= first32);
                        let mut ci = 0usize;
                        for &(rf, rn) in &taken_in_check[start_run..] {
                            if rf >= end32 {
                                break;
                            }
                            let lo = rf.max(first32);
                            let hi = rf.saturating_add(rn).min(end32);
                            for slot in lo..hi {
                                while ci < changed.len() && changed[ci] < slot {
                                    ci += 1;
                                }
                                if ci < changed.len() && changed[ci] == slot {
                                    continue;
                                }
                                if host.peek_api_key(slot) != 0 {
                                    let api = host.take_api_key(slot);
                                    if api != 0 && api != api_record_key(word_at(slot, 0), word_at(slot, 1), word_at(slot, 2)) {
                                        out.make.push(slot);
                                    }
                                }
                            }
                        }
                    }
                }
                out.ns[2] += since(at);
                if let Some(began) = checking {
                    crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: made");
        let chunk = make.len().div_ceil(12).clamp(16, records_a_job);
        crate::land::each_view(true, make.len().div_ceil(chunk), &|n| {
            for &index in make.chunks(chunk).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        phase.end();
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Chunked, optionally preemptible maintenance step for aged slots that waited
/// for a draw. When `preemptible` is `true`, limits each slice to `MAINT_CHUNK`
/// slots and yields immediately when `SYNC_ASKED > SYNC_DONE`.
#[cfg(windows)]
fn sync_heaps_maintenance_step(pending: &mut Vec<(usize, Vec<u32>)>, preemptible: bool) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if !sync_on() {
        pending.clear();
        return;
    }
    const MAINT_CHUNK: usize = 512;
    let demanded = || preemptible && SYNC_ASKED.load(Acquire) > SYNC_DONE.load(Acquire);
    let started = std::time::Instant::now();
    let (mut mirrored, mut tabled) = (0u64, 0u64);
    let (_, records_a_job) = sync_jobs();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mirror_before_slice = |host: &host::HostHeap, start: u64, step: u64, slice: &[u32]| -> (u64, u64) {
        if slice.is_empty() {
            return (0, 0);
        }
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let phase = crate::timeline::span("the heaps' records: those that waited");
        crate::land::each_view(true, slice.len().div_ceil(records_a_job), &|n| {
            for &index in slice.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        phase.end();
        let of_tables = of_tables.into_inner();
        (of_tables, slice.len() as u64 - of_tables)
    };

    if !pending.is_empty() {
        while let Some((at, mut slots)) = pending.pop() {
            let Some(entry) = heaps.iter().find(|h| h.ptr == at) else {
                continue;
            };
            // SAFETY: registered heap found under `SHADER_HEAPS` read lock.
            let heap = unsafe { &*(at as *const Heap) };
            let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
                continue;
            };
            let step = u64::from(step);
            if preemptible && slots.len() > MAINT_CHUNK {
                let take_at = slots.len() - MAINT_CHUNK;
                let slice = slots.split_off(take_at);
                pending.push((at, slots));
                let (t, m) = mirror_before_slice(host, entry.start, step, &slice);
                tabled += t;
                mirrored += m;
                break;
            }
            let (t, m) = mirror_before_slice(host, entry.start, step, &slots);
            tabled += t;
            mirrored += m;
            if demanded() {
                break;
            }
        }
    } else {
        for entry in heaps.iter() {
            // SAFETY: registered heaps are live (removed when dropped).
            let heap = unsafe { &*(entry.ptr as *const Heap) };
            let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
                continue;
            };
            let step = u64::from(step);
            let mut before = host.copied_before(frame);
            if !before.is_empty() {
                if preemptible && before.len() > MAINT_CHUNK {
                    let take_at = before.len() - MAINT_CHUNK;
                    let slice = before.split_off(take_at);
                    pending.push((entry.ptr, before));
                    let (t, m) = mirror_before_slice(host, entry.start, step, &slice);
                    tabled += t;
                    mirrored += m;
                    if demanded() {
                        break;
                    }
                } else {
                    let (t, m) = mirror_before_slice(host, entry.start, step, &before);
                    tabled += t;
                    mirrored += m;
                }
            }
            if demanded() {
                break;
            }
        }
    }
    drop(heaps);
    if mirrored > 0 || tabled > 0 {
        SYNCED[2].fetch_add(mirrored, Relaxed);
        SYNCED[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        SYNCED[4].fetch_add(tabled, Relaxed);
        SYNCED_KINDS[4].fetch_add(mirrored, Relaxed);
    }
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VESPER_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VESPER_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VESPER_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VESPER_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VESPER_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    crate::draw::in_place_indirect_line(frames);
    let [twins, moved, lost, exact] =
        [0, 1, 2, 3].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if exact > 0 {
        tracing::info!(
            exact,
            "raw twins made from their own dword, not on 16 bytes (VESPER_TWIN_EXACT=1), since the last line"
        );
    }
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VESPER_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let retired = RETIRED_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
    let retired_reads = RETIRED_READS.load(std::sync::atomic::Ordering::Relaxed);
    {
        let views = views_read();
        let list_len = views.list.len();
        let free_len = views.free.len();
        let shapes_len = views.shapes.len();
        if retired > 0 || retired_reads > 0 || list_len > 0 || shapes_len > 0 {
            tracing::info!(
                evict = view_evict_on(),
                list = list_len,
                free = free_len,
                shapes = shapes_len,
                retired,
                retired_reads,
                "placed-view table state"
            );
        }
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VESPER_SYNC_FINE={}, VESPER_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VESPER_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VESPER_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making; \
         {:.1} submissions whose round was asked for when the title submitted them (VESPER_SYNC_AT_SUBMIT)",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames,
        SYNC_ASKED_AT_SUBMIT.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VESPER_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VESPER_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|h| (h.ptr, unsafe { &*(h.ptr as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap with unique id `id`, if that heap still exists; it
/// stays until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(id: u64, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().find(|h| h.id == id).map(|h| f(unsafe { &*(h.ptr as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap with
/// unique id `id`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = heaps.iter().find(|h| h.id == id)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(entry.ptr as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Gives back a batch of `(heap_id, first, n)` dynamic slot ranges, taking
/// `SHADER_HEAPS` once and each host heap lock once per contiguous run.
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(items: &[(u64, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut start = 0;
    while start < items.len() {
        let id = items[start].0;
        let mut end = start + 1;
        while end < items.len() && items[end].0 == id {
            end += 1;
        }
        if let Some(entry) = heaps.iter().find(|h| h.id == id)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(entry.ptr as *const Heap) }.host.get()
        {
            host.release_many(items[start..end].iter().map(|&(_, first, n)| (first, n)));
        }
        start = end;
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|h| unsafe { &*(h.ptr as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap with
/// unique id `id`, if that heap still exists, the constant buffer view of
/// `size` bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    id: u64,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = heaps.iter().find(|h| h.id == id)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(entry.ptr as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|h| h.id != self.id);
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VESPER_VIEW_INLINE=0`: every view is an entry, as before.
/// A single slot in [`Views::list`].
struct ViewEntry {
    view: View,
    generation: u32,
    /// Last frame this entry was written or looked up; updated atomically
    /// under the read lock so hot lookups never contend for a write lock.
    last_used: std::sync::atomic::AtomicU64,
    /// False while the slot sits in [`Views::free`].
    live: bool,
    /// Recent generations of this slot retired by idle eviction (preserved
    /// across slot reuse so stale reads of a retired handle are still
    /// counted in `RETIRED_READS` even after a newer view takes the slot).
    retired_gens: [u32; 4],
    retired_next: u8,
}

impl ViewEntry {
    fn new(view: View, generation: u32, frame: u64) -> Self {
        Self {
            view,
            generation,
            last_used: std::sync::atomic::AtomicU64::new(frame),
            live: true,
            retired_gens: [0; 4],
            retired_next: 0,
        }
    }

    #[inline]
    fn note_retired(&mut self, old_generation: u32) {
        let idx = usize::from(self.retired_next) % self.retired_gens.len();
        self.retired_gens[idx] = old_generation;
        self.retired_next = ((idx + 1) % self.retired_gens.len()) as u8;
    }

    #[inline]
    fn was_retired(&self, generation: u32) -> bool {
        generation != 0 && self.retired_gens.contains(&generation)
    }

    #[inline]
    fn touch(&self, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.last_used.load(Relaxed) != frame {
            self.last_used.store(frame, Relaxed);
        }
    }
}

struct Views {
    /// Each entry's view, generation, and last-used frame.
    list: Vec<ViewEntry>,
    index: std::collections::HashMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::HashMap<Shape, u32>,
    /// Maximum number of placed-view shapes kept inline before overflowing
    /// into the evictable table.
    shape_cap: usize,
    /// Cursor for sliced idle-eviction sweeps across `list`.
    sweep_cursor: usize,
    /// Last frame a sweep slice ran, preventing repeated scans per frame
    /// under `entry()` when `free` is empty.
    last_sweep_frame: u64,
}

impl Views {
    fn with_shape_cap(shape_cap: usize) -> Self {
        Self {
            list: Vec::new(),
            index: std::collections::HashMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: std::collections::HashMap::new(),
            shape_cap: shape_cap.min(SHAPES),
            sweep_cursor: 0,
            last_sweep_frame: 0,
        }
    }
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape), idle eviction, and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> = std::sync::LazyLock::new(|| {
    let cap = if view_evict_on() {
        PLACED_SHAPE_CAP
    } else {
        SHAPES
    };
    std::sync::RwLock::new(Views::with_shape_cap(cap))
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);
/// Bounded cap on inline placed-view shapes so long sessions cannot grow
/// `shapes` / `shape_index` without bound; shapes past this cap overflow
/// into the idle-evictable table.
const PLACED_SHAPE_CAP: usize = 262_144;
/// Idle frame age before a resource-less table entry (`View::Placed` or
/// `View::Constant`) is retired and its slot recycled (~20s at 30 FPS).
const IDLE_EVICT_FRAMES: u64 = 600;
/// Minimum table size before periodic or on-insert idle eviction runs.
const EVICT_HIGH_WATER: usize = 65_536;
/// Minimum/maximum table entries inspected per sliced idle-eviction sweep.
const SWEEP_SLICE: usize = 4096;
const SWEEP_SLICE_MAX: usize = 32_768;
/// Minimum frames between periodic background sweep slices in `sync_heaps`.
const SWEEP_PERIOD_FRAMES: u64 = 4;

/// Counters for idle eviction diagnostics: retired entries and any reads
/// that hit a retired slot (expected to stay 0).
static RETIRED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RETIRED_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VESPER_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Whether idle eviction and the bounded placed-view shape cap are active
/// (`VESPER_VIEW_EVICT=0` disables both for single-binary A/B comparisons).
fn view_evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_VIEW_EVICT").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= self.shape_cap {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View, now: u64) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        let slot = &self.list[i as usize];
        slot.touch(now);
        Some([i, slot.generation])
    }

    /// Look up table entry `i` at `generation`, touching `last_used` on hit
    /// and counting any stale read of an idle-retired generation (even after
    /// the slot has been reused by a newer view).
    fn lookup_entry(&self, i: u32, generation: u32, now: u64) -> Option<View> {
        let slot = self.list.get(i as usize)?;
        if slot.live && slot.generation == generation {
            slot.touch(now);
            return Some(slot.view.clone());
        }
        if slot.was_retired(generation) {
            RETIRED_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        None
    }

    /// Retire up to `slice` idle resource-less entries (`View::Placed` or
    /// `View::Constant`) whose `last_used` is at least `idle_frames` old.
    /// Increments generation so any stale record still referencing the slot
    /// resolves to `None`.
    fn evict_idle_slice(&mut self, now: u64, idle_frames: u64, slice: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let len = self.list.len();
        if len == 0 || slice == 0 {
            return 0;
        }
        if self.sweep_cursor >= len {
            self.sweep_cursor = 0;
        }
        let steps = slice.min(len);
        let mut evicted = 0usize;
        for _ in 0..steps {
            let idx = self.sweep_cursor;
            self.sweep_cursor += 1;
            if self.sweep_cursor >= len {
                self.sweep_cursor = 0;
            }
            let slot = &mut self.list[idx];
            if !slot.live || !slot.view.is_evictable() {
                continue;
            }
            let age = now.saturating_sub(slot.last_used.load(Relaxed));
            if age < idle_frames {
                continue;
            }
            if self.index.get(&slot.view) == Some(&(idx as u32)) {
                self.index.remove(&slot.view);
            }
            let old_gen = slot.generation;
            slot.live = false;
            slot.note_retired(old_gen);
            slot.generation = ((old_gen + 1) & GENERATIONS).max(1);
            self.free.push(idx as u32);
            evicted += 1;
        }
        if evicted > 0 {
            RETIRED_TOTAL.fetch_add(evicted as u64, Relaxed);
        }
        evicted
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View, now: u64) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => {
                self.list[i as usize].touch(now);
                i
            }
            None => {
                if view_evict_on()
                    && self.free.is_empty()
                    && self.list.len() >= EVICT_HIGH_WATER
                    && self.last_sweep_frame != now
                {
                    self.last_sweep_frame = now;
                    let slice = (self.list.len() / 64).clamp(SWEEP_SLICE, SWEEP_SLICE_MAX);
                    self.evict_idle_slice(now, IDLE_EVICT_FRAMES, slice);
                }
                let i = match self.free.pop() {
                    Some(i) => {
                        let slot = &mut self.list[i as usize];
                        slot.view = view.clone();
                        slot.touch(now);
                        slot.live = true;
                        i
                    }
                    None => {
                        self.list.push(ViewEntry::new(view.clone(), 1, now));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].generation]
    }
}

/// Periodically sweeps a bounded slice of `VIEWS` from `sync_heaps` so idle
/// placed/constant entries are recycled even when no new table entries are
/// being allocated.
#[cfg(windows)]
fn maybe_sweep_idle_views() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    if !view_evict_on() {
        return;
    }
    static LAST_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
    let now = crate::frame::current();
    let prev = LAST_SWEEP_FRAME.load(Relaxed);
    if now.saturating_sub(prev) < SWEEP_PERIOD_FRAMES {
        return;
    }
    if LAST_SWEEP_FRAME
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let len = views_read().list.len();
    if len < EVICT_HIGH_WATER {
        return;
    }
    let slice = (len / 64).clamp(SWEEP_SLICE, SWEEP_SLICE_MAX);
    let mut views = views_write();
    if views.last_sweep_frame != now {
        views.last_sweep_frame = now;
        views.evict_idle_slice(now, IDLE_EVICT_FRAMES, slice);
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    let now = crate::frame::current();
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view, now) {
        return words;
    }
    views_write().entry(view, now)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VESPER_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<ViewEntry>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for entry in &views.list {
        if !entry.live {
            continue;
        }
        match entry.view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.capacity() as u64 * (size_of::<(View, u32)>() as u64 + 8)
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.capacity() as u64 * (size_of::<(Shape, u32)>() as u64 + 8),
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// Whether this view has no owning resource object and may be retired
    /// by idle eviction when stored in [`Views::list`].
    fn is_evictable(&self) -> bool {
        matches!(self, View::Placed(..) | View::Constant(..))
    }

    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = heaps.iter().find(|h| (h.start..h.end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(entry.ptr as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let slot = &views.list[i as usize];
        if !slot.live {
            continue;
        }
        let view = slot.view.clone();
        let generation = slot.generation;
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        let slot = &mut views.list[i as usize];
        slot.live = false;
        // (Below the bits that say a record is no table entry.)
        slot.generation = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => views_read().lookup_entry(i, generation, crate::frame::current()),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    static NEXT_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        id: NEXT_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push(ShaderHeap {
            start,
            end: start + size,
            ptr: at,
            id: heap.id,
        });
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's. (The case avt0m4t48 found in review on
    /// upstream descriptor fix.)
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use vesper_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let plan = crate::draw::TablePlan::new(&[range], &[], &[(1, 8)]);
        let made = state.tables(&list, &plan, true);
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {:?}", &made[..]);
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = host_heap.dynamic(1).expect("a dynamic slot");
        host_heap.release(next, 1);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || {
            VIEWS
                .read()
                .unwrap()
                .list
                .iter()
                .filter(|e| e.live && mine(&e.view))
                .count()
        };
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[cfg(windows)]
    #[test]
    fn stale_heap_id_cannot_release_or_touch_newer_heap_at_same_pointer() {
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement { address: 0, size: 0 };
        let mut raw_a = std::ptr::null();
        assert_eq!(create(desc, none, &mut raw_a), S_OK);
        let id_a = heap(raw_a).id;
        let Some(host_a) = heap(raw_a).host() else {
            assert_eq!(release(raw_a), 0);
            return; // no host GPU
        };
        let slot_a = host_a.dynamic(1).unwrap();
        assert_eq!(release(raw_a), 0);

        let mut raw_b = std::ptr::null();
        assert_eq!(create(desc, none, &mut raw_b), S_OK);
        let id_b = heap(raw_b).id;
        assert_ne!(id_a, id_b);
        let ptr_b = raw_b as usize;
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let entry = heaps.iter().find(|h| h.id == id_b).unwrap();
            assert_eq!(entry.ptr, ptr_b);
        }

        let host_b = heap(raw_b).host().unwrap();
        let count = host_b.dynamic_count();
        let all = host_b.dynamic(count).unwrap();
        assert_eq!(host_b.free_dynamic(), 0);
        assert_eq!(host_b.dynamic(1), None);

        // Stale heap id must neither release `raw_b`'s dynamic slots nor resolve `with_heap`.
        release_dynamic(id_a, all, 1);
        assert_eq!(host_b.free_dynamic(), 0);
        assert_eq!(host_b.dynamic(1), None);
        assert!(with_heap(id_a, |h| h.id).is_none());
        assert_eq!(with_heap(id_b, |h| h.id), Some(id_b));

        // The live heap id releases the slot normally.
        release_dynamic(id_b, all, 1);
        assert_eq!(host_b.free_dynamic(), 1);
        assert_eq!(host_b.dynamic(1), Some(all));

        // Batched release across mixed valid/stale ids frees multiple ranges cleanly.
        let extra = u32::from(count > 1);
        release_dynamic_batch(&[(id_a, all, 1), (id_b, all, 1), (id_b, all + 1, extra)]);
        assert_eq!(host_b.free_dynamic(), 1 + extra);
        assert_eq!(host_b.dynamic(1 + extra), Some(all));

        let _ = slot_a;
        assert_eq!(release(raw_b), 0);
    }

    #[test]
    fn placed_shape_cap_bounds_shapes_and_falls_back_to_table() {
        let mut views = Views::with_shape_cap(4);
        let mut records = Vec::new();
        for n in 0..10u32 {
            let mut resource = [0u32; 14];
            resource[0] = n;
            let mut desc = [0u32; 16];
            let addr = 0x1_0000_0000u64 + u64::from(n) * 0x1000;
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            let (shape, address) = shape_of(false, &resource, &desc);
            let view = View::Placed(false, resource, desc);
            let words = match views.shape(shape) {
                Some(s) => placed_words(s, address),
                None => views.entry(view.clone(), 1),
            };
            records.push((words, view));
        }
        assert_eq!(views.shapes.len(), 4, "shapes capped at 4");
        assert_eq!(views.list.len(), 6, "remaining 6 overflowed into table");
        for ([i, generation], expected) in records {
            let resolved = match generation >> KIND_SHIFT {
                PLACED => views.placed_of(i, generation),
                0 => views.lookup_entry(i, generation, 2),
                _ => None,
            };
            assert_eq!(resolved, Some(expected));
        }
    }

    #[test]
    fn idle_eviction_retires_stale_placed_views_and_reuses_slots() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut views = Views::with_shape_cap(0);
        let mut handles = Vec::new();
        for n in 0..100u32 {
            let mut resource = [0u32; 14];
            resource[0] = 0x1000 + n;
            let mut desc = [0u32; 16];
            desc[0] = n;
            let v = View::Placed(false, resource, desc);
            let words = views.entry(v.clone(), 10);
            handles.push((words, v));
        }
        assert_eq!(views.list.len(), 100);
        // Keep the first 10 entries active at frame 1_800.
        for ([i, generation], expected) in &handles[..10] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_800), Some(expected.clone()));
        }
        // Two sliced sweeps of 64 entries cover all 100 entries at frame 1_810.
        let evicted1 = views.evict_idle_slice(1_810, IDLE_EVICT_FRAMES, 64);
        let evicted2 = views.evict_idle_slice(1_810, IDLE_EVICT_FRAMES, 64);
        assert_eq!(evicted1 + evicted2, 90);
        assert_eq!(views.free.len(), 90);
        // Active 10 still resolve cleanly.
        for ([i, generation], expected) in &handles[..10] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_811), Some(expected.clone()));
        }
        // Retired 90 must resolve to None (never stale/wrong view) and count retired reads.
        let before_reads = RETIRED_READS.load(Relaxed);
        for ([i, generation], _) in &handles[10..] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_811), None);
        }
        assert_eq!(RETIRED_READS.load(Relaxed) - before_reads, 90);
        // Inserting 90 fresh placed views reuses all 90 recycled slots without growing `list`.
        for n in 0..90u32 {
            let mut resource = [0u32; 14];
            resource[0] = 0x2000 + n;
            let desc = [n; 16];
            let v = View::Placed(true, resource, desc);
            let [i, generation] = views.entry(v.clone(), 1_812);
            assert_eq!(views.lookup_entry(i, generation, 1_812), Some(v));
        }
        assert_eq!(views.list.len(), 100, "table did not grow past 100 slots");
        assert_eq!(views.free.len(), 0);
        // Old retired generations still fail AND still count as retired reads even after slots are reused.
        let before_reuse_reads = RETIRED_READS.load(Relaxed);
        for ([i, generation], _) in &handles[10..] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_813), None);
        }
        assert_eq!(RETIRED_READS.load(Relaxed) - before_reuse_reads, 90);
    }

    #[test]
    fn idle_eviction_never_retires_resource_views_or_samplers() {
        let mut views = Views::with_shape_cap(0);
        let srv = views.entry(View::Shader(0xdead_beef, None), 1);
        let uav = views.entry(View::Unordered(0xdead_beef, 0, None), 1);
        let sampler = views.entry(View::Sampler([1; 13]), 1);
        let console_sampler = views.entry(View::ConsoleSampler([2; 27]), 1);
        let constant = views.entry(View::Constant(0x1000, 256), 1);

        let evicted = views.evict_idle_slice(10_000, IDLE_EVICT_FRAMES, 64);
        assert_eq!(evicted, 1, "only resource-less constant/placed entry retired");
        assert!(views.lookup_entry(srv[0], srv[1], 10_001).is_some());
        assert!(views.lookup_entry(uav[0], uav[1], 10_001).is_some());
        assert!(views.lookup_entry(sampler[0], sampler[1], 10_001).is_some());
        assert!(views.lookup_entry(console_sampler[0], console_sampler[1], 10_001).is_some());
        assert_eq!(views.lookup_entry(constant[0], constant[1], 10_001), None);
    }
}
