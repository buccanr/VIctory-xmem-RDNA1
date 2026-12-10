//! Mesh draws on a host without mesh shaders (`VICTORY_MESH_EXPANSION=1`,
//! after ITzNomadic/VIctory and DanShag/deVIant).
//! The title's mesh program runs as a compute pass. It writes one record
//! per group into a scratch buffer (`victory_shader::emit::MeshExpansion`).
//! Then a draw pulls the triangles from it: one instance per group,
//! `group_vertices` vertices per instance
//! ([`crate::pipeline::host::MeshDraw`]).
//!
//! Expanded draws are batched in windows. A window is a run of expanded
//! draws on one title list, with nothing in between that could write what
//! they read. It holds at most `VICTORY_MESH_WINDOW` draws (default 64).
//!
//! A window uses one buffer of a small ring (`VICTORY_MESH_EXPANSION_MB`,
//! default 128 MiB split over two). It is recorded on three host lists,
//! which run in this order:
//! 1. The arguments list: one arguments pass per draw, with no barriers
//!    between them. Each pass takes space for its draw's records from the
//!    window's counter. It writes the start of that space into the draw's
//!    header, and writes the draw's dispatch and draw arguments.
//! 2. The expansion list: one expansion pass per draw, no barriers between.
//! 3. The title list, cut where the window opened, with the draws.
//!
//! Before windows, every draw paid three barriers and a render pass break
//! (RGP, RX 5700, 2026-12-10: 13-17 us per draw, ~7,000 draws per frame).
//! A window pays one barrier per stage.
//!
//! An indirect mesh draw (one record, no count) is turned into a dispatch
//! and a draw on the GPU. If it asks for more groups than the buffer, or
//! than what is left in its window, it runs empty.
//! The pass writes counts into a mapped buffer ([`indirect_line`]), so
//! emptied draws show in the log. Before, they were lost silently: on
//! 2026-12-02 the faces of close, detailed models went missing this way
//! (pre-skinned meshlet cull 9f017d90, one indirect record).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

/// Counters: direct draws, indirect draws, groups run, and draws dropped
/// for lack of room.
pub(crate) static DIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static TOO_BIG: AtomicU64 = AtomicU64::new(0);

/// One buffer of the ring.
/// `records`: one 16-byte header per draw, then the records. Word 0 of a
/// header is the offset of the draw's records, relative to the header.
/// `args`: per draw k, a dispatch at 32 k and a draw at 32 k + 16. The
/// window's allocation counter comes after them.
pub(crate) struct Scratch {
    pub(crate) records: ID3D12Resource,
    pub(crate) args: ID3D12Resource,
    pub(crate) bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

/// The maximum number of draws in a window (`VICTORY_MESH_WINDOW`,
/// default 64). At 128, the heaviest open-world frames (about 40,000 groups)
/// sometimes filled a window's half of the buffer, and a few draws were
/// emptied. At 64, none were, with the same FPS (RX 5700, 2026-12-10).
pub(crate) fn window_draws() -> u32 {
    static DRAWS: OnceLock<u32> = OnceLock::new();
    *DRAWS.get_or_init(|| {
        std::env::var("VICTORY_MESH_WINDOW")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(64)
            .clamp(1, 1024)
    })
}

const RING: usize = 2;

fn ring() -> Option<&'static [Arc<Scratch>]> {
    static RING_: OnceLock<Option<Vec<Arc<Scratch>>>> = OnceLock::new();
    RING_
        .get_or_init(|| {
            let mb = std::env::var("VICTORY_MESH_EXPANSION_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(128)
                .clamp(8, 2048);
            let bytes = (mb << 20) / RING as u64;
            let h = host()?;
            let made: Option<Vec<_>> = (0..RING)
                .map(|_| {
                    Some(Arc::new(Scratch {
                        records: h.uav_buffer(bytes)?,
                        args: h.uav_buffer(u64::from(window_draws()) * 32 + 256)?,
                        bytes,
                    }))
                })
                .collect();
            match &made {
                Some(_) => {
                    tracing::info!(buffers = RING, mib = bytes >> 20, "mesh expansion scratch")
                }
                None => {
                    tracing::warn!("no mesh expansion scratch: expanded mesh draws are dropped")
                }
            }
            made
        })
        .as_deref()
}

/// Counters the arguments pass adds to (see `ARGS`).
/// They are never reset. The frame line uses the difference.
const STAT_WORDS: usize = 8;
const STAT_BYTES: usize = STAT_WORDS * 4;

/// The mapped buffer that holds those counters. All lists share it and
/// only write it with atomics.
struct Stats {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded. The mapping lives as long as
// the buffer, and only GPU atomics write it.
unsafe impl Send for Stats {}
// SAFETY: as above.
unsafe impl Sync for Stats {}

fn stats() -> Option<&'static Stats> {
    static STATS: OnceLock<Option<Stats>> = OnceLock::new();
    STATS
        .get_or_init(|| {
            let (buffer, data) = host()?.shared_buffer(STAT_BYTES as u64)?;
            crate::host::name(&buffer, || "mesh expansion indirect counts".into());
            // SAFETY: the buffer's own mapped words. No pass uses them yet.
            unsafe { std::ptr::write_bytes(data, 0, STAT_BYTES) };
            Some(Stats {
                buffer,
                data: data as usize,
            })
        })
        .as_ref()
}

/// The offset of the records in a buffer: after the headers, 256-aligned.
fn records_start() -> u64 {
    (u64::from(window_draws()) * 16).next_multiple_of(256)
}

/// Takes the next buffer of the ring for a window.
/// Each window can use the whole buffer. Windows run in submission order,
/// and every host list returns the buffers to the common state when it
/// closes (`HostList::mesh_left`). Those transitions make earlier reads
/// finish before the next window writes.
pub(crate) fn take_scratch(list: &HostList) -> Option<Arc<Scratch>> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let ring = ring()?;
    let scratch = ring[NEXT.fetch_add(1, Ordering::Relaxed) % ring.len()].clone();
    list.keep(&scratch.records);
    list.keep(&scratch.args);
    Some(scratch)
}

/// The state of a window's buffers on one host list.
/// Every list starts in the common state.
#[derive(Clone, Copy)]
pub(crate) struct States {
    records: D3D12_RESOURCE_STATES,
    args: D3D12_RESOURCE_STATES,
}

impl Default for States {
    fn default() -> Self {
        Self {
            records: D3D12_RESOURCE_STATE_COMMON,
            args: D3D12_RESOURCE_STATE_COMMON,
        }
    }
}

impl States {
    /// Moves the buffers to the `records` and `args` states on `list`.
    /// With `uav`, adds a UAV barrier first.
    /// Notes the final states so the list's close can reset them.
    pub(crate) fn want(
        &mut self,
        list: &HostList,
        scratch: &Scratch,
        records: D3D12_RESOURCE_STATES,
        args: D3D12_RESOURCE_STATES,
        uav: bool,
    ) {
        barriers(
            list,
            &mut [
                (&scratch.records, &mut self.records, records),
                (&scratch.args, &mut self.args, args),
            ],
            uav,
        );
        list.mesh_left([
            (scratch.records.clone(), self.records),
            (scratch.args.clone(), self.args),
        ]);
    }
}

fn barriers(
    list: &HostList,
    wanted: &mut [(
        &ID3D12Resource,
        &mut D3D12_RESOURCE_STATES,
        D3D12_RESOURCE_STATES,
    )],
    uav: bool,
) {
    let mut b = Vec::with_capacity(wanted.len() + 1);
    if uav {
        b.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        });
    }
    for (resource, state, after) in wanted.iter_mut() {
        if **state != *after {
            b.push(transition(resource, **state, *after));
            **state = *after;
        }
    }
    if !b.is_empty() {
        // SAFETY: the list is open. The barriers name live resources in the
        // states this list left them in.
        unsafe { list.list.ResourceBarrier(&b) };
    }
}

/// The address of the header of draw `slot`.
/// The expansion pass and the draw both get it as their root view.
pub(crate) fn header(scratch: &Scratch, slot: u32) -> u64 {
    // SAFETY: the buffer is alive.
    unsafe { scratch.records.GetGPUVirtualAddress() + u64::from(slot) * 16 }
}

/// The offset of draw `slot`'s dispatch arguments. Its draw arguments are
/// 16 bytes after.
pub(crate) fn dispatch_at(slot: u32) -> u64 {
    u64::from(slot) * 32
}

/// Records an arguments pass on `list`. The buffers must be writable.
/// With `slot: None`, it clears the window's allocation counter. A UAV
/// barrier must follow before the first draw's pass.
/// Otherwise it prepares draw `slot`. `work` is `Ok(groups)`, or
/// `Err(address)` of the title's indirect record.
/// The pass takes space for the draw's records and writes its offset into
/// the header. It writes the dispatch and draw arguments. A draw that does
/// not fit in the space left is emptied and counted.
/// It binds its own compute pipeline.
pub(crate) fn args_pass_for(
    list: &HostList,
    scratch: &Scratch,
    slot: Option<u32>,
    work: Result<u32, u64>,
    group_vertices: u32,
    group_bytes: u32,
) -> bool {
    let Some(a) = args_pass() else {
        return false;
    };
    let start = records_start();
    let room_units = (scratch.bytes.saturating_sub(start) / 256).min(u64::from(u32::MAX)) as u32;
    let constants = [
        slot.unwrap_or(u32::MAX),
        group_vertices,
        group_bytes,
        match work {
            Ok(groups) => groups,
            Err(_) => u32::MAX,
        },
        window_draws(),
        room_units,
        start as u32,
    ];
    // SAFETY: the list is open, and the root signature and pipeline are
    // ours. The source is a live title buffer. For a direct draw or the
    // reset it is our own arguments buffer, which is not read.
    unsafe {
        let l = &list.list;
        let counts = match stats() {
            Some(st) => {
                list.keep(&st.buffer);
                st.buffer.GetGPUVirtualAddress()
            }
            None => scratch.args.GetGPUVirtualAddress() + u64::from(window_draws()) * 32 + 64,
        };
        let source = match work {
            Err(address) => address,
            Ok(_) => scratch.args.GetGPUVirtualAddress(),
        };
        l.SetComputeRootSignature(&a.root);
        l.SetPipelineState(&a.pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, source);
        l.SetComputeRootUnorderedAccessView(2, scratch.args.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, counts);
        l.SetComputeRootUnorderedAccessView(4, scratch.records.GetGPUVirtualAddress());
        l.Dispatch(1, 1, 1);
    }
    true
}

const ARGS: &str = r#"
#define RS "RootConstants(num32BitConstants=7, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Draw : register(b0) {
    uint slot;            // the draw's place in its window; ~0: clear the counter
    uint group_vertices;
    uint group_bytes;
    uint direct;          // groups of a direct draw; ~0: read the title's record
    uint heads;           // headers a window has (the counter is at 32 heads)
    uint room;            // 256-byte units of records a window has
    uint start;           // where the records start, in bytes
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer args : register(u0);
// Counters. They are never reset; the frame line uses the difference.
// 0: draws read.
// 1: draws emptied for lack of room (more groups than `most`, or a
//    dimension above 65535).
// 2: records with y or z above 1. The expansion indexes records by group x
//    only, so those groups share records.
// 3: groups asked in total (at most 2^20 per draw).
// 4: the largest count asked.
// 5: the largest count emptied for lack of room.
// 6: records of 0 groups.
// 7: draws emptied because their window had no room left.
RWByteAddressBuffer counts : register(u1);
RWByteAddressBuffer records : register(u2);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint was;
    if (slot == 0xffffffffu) {
        args.Store(heads * 32u, 0u);
        return;
    }
    uint3 g = direct == 0xffffffffu ? src.Load3(0) : uint3(direct, 1u, 1u);
    counts.InterlockedAdd(0, 1u, was);
    if (g.y > 1u || g.z > 1u) {
        counts.InterlockedAdd(8, 1u, was);
    }
    bool fits = g.x <= 65535u && g.y <= 65535u && g.z <= 65535u;
    uint n = fits ? g.x * g.y * g.z : 0xffffffffu;
    counts.InterlockedAdd(12, min(n, 1u << 20), was);
    counts.InterlockedMax(16, n, was);
    if (n == 0u) {
        counts.InterlockedAdd(24, 1u, was);
    }
    uint most = (room * 256u) / max(group_bytes, 1u);
    if (n > most) {
        counts.InterlockedAdd(4, 1u, was);
        counts.InterlockedMax(20, n, was);
        g = uint3(0, 0, 0);
        n = 0;
    }
    uint at = 0u;
    if (n != 0u) {
        uint units = (n * group_bytes + 255u) / 256u;
        args.InterlockedAdd(heads * 32u, units, at);
        if (at > room || units > room - at) {
            counts.InterlockedAdd(28, 1u, was);
            g = uint3(0, 0, 0);
            n = 0;
            at = 0u;
        }
    }
    records.Store(slot * 16u, start + at * 256u - slot * 16u);
    args.Store3(slot * 32u, g);
    args.Store4(slot * 32u + 16u, uint4(group_vertices, n, 0, 0));
}
"#;

struct ArgsPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for ArgsPass {}
// SAFETY: as above.
unsafe impl Sync for ArgsPass {}

fn args_pass() -> Option<&'static ArgsPass> {
    static PASS: OnceLock<Option<ArgsPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let made = make_args_pass();
        if let Err(e) = &made {
            tracing::warn!(error = %e, "no indirect mesh expansion pass: indirect expanded mesh draws are dropped");
        }
        made.ok()
    })
    .as_ref()
}

fn make_args_pass() -> windows::core::Result<ArgsPass> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names outlive the call. The out pointers are
    // ours.
    let compiled = unsafe {
        D3DCompile(
            ARGS.as_ptr().cast(),
            ARGS.len(),
            s!("mesh_args"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("mesh args pass: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes. The root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        crate::host::name(&pso, || "mesh expansion arguments".into());
        Ok(ArgsPass { root, pso })
    }
}

/// For the frame line: what the arguments pass counted since the last call
/// (see `ARGS`). Logs only when it read at least one draw.
pub(crate) fn indirect_line(frames: f64) {
    use std::sync::Mutex;
    static LAST: Mutex<[u32; STAT_WORDS]> = Mutex::new([0; STAT_WORDS]);
    let Some(st) = stats() else {
        return;
    };
    let mut now = [0u32; STAT_WORDS];
    for (k, w) in now.iter_mut().enumerate() {
        // SAFETY: the buffer's own mapped words, which only GPU atomics write.
        *w = unsafe { (st.data as *const u32).add(k).read_volatile() };
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: Vec<f64> = (0..STAT_WORDS)
        .map(|k| f64::from(now[k].wrapping_sub(last[k])) / frames.max(1.0))
        .collect();
    let largest_emptied_changed = now[5] != last[5];
    *last = now;
    if d[0] == 0.0 {
        return;
    }
    let mib = ring().map_or(0, |r| r[0].bytes >> 20);
    let line = format!(
        "expanded mesh draws per frame: {:.0} read, {:.2} emptied for want of room ({mib} MiB a buffer, \
         VICTORY_MESH_EXPANSION_MB), {:.2} emptied for want of room left in their window, {:.2} with y or z \
         above 1, {:.0} empty records, {:.0} groups asked; the largest count asked so far {}, the largest \
         emptied for room {}",
        d[0], d[1], d[7], d[2], d[6], d[3], now[4], now[5]
    );
    if d[1] > 0.0 || d[7] > 0.0 || largest_emptied_changed {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
}

/// For the frame line: direct and indirect expanded draws, groups, and
/// draws too big for the buffer, since the last call.
pub(crate) fn take_counts() -> [u64; 4] {
    [&DIRECT, &INDIRECT, &GROUPS, &TOO_BIG].map(|c| c.swap(0, Ordering::Relaxed))
}

/// Named spans around the expansion's GPU work (`VICTORY_MESH_MARKERS=1`).
/// vkd3d-proton turns them into debug labels. In a Radeon GPU Profiler
/// capture, they show as user events.
pub(crate) fn begin_marker(list: &HostList, name: &'static std::ffi::CStr) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("VICTORY_MESH_MARKERS")) {
        return;
    }
    let bytes = name.to_bytes_with_nul();
    // SAFETY: the list is open. Metadata 1 is a nul-terminated ANSI string.
    unsafe { list.list.BeginEvent(1, Some(bytes.as_ptr().cast()), bytes.len() as u32) };
    MARKED.with(|m| m.set(m.get() + 1));
}

/// Ends the span [`begin_marker`] opened, if it opened one.
pub(crate) fn end_marker(list: &HostList) {
    MARKED.with(|m| {
        if m.get() > 0 {
            m.set(m.get() - 1);
            // SAFETY: the list is open and one of our spans is open.
            unsafe { list.list.EndEvent() };
        }
    });
}

thread_local! {
    static MARKED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
