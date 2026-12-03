//! Mesh draws on a host without mesh shaders (after ITzNomadic/VIctory and
//! DanShag/deVIant): the title's mesh program runs as a compute pass that
//! writes one record a group into a scratch buffer
//! (`victory_shader::emit::MeshExpansion`), and a draw of
//! `group_vertices` vertices an instance, one instance a group, pulls the
//! triangles from it ([`crate::pipeline::host::MeshDraw`]).
//!
//! Each host list takes one buffer of a small ring
//! (`VICTORY_MESH_EXPANSION_MB`, default 128 MiB split over two), so the
//! list before it may still read its own while this one writes. Every
//! expanded draw writes its records from the start of the buffer: the
//! transition back to unordered access orders the writes after the last
//! draw's reads.
//!
//! `VICTORY_MESH_BATCH=1` (off; for vkd3d-proton, where a UAV barrier is a
//! global memory barrier and states are not checked) gives each draw its own
//! place in the buffer, growing, and keeps the buffer in the unordered
//! state: a draw's records are read in place after one UAV barrier, and the
//! next draw's pass writes elsewhere, so the transition back is gone and
//! the buffer is only waited for when it wraps. A list leaves the buffer in
//! the common state where the next expects it. An indirect draw has no
//! known size: with `VICTORY_MESH_BATCH_KB` (0, off) it gets that many KiB
//! and runs empty past them, otherwise it takes the whole buffer as before.
//!
//! `VICTORY_MESH_EXPANSION_SKIP` (comma separated 16-digit shader hashes)
//! leaves the mesh pipelines using such a mesh or pixel shader unexpanded,
//! refused as without expansion: their draws are dropped.
//!
//! An indirect mesh draw (one record, no count) is turned on the GPU by a
//! small pass of ours into a dispatch and a draw; one that asks for more
//! groups than the buffer holds runs empty. The pass counts what it read
//! into a mapped buffer of ours ([`indirect_line`]): the draws it emptied
//! for want of room were not counted anywhere before (the faces of the
//! close, detailed models, 2026-12-02: drawn through the title's
//! pre-skinned meshlet cull 9f017d90 and one indirect record, and lost
//! where the distant model with fewer meshlets is drawn).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

/// Draws expanded directly and indirectly, groups run, and draws dropped
/// for want of room.
pub(crate) static DIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static TOO_BIG: AtomicU64 = AtomicU64::new(0);
/// Draws given a place of their own, runs between waits for the buffer, and
/// barriers recorded.
pub(crate) static BATCHED: AtomicU64 = AtomicU64::new(0);
pub(crate) static BATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static BARRIERS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_MESH_BATCH=1`: see the top.
pub(crate) fn batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_BATCH").is_some_and(|v| v == "1"))
}

/// Bytes an indirect draw gets under the batch (0: the whole buffer).
pub(crate) fn chunk() -> u64 {
    static KB: OnceLock<u64> = OnceLock::new();
    *KB.get_or_init(|| {
        std::env::var("VICTORY_MESH_BATCH_KB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            << 10
    })
}

/// One buffer of the ring: the records, and the arguments of an indirect
/// draw (a dispatch at 0, a draw at 16).
pub(crate) struct Scratch {
    pub(crate) records: ID3D12Resource,
    pub(crate) args: ID3D12Resource,
    pub(crate) bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

/// A list's buffer and the states this list has put its parts in.
pub(crate) struct Slot {
    pub(crate) scratch: Arc<Scratch>,
    records: D3D12_RESOURCE_STATES,
    args: D3D12_RESOURCE_STATES,
    /// Where the next draw's records go under the batch.
    offset: u64,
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
                        args: h.uav_buffer(256)?,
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

/// Words the indirect arguments pass adds to (never zeroed; the frame line
/// takes differences): see `ARGS`.
const STAT_WORDS: usize = 8;
/// The counts buffer's bytes: the words above, then two a traced pipeline
/// (`crate::meshtrace`): its draws that asked for any group, and the groups.
const STAT_BYTES: usize = 4096;

/// The mapped buffer of those words, shared by every list (atomics only).
struct Stats {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded; the mapping lives as long as the
// buffer, and only GPU atomics write it.
unsafe impl Send for Stats {}
// SAFETY: as above.
unsafe impl Sync for Stats {}

fn stats() -> Option<&'static Stats> {
    static STATS: OnceLock<Option<Stats>> = OnceLock::new();
    STATS
        .get_or_init(|| {
            let (buffer, data) = host()?.shared_buffer(STAT_BYTES as u64)?;
            crate::host::name(&buffer, || "mesh expansion indirect counts".into());
            // SAFETY: the buffer's own mapped words, before any pass uses them.
            unsafe { std::ptr::write_bytes(data, 0, STAT_BYTES) };
            Some(Stats {
                buffer,
                data: data as usize,
            })
        })
        .as_ref()
}

/// What tells a list's first expanded draw (`HostList::first_use`).
const FIRST_USE: usize = usize::MAX - 0x6d65;

/// The list's buffer, taken from the ring on its first expanded draw.
pub(crate) fn slot<'a>(list: &HostList, slot: &'a mut Option<Slot>) -> Option<&'a mut Slot> {
    if list.first_use(FIRST_USE) || slot.is_none() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let ring = ring()?;
        let scratch = ring[NEXT.fetch_add(1, Ordering::Relaxed) % ring.len()].clone();
        list.keep(&scratch.records);
        list.keep(&scratch.args);
        *slot = Some(Slot {
            scratch,
            records: D3D12_RESOURCE_STATE_COMMON,
            args: D3D12_RESOURCE_STATE_COMMON,
            offset: 0,
        });
        BATCHES.fetch_add(1, Ordering::Relaxed);
    }
    slot.as_mut()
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
        BARRIERS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; the barriers name live resources in the
        // states this list left them in.
        unsafe { list.list.ResourceBarrier(&b) };
    }
}

impl Slot {
    /// Before the expansion pass: the records writable, after the
    /// previous draw's reads.
    pub(crate) fn for_writes(&mut self, list: &HostList) {
        let records = self.scratch.records.clone();
        // Under the batch it may still be read from earlier draws.
        let wait = batch_on() && self.records == D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barriers(
            list,
            &mut [(
                &records,
                &mut self.records,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
            wait,
        );
        if batch_on() {
            self.offset = self.scratch.bytes;
        }
    }

    /// Under the batch: a place of `need` bytes for a draw's records, the
    /// buffer writable; at the start, after the draws before it, if it is
    /// full.
    pub(crate) fn reserve(&mut self, list: &HostList, need: u64) -> u64 {
        let need = need.max(1).next_multiple_of(256);
        let wrap = self.offset + need > self.scratch.bytes;
        let wait = wrap && self.records == D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let records = self.scratch.records.clone();
        barriers(
            list,
            &mut [(
                &records,
                &mut self.records,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
            wait,
        );
        if wrap {
            self.offset = 0;
            BATCHES.fetch_add(1, Ordering::Relaxed);
        }
        let at = self.offset;
        self.offset += need;
        BATCHED.fetch_add(1, Ordering::Relaxed);
        at
    }

    /// Under the batch, before the draw: the pass's writes seen by it, the
    /// buffer left as it is.
    pub(crate) fn batch_reads(&mut self, list: &HostList) {
        let records = self.scratch.records.clone();
        barriers(
            list,
            &mut [(
                &records,
                &mut self.records,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
            true,
        );
    }

    /// For the list's close: the buffers' states as the list leaves them.
    pub(crate) fn left(&self) -> [(ID3D12Resource, D3D12_RESOURCE_STATES); 2] {
        [
            (self.scratch.records.clone(), self.records),
            (self.scratch.args.clone(), self.args),
        ]
    }

    /// Before the draw: the records readable by the vertex stage, after
    /// the pass's writes.
    pub(crate) fn for_reads(&mut self, list: &HostList) {
        let records = self.scratch.records.clone();
        barriers(
            list,
            &mut [(
                &records,
                &mut self.records,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )],
            false,
        );
    }

    /// The arguments of an indirect expanded draw: our pass reads the
    /// title's record at `source` (4-byte aligned) and writes a dispatch
    /// of the expansion pass and a draw of its triangles, both empty if
    /// the record asks for more groups than the buffer holds. Leaves the
    /// arguments readable as such. Binds a compute pipeline of its own:
    /// the caller binds again after it.
    /// `counter`: the traced pipeline's counter slot (`crate::meshtrace`),
    /// `u32::MAX` for none.
    pub(crate) fn indirect_args(
        &mut self,
        list: &HostList,
        source: u64,
        room: u64,
        group_bytes: u32,
        group_vertices: u32,
        counter: u32,
    ) -> bool {
        let Some(a) = args_pass() else {
            return false;
        };
        let most = (room / u64::from(group_bytes.max(1))).min(u64::from(u32::MAX)) as u32;
        let args = self.scratch.args.clone();
        barriers(
            list,
            &mut [(&args, &mut self.args, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
            true,
        );
        // Without the counts buffer, no slot: the arguments' end is small.
        let counter = if stats().is_some() { counter } else { u32::MAX };
        let constants = [
            group_vertices,
            most,
            crate::pipeline::host::live_indirect_mode(),
            counter,
        ];
        // SAFETY: an open list; our root signature and pipeline; `source`
        // is a live title buffer copy, the arguments ours. Without the
        // counts buffer the pass counts into the unused end of the
        // arguments (past the draw at 16).
        unsafe {
            let l = &list.list;
            let counts = match stats() {
                Some(st) => {
                    list.keep(&st.buffer);
                    st.buffer.GetGPUVirtualAddress()
                }
                None => args.GetGPUVirtualAddress() + 128,
            };
            l.SetComputeRootSignature(&a.root);
            l.SetPipelineState(&a.pso);
            l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, source);
            l.SetComputeRootUnorderedAccessView(2, args.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(3, counts);
            l.Dispatch(1, 1, 1);
        }
        barriers(
            list,
            &mut [(
                &args,
                &mut self.args,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )],
            true,
        );
        true
    }
}

const ARGS: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Draw : register(b0) {
    uint group_vertices;
    uint most;
    // 0: the title's x, y, z as they are; 1: their product along x (one
    // record a group, as the expansion indexes them by group x alone);
    // 2: x alone (the record read as the console's one-dimensional count).
    uint mode;
    // The traced pipeline's counter slot (`crate::meshtrace`), or ~0.
    uint slot;
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
// Counts, added to and never zeroed (the frame line takes differences):
// 0 draws read, 1 emptied for want of room (more groups than `most`),
// 2 emptied as too large to dispatch, 3 records with y or z above 1 (the
// expansion indexes records by group x alone: under mode 0 those groups
// share records), 4 groups asked in all (clamped to 2^20 a draw), 5 the
// largest count asked, 6 the largest emptied for room, 7 records of 0;
// from word 8, two a traced pipeline's slot: draws asking for any group,
// groups asked (clamped to 2^20 a draw).
RWByteAddressBuffer counts : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = src.Load3(0);
    uint was;
    counts.InterlockedAdd(0, 1u, was);
    if (mode != 2u && (g.y > 1u || g.z > 1u)) {
        counts.InterlockedAdd(12, 1u, was);
    }
    if (mode == 2u) {
        g = uint3(g.x, 1u, 1u);
    }
    bool fits = g.x <= 65535u && g.y <= 65535u && g.z <= 65535u;
    uint n = fits ? g.x * g.y * g.z : 0xffffffffu;
    counts.InterlockedAdd(16, min(n, 1u << 20), was);
    counts.InterlockedMax(20, n, was);
    if (slot < 480u && n > 0u) {
        counts.InterlockedAdd(32 + slot * 8, 1u, was);
        counts.InterlockedAdd(36 + slot * 8, min(n, 1u << 20), was);
    }
    if (n == 0u) {
        counts.InterlockedAdd(28, 1u, was);
    }
    if (mode == 1u && n <= 65535u) {
        g = uint3(n, 1u, 1u);
    }
    if (n > most) {
        counts.InterlockedAdd(4, 1u, was);
        counts.InterlockedMax(24, n, was);
    } else if (mode != 0u && n > 65535u) {
        counts.InterlockedAdd(8, 1u, was);
    }
    if (n > most || (mode != 0u && n > 65535u)) {
        g = uint3(0, 0, 0);
        n = 0;
    }
    dst.Store3(0, g);
    dst.Store4(16, uint4(group_vertices, n, 0, 0));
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
    // SAFETY: the source and names live through the call; out pointers ours.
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
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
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

/// For the frame line: what the indirect arguments pass counted since the
/// last call (see `ARGS`), told only when it read any draw.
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
    let largest_emptied_changed = now[6] != last[6];
    *last = now;
    if d[0] == 0.0 {
        return;
    }
    let mib = ring().map_or(0, |r| r[0].bytes >> 20);
    let line = format!(
        "indirect expanded mesh draws per frame: {:.0} read, {:.2} emptied for want of room ({mib} MiB a buffer, \
         VICTORY_MESH_EXPANSION_MB), {:.2} too large to dispatch, {:.2} with y or z above 1, {:.0} empty records, \
         {:.0} groups asked; the largest count asked so far {}, the largest emptied for room {}",
        d[0], d[1], d[2], d[3], d[7], d[4], now[5], now[6]
    );
    if d[1] > 0.0 || largest_emptied_changed {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
}

/// For the frame line: expanded draws (direct, indirect), groups, draws
/// too big for the buffer, draws placed, runs between waits and barriers, since the last call.
pub(crate) fn take_counts() -> [u64; 7] {
    [
        &DIRECT, &INDIRECT, &GROUPS, &TOO_BIG, &BATCHED, &BATCHES, &BARRIERS,
    ]
    .map(|c| c.swap(0, Ordering::Relaxed))
}
