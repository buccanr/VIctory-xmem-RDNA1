//! A compute meshlet and a vertex shader which pulls its triangle corners,
//! for hosts without mesh shaders (after ITzNomadic/VIctory, from
//! DanShag/deVIant, GPLv3).
//! The device buffer contains one fixed-size record per dispatched group.

use super::HostShader;
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;
use crate::ShaderError;
use crate::native::{HwStage, StageIo};

/// The compute UAV and the raster vertex SRV in the translator's root space.
pub const SLOT_MESH_DATA: u8 = 251;
pub(super) const CULLED: u32 = 1 << 31;
const CLIP_VECTOR_0: u32 = 1 << 22;

pub struct MeshExpansion {
    pub compute: HostShader,
    pub vertex: HostShader,
    pub bytes_per_group: u32,
    pub vertices_per_group: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub bytes_per_group: u32,
    pub vertices: u32,
    pub primitives: u32,
    pub clip_columns: u8,
    vertex_stride: u32,
}

impl Layout {
    pub(super) fn new(
        io: &StageIo,
        outputs: &[SigElement],
        prims: &[SigElement],
    ) -> Result<Self, ShaderError> {
        let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
        let StageIo::Ms(mesh) = io else {
            return Err(unsupported("mesh expansion of a non-mesh program"));
        };
        if mesh.topology != 2
            || mesh.lds_bytes != 0
            || !prims.is_empty()
            || !(1..=128).contains(&mesh.threads)
            || !(1..=256).contains(&mesh.max_vertices)
            || !(1..=256).contains(&mesh.max_primitives)
            || outputs
                .iter()
                .any(|e| !matches!(e.kind, 0 | 3 | 6) || e.row.is_none_or(|r| r >= 32))
            || !outputs
                .iter()
                .any(|e| e.kind == 3 && e.comp == 9 && e.col == 0 && e.cols == 4)
        {
            return Err(unsupported(
                "mesh expansion requires triangle output, a position and no LDS or primitive attributes",
            ));
        }
        // PA_CL_VS_OUT_CNTL: a dense set of enabled clip planes in the
        // first distance vector, with no preceding miscellaneous export.
        // The existing pos1 mapping uses this order. Match the physical
        // mask to the DXIL signature before relying on it.
        let mut clip = outputs.iter().filter(|e| e.kind == 6);
        let clip_columns = match clip.next() {
            None if mesh.clip_cntl == 0 => 0,
            Some(e)
                if e.comp == 9
                    && !e.half
                    && e.index == 0
                    && (1..=4).contains(&e.cols)
                    && clip.next().is_none()
                    && mesh.clip_cntl == (CLIP_VECTOR_0 | ((1u32 << e.cols) - 1)) =>
            {
                e.cols
            }
            _ => {
                return Err(unsupported(
                    "a mesh clip mask outside the first packed distance vector",
                ));
            }
        };
        let rows = outputs.iter().filter_map(|e| e.row).max().unwrap_or(0) + 1;
        let vertex_stride = (1 + u32::from(clip_columns != 0)) * 4 + rows * 16;
        Ok(Self {
            bytes_per_group: mesh.max_primitives * 4 + mesh.max_vertices * vertex_stride,
            vertices: mesh.max_vertices,
            primitives: mesh.max_primitives,
            clip_columns,
            vertex_stride,
        })
    }

    /// The byte offset of `group`'s record from the root view.
    /// Word 0 at the root view is the offset of the draw's records. The
    /// host's arguments pass writes it (`victory-gpu`'s `mesh_expansion`).
    /// This lets many draws share one buffer, even when the CPU does not
    /// know how many groups each draw has.
    /// `uav`: read through the compute pass's UAV; otherwise through the
    /// vertex shader's SRV.
    pub(super) fn group_base(self, s: &mut Shader, group: V, uav: bool) -> V {
        let b = s.entry;
        let handle = if uav {
            s.root_uav_handle(SLOT_MESH_DATA)
        } else {
            s.root_srv_handle(SLOT_MESH_DATA)
        };
        let zero = s.m.i32(0);
        let first = load_from(s, b, handle, zero, 1);
        let first = word(s, b, first, 0);
        let stride = s.m.i32(self.bytes_per_group);
        let step = s.m.bin(b, Bin::Mul, group, stride);
        s.m.bin(b, Bin::Add, first, step)
    }

    pub(super) fn primitive_at(self, s: &mut Shader, block: usize, base: V, primitive: V) -> V {
        offset(s, block, base, primitive, 4, 0)
    }

    /// The first dword is zero until this invocation exports all of position.
    pub(super) fn vertex_at(self, s: &mut Shader, block: usize, base: V, vertex: V) -> V {
        offset(
            s,
            block,
            base,
            vertex,
            self.vertex_stride,
            self.primitives * 4,
        )
    }

    pub(super) fn component(self, e: &SigElement, col: u8) -> u32 {
        4 * (1 + u32::from(self.clip_columns != 0))
            + e.row.expect("packed mesh output") * 16
            + u32::from(e.col + col) * 4
    }

    pub(super) fn clear_vertex(self, s: &mut Shader, block: usize, at: V) {
        let zero = s.m.i32(0);
        if self.clip_columns == 0 {
            write(s, block, at, zero);
        } else {
            write_words(s, block, at, &[zero, zero]);
        }
    }
}

fn offset(s: &mut Shader, block: usize, base: V, index: V, stride: u32, tail: u32) -> V {
    let stride = s.m.i32(stride);
    let step = s.m.bin(block, Bin::Mul, index, stride);
    let at = s.m.bin(block, Bin::Add, base, step);
    let tail = s.m.i32(tail);
    s.m.bin(block, Bin::Add, at, tail)
}

pub(super) fn write(s: &mut Shader, block: usize, at: V, value: V) {
    write_words(s, block, at, &[value]);
}

pub(super) fn write_words(s: &mut Shader, block: usize, at: V, values: &[V]) {
    let output = s.root_uav_handle(SLOT_MESH_DATA);
    let undef = s.m.undef(s.t.i32);
    let mut words = [undef; 4];
    words[..values.len()].copy_from_slice(values);
    let (mask, alignment) = (s.m.i8((1 << values.len()) - 1), s.m.i32(4));
    s.op(
        block,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            output, at, undef, words[0], words[1], words[2], words[3], mask, alignment,
        ],
    );
}

fn load(s: &mut Shader, block: usize, at: V, mask: u8) -> V {
    let input = s.root_srv_handle(SLOT_MESH_DATA);
    load_from(s, block, input, at, mask)
}

fn load_from(s: &mut Shader, block: usize, input: V, at: V, mask: u8) -> V {
    let undef = s.m.undef(s.t.i32);
    let (mask, alignment) = (s.m.i8(mask), s.m.i32(4));
    s.op(
        block,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[input, at, undef, mask, alignment],
    )
}

fn word(s: &mut Shader, block: usize, loaded: V, index: u32) -> V {
    let value = s.m.extract(block, loaded, index);
    s.m.cast(block, Cast::Bitcast, value, s.t.i32)
}

fn read(s: &mut Shader, block: usize, at: V) -> V {
    let loaded = load(s, block, at, 1);
    word(s, block, loaded, 0)
}

/// VertexID selects the corner and InstanceID selects the meshlet. Every
/// corner makes the same validity decision, including the vertex-written
/// masks, so an invalid primitive always has zero area. With `passed`
/// (barycentrics without host support, after cyberclanker/victory-rhi
/// 30438d1) it also writes the barycentrics a pixel shader reads
/// (`lower::BARY_NAME`): corner `vertex % 3` has weight 1, in both rows.
pub(super) fn vertex_shader(layout: Layout, outputs: Vec<SigElement>, passed: bool) -> HostShader {
    let mut s = Shader::new(false);
    s.outputs = outputs;
    for (row, (name, kind)) in [("SV_VertexID", 1), ("SV_InstanceID", 2)]
        .into_iter()
        .enumerate()
    {
        s.inputs.push(SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 5,
            interp: 0,
            row: Some(row as u32),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
    }
    let b = s.entry;
    let mut id = |slot| {
        let args = [s.m.i32(slot), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
        s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args)
    };
    let (vertex, group) = (id(0), id(1));
    let base = layout.group_base(&mut s, group, false);
    let three = s.m.i32(3);
    let primitive = s.m.bin(b, Bin::UDiv, vertex, three);
    let corner = s.m.bin(b, Bin::URem, vertex, three);
    let primitive_at = layout.primitive_at(&mut s, b, base, primitive);
    let packed = read(&mut s, b, primitive_at);
    let zero = s.m.i32(0);
    let one_f = s.m.i32(1f32.to_bits());
    let limit = s.m.i32(layout.vertices);
    let mask = s.m.i32(0x1ff);
    let prim_ok = s.m.cmp(b, pred::SGE, packed, zero);

    let check_corners = s.m.new_block();
    let emit_valid = s.m.new_block();
    let emit_degenerate = s.m.new_block();
    let done = s.m.new_block();
    s.m.terminate(b, Term::CondBr(prim_ok, check_corners, emit_degenerate));

    let mut valid: Option<V> = None;
    let mut at = layout.vertex_at(&mut s, check_corners, base, zero);
    for k in 0..3 {
        let shift = s.m.i32(k * 10);
        let shifted = s.m.bin(check_corners, Bin::LShr, packed, shift);
        let index = s.m.bin(check_corners, Bin::And, shifted, mask);
        let in_bounds = s.m.cmp(check_corners, pred::IULT, index, limit);
        let safe = s.m.select(check_corners, in_bounds, index, zero);
        let address = layout.vertex_at(&mut s, check_corners, base, safe);
        let loaded = load(
            &mut s,
            check_corners,
            address,
            if layout.clip_columns == 0 { 1 } else { 3 },
        );
        let mut written = word(&mut s, check_corners, loaded, 0);
        if layout.clip_columns != 0 {
            let clip_written = word(&mut s, check_corners, loaded, 1);
            written = s.m.bin(check_corners, Bin::And, written, clip_written);
        }
        let written = s.m.cmp(check_corners, pred::NE, written, zero);
        let reachable = s.m.bin(check_corners, Bin::And, in_bounds, written);
        valid = Some(match valid {
            None => reachable,
            Some(prev) => s.m.bin(check_corners, Bin::And, prev, reachable),
        });
        let k = s.m.i32(k);
        let select = s.m.cmp(check_corners, pred::EQ, corner, k);
        at = s.m.select(check_corners, select, address, at);
    }
    s.m.terminate(
        check_corners,
        Term::CondBr(valid.expect("three corners"), emit_valid, emit_degenerate),
    );

    for id in 0..s.outputs.len() {
        let e = &mut s.outputs[id];
        e.usage = (1 << e.cols) - 1;
        let cols = e.cols;
        let float = e.comp == 9;
        let position = e.kind == 3;
        let offset = s.m.i32(layout.component(&s.outputs[id], 0));
        // A signature element's components occupy consecutive dwords.
        let address = s.m.bin(emit_valid, Bin::Add, at, offset);
        let loaded = load(&mut s, emit_valid, address, (1 << cols) - 1);
        for col in 0..cols {
            let val = word(&mut s, emit_valid, loaded, col.into());
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_valid, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_valid, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
        // Degenerate path: zero-area triangle with no buffer loads.
        for col in 0..cols {
            let val = if position && col == 3 { one_f } else { zero };
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_degenerate, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_degenerate, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(emit_valid, Term::Br(done));
    s.m.terminate(emit_degenerate, Term::Br(done));
    if passed {
        // Both paths: a degenerate triangle has no area to shade.
        let first = s.outputs.len() as u32;
        for n in 0..2u32 {
            s.outputs.push(SigElement {
                name: super::lower::BARY_NAME.into(),
                index: n,
                kind: 0,
                comp: 9,
                interp: [2, 4][n as usize],
                row: Some(super::lower::BARY_ROW + n),
                col: 0,
                cols: 3,
                usage: 7,
                half: false,
            });
            for col in 0..3u32 {
                let k = s.m.i32(col);
                let is = s.m.cmp(done, pred::EQ, corner, k);
                let (one, none) = (s.m.f32(1f32.to_bits()), s.m.f32(0));
                let weight = s.m.select(done, is, one, none);
                let args = [s.m.i32(first + n), zero, s.m.i8(col as u8), weight];
                s.op(done, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
    }
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_MESH_DATA],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};
    use crate::native::MeshIo;

    fn element(name: &str, kind: u8, comp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        }
    }

    fn mesh(clip_cntl: u32, lds_bytes: u32) -> StageIo {
        StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl,
            threads: 64,
            max_vertices: 64,
            max_primitives: 126,
            topology: 2,
            lds_bytes,
        })
    }

    /// A group's record: one word per primitive, then one stride per vertex
    /// (its written flag and its rows).
    /// The vertex shader that reads it declares the title's outputs, plus
    /// the two barycentric rows when barycentrics are passed.
    /// The validator, where there is one, accepts it.
    #[test]
    fn a_mesh_group_is_laid_out_and_drawn_from_its_record() {
        let outputs = vec![element("SV_Position", 3, 9, 0, 4), element("TEXCOORD", 0, 9, 1, 2)];
        let layout = Layout::new(&mesh(0, 0), &outputs, &[]).unwrap();
        assert_eq!(layout.bytes_per_group, 126 * 4 + 64 * (4 + 2 * 16));
        assert_eq!(layout.component(&outputs[1], 1), 4 + 16 + 4);
        for passed in [false, true] {
            let vs = vertex_shader(layout, outputs.clone(), passed);
            assert_eq!(vs.root_srvs, [SLOT_MESH_DATA]);
            let c = Container::parse(&vs.dxil).unwrap();
            let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            assert_eq!(outs.len(), if passed { 4 } else { 2 });
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(
                super::super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut vs.dxil.clone()).unwrap();
            }
        }
        // What the expansion does not cover is refused, not drawn wrong.
        assert!(Layout::new(&mesh(0, 256), &outputs, &[]).is_err());
        assert!(Layout::new(&mesh(1, 0), &outputs, &[]).is_err());
    }
}
