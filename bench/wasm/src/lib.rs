//! WASM variant of shufflesnap.js: the loop over one phase's windows (solveWindows in
//! src/snap.js) and the window solvers (src/lap.js, bench/solvers/geometric.js), ported
//! line by line. Every number is computed with the same operations in the same order as
//! in JS, so the result is identical, cell for cell. JS keeps the schedule loop and owns
//! the data: it reserves every array in WASM memory, fills it, and calls `solve_windows`
//! once per phase (see ../snap_wasm.js).
//!
//! Raw exports, no wasm-bindgen; `no_std` with a bump allocator to keep the binary small.

#![no_std]

extern crate alloc;

mod geometric;
mod hungarian;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::slice;
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use geometric::Geometric;
use hungarian::Hungarian;

/// A window is reassigned only if its cost drops by more than this relative amount (as in JS).
const TOL: f64 = 1e-12;

/// The interface of both window solvers (the JS `solve(cost, k, m, rowToCol, pointXY, cellXY)`).
pub trait Solver {
    fn solve(&mut self, cost: &[f64], k: usize, m: usize, row_to_col: &mut [usize],
             point_xy: &[f64], cell_xy: &[f64]) -> f64;
}

// ---- Memory ----------------------------------------------------------------------------
// A bump allocator: memory is handed out from __heap_base upwards and never freed one by
// one. JS calls reset() at the start of each run and then reserves everything that run
// needs, so the memory grows only before any JS view on it is made.

const PAGE: usize = 65536;
static NEXT: AtomicUsize = AtomicUsize::new(0); // wasm32 has one thread: Relaxed is plain load/store

unsafe extern "C" {
    static __heap_base: u8; // first free byte after the stack and static data (set by the linker)
}

struct Bump;

unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let mut next = NEXT.load(Relaxed);
        if next == 0 {
            next = &raw const __heap_base as usize;
        }
        let start = (next + layout.align() - 1) & !(layout.align() - 1);
        let end = start + layout.size();
        let have = core::arch::wasm32::memory_size(0) * PAGE;
        if end > have && core::arch::wasm32::memory_grow(0, (end - have).div_ceil(PAGE)) == usize::MAX {
            return core::ptr::null_mut();
        }
        NEXT.store(end, Relaxed);
        start as *mut u8
    }
    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}

#[global_allocator]
static ALLOCATOR: Bump = Bump;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable() // shows up in JS as a RuntimeError
}

/// Forget everything reserved so far (the next run starts from an empty heap).
#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    NEXT.store(0, Relaxed);
}

/// Reserve `bytes` bytes, 8-byte aligned, and return their address.
#[unsafe(no_mangle)]
pub extern "C" fn reserve(bytes: usize) -> *mut u8 {
    unsafe { alloc::alloc::alloc(Layout::from_size_align(bytes, 8).unwrap()) }
}

// ---- One phase ---------------------------------------------------------------------------

/// Both solvers and the scratch arrays for one window (the JS makeWorkspace).
pub struct Workspace {
    scratch: Scratch,
    hungarian: Hungarian,
    geometric: Geometric,
}

struct Scratch {
    cost: Vec<f64>,     // occupants x cells
    point_xy: Vec<f64>, // occupant coordinates, x0, y0, x1, y1, ...
    cell_xy: Vec<f64>,  // cell centers
    points: Vec<i32>,   // occupants of the window
    cur_col: Vec<usize>, // current cell (column) of each occupant
    new_col: Vec<usize>, // optimal cell of each occupant
    old_occ: Vec<i32>,  // occupant of each cell before (-1 = empty)
    new_occ: Vec<i32>,  // occupant of each cell after
}

/// A workspace for windows of up to `max_cells` cells (window * window).
#[unsafe(no_mangle)]
pub extern "C" fn new_workspace(max_cells: usize) -> *mut Workspace {
    let n = max_cells;
    Box::into_raw(Box::new(Workspace {
        scratch: Scratch {
            cost: vec![0.0; n * n],
            point_xy: vec![0.0; 2 * n],
            cell_xy: vec![0.0; 2 * n],
            points: vec![0; n],
            cur_col: vec![0; n],
            new_col: vec![0; n],
            old_occ: vec![0; n],
            new_occ: vec![0; n],
        },
        hungarian: Hungarian::new(n),
        geometric: Geometric::new(n),
    }))
}

/// The arrays one phase reads and writes (the JS state, windows and lastSolved).
struct Phase<'a> {
    p: &'a [f64],
    cx: &'a [f64],
    cy: &'a [f64],
    occ: &'a mut [i32],
    pos: &'a mut [i32],
    stamp: &'a mut [i32],
    start: &'a [i32],
    cells: &'a [i32],
    last_solved: &'a mut [i32],
    phase_id: i32,
}

/// Solve every window of one tiling; writes [solved, improved, moved] to `counts`.
///
/// Arguments are addresses in this memory, as reserved by JS: the points (2 * n_points
/// f64), cell centers cx, cy (n_cells f64 each), occ, stamp (n_cells i32), pos (n_points
/// i32), the tiling's window starts (n_windows + 1 i32) and cells, last_solved (n_windows
/// i32). `solver` is 0 for Hungarian, 1 for geometric.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solve_windows(
    ws: *mut Workspace, solver: u32,
    p: *const f64, cx: *const f64, cy: *const f64,
    occ: *mut i32, pos: *mut i32, stamp: *mut i32, n_points: usize, n_cells: usize,
    start: *const i32, cells: *const i32, n_windows: usize, last_solved: *mut i32,
    phase_id: i32, counts: *mut i32,
) {
    unsafe {
        let start = slice::from_raw_parts(start, n_windows + 1);
        let mut phase = Phase {
            p: slice::from_raw_parts(p, 2 * n_points),
            cx: slice::from_raw_parts(cx, n_cells),
            cy: slice::from_raw_parts(cy, n_cells),
            occ: slice::from_raw_parts_mut(occ, n_cells),
            pos: slice::from_raw_parts_mut(pos, n_points),
            stamp: slice::from_raw_parts_mut(stamp, n_cells),
            start,
            cells: slice::from_raw_parts(cells, start[n_windows] as usize),
            last_solved: slice::from_raw_parts_mut(last_solved, n_windows),
            phase_id,
        };
        let Workspace { scratch, hungarian, geometric } = &mut *ws;
        // One copy of the loop per solver, so the solve call is direct (no dispatch).
        let result = match solver {
            0 => run(&mut phase, scratch, hungarian),
            _ => run(&mut phase, scratch, geometric),
        };
        slice::from_raw_parts_mut(counts, 3).copy_from_slice(&result);
    }
}

/// The JS solveWindows over all windows: gather, skip if clean, build costs, solve, write back.
fn run<S: Solver>(ph: &mut Phase, ws: &mut Scratch, solver: &mut S) -> [i32; 3] {
    let (mut solved, mut improved, mut moved) = (0, 0, 0);
    for win in 0..ph.start.len() - 1 {
        let first = ph.start[win] as usize;
        let m = ph.start[win + 1] as usize - first;
        let cells = &ph.cells[first..first + m];

        // Gather the occupants and the newest change among the window's cells.
        let mut k = 0;
        let mut newest = -1;
        for c in 0..m {
            let cell = cells[c] as usize;
            let o = ph.occ[cell];
            ws.old_occ[c] = o;
            if o >= 0 {
                ws.points[k] = o;
                ws.cur_col[k] = c;
                k += 1;
            }
            if ph.stamp[cell] > newest {
                newest = ph.stamp[cell];
            }
        }
        if k == 0 {
            continue;
        }
        if ph.last_solved[win] >= 0 && newest <= ph.last_solved[win] {
            continue; // unchanged since solved
        }

        // Cost matrix: squared distance from each occupant to each cell.
        for c in 0..m {
            ws.cell_xy[2 * c] = ph.cx[cells[c] as usize];
            ws.cell_xy[2 * c + 1] = ph.cy[cells[c] as usize];
        }
        for r in 0..k {
            let i = ws.points[r] as usize;
            let (px, py) = (ph.p[2 * i], ph.p[2 * i + 1]);
            ws.point_xy[2 * r] = px;
            ws.point_xy[2 * r + 1] = py;
            let row = &mut ws.cost[r * m..(r + 1) * m];
            for c in 0..m {
                let dx = px - ws.cell_xy[2 * c];
                let dy = py - ws.cell_xy[2 * c + 1];
                row[c] = dx * dx + dy * dy;
            }
        }
        let mut current = 0.0;
        for r in 0..k {
            current += ws.cost[r * m + ws.cur_col[r]];
        }
        let best = solver.solve(&ws.cost[..k * m], k, m, &mut ws.new_col, &ws.point_xy[..2 * k], &ws.cell_xy[..2 * m]);
        solved += 1;
        ph.last_solved[win] = ph.phase_id;

        if best < current - TOL * current {
            // Write the new occupants; stamp only the cells that changed.
            ws.new_occ[..m].fill(-1);
            for r in 0..k {
                ws.new_occ[ws.new_col[r]] = ws.points[r];
            }
            for c in 0..m {
                if ws.new_occ[c] == ws.old_occ[c] {
                    continue;
                }
                let cell = cells[c] as usize;
                ph.occ[cell] = ws.new_occ[c];
                ph.stamp[cell] = ph.phase_id;
                if ws.new_occ[c] >= 0 {
                    ph.pos[ws.new_occ[c] as usize] = cell as i32;
                    moved += 1;
                }
            }
            improved += 1;
        }
    }
    [solved, improved, moved]
}
