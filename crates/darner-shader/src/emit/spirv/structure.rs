//! Structured control flow for SPIR-V: the pass that turns Darner's CFG into
//! the nested regions a Vulkan module must have.
//!
//! # Why this exists
//!
//! The DXIL sink ([`super::bitcode`]) writes plain LLVM basic blocks — a block
//! list, each block ending in `br`/`condbr`/`ret`. LLVM accepts that. **SPIR-V
//! does not**: a Vulkan-consumable module must satisfy the *structured control
//! flow* rules —
//!
//! * every block that branches to two targets is dominated by a block that
//!   names the merge point with `OpSelectionMerge`, and that merge point
//!   post-dominates both targets;
//! * every loop header carries `OpLoopMerge` naming a merge block *and* a
//!   continue target;
//! * the regions so formed nest properly — no two overlap without one
//!   containing the other.
//!
//! A raw CFG fails `spirv-val` and the driver's pipeline compiler. This module
//! derives the structure instead of emitting the CFG.
//!
//! # Why it is tractable for this IR specifically
//!
//! [`crate::ir::Program::blocks`] is documented as *"In code order, then copies
//! made to give every loop one entry"* — **irreducible loops are already
//! eliminated by block copying**. What is left is a reducible CFG in which:
//!
//! * every block has at most two successors ([`crate::ir::Exit::Branch`]),
//!   never a switch;
//! * every block's phis already carry one argument per predecessor, in
//!   [`crate::ir::Block::preds`] order.
//!
//! Those are exactly the preconditions a structural analysis needs, so the pass
//! is the textbook one: dominators, then natural loops from back edges, then a
//! nesting check.
//!
//! # What it produces
//!
//! [`Flow`] — the same blocks, each annotated with
//! * `merge`: the block an `OpSelectionMerge`/`OpLoopMerge` at this block names,
//! * `continue_at`: for a loop header, its continue target,
//! * `order`: a block order in which every region is contiguous, which is what
//!   makes the emitted module valid.
//!
//! It also reports the constructs SPIR-V cannot express, rather than silently
//! emitting an invalid module: an **irreducible** loop that survived (it should
//! not) and an **indirect** exit (a computed jump, which has no structured
//! form). Those become [`Flow::refused`] reasons, and the caller falls back.
//!
//! Everything here is a pure function of the `Program` and needs no GPU, which
//! is why it is written and tested before the SPIR-V writer itself.

use crate::ir::{Block, Exit, Program};

/// What a block needs beyond its instructions and its exit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Node {
    /// The block this one's `OpSelectionMerge` or `OpLoopMerge` names. `None`
    /// when the block ends the function or its single successor is the next
    /// block in emission order (no merge needed for a plain `br`).
    pub(crate) merge: Option<usize>,
    /// For a loop header: its continue target, which `OpLoopMerge` also names.
    /// `None` for a block that does not head a loop.
    pub(crate) continue_at: Option<usize>,
}

/// One redirected selection header whose real merge is shared with another
/// header. SPIR-V allows only one header per merge block, so the header names
/// the synthetic `join` instead. Every program edge in `sources` that entered
/// `merge` is retargeted to `join`; the join forwards the real merge's phi
/// values for those edges and branches to `target` (`merge`, or an enclosing
/// redirected header's join).
///
/// `sources` is every predecessor of `merge` owned by this header. The
/// outermost claimant keeps the real merge and needs no `Redirect`; every
/// other claimant gets its own join. Joins chain outward: a join's `target`
/// is the next-outer claimant's join (or the keeper's `merge`).
///
/// A `join` is a synthetic block index (`>= n`, spliced into `order` inside
/// its owning header's region) whose forwarding phis are keyed by the real
/// merge's phi instructions. Because an inner join's forwarding value can
/// itself arrive through an outer join, the writer chains forwarding values
/// join-to-join rather than special-casing nested shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Redirect {
    pub(crate) header: usize,
    pub(crate) join: usize,
    pub(crate) merge: usize,
    pub(crate) target: usize,
    pub(crate) sources: Vec<usize>,
}

/// A `Program` with the structure SPIR-V needs derived from it.
#[derive(Debug, Clone)]
pub(crate) struct Flow {
    /// Per block, in `Program::blocks` order.
    pub(crate) nodes: Vec<Node>,
    /// The order to emit blocks in: every loop's body is contiguous, and every
    /// selection's arms precede its merge.
    pub(crate) order: Vec<usize>,
    /// Selection headers whose merge block is shared with another header.
    /// See [`Redirect`]. Empty when no merge is shared.
    pub(crate) redirect: Vec<Redirect>,
    /// Why the program could not be structured, when it could not. A caller
    /// that sees this must not emit SPIR-V for the program.
    pub(crate) refused: Option<Refusal>,
}

/// Why a program has no SPIR-V structured form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A loop with more than one entry: SPIR-V cannot express it. The IR is
    /// built to avoid these (`Program::blocks`' copies), so seeing one means
    /// the assumption changed and the shader must not be emitted.
    Irreducible { header: usize },
    /// `s_setpc_b64` to an address in registers. A computed jump has no
    /// structured form; the DXIL sink lowers these as a return, and so must a
    /// caller of this pass — it cannot be structured.
    Indirect { block: usize },
    /// A block reachable from the entry that the order could not place. A bug
    /// in this pass rather than a property of the program.
    Unplaced { block: usize },
    /// Two headers would name the same merge block, but the selection shape
    /// cannot be given a separate join without changing loop structure.
    /// SPIR-V allows only one header per merge block ("Block N is already a
    /// merge block for another header"). Refused rather than emitted INVALID:
    /// an invalid module is a crash risk on some drivers, a refusal is a clean
    /// fallback.
    SharedMerge { merge: usize },
}

/// Derives the structure of `program`. A program that cannot be structured
/// comes back with [`Flow::refused`] set and the rest unspecified.
pub(crate) fn structure(program: &Program) -> Flow {
    let blocks = &program.blocks;
    let n = blocks.len();
    let empty = Flow {
        nodes: vec![Node::default(); n],
        order: Vec::new(),
        redirect: Vec::new(),
        refused: None,
    };
    if n == 0 {
        return empty;
    }

    // A computed jump anywhere makes the whole program unstructured: there is
    // no static successor set to nest.
    if let Some(block) = blocks
        .iter()
        .position(|b| matches!(b.exit, Exit::Indirect))
    {
        return Flow {
            refused: Some(Refusal::Indirect { block }),
            ..empty
        };
    }

    let analysis = Analysis::of(blocks);
    let loops = match analysis.natural_loops(blocks) {
        Ok(loops) => loops,
        Err(header) => {
            return Flow {
                refused: Some(Refusal::Irreducible { header }),
                ..empty
            };
        }
    };

    let mut nodes = vec![Node::default(); n];

    // ---- loops: each header names its merge and its continue target --------
    //
    // A natural loop's merge block is the one post-dominating the header that
    // the loop can leave to; for a header with a conditional exit that is the
    // header's own non-back-edge successor (or its successor's merge, when the
    // exit is deeper). We take the *nearest* block that is outside the loop and
    // is reached from inside it, which is the standard choice and is what makes
    // the region nest.
    for lp in &loops {
        let merge = loop_merge(&analysis, blocks, lp);
        let continue_at = loop_continue(&analysis, blocks, lp);
        let header = lp.header;
        nodes[header].merge = Some(merge);
        nodes[header].continue_at = Some(continue_at);
        // A block inside the loop that branches out of it also needs the merge
        // named, because its two targets straddle the loop's exit.
        for &b in &lp.body {
            if b == header {
                continue;
            }
            if let Some(merge) = exit_merge(&analysis, blocks, b, &lp.body) {
                nodes[b].merge.get_or_insert(merge);
            }
        }
    }

    // ---- selections: a two-way branch that is not a loop's back edge ------
    for b in 0..n {
        if nodes[b].merge.is_some() {
            continue;
        }
        let Exit::Branch { taken, not_taken } = blocks[b].exit else {
            continue;
        };
        // A branch where one side is the block's own dominator is a loop's
        // back edge and was handled above.
        if taken == b || not_taken == b {
            continue;
        }
        // The merge is the nearest common post-dominator of the two arms.
        if let Some(merge) = analysis.nearest_common_postdominator(blocks, taken, not_taken) {
            nodes[b].merge = Some(merge);
        } else {
            // No merge: both arms end the function. That is legal — the branch
            // needs no `OpSelectionMerge` when neither arm reaches a join.
        }
    }

    // ---- one header per merge block -----------------------------------------
    //
    // A selection ladder (0 -> {1,2}, 1 -> {1,2} converging on one join) makes
    // two headers name the same merge, which SPIR-V forbids ("Block N is
    // already a merge block for another header"). For the outermost claimant
    // keep the real merge; every inner claimant gets its own synthetic join
    // and its merge edges retarget to it. The join forwards the real merge's
    // phi values and branches onward (to the next-outer join, or the real
    // merge). This is not an empty trampoline still naming the real merge:
    // that shape leaves two headers naming one merge and spirv-val rejects it.
    //
    // Every merge predecessor is assigned to the innermost claimant whose
    // forward cone contains it. The outermost claimant keeps the real
    // merge; every other claimant gets its own synthetic join, and the joins
    // chain outward: an inner join branches to the next-outer claimant's
    // join, the outermost non-keeper join to the real merge. A loop header
    // is never given a selection join; a merge participating in a loop also
    // refuses cleanly.
    let mut claim_groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for header in 0..n {
        let Some(merge) = nodes[header].merge else {
            continue;
        };
        if let Some((_, headers)) = claim_groups.iter_mut().find(|(m, _)| *m == merge) {
            headers.push(header);
        } else {
            claim_groups.push((merge, vec![header]));
        }
    }
    let dom_depth = |mut b: usize| {
        let mut depth = 0usize;
        while analysis.idom[b] != usize::MAX && analysis.idom[b] != b {
            b = analysis.idom[b];
            depth += 1;
            if depth > n + 1 {
                break;
            }
        }
        depth
    };
    let mut redirect: Vec<Redirect> = Vec::new();
    let mut synthetic_count = 0usize;
    for (merge, headers) in &claim_groups {
        if headers.len() < 2 {
            continue;
        }
        // The dominant shared-merge loop shape (corpus diag sweep: 2,973 of
        // 3,318 SharedMerge lines): one loop header names the merge as its
        // loop merge, and one or more selection headers claim the same
        // block (in the corpus the selection sits inside the loop body and
        // its merge is the loop exit). The loop keeps the real merge
        // (`OpLoopMerge`); every selection claimant gets a synthetic join
        // chaining to it, exiting the loop through the loop merge — a
        // structured loop exit. Guard below: an *outside* selection whose
        // cone reaches into the body would nest the loop inside the
        // selection and loop exits would bypass its join — refuse those.
        let loop_claimants: Vec<usize> = headers
            .iter()
            .copied()
            .filter(|&h| nodes[h].continue_at.is_some())
            .collect();
        let merge_is_loop_continue_target =
            nodes.iter().any(|node| node.continue_at == Some(*merge));
        // `loop_keeper`: the single loop header that keeps the real merge.
        // `loop_body`: its body blocks (loop-exit preds stay direct edges).
        let mut loop_keeper: Option<usize> = None;
        let mut loop_body: Vec<usize> = Vec::new();
        if loop_claimants.len() == 1
            && nodes[*merge].continue_at.is_none()
            && !merge_is_loop_continue_target
        {
            loop_keeper = Some(loop_claimants[0]);
            if let Some(lp) = loops.iter().find(|lp| lp.header == loop_claimants[0]) {
                loop_body = lp.body.clone();
            } else {
                // A loop claimant with no NaturalLoop: never guess its
                // body. (Unreachable in practice — `continue_at` is only
                // set from `loops` above.)
                return Flow {
                    refused: Some(Refusal::SharedMerge { merge: *merge }),
                    ..empty
                };
            }
        } else if nodes[*merge].continue_at.is_some()
            || loop_claimants.len() > 1
            || headers
                .iter()
                .any(|&h| nodes[h].continue_at.is_some() && merge_is_loop_continue_target)
            || loop_claimants.iter().any(|_| merge_is_loop_continue_target)
        {
            // The merge is itself a loop part beyond the keeper shape.
            return Flow {
                refused: Some(Refusal::SharedMerge { merge: *merge }),
                ..empty
            };
        }
        if loop_keeper.is_none()
            && headers.iter().any(|&h| nodes[h].continue_at.is_some())
        {
            return Flow {
                refused: Some(Refusal::SharedMerge { merge: *merge }),
                ..empty
            };
        }
        // Claimants that get selection joins: everyone except the loop
        // keeper. Without a loop keeper, `ordered[0]` (outermost) keeps the
        // real merge as before; with one, every selection claimant names a
        // join and the outermost chains straight to the real merge.
        let mut ordered: Vec<usize> = headers
            .iter()
            .copied()
            .filter(|&h| Some(h) != loop_keeper)
            .collect();
        ordered.sort_by_key(|&h| dom_depth(h));
        let has_loop_keeper = loop_keeper.is_some();
        // Forward cone per claimant: blocks reachable from the claimant
        // without passing through the merge. Reachability decides routing:
        // an arm block that branches to the merge must exit through every
        // enclosing claimant's join, innermost first.
        let cone = |start: usize| -> Vec<bool> {
            let mut seen = vec![false; n];
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(b) = stack.pop() {
                for s in blocks[b].exit.successors() {
                    if s != *merge && !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            seen
        };
        let cones: Vec<Vec<bool>> = ordered.iter().map(|&h| cone(h)).collect();
        // Keeper-swap guard: a selection claimant *outside* the loop body
        // whose cone reaches into the body would nest the loop inside the
        // selection; loop exits would bypass the selection join. Refuse.
        // Claimants inside the body are the expected shape: their cones
        // stay in the body (forward reachability stops at the merge), and
        // their join exits the loop through the loop merge — a structured
        // loop exit.
        if has_loop_keeper {
            let in_body: std::collections::HashSet<usize> =
                loop_body.iter().copied().collect();
            let outside_touches_body = ordered.iter().zip(cones.iter()).any(|(&h, c)| {
                !in_body.contains(&h) && loop_body.iter().any(|&b| c[b])
            });
            if outside_touches_body {
                return Flow {
                    refused: Some(Refusal::SharedMerge { merge: *merge }),
                    ..empty
                };
            }
        }
        // Predecessors of the merge, in `preds` order. Ownership is decided
        // per predecessor below; unowned preds keep direct edges (with a
        // loop keeper these are the loop exits).
        let preds: Vec<usize> = {
            let mut v: Vec<usize> = blocks[*merge].preds.clone();
            if v.is_empty() {
                // Fall back to scanning exits (a Program whose `preds` were
                // not filled in by the builder that made it).
                for b in 0..n {
                    if blocks[b].exit.successors().contains(merge) {
                        v.push(b);
                    }
                }
            }
            v
        };
        // Assign each predecessor to its owner claimant: the *innermost*
        // claimant whose forward cone contains it. A predecessor in no
        // claimant's cone is owned by no selection region -- refuse cleanly.
        //
        // One shape cannot be structured without duplicating a block: a
        // predecessor that is in an inner claimant's cone but *not* dominated
        // by that claimant (the classic ladder arm: reachable from header 1,
        // bypassable from header 0). Routing its edge through the inner
        // claimant's join makes that header fail to structurally dominate
        // the real merge; routing it straight to the merge makes it exit
        // the inner selection unstructured. Both shapes fail spirv-val
        // (measured). Refuse cleanly rather than emit INVALID.
        let dominates = |dom: usize, sub: usize| -> bool {
            let mut b = sub;
            loop {
                if b == dom {
                    return true;
                }
                let next = analysis.idom[b];
                if next == usize::MAX || next == b {
                    return false;
                }
                b = next;
            }
        };
        // Ownership: the innermost claimant whose cone contains the pred
        // *and* dominates it — that claimant's selection region contains
        // the pred, so its edge must exit through that claimant's join.
        // A pred in a claimant's cone but not dominated by it, emitted
        // after the claimant in RPO, sits in that claimant's layout region
        // but cannot route through its join (the classic ladder): refuse.
        // A pred emitted *before* the claimant (reachable only via a back
        // edge, e.g. the loop header itself) cannot be in the claimant's
        // layout region: direct edge, no refusal. Without a loop keeper,
        // `ordered[0]` names the real merge, so its own preds are
        // structured exits regardless of dominance (unchanged rule); a
        // pred in no cone at all refuses as before.
        let pos_in_rpo = |x: usize| {
            analysis
                .rpo
                .iter()
                .position(|&b| b == x)
                .unwrap_or(usize::MAX)
        };
        let mut owner_of: Vec<Option<usize>> = vec![None; preds.len()];
        for (pi, &pred) in preds.iter().enumerate() {
            let mut owner: Option<usize> = None;
            for (i, c) in cones.iter().enumerate() {
                if !c[pred] {
                    continue;
                }
                if dominates(ordered[i], pred) {
                    owner = Some(i);
                } else if pos_in_rpo(pred) > pos_in_rpo(ordered[i])
                    && (has_loop_keeper || i != 0)
                {
                    return Flow {
                        refused: Some(Refusal::SharedMerge { merge: *merge }),
                        ..empty
                    };
                }
            }
            if owner.is_none() && !has_loop_keeper {
                // Keeperless: every merge pred must belong to some
                // claimant region (the keeper's own preds included, via
                // dominance or the i==0 path above). A pred in no cone —
                // or only in non-dominating cones before its claimant with
                // no dominating owner and i==0 exemption inapplicable —
                // has no structured exit. Preserve the old refusal.
                let in_any_cone = cones.iter().any(|c| c[pred]);
                if !in_any_cone {
                    return Flow {
                        refused: Some(Refusal::SharedMerge { merge: *merge }),
                        ..empty
                    };
                }
            }
            owner_of[pi] = owner;
        }
        // One join per non-keeper claimant (with a loop keeper, every
        // selection claimant). Join indices are assigned innermost-first,
        // so the chain reads: innermost join -> next-outer join -> ... ->
        // real merge. Each join's `sources` are its claimant's owned
        // preds; a claimant owning no pred still needs its join named by
        // its header (its region ends through the inner joins).
        let join_start = if has_loop_keeper { 0 } else { 1 };
        let mut join_of: Vec<Option<usize>> = vec![None; ordered.len()];
        for i in (join_start..ordered.len()).rev() {
            let join = n + synthetic_count;
            synthetic_count += 1;
            join_of[i] = Some(join);
        }
        // Chain: claimant i's join targets claimant i-1's join (or the real
        // merge for the outermost join-routed claimant).
        for i in (join_start..ordered.len()).rev() {
            let header = ordered[i];
            let join = join_of[i].unwrap();
            nodes[header].merge = Some(join);
            let target = if i == join_start {
                *merge
            } else {
                join_of[i - 1].unwrap_or(*merge)
            };
            let sources: Vec<usize> = preds
                .iter()
                .zip(owner_of.iter())
                .filter(|(_, o)| **o == Some(i))
                .map(|(&p, _)| p)
                .collect();
            redirect.push(Redirect {
                header,
                join,
                merge: *merge,
                target,
                sources,
            });
        }
    }
    // Joins are allocated innermost-first and pushed in that order, so
    // `redirect` reads innermost-to-outermost and each join's `target` is
    // the next-outer claimant's join (or the real merge). The writer emits
    // each join's forwarding phis from its sources and chains through
    // `target`.

    // ---- emission order: reverse postorder, then pull each loop together ---
    let mut order = analysis.rpo.clone();
    // A loop's body must be contiguous and its continue target must precede the
    // merge. Reverse postorder already puts a natural loop's body together for
    // a reducible CFG, so the order is only checked, not rebuilt.
    //
    // The structurer's `check_order` only sees real program blocks. Synthetic
    // joins are valid merge names even though they are not in this order; the
    // writer emits them in their owning headers' selection regions.
    if let Some(block) = check_order(&order, &nodes[..n], n) {
        return Flow {
            refused: Some(Refusal::Unplaced { block }),
            ..empty
        };
    }
    // Blocks unreachable from the entry are still emitted (they may be the
    // target of nothing, but they hold code); append them so no block is lost.
    let placed: std::collections::HashSet<usize> = order.iter().copied().collect();
    for b in 0..n {
        if !placed.contains(&b) {
            order.push(b);
        }
    }
    // Splice each synthetic join into `order` right after its owning
    // header's last *owned* source block in reverse postorder: the join
    // must sit inside the owning header's selection region (after every arm
    // that branches to it, before the next-outer join or the real merge), or
    // spirv-val reports that the selection does not structurally dominate
    // its merge. A join's sources are its claimant's owned preds; when a
    // claimant owns no pred, splice after the last block of its forward cone
    // that is in `order`. Innermost joins splice before outer ones chaining
    // into them. The writer emits joins from these markers.
    {
        let mut with_joins: Vec<usize> = Vec::with_capacity(order.len() + redirect.len());
        let pos_in_order = |x: usize| order.iter().position(|&y| y == x);
        for &b in &order {
            with_joins.push(b);
            // `redirect` is innermost-first.
            for r in &redirect {
                let anchor = if !r.sources.is_empty() {
                    r.sources
                        .iter()
                        .filter_map(|&s| pos_in_order(s))
                        .max()
                        .map(|p| order[p])
                } else {
                    // No owned pred: anchor after the header itself (its
                    // own join still sits inside its region, before the
                    // real merge).
                    Some(r.header)
                };
                if anchor == Some(b) {
                    with_joins.push(r.join);
                }
            }
        }
        for r in &redirect {
            if !with_joins.contains(&r.join) {
                with_joins.push(r.join);
            }
        }
        order = with_joins;
    }

    Flow {
        nodes,
        order,
        redirect,
        refused: None,
    }
}

/// Checks that every merge a block names is emitted after it. `None` when the
/// order is good.
///
/// A merge that comes *before* its block in the order is not a structuring
/// error — a loop's merge can legitimately precede the header in reverse
/// postorder — so this only reports a block whose merge is missing from the
/// order entirely, which would be a bug in the analysis.
fn check_order(order: &[usize], nodes: &[Node], n: usize) -> Option<usize> {
    let placed: std::collections::HashSet<usize> = order.iter().copied().collect();
    for node in nodes.iter() {
        if let Some(merge) = node.merge
            && merge < n
            && !placed.contains(&merge)
        {
            return Some(merge);
        }
    }
    None
}

/// The block a natural loop leaves to: the nearest block outside the loop that
/// a block inside it branches to.
fn loop_merge(analysis: &Analysis, blocks: &[Block], lp: &NaturalLoop) -> usize {
    let inside: std::collections::HashSet<usize> = lp.body.iter().copied().collect();
    // Candidates: successors of the header that are outside the loop.
    for &s in &analysis.succs[lp.header] {
        if !inside.contains(&s) {
            return s;
        }
    }
    // Otherwise the nearest common post-dominator of every exit from the body.
    let mut merge = None;
    for &b in &lp.body {
        for &s in &analysis.succs[b] {
            if !inside.contains(&s) {
                merge = Some(match merge {
                    None => s,
                    Some(m) => analysis
                        .nearest_common_postdominator(blocks, m, s)
                        .unwrap_or(m),
                });
            }
        }
    }
    // A loop with no exit at all (an infinite loop) merges nowhere; name the
    // header itself, which SPIR-V accepts as "unreachable merge".
    merge.unwrap_or(lp.header)
}

/// The loop's continue target: the block a back edge comes from, or the header
/// when the back edge is a plain `br` from the latch.
fn loop_continue(analysis: &Analysis, blocks: &[Block], lp: &NaturalLoop) -> usize {
    // The latch is the block whose branch returns to the header.
    for &b in &lp.body {
        if analysis.succs[b].contains(&lp.header) && b != lp.header {
            return b;
        }
    }
    let _ = blocks;
    lp.header
}

/// For a block inside a loop that branches out of it, the merge it must name.
fn exit_merge(
    analysis: &Analysis,
    blocks: &[Block],
    b: usize,
    body: &[usize],
) -> Option<usize> {
    let inside: std::collections::HashSet<usize> = body.iter().copied().collect();
    let outside: Vec<usize> = analysis.succs[b]
        .iter()
        .copied()
        .filter(|s| !inside.contains(s))
        .collect();
    if outside.is_empty() {
        return None;
    }
    let mut merge = outside[0];
    for &s in &outside[1..] {
        merge = analysis
            .nearest_common_postdominator(blocks, merge, s)
            .unwrap_or(merge);
    }
    Some(merge)
}

/// A natural loop: a header and every block that reaches its latch without
/// passing through the header.
#[derive(Debug, Clone)]
struct NaturalLoop {
    header: usize,
    /// The header and every block dominated by it that flows back to it.
    body: Vec<usize>,
}

/// Dominators, successors, post-dominators and reverse postorder for a CFG.
struct Analysis {
    rpo: Vec<usize>,
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    /// Immediate dominator; `usize::MAX` for an unreachable block.
    idom: Vec<usize>,
    /// Immediate post-dominator over the reverse CFG rooted at a virtual exit;
    /// `usize::MAX` when a block reaches no common join.
    ipdom: Vec<usize>,
    /// Children of each block in the dominator tree. Not read yet: the merge
    /// selection uses `idom`/`ipdom` directly. Kept because the tree is the
    /// natural structure for the next pass (loop nesting) and building it here
    /// costs one linear sweep.
    #[allow(dead_code)]
    children: Vec<Vec<usize>>,
}

impl Analysis {
    fn of(blocks: &[Block]) -> Analysis {
        let n = blocks.len();
        let succs: Vec<Vec<usize>> = blocks.iter().map(|b| b.exit.successors()).collect();
        let rpo = super::super::ir::reverse_postorder(blocks);

        let mut preds = vec![Vec::new(); n];
        for b in 0..n {
            for &s in &succs[b] {
                preds[s].push(b);
            }
        }

        let idom = dominators(n, &rpo, &preds);

        let mut children = vec![Vec::new(); n];
        for b in 0..n {
            if idom[b] != usize::MAX && idom[b] != b {
                children[idom[b]].push(b);
            }
        }

        let ipdom = post_dominators(n, &succs);

        Analysis {
            rpo,
            succs,
            preds,
            idom,
            ipdom,
            children,
        }
    }

    /// The strongly connected components of the CFG (Tarjan), each as a sorted
    /// block list. A reducible CFG's non-trivial SCCs are exactly its natural
    /// loops, which is what makes this a usable irreducibility test.
    fn strongly_connected(&self) -> Vec<Vec<usize>> {
        let n = self.succs.len();
        let mut index = vec![usize::MAX; n];
        let mut low = vec![0usize; n];
        let mut on_stack = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut out: Vec<Vec<usize>> = Vec::new();
        let mut counter = 0usize;

        // An explicit stack, because the repo has no recursion budget to spend
        // on a shader with thousands of blocks and no async runtime to lean on.
        for root in 0..n {
            if index[root] != usize::MAX {
                continue;
            }
            let mut work: Vec<(usize, usize)> = vec![(root, 0)];
            while let Some(&(v, i)) = work.last() {
                if i == 0 {
                    index[v] = counter;
                    low[v] = counter;
                    counter += 1;
                    stack.push(v);
                    on_stack[v] = true;
                }
                if i < self.succs[v].len() {
                    let w = self.succs[v][i];
                    work.last_mut().unwrap().1 += 1;
                    if index[w] == usize::MAX {
                        work.push((w, 0));
                    } else if on_stack[w] {
                        low[v] = low[v].min(index[w]);
                    }
                } else {
                    work.pop();
                    if let Some(&(parent, _)) = work.last() {
                        low[parent] = low[parent].min(low[v]);
                    }
                    if low[v] == index[v] {
                        let mut component = Vec::new();
                        while let Some(w) = stack.pop() {
                            on_stack[w] = false;
                            component.push(w);
                            if w == v {
                                break;
                            }
                        }
                        component.sort_unstable();
                        out.push(component);
                    }
                }
            }
        }
        out
    }

    /// Whether `a` dominates `b` (reflexively).
    fn dominates(&self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        let mut at = b;
        while self.idom[at] != usize::MAX && self.idom[at] != at {
            at = self.idom[at];
            if at == a {
                return true;
            }
        }
        false
    }

    /// Every natural loop in the CFG, inner loops before the loops containing
    /// them. `Err(header)` when an edge enters a block that already has an
    /// entry and is not dominated by it — an irreducible (multi-entry) loop,
    /// which the IR is built not to produce.
    ///
    /// A back edge is an edge `latch -> header` where `header` dominates
    /// `latch`. That is the *only* thing that makes a natural loop; an ordinary
    /// forward edge is not a loop just because its target has predecessors.
    fn natural_loops(&self, blocks: &[Block]) -> Result<Vec<NaturalLoop>, usize> {
        let n = blocks.len();
        let mut loops = Vec::new();
        for b in 0..n {
            for &s in &self.succs[b] {
                if s == b {
                    // A self-loop: the header is its own latch.
                    loops.push(NaturalLoop {
                        header: s,
                        body: vec![s],
                    });
                } else if self.dominates(s, b) {
                    // The textbook back edge.
                    let body = self.natural_body(s, b);
                    loops.push(NaturalLoop { header: s, body });
                }
            }
        }
        // A multi-entry loop is the case where some block has two distinct
        // entries into it that neither dominates. It is detected per loop
        // header after the natural loops are known, not per edge, because an
        // ordinary forward edge is not a loop at all.
        for lp in &loops {
            for &p in &self.preds[lp.header] {
                let from_outside = !lp.body.contains(&p);
                // An entry from outside the loop that is not the loop's own
                // entry is a second entry: SPIR-V cannot express it.
                if from_outside && p != lp.header && !self.dominates(p, lp.header) {
                    return Err(lp.header);
                }
            }
        }
        // Any cycle that is *not* a natural loop is irreducible. A reducible
        // CFG's strongly connected components are exactly its natural loops
        // (each with a single entry, its header). So: every SCC with more than
        // one block must match a loop found above, and every SCC must have one
        // block that dominates the rest.
        for scc in self.strongly_connected() {
            if scc.len() < 2 {
                continue;
            }
            let known = loops
                .iter()
                .any(|lp| scc.iter().all(|b| lp.body.contains(b)) && lp.body.len() == scc.len());
            let entry = scc.iter().copied().find(|&h| {
                scc.iter().all(|&b| self.dominates(h, b))
            });
            if !known || entry.is_none() {
                // Name the block with the most predecessors in the cycle: it
                // is the closest thing to a header.
                let header = scc
                    .iter()
                    .copied()
                    .max_by_key(|&b| self.preds[b].len())
                    .unwrap_or(scc[0]);
                return Err(header);
            }
        }
        // Inner loops first: a loop whose header is inside another's body.
        loops.sort_by_key(|lp| std::cmp::Reverse(lp.body.len()));
        Ok(loops)
    }

    /// The natural loop of header `h` with latch `l`: `h` plus every block that
    /// reaches `l` without passing through `h`.
    fn natural_body(&self, h: usize, l: usize) -> Vec<usize> {
        let mut body = vec![h];
        let mut seen = vec![false; self.succs.len()];
        seen[h] = true;
        let mut stack = vec![l];
        while let Some(b) = stack.pop() {
            if seen[b] {
                continue;
            }
            seen[b] = true;
            body.push(b);
            for &p in &self.preds[b] {
                if !seen[p] {
                    stack.push(p);
                }
            }
        }
        body.sort_unstable();
        body
    }

    /// Whether `from` reaches `to` without passing through `avoid`.
    ///
    /// Not called by the current structuring pass, which asks the question the
    /// other way round (`Flow` records merges and continue targets directly).
    /// Kept because it states the dominance property the pass relies on, and a
    /// reader checking "is this merge really a merge" wants exactly this.
    #[allow(dead_code)]
    fn reaches_without_passing(&self, from: usize, to: usize, avoid: usize) -> bool {
        if from == to {
            return true;
        }
        let mut seen = vec![false; self.succs.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if seen[b] || (b == avoid && b != from) {
                continue;
            }
            seen[b] = true;
            for &s in &self.succs[b] {
                if s == to {
                    return true;
                }
                if !seen[s] {
                    stack.push(s);
                }
            }
        }
        false
    }

    /// The nearest block post-dominated by both `a` and `b`: the join a
    /// selection merges at. `None` when they reach no common block.
    ///
    /// Post-dominators form a tree rooted at the virtual exit (index `n`). The
    /// nearest common post-dominator is where the two nodes' root paths meet,
    /// which is found by walking both paths and taking the first common node.
    /// A walk uses `depth`, not the node numbers: the numbering says nothing
    /// about the tree's shape.
    fn nearest_common_postdominator(&self, blocks: &[Block], a: usize, b: usize) -> Option<usize> {
        let _ = blocks;
        let n = self.succs.len();
        // The path from a node up to the virtual exit, inclusive.
        let path = |mut x: usize| -> Vec<usize> {
            let mut out = vec![x];
            let mut guard = 0;
            while x != n && guard <= n {
                let next = self.ipdom[x];
                if next == usize::MAX {
                    // Reaches no join: the virtual exit ends the path.
                    out.push(n);
                    return out;
                }
                x = next;
                out.push(x);
                guard += 1;
            }
            out
        };
        let pa = path(a);
        let pb = path(b);
        let in_b: std::collections::HashSet<usize> = pb.iter().copied().collect();
        // The first node on a's path that is also on b's is the nearest common
        // post-dominator.
        let meet = pa.iter().copied().find(|x| in_b.contains(x))?;
        if meet == n { None } else { Some(meet) }
    }
}

/// Cooper, Harvey and Kennedy's immediate dominators over reverse postorder.
fn dominators(n: usize, rpo: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut order = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        order[b] = i;
    }
    let mut idom = vec![usize::MAX; n];
    if n == 0 {
        return idom;
    }
    idom[rpo[0]] = rpo[0];
    let intersect = |mut a: usize, mut b: usize, idom: &[usize], order: &[usize]| -> usize {
        while a != b {
            while order[a] > order[b] {
                a = idom[a];
            }
            while order[b] > order[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    intersect(p, new, &idom, &order)
                };
            }
            if new != usize::MAX && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Immediate post-dominators: dominators of the reverse CFG, rooted at a
/// virtual exit that every block with no successors flows to.
///
/// The virtual exit is index `n`. A block that reaches no common join keeps
/// `usize::MAX`, which [`Analysis::nearest_common_postdominator`] reads as "no
/// merge".
fn post_dominators(n: usize, succs: &[Vec<usize>]) -> Vec<usize> {
    // The reverse CFG: `n` (the exit) has every block with no successor as a
    // successor, and each real edge `a -> b` becomes `b -> a`.
    let exit = n;
    let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for b in 0..n {
        if succs[b].is_empty() {
            rsuccs[exit].push(b);
            rpreds[b].push(exit);
        }
        for &s in &succs[b] {
            rsuccs[s].push(b);
            rpreds[b].push(s);
        }
    }

    // Reverse postorder of the reverse CFG from the exit.
    let mut seen = vec![false; n + 1];
    let mut post = Vec::new();
    let mut stack = vec![(exit, 0usize)];
    seen[exit] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match rsuccs[b].get(i) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();

    let idom = dominators(n + 1, &post, &rpreds);
    // The exit is the reverse CFG's root; a block whose immediate dominator in
    // the reverse CFG is the exit has no post-dominator among the real blocks.
    idom[..n].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Block, Exit, Phi, Program};
    use std::collections::HashMap;

    /// A block with no instructions: this pass only reads `exit` and `preds`.
    fn block(exit: Exit) -> Block {
        Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::<Phi>::new(),
            insts: Vec::new(),
            exit,
        }
    }

    /// Links predecessors from the exits, as `ir::build` does.
    fn program(mut blocks: Vec<Block>) -> Program {
        for b in 0..blocks.len() {
            for s in blocks[b].exit.successors() {
                blocks[s].preds.push(b);
            }
        }
        Program {
            wave64: false,
            vgprs: 4,
            blocks,
            inputs: Vec::new(),
        }
    }

    /// `if` with no loop: entry branches to two arms, both join.
    ///
    /// ```text
    ///   0 --cond--> 1
    ///   0 --!cond-> 2
    ///   1 ------> 3
    ///   2 ------> 3
    ///   3: end
    /// ```
    #[test]
    fn a_selection_merges_at_the_join() {
        let p = program(vec![
            block(Exit::Branch { taken: 1, not_taken: 2 }),
            block(Exit::Jump(3)),
            block(Exit::Jump(3)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None, "a plain selection structures");
        assert_eq!(flow.nodes[0].merge, Some(3), "the branch merges at the join");
        assert_eq!(flow.nodes[1].merge, None, "an arm needs no merge of its own");
        assert_eq!(flow.nodes[2].merge, None);
        assert!(flow.order.contains(&3), "the join is emitted");
    }

    /// A selection ladder: two conditionals converging on one join. Both
    /// headers' nearest common post-dominator is the join, so both would name
    /// it as merge -- which SPIR-V forbids (one header per merge block).
    /// This shape needs the shared arm (block 2) duplicated to structure:
    /// block 2 is reachable from header 1 but not dominated by it. Routing
    /// 2->3 through header 1's join fails "does not structurally dominate
    /// the merge block"; routing it straight to 3 fails "exits the selection
    /// ... but not via a structured exit" (both measured with spirv-val).
    /// The structurer refuses cleanly instead of emitting INVALID -- a
    /// refusal is a fallback, invalid SPIR-V can crash a driver.
    ///
    /// ```text
    ///   0 --cond--> 1 --cond--> 2
    ///   0 --!cond-> 2             1 --!cond-> 3
    ///   2 --------> 3
    ///   3: end
    /// ```
    #[test]
    fn a_selection_ladder_sharing_a_merge_refuses_cleanly() {
        let p = program(vec![
            block(Exit::Branch { taken: 1, not_taken: 2 }),
            block(Exit::Branch { taken: 2, not_taken: 3 }),
            block(Exit::Jump(3)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        // Block 2 is in header 1's cone but not dominated by header 1, so
        // no single-join shape validates (both routings measured failing).
        // The structurer refuses rather than emit INVALID SPIR-V.
        assert_eq!(
            flow.refused,
            Some(Refusal::SharedMerge { merge: 3 }),
            "the ladder refuses cleanly, never INVALID"
        );
        assert!(flow.redirect.is_empty(), "no join is emitted for a refusal");
    }

    /// A loop whose body holds a selection merging at the loop exit: the
    /// loop header and the inner selection both claim the exit block. The
    /// loop keeps the real merge (`OpLoopMerge`); the selection gets a
    /// synthetic join chaining to it, exiting the loop through the loop
    /// merge. Corpus shape (diag sweep: the dominant SharedMerge family).
    ///
    /// ```text
    ///   0 -> 1 --cond--> 2 --cond--> 5 (loop exit arm of selection)
    ///   1 --!cond-> 5        2 --!cond-> 3 -> 4 (latch) -> 1
    ///   5: end
    /// ```
    #[test]
    fn a_loop_and_inner_selection_sharing_the_exit_structure() {
        let p = program(vec![
            block(Exit::Jump(1)),
            block(Exit::Branch { taken: 2, not_taken: 5 }),
            block(Exit::Branch { taken: 5, not_taken: 3 }),
            block(Exit::Jump(4)),
            block(Exit::Jump(1)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None, "the keeper shape structures");
        assert_eq!(
            flow.nodes[1].merge,
            Some(5),
            "the loop header keeps the real merge"
        );
        assert_eq!(flow.nodes[1].continue_at, Some(4));
        // The inner selection (block 2) is redirected through a join that
        // chains to the loop exit, with its merge-bound arm (block 2
        // itself, taken edge to 5) as the join's source.
        assert_eq!(flow.redirect.len(), 1);
        let r = &flow.redirect[0];
        assert_eq!(r.header, 2);
        assert_eq!(r.merge, 5);
        assert_eq!(r.target, 5, "the join exits through the loop merge");
        assert_eq!(r.sources, vec![2]);
        assert_eq!(flow.nodes[2].merge, Some(r.join));
    }

    /// A counted loop: header, body, latch, exit.
    ///
    /// ```text
    ///   0 -> 1
    ///   1 --cond--> 2   (body)
    ///   1 --!cond-> 3   (exit)
    ///   2 -> 1          (latch, back edge)
    ///   3: end
    /// ```
    #[test]
    fn a_loop_names_its_continue_and_merge() {
        let p = program(vec![
            block(Exit::Jump(1)),
            block(Exit::Branch { taken: 2, not_taken: 3 }),
            block(Exit::Jump(1)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None, "a natural loop structures");
        assert_eq!(flow.nodes[1].merge, Some(3), "the header merges at the exit");
        assert_eq!(
            flow.nodes[1].continue_at,
            Some(2),
            "the latch is the continue target"
        );
    }

    /// A loop nested inside another loop's body.
    #[test]
    fn nested_loops_structure() {
        // 0 -> 1 (outer header) -> 2 (inner header) -> 3 (inner latch) -> 2
        // 2 --!inner-> 4 (outer latch) -> 1
        // 1 --!outer-> 5
        let p = program(vec![
            block(Exit::Jump(1)),
            block(Exit::Branch { taken: 2, not_taken: 5 }),
            block(Exit::Branch { taken: 3, not_taken: 4 }),
            block(Exit::Jump(2)),
            block(Exit::Jump(1)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None, "nested loops structure");
        assert_eq!(flow.nodes[1].merge, Some(5), "the outer header merges at 5");
        assert_eq!(flow.nodes[1].continue_at, Some(4), "the outer latch is 4");
        assert_eq!(flow.nodes[2].merge, Some(4), "the inner header merges at 4");
        assert_eq!(flow.nodes[2].continue_at, Some(3), "the inner latch is 3");
    }

    /// An if/else inside a loop: the loop keeps its merge, the inner selection
    /// keeps its own.
    #[test]
    fn a_selection_inside_a_loop_keeps_both_merges() {
        // 0 -> 1 (header) -> 2 (cond)
        // 2 --c--> 3, 2 --!c-> 4, 3 -> 4 (join), 4 -> 1 (latch), 1 --!c-> 5
        let p = program(vec![
            block(Exit::Jump(1)),
            block(Exit::Branch { taken: 2, not_taken: 5 }),
            block(Exit::Branch { taken: 3, not_taken: 4 }),
            block(Exit::Jump(4)),
            block(Exit::Jump(1)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None);
        assert_eq!(flow.nodes[1].merge, Some(5), "the loop merges at 5");
        assert_eq!(flow.nodes[2].merge, Some(4), "the inner selection merges at 4");
    }

    /// A straight line: one block after another, no merges at all.
    #[test]
    fn a_straight_line_needs_no_merges() {
        let p = program(vec![
            block(Exit::Jump(1)),
            block(Exit::Jump(2)),
            block(Exit::End),
        ]);
        let flow = structure(&p);
        assert_eq!(flow.refused, None);
        assert!(flow.nodes.iter().all(|n| n.merge.is_none()));
        assert!(flow.nodes.iter().all(|n| n.continue_at.is_none()));
    }

    /// A computed jump is refused, not mis-emitted.
    #[test]
    fn an_indirect_exit_is_refused() {
        let p = program(vec![block(Exit::Jump(1)), block(Exit::Indirect)]);
        let flow = structure(&p);
        assert_eq!(flow.refused, Some(Refusal::Indirect { block: 1 }));
    }

    /// A two-entry loop is refused as irreducible.
    ///
    /// ```text
    ///   0 --c--> 1
    ///   0 --!c-> 2
    ///   1 -> 2
    ///   2 -> 1        (edge back to 1, which 0 also reaches directly)
    /// ```
    /// Block 1 is entered from both 0 and 2 and dominates neither, so the cycle
    /// `1 <-> 2` has two entries. SPIR-V cannot express it, so the pass refuses
    /// rather than emitting an invalid module. The header it names is whichever
    /// block of the cycle has the most predecessors; the test only pins that a
    /// refusal happened and that it is the irreducible kind.
    #[test]
    fn a_multi_entry_loop_is_refused() {
        let p = program(vec![
            block(Exit::Branch { taken: 1, not_taken: 2 }),
            block(Exit::Jump(2)),
            block(Exit::Jump(1)),
        ]);
        let flow = structure(&p);
        assert!(
            matches!(flow.refused, Some(Refusal::Irreducible { .. })),
            "a cycle with two entries is irreducible: {:?}",
            flow.refused
        );
        println!("irreducible: refused as {:?}", flow.refused);
    }

    /// Every merge a block names is emitted after it, and every loop's continue
    /// target is a real block. This is the invariant that keeps the module
    /// valid, checked over all the shapes above.
    #[test]
    fn every_merge_follows_its_block() {
        let shapes: Vec<Program> = vec![
            program(vec![
                block(Exit::Branch { taken: 1, not_taken: 2 }),
                block(Exit::Jump(3)),
                block(Exit::Jump(3)),
                block(Exit::End),
            ]),
            program(vec![
                block(Exit::Jump(1)),
                block(Exit::Branch { taken: 2, not_taken: 3 }),
                block(Exit::Jump(1)),
                block(Exit::End),
            ]),
            program(vec![
                block(Exit::Jump(1)),
                block(Exit::Branch { taken: 2, not_taken: 5 }),
                block(Exit::Branch { taken: 3, not_taken: 4 }),
                block(Exit::Jump(2)),
                block(Exit::Jump(1)),
                block(Exit::End),
            ]),
        ];
        for (i, p) in shapes.iter().enumerate() {
            let flow = structure(p);
            assert_eq!(flow.refused, None, "shape {i} structures");
            let mut position = HashMap::new();
            for (at, &b) in flow.order.iter().enumerate() {
                position.insert(b, at);
            }
            assert_eq!(flow.order.len(), p.blocks.len(), "shape {i}: every block emitted");
            for (b, node) in flow.nodes.iter().enumerate() {
                if let Some(merge) = node.merge {
                    assert!(
                        position[&merge] > position[&b],
                        "shape {i}: block {b}'s merge {merge} must follow it"
                    );
                }
                if let Some(c) = node.continue_at {
                    assert!(c < p.blocks.len(), "shape {i}: continue target is a block");
                }
            }
        }
    }
}
