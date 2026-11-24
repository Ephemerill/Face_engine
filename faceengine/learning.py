"""Sample judgement: decides whether a new face sample improves a person's recognition profile.

A sample is kept only if it passes every gate, otherwise it is discarded with a reason (shown in the UI):

  low_quality   geometric/photometric quality too low (size, pose, blur, exposure, detector score)
  inconsistent  BOTH recognisers must independently place it clearly with this person (two-judge
                agreement) - rejects occlusions, motion blur, mid-blink frames and mis-associations
  redundant     a near-identical view is already stored - no new information
  saturated     this head-pose cell already has enough good views; a new sample only replaces the
                weakest one if it is clearly better quality ("upgrade")

Because each pose cell has a capacity, gathering naturally stops once the profile covers every
angle well; after that only quality upgrades happen.
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .gallery import CELL_CAP, Gallery, fuse, pose_cell

KEPT, UPGRADE = "kept", "upgrade"
LOW_QUALITY, INCONSISTENT, REDUNDANT, SATURATED = "low_quality", "inconsistent", "redundant", "saturated"


def judge(g: Gallery, cfg: Config, ident: int, ada, arc, q: float, yaw: float, pitch: float,
          check_consistency: bool = True, q_min: float | None = None, upgrade_dup: float = 0.15,
          upgrade_cell: float = 0.08) -> tuple[str, int | None]:
    """Returns (verdict, template_id_to_replace). Verdict in KEPT/UPGRADE (accept) or a rejection reason.

    `q` is on whatever scale the stored templates use (eDifFIQA utility once audited); the upgrade
    margins must match that scale.
    """
    if q < (cfg.q_min_template if q_min is None else q_min):
        return LOW_QUALITY, None
    with g.lock:
        n = g.count(ident)
        if n and check_consistency:
            sa, sb = g.model_scores_for(ident, ada, arc)
            m = g.match(ada, arc)
            if (min(sa, sb) < cfg.t_accept or m is None or m.identity != ident
                    or m.score - m.second < cfg.t_margin):
                return INCONSISTENT, None
        if n == 0:
            return KEPT, None
        idx, cells, counts = g.cells(ident)
        sims = g.similarities(ada, arc)[idx]
        cell = pose_cell(yaw, pitch)
        nearest = int(np.argmax(sims))
        if sims[nearest] >= cfg.template_diversity:
            # near-duplicate: only worth it as a clearly better-quality replacement of that view
            if g.t_q[idx[nearest]] + upgrade_dup < q and cells[nearest] == cell:
                return UPGRADE, int(g.t_id[idx[nearest]])
            return REDUNDANT, None
        if counts[cell] >= CELL_CAP[cell]:
            in_cell = np.flatnonzero(cells == cell)
            weakest = in_cell[int(np.argmin(g.t_q[idx[in_cell]]))]
            if g.t_q[idx[weakest]] + upgrade_cell < q:
                return UPGRADE, int(g.t_id[idx[weakest]])
            return SATURATED, None
        return KEPT, None


def consider(g: Gallery, cfg: Config, ident: int, smp, source: str, check_consistency=True, curator=None) -> str:
    """Stage 1 of sample judgement (cheap, on the recognition thread): capture context, geometric quality,
    two-recogniser consistency and novelty against the stored views. Candidates that pass go to the
    curator (stage 2: full chip check + final decision on the eDifFIQA scale) when one is running."""
    g.bump_stat(ident, "seen")
    ctx = getattr(smp, "ctx", None)
    veto = ctx.veto(cfg) if ctx is not None else None
    if veto:
        g.bump_stat(ident, veto)
        from .quality import debug_save
        debug_save(cfg, smp.chip, f"{ident}_live-{veto}")
        return veto
    if curator is not None:
        # novelty on the stored (utility) scale is decided by the curator; here only cheap gates
        verdict, _ = judge(g, cfg, ident, smp.ada, smp.arc, 1.0, smp.yaw, smp.pitch, check_consistency, q_min=0.0)
        if smp.q < curator.cam.q_template():      # geometric gate, relative to what this camera delivers
            verdict = LOW_QUALITY
        elif verdict == UPGRADE and smp.q < 0.7:      # near-duplicate that is unlikely to be a better photo
            verdict = REDUNDANT
        if verdict in (KEPT, UPGRADE, SATURATED):     # saturated cells may still take a better photo
            curator.submit(ident, smp, source)
            return "pending"
        g.bump_stat(ident, verdict)
        return verdict
    verdict, replace = judge(g, cfg, ident, smp.ada, smp.arc, smp.q, smp.yaw, smp.pitch, check_consistency)
    g.bump_stat(ident, verdict)
    if verdict in (KEPT, UPGRADE):
        g.add_template(ident, smp.ada, smp.arc, smp.q, smp.chip, source, cfg.max_templates,
                       smp.yaw, smp.pitch, replace_tid=replace)
    return verdict


def select_initial(samples: list, k: int, diversity: float) -> list:
    """Pick up to k samples covering as many pose cells as possible, best quality first, no near-duplicates."""
    chosen, cell_count = [], np.zeros(9, int)
    for x in sorted(samples, key=lambda x: -x.q):
        c = pose_cell(x.yaw, x.pitch)
        if cell_count[c] >= CELL_CAP[c]:
            continue
        fx = fuse(x.ada, x.arc)
        if any(float(fx @ fuse(y.ada, y.arc)) >= diversity for y in chosen):
            continue
        chosen.append(x)
        cell_count[c] += 1
        if len(chosen) >= k:
            break
    return chosen or sorted(samples, key=lambda x: -x.q)[:1]
