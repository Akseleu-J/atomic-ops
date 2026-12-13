"""B4 (intra-chunk backward). NO clamp masks on level-1/2 (fix of O-1) and no dr scatter.
Concatenate-based placement only (Mosaic has no scatter-add)."""
import jax.numpy as jnp
from ..precision import exp_nonpos, sanitize


def local_scatter(x, lo, bs, D):
    n = x.shape[0]
    parts = []
    if lo: parts.append(jnp.zeros((lo, D), jnp.float32))
    parts.append(x)
    if bs - lo - n: parts.append(jnp.zeros((bs - lo - n, D), jnp.float32))
    return jnp.concatenate(parts, 0) if len(parts) > 1 else x


def local_place(vals, T, offset):
    return local_scatter(vals, offset, T, vals.shape[-1])


def _diag_lean(q, k, bk, gc, dAqk, dAkk, s0, s1, scale, dc_):
    """Pairwise diagonal. Causal pairs i > j only, with the mask applied before exp
    (the device Marin and deltanet-tpu use): exp(-inf) = 0 above the diagonal, and
    no clip, so strong decay is not biased upward by exp(-diff_clip). The i == j
    pair (decay exactly 1) is handled analytically and left out of dgc, where its
    terms cancel exactly (see _diag_btl). dc_ is kept for the signature only."""
    del dc_
    gd = gc[s0:s1]
    n = s1 - s0
    ii = jnp.arange(n)
    below = (ii[:, None] > ii[None, :]).astype(jnp.float32)[:, :, None]
    E = jnp.exp(jnp.minimum(gd[:, None, :] - gd[None, :, :], 0.0)) * below   # see fwd/scores.py::_dia_lean
    dMq, dMk = dAqk[s0:s1, s0:s1], dAkk[s0:s1, s0:s1]
    diag_q = jnp.sum(dMq * (ii[:, None] == ii[None, :]), axis=1)[:, None]
    qd, kd, bkd = q[s0:s1], k[s0:s1], bk[s0:s1]
    Ek = E * kd[None, :, :]
    dq_d = scale * jnp.sum(dMq[:, :, None] * Ek, axis=1)
    dbk_d = jnp.sum(dMk[:, :, None] * Ek, axis=1)
    M = dMq[:, :, None] * (scale * qd)[:, None, :] + dMk[:, :, None] * bkd[:, None, :]
    dk_d = jnp.sum(M * E, axis=0)
    dgc_d = qd * dq_d + bkd * dbk_d - kd * dk_d
    return dq_d + scale * diag_q * kd, dbk_d, dk_d + scale * diag_q * qd, dgc_d


def _unit_scale(m, axis):
    """max |m| along axis and its reciprocal (1 where the max is 0)."""
    s = jnp.max(jnp.abs(m), axis=axis)
    return s, jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), 1.0)


def _left2(mq, mk, r, dot, stack):
    """(mq @ r, mk @ r): one MXU call on [mq; mk] when stacking."""
    from ..fwd.scores import pair_dot
    return pair_dot(mq, mk, r, dot, stack)


def _right2(mq, mk, lq, lk, dot, stack, sq=1.0):
    """sq * mq.T @ lq + mk.T @ lk: one contraction over [sq * mq; mk] when stacking
    (the unstacked form keeps the original rounding order)."""
    if not stack:
        return sq * dot(mq.T, lq) + dot(mk.T, lk)
    return dot(jnp.concatenate([sq * mq, mk], 0).T, jnp.concatenate([lq, lk], 0))


def _diag_btl(q, k, bk, gc, dAqk, dAkk, s0, s1, scale, dot, dm_scaling=True, stack=False):
    """BTL diagonal block of B4.

    The legs ea, ec span e^{-half}..e^{+half}. Their product is exact, but in a
    dot the small leg meets the small score gradient dM first: dM * k * ec can
    fall below the float32 normal range (~1.2e-38), and TPU flushes such
    values to zero. At bs2=32, g=-5 (half ~ 77.5) this lost the dominant terms
    of dg (rel L2 0.70 on TPU). With dm_scaling, each row (for the left dots)
    or column (for the right dots) of dM is first scaled to max |.| = 1 and the
    scale is restored after the large leg is applied, so only terms that are
    negligible relative to their row/column can underflow. Off-diagonal blocks
    never need this: there both legs are <= 1 (as in Marin and deltanet-tpu).
    """
    from ..fwd.scores import btl_legs
    ea, ec = btl_legs(gc, s0, s1)
    qt, bkt, kt = q[s0:s1] * ea, bk[s0:s1] * ea, k[s0:s1] * ec
    dMq, dMk = dAqk[s0:s1, s0:s1], dAkk[s0:s1, s0:s1]
    if dm_scaling:
        # Second cause, the larger one (probe_b4_localize.py): each leg is exp of an
        # argument up to +-half, whose rounding (~half * 6e-8) makes the leg off by
        # ~5e-6 relative. dgc is a row-minus-column difference in which the i == j
        # terms cancel exactly; through the legs they did not, and at strong decay
        # dgc is small, so the residue dominated (dgc rel 4.5e-3 at bs2=32, g=-5).
        # The i == j pair has decay exp(0) = 1 exactly: take it out of the dots,
        # add its dq/dk contribution analytically, and leave it out of dgc.
        n = s1 - s0
        ii = jnp.arange(n)
        eye = (ii[:, None] == ii[None, :]).astype(dMq.dtype)
        diag_q = jnp.sum(dMq * eye, axis=1)[:, None]          # dAqk_ii (dAkk_ii is 0: strict)
        dMq = dMq * (1.0 - eye)
        sq, iq = _unit_scale(dMq, 1); sk, ik = _unit_scale(dMk, 1)       # rows
        lq, lk = _left2(dMq * iq[:, None], dMk * ik[:, None], kt, dot, stack)
        dq_d = (scale * lq * ea) * sq[:, None]
        dbk_d = (lk * ea) * sk[:, None]
        # Right dots stay separate even when stacking: a column scale shared by dMq
        # and dMk lets the smaller one's terms underflow again at long half-spans
        # (bs2=32, g=-5: dg 1.3e-5 -> 1.2e-4 on CPU), and dgc's cancellation needs them.
        cq, jq = _unit_scale(dMq, 0); ck, jk = _unit_scale(dMk, 0)       # columns
        dk_d = ((scale * dot((dMq * jq[None, :]).T, qt) * ec) * cq[:, None]
                + (dot((dMk * jk[None, :]).T, bkt) * ec) * ck[:, None])
        qd, kd, bkd = q[s0:s1], k[s0:s1], bk[s0:s1]
        dgc_d = qd * dq_d + bkd * dbk_d - kd * dk_d          # i == j terms cancel: omitted
        return dq_d + scale * diag_q * kd, dbk_d, dk_d + scale * diag_q * qd, dgc_d
    dqt, dbkt = _left2(dMq, dMk, kt, dot, stack); dqt = scale * dqt
    dkt = _right2(dMq, dMk, qt, bkt, dot, stack, scale)
    dq_d, dbk_d, dk_d = dqt * ea, dbkt * ea, dkt * ec
    qd, kd, bkd = q[s0:s1], k[s0:s1], bk[s0:s1]
    return dq_d, dbk_d, dk_d, qd * dq_d + bkd * dbk_d - kd * dk_d


def b4_2l_values(q, k, b, gc, dAqk, dAkk, *, scale, cfg, dot):
    """dAqk/dAkk already causal/strict-masked. Returns dq, dk, db, dgc for one chunk."""
    T, bs, bs2, dc_, c_ = cfg.bt, cfg.score_bs, cfg.bs2, cfg.diff_clip, cfg.clip
    st = cfg.stack_dots
    idx = jnp.arange(T); bk = b * k; D = q.shape[-1]
    dk_global = jnp.zeros((T, D), jnp.float32); dgc_global = jnp.zeros((T, D), jnp.float32)
    dq_parts, dbk_parts = [], []
    for p in range(T // bs):
        p0, p1 = p * bs, (p + 1) * bs
        z = jnp.zeros((bs, D), jnp.float32)
        dq_loc = dbk_loc = dk_loc = dgc_loc = z
        before = (idx < p0).astype(jnp.float32)
        if p0 > 0:
            r1 = gc[p0]
            a1, _ = exp_nonpos(gc[p0:p1] - r1[None, :]); c1, _ = exp_nonpos(r1[None, :] - gc)
            qt1, bkt1 = q[p0:p1] * a1, bk[p0:p1] * a1
            kt1 = k * c1 * before[:, None]
            dMq1 = dAqk[p0:p1] * before[None, :]; dMk1 = dAkk[p0:p1] * before[None, :]
            dqt1, dbkt1 = _left2(dMq1, dMk1, kt1, dot, st); dqt1 = scale * dqt1
            dkt1 = _right2(dMq1, dMk1, qt1, bkt1, dot, st, scale)
            dq_loc = dq_loc + dqt1 * a1; dbk_loc = dbk_loc + dbkt1 * a1
            dk_global = sanitize(dk_global + dkt1 * c1 * before[:, None], c_)
            dgc_global = sanitize(dgc_global - dkt1 * kt1, c_)          # no mask (O-1)
            dgc_loc = dgc_loc + (dqt1 * qt1 + dbkt1 * bkt1)
        for kk in range(bs // bs2):
            lo, hi = kk * bs2, (kk + 1) * bs2
            q0, q1 = p0 + lo, p0 + hi
            if kk > 0:
                r2 = gc[q0]
                a2, _ = exp_nonpos(gc[q0:q1] - r2[None, :]); c2, _ = exp_nonpos(r2[None, :] - gc[p0:q0])
                qt2, bkt2 = q[q0:q1] * a2, bk[q0:q1] * a2
                kt2 = k[p0:q0] * c2
                dMq2, dMk2 = dAqk[q0:q1, p0:q0], dAkk[q0:q1, p0:q0]
                dqt2, dbkt2 = _left2(dMq2, dMk2, kt2, dot, st); dqt2 = scale * dqt2
                dkt2 = _right2(dMq2, dMk2, qt2, bkt2, dot, st, scale)
                dq_loc = dq_loc + local_scatter(dqt2 * a2, lo, bs, D)
                dbk_loc = dbk_loc + local_scatter(dbkt2 * a2, lo, bs, D)
                dk_loc = dk_loc + local_scatter(dkt2 * c2, 0, bs, D)
                dgc_loc = dgc_loc + local_scatter(-(dkt2 * kt2), 0, bs, D)
                dgc_loc = dgc_loc + local_scatter(dqt2 * qt2 + dbkt2 * bkt2, lo, bs, D)
            if cfg.diag == "btl":
                dq_d, dbk_d, dk_d, dgc_d = _diag_btl(q, k, bk, gc, dAqk, dAkk, q0, q1, scale, dot,
                                                     dm_scaling=cfg.btl_dm_scaling, stack=st)
            else:
                dq_d, dbk_d, dk_d, dgc_d = _diag_lean(q, k, bk, gc, dAqk, dAkk, q0, q1, scale, dc_)
            dq_loc = dq_loc + local_scatter(dq_d, lo, bs, D)
            dbk_loc = dbk_loc + local_scatter(dbk_d, lo, bs, D)
            dk_loc = dk_loc + local_scatter(dk_d, lo, bs, D)
            dgc_loc = dgc_loc + local_scatter(dgc_d, lo, bs, D)
        dq_parts.append(dq_loc); dbk_parts.append(dbk_loc)
        dk_global = sanitize(dk_global + local_place(dk_loc, T, p0), c_)
        dgc_global = sanitize(dgc_global + local_place(dgc_loc, T, p0), c_)
    dq_v = sanitize(jnp.concatenate(dq_parts, 0), c_)
    dbk_v = sanitize(jnp.concatenate(dbk_parts, 0), c_)
    return dq_v, sanitize(dk_global + dbk_v * b, c_), sanitize(dbk_v * k, c_), sanitize(dgc_global, c_)
