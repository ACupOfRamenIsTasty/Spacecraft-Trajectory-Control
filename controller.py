import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Persistent module-level state.
#
# main.py calls compute_control_action() as a plain function, once per
# integration step, for 64 different initial conditions in sequence (it
# never re-imports controller.py). We therefore keep our own state in a
# module-level dict and detect the start of a new run ourselves: every run
# begins at t = 0, at which point (by construction) xm = D_EM, ym = 0
# exactly. That is a cheap, exact way to detect "a new 10-day mission has
# just started" without needing t to be passed into the function.
# ---------------------------------------------------------------------------
_STATE = {
    'initialized': False,
    'call_count': 0,           # steps since the outbound burn
    'ref_traj': None,          # reference trajectory after outbound burn
    'return_planned': False,
    'return_call_count': 0,
    'return_ref_traj': None,
}

DT = 60.0                      # must match main.py's fixed time step
OUTBOUND_HORIZON = 8 * 24 * 3600.0   # search window used only for planning
RETURN_HORIZON = 9 * 24 * 3600.0

# Gains for the PD trim (regulation) loop that keeps the spacecraft on the
# planned reference trajectory. These are intentionally small: the plant
# model used for planning is *identical* to main.py's, so in the absence of
# any disturbance the tracking error is ~0 and the trim term is essentially
# a safety net, not the primary control effort.
KP_TRIM = 2.0e-9   # 1/s^2  (acts on a position error in km)
KD_TRIM = 4.0e-5   # 1/s    (acts on a velocity error in km/s)


def _advance_one_burn_step(x, y, vx, vy, t, dvx, dvy, pc, dt=DT):
    """Replicate main.py's own one-step update (gravity + the impulsive
    burn's acceleration integrated together, velocity updated before
    position) so a reference trajectory built for the PD trim starts from
    the *actual* post-burn state at t + dt, not from the pre-burn position
    mislabeled with the post-burn time. Skipping this was harmless for the
    small (~1-2 km/s) burns the outbound leg uses, but introduces a
    position error of hundreds of km for the larger return burns now in
    play, which the trim's small gains then have to (expensively, or
    unsuccessfully) claw back over the following days."""
    xm = pc['D_EM'] * np.cos(pc['OMEGA_M'] * t)
    ym = pc['D_EM'] * np.sin(pc['OMEGA_M'] * t)
    ax_grav, ay_grav, _, _ = _gravity(x, y, xm, ym, pc)
    ax_ctrl, ay_ctrl = dvx / dt, dvy / dt
    vx_new = vx + (ax_grav + ax_ctrl) * dt
    vy_new = vy + (ay_grav + ay_ctrl) * dt
    x_new = x + vx_new * dt
    y_new = y + vy_new * dt
    return x_new, y_new, vx_new, vy_new, t + dt


def _gravity(x, y, xm, ym, pc):
    G, M_E, M_M = pc['G'], pc['M_E'], pc['M_M']
    d_e = np.hypot(x, y)
    d_m = np.hypot(x - xm, y - ym)
    ax = -G * M_E * x / d_e**3 - G * M_M * (x - xm) / d_m**3
    ay = -G * M_E * y / d_e**3 - G * M_M * (y - ym) / d_m**3
    return ax, ay, d_e, d_m


def _coast_forward(x, y, vx, vy, t0, duration, pc, watch='moon', dt=DT, max_steps=None):
    """Propagate the (uncontrolled, coasting) two-body-with-Moon dynamics
    forward using the same explicit-Euler scheme as main.py (at time step
    `dt`, which may be coarser than main.py's 60 s for a fast search, and
    is set back to 60 s when building the final reference trajectory).
    Stops early once the tracked distance (to the Moon for the outbound
    leg, to the Earth for the return leg) has clearly passed its minimum,
    to keep the optimizer's search cheap.
    """
    D_EM, OMEGA_M = pc['D_EM'], pc['OMEGA_M']
    R_E = pc['R_E']
    n_steps = int(duration / dt)
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)
    t = t0
    traj = []
    best = np.inf
    worse_count = 0
    patience_steps = max(20, int(6 * 3600.0 / dt))  # ~6 hours of "no improvement" before stopping
    for _ in range(n_steps):
        xm = D_EM * np.cos(OMEGA_M * t)
        ym = D_EM * np.sin(OMEGA_M * t)
        ax_g, ay_g, d_e, d_m = _gravity(x, y, xm, ym, pc)
        vx += ax_g * dt
        vy += ay_g * dt
        x += vx * dt
        y += vy * dt
        t += dt
        traj.append((t, x, y, vx, vy, d_e, d_m))

        tracked = d_m if watch == 'moon' else d_e
        if tracked < best:
            best = tracked
            worse_count = 0
        else:
            worse_count += 1
        # Stop once we are clearly past the closest approach (saves a lot
        # of compute during the optimizer's search) or if we hit Earth.
        if worse_count > patience_steps or d_e < R_E:
            break
    return traj


SEARCH_DT = 180.0        # 3x coarser than main.py's dt, used only inside the optimizer
SEARCH_MAX_STEPS = 2000  # hard cap on simulated steps per optimizer evaluation


def _minimize_nelder_mead(objective, x0, args=(), bounds=None, xatol=1e-3, fatol=1e0, maxiter=60):
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    if bounds is None:
        bounds = [(-np.inf, np.inf)] * n
    lower = np.array([b[0] for b in bounds], dtype=float)
    upper = np.array([b[1] for b in bounds], dtype=float)

    def clip(vec):
        return np.clip(vec, lower, upper)

    x = clip(x0)
    best_val = objective(x, *args)
    step = np.maximum(1e-2, 0.25 * np.maximum(1.0, np.abs(x)))

    for _ in range(maxiter):
        improved = False
        for i in range(n):
            for direction in (1.0, -1.0):
                cand = x.copy()
                cand[i] = np.clip(cand[i] + direction * step[i], lower[i], upper[i])
                cand_val = objective(cand, *args)
                if cand_val < best_val:
                    x = cand
                    best_val = cand_val
                    improved = True
        if not improved:
            step *= 0.5
            if np.max(step) <= xatol:
                break

    return type('Result', (), {'x': x, 'fun': best_val})()


def _objective_outbound_locate(dv, x0, y0, vx0, vy0, t0, pc, dt=SEARCH_DT, max_steps=None):
    """Coarse, quadratic-pull objective used only to locate the right
    region of burn-space (aims at a single target miss distance, which
    gives the optimizer a much clearer gradient than a flat safe band)."""
    # NOTE: max_steps now defaults to covering the *full* OUTBOUND_HORIZON at
    # whatever dt is passed in, rather than a fixed step cap. The fixed cap
    # (SEARCH_MAX_STEPS steps at SEARCH_DT) previously covered only ~4.17 days
    # regardless of the intended horizon, silently blinding the coarse search
    # to anything past that point.
    if max_steps is None:
        max_steps = int(OUTBOUND_HORIZON / dt) + 10
    dvx, dvy = dv
    traj = _coast_forward(x0, y0, vx0 + dvx, vy0 + dvy, t0, OUTBOUND_HORIZON, pc,
                           watch='moon', dt=dt, max_steps=max_steps)
    if not traj:
        return 1e12
    d_m_vals = np.array([row[6] for row in traj])
    d_e_vals = np.array([row[5] for row in traj])
    miss = d_m_vals.min() - pc['R_M']
    target = 3000.0
    min_d_e = d_e_vals.min()
    safety_margin = pc['R_E'] + 300.0
    penalty = 0.0
    if min_d_e < safety_margin:
        penalty = 1e3 * ((safety_margin - min_d_e) / 100.0)**2
    reg = 1e-8 * (dvx**2 + dvy**2)
    return ((miss - target) / 1000.0)**2 + reg + penalty


def _objective_outbound(dv, x0, y0, vx0, vy0, t0, pc, dt=SEARCH_DT, max_steps=None):
    if max_steps is None:
        max_steps = int(OUTBOUND_HORIZON / dt) + 10
    dvx, dvy = dv
    traj = _coast_forward(x0, y0, vx0 + dvx, vy0 + dvy, t0, OUTBOUND_HORIZON, pc,
                           watch='moon', dt=dt, max_steps=max_steps)
    if not traj:
        return 1e12
    d_m_vals = np.array([row[6] for row in traj])
    d_e_vals = np.array([row[5] for row in traj])
    miss = d_m_vals.min() - pc['R_M']

    # Safe-band objective: any close approach between 1000 km and 5000 km
    # from the Moon's surface counts as equally good (well clear of both a
    # surface graze and the 6500 km success threshold); push back smoothly
    # outside that band instead of chasing one exact point (which was
    # letting the optimizer occasionally overshoot onto a collision course).
    low, high = 1000.0, 5000.0
    if miss < low:
        core = ((low - miss) / 1000.0)**2
    elif miss > high:
        core = ((miss - high) / 1000.0)**2
    else:
        core = 0.0

    # Safety margin: main.py ends the run the instant d_e < R_E + 100, which
    # would prematurely terminate the mission before the Moon is reached.
    # Penalize any outbound trajectory that dips too close to Earth first.
    min_d_e = d_e_vals.min()
    safety_margin = pc['R_E'] + 300.0
    penalty = 0.0
    if min_d_e < safety_margin:
        penalty = 1e3 * ((safety_margin - min_d_e) / 100.0)**2
    # small regularization keeps the optimizer from wandering to
    # needlessly large (still affordable, but pointless) burns
    reg = 1e-8 * (dvx**2 + dvy**2)
    return core + reg + penalty


def _objective_return(dv, x0, y0, vx0, vy0, t0, pc, horizon=RETURN_HORIZON, dt=SEARCH_DT, max_steps=None):
    # t0 here must be the TRUE pre-integration simulation time (matching
    # what main.py's xm, ym were computed at for this step) -- see
    # _plan_return_burn_grid and its caller for why this matters. The burn
    # is not applied "in place": we first replicate main.py's one-step
    # update (gravity + burn acceleration integrated together, position
    # updated from the new velocity) to get the true state at t0 + DT,
    # then coast from there for the rest of the horizon.
    dvx, dvy = dv
    x1, y1, vx1, vy1, t1 = _advance_one_burn_step(x0, y0, vx0, vy0, t0, dvx, dvy, pc, dt=DT)
    remaining = horizon - DT
    if remaining <= 0:
        return np.hypot(x1, y1)
    if max_steps is None:
        max_steps = int(remaining / dt) + 10
    traj = _coast_forward(x1, y1, vx1, vy1, t1, remaining, pc,
                           watch='earth', dt=dt, max_steps=max_steps)
    d_e_first = np.hypot(x1, y1)
    if not traj:
        return d_e_first
    d_e_vals = np.array([row[5] for row in traj])
    reg = 1e-8 * (dvx**2 + dvy**2)
    return min(d_e_vals.min(), d_e_first) + reg


MAX_BURN_DV = 4.5  # km/s cap per burn -- keeps total mission fuel safely under budget


def _plan_burn(objective, x0, y0, vx0, vy0, t0, pc, target_xy=(0.0, 0.0), horizon=None,
               locate_objective=None):
    """Multi-start, bounded Nelder-Mead search for the burn (dvx, dvy) that
    best satisfies the objective, capped at MAX_BURN_DV so fuel use stays
    safely within budget. If locate_objective is given, it is used for the
    coarse multi-start phase (it should have a clear gradient everywhere,
    e.g. a single-point target) while `objective` is used only for the
    final fine-resolution polish (it may instead specify a safe band, to
    avoid the polish stage overshooting onto a collision course)."""
    coarse_objective = locate_objective if locate_objective is not None else objective
    speed = np.hypot(vx0, vy0)
    starts = [(0.0, 0.0)]

    # small local corrections (coarse angular grid)
    for s in (0.25, 0.75):
        for ang in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            starts.append((s * np.cos(ang), s * np.sin(ang)))

    # a small set of state-informed guesses (retrograde, and pointed at the target)
    if speed > 1e-6:
        retro = np.array([-vx0, -vy0]) / speed
        to_target = np.array([target_xy[0] - x0, target_xy[1] - y0])
        tnorm = np.linalg.norm(to_target)
        to_target = to_target / tnorm if tnorm > 1e-6 else np.array([0.0, 0.0])
        for frac in (0.5, 1.0):
            mag = min(speed * frac, MAX_BURN_DV)
            starts.append(tuple(retro * mag))
            starts.append(tuple(to_target * mag))

    bounds = [(-MAX_BURN_DV, MAX_BURN_DV), (-MAX_BURN_DV, MAX_BURN_DV)]
    extra_args = (x0, y0, vx0, vy0, t0, pc) if horizon is None else (x0, y0, vx0, vy0, t0, pc, horizon)
    best_res = None
    for guess in starts:
        res = _minimize_nelder_mead(coarse_objective, guess, args=extra_args,
                                    bounds=bounds, xatol=1e-3, fatol=1e0, maxiter=60)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    # Polish the best coarse solution with the real (fine) 60 s time step
    # and the caller's actual objective (which may specify a safe band
    # rather than a single point, to avoid the polish overshooting onto a
    # collision course).
    fine_horizon = horizon if horizon is not None else OUTBOUND_HORIZON
    if horizon is None:
        fine_objective = lambda dv, x0=x0, y0=y0, vx0=vx0, vy0=vy0, t0=t0, pc=pc, horizon=fine_horizon: objective(
            dv, x0, y0, vx0, vy0, t0, pc, dt=DT, max_steps=int(fine_horizon / DT) + 10
        )
    else:
        fine_objective = lambda dv, x0=x0, y0=y0, vx0=vx0, vy0=vy0, t0=t0, pc=pc, horizon=fine_horizon: objective(
            dv, x0, y0, vx0, vy0, t0, pc, horizon=horizon, dt=DT, max_steps=int(fine_horizon / DT) + 10
        )
    res_fine = _minimize_nelder_mead(fine_objective, best_res.x, args=(), bounds=bounds,
                                     xatol=1e-4, fatol=1e-1, maxiter=75)
    return res_fine.x  # (dvx, dvy)


# ---------------------------------------------------------------------------
# Return-burn planning: dedicated coarse-to-fine magnitude search.
#
# Diagnostics on the outbound leg's typical hand-off state showed the return
# objective (min distance to Earth over the remaining horizon, as a function
# of burn magnitude along a fixed direction) is NOT smooth: it is flat/tied
# with the "no burn" value over most of the burn-magnitude range, then dips
# sharply into a narrow (~0.1 km/s wide) success window before rising again.
# A local coordinate-wise optimizer (Nelder-Mead-style pattern search) has no
# gradient to follow on the flat plateau and reliably misses that window.
# A dense, direction-by-direction magnitude sweep (bisected/refined once a
# promising bracket is found) finds it reliably instead, and is cheaper per
# call than the previous multi-start local search because most flat-plateau
# evaluations terminate almost immediately via _coast_forward's patience-based
# early stop.
# ---------------------------------------------------------------------------

RETURN_GRID_STEP = 0.05          # km/s -- finer than the narrowest observed canyon
RETURN_GRID_MIN_POINTS = 60
RETURN_GRID_MAX_POINTS = 400
RETURN_FINE_POINTS = 80
FUEL_SAFETY_FACTOR = 0.85        # keep a reserve for the PD trim after the burn
ABS_DV_CEILING = 15.0            # km/s -- sanity bound so the search stays affordable


def _return_burn_dv_cap(fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST):
    """Size the return burn's search range from the fuel actually left,
    instead of a fixed constant. main.py accounts for an impulsive one-step
    burn's fuel cost as ACCEL_FUEL_CONST * sqrt(ax_ctrl**2 + ax_ctrl**2) * dt
    (note: this only involves the x-component of the requested acceleration),
    which for a burn (dvx, dvy) applied over one DT-second step works out to
    ACCEL_FUEL_CONST * sqrt(2) * |dvx|. We bound the search radius using the
    conservative worst case |dvx| == |dv|, and keep a safety-factor reserve
    for the PD trim that follows."""
    remaining_fuel = max(0.0, TOTAL_FUEL - fuel_used)
    budget = FUEL_SAFETY_FACTOR * remaining_fuel
    denom = ACCEL_FUEL_CONST * np.sqrt(2.0)
    if denom <= 0:
        return MAX_BURN_DV
    cap = budget / denom
    return float(np.clip(cap, 0.5, ABS_DV_CEILING))


def _grid_refine_magnitude(direction, x0, y0, vx0, vy0, t0, pc, horizon, dv_cap,
                            n_coarse, obj):
    mags = np.linspace(0.0, dv_cap, n_coarse)
    vals = np.array([obj(tuple(direction * m)) for m in mags])
    i = int(vals.argmin())
    best_mag, best_val = mags[i], vals[i]

    lo = mags[max(0, i - 2)]
    hi = mags[min(len(mags) - 1, i + 2)]
    if hi > lo:
        fine_mags = np.linspace(lo, hi, RETURN_FINE_POINTS)
        fine_vals = np.array([obj(tuple(direction * m)) for m in fine_mags])
        j = int(fine_vals.argmin())
        if fine_vals[j] < best_val:
            best_mag, best_val = fine_mags[j], fine_vals[j]

    return best_mag, best_val


def _plan_return_burn_grid(x0, y0, vx0, vy0, t0, pc, horizon, dv_cap):
    max_steps = int(horizon / DT) + 10

    def obj(dv):
        return _objective_return(dv, x0, y0, vx0, vy0, t0, pc,
                                  horizon=horizon, dt=DT, max_steps=max_steps)

    baseline = obj((0.0, 0.0))
    best_dv = (0.0, 0.0)
    best_val = baseline

    speed = np.hypot(vx0, vy0)
    r = np.hypot(x0, y0)
    directions = []
    if speed > 1e-9:
        base_angle = np.arctan2(-vy0, -vx0)  # retrograde
        for offset_deg in (0, -20, -10, 10, 20):
            ang = base_angle + np.radians(offset_deg)
            directions.append(np.array([np.cos(ang), np.sin(ang)]))
    if r > 1e-9:
        directions.append(np.array([-x0, -y0]) / r)  # straight at Earth

    n_coarse = int(np.clip(dv_cap / RETURN_GRID_STEP, RETURN_GRID_MIN_POINTS, RETURN_GRID_MAX_POINTS))

    for d in directions:
        mag, val = _grid_refine_magnitude(d, x0, y0, vx0, vy0, t0, pc, horizon, dv_cap, n_coarse, obj)
        if val < best_val:
            best_val = val
            best_dv = tuple(d * mag)

    # Sanity-check fallback: if nothing meaningfully beat doing nothing (i.e.
    # every direction stayed on the flat plateau), widen the search once with
    # a denser angular fan and a larger radius before giving up. Silently
    # accepting a "best of a flat plateau" burn (numerically indistinguishable
    # from a zero burn) was the original failure mode.
    if best_val > 0.5 * baseline + 1.0 and speed > 1e-9:
        wider_cap = min(ABS_DV_CEILING, dv_cap * 2.0)
        n_coarse_wide = int(np.clip(wider_cap / (RETURN_GRID_STEP * 0.6), RETURN_GRID_MIN_POINTS, 600))
        base_angle = np.arctan2(-vy0, -vx0)
        for offset_deg in range(-60, 61, 5):
            if offset_deg in (0, -20, -10, 10, 20):
                continue  # already tried
            ang = base_angle + np.radians(offset_deg)
            d = np.array([np.cos(ang), np.sin(ang)])
            mag, val = _grid_refine_magnitude(d, x0, y0, vx0, vy0, t0, pc, horizon, wider_cap, n_coarse_wide, obj)
            if val < best_val:
                best_val = val
                best_dv = tuple(d * mag)

    return best_dv


def compute_control_action(x, y, vx, vy, xe, ye, xm, ym, fuel_used, TOTAL_FUEL,
                            ACCEL_FUEL_CONST, moon_reached, physics_constants):
    pc = physics_constants

    # --- detect the start of a brand-new 10-day run -----------------------
    if abs(xm - pc['D_EM']) < 1.0 and abs(ym) < 1.0:
        dvx, dvy = _plan_burn(_objective_outbound, x, y, vx, vy, 0.0, pc, target_xy=(xm, ym),
                               locate_objective=_objective_outbound_locate)
        x1, y1, vx1, vy1, t1 = _advance_one_burn_step(x, y, vx, vy, 0.0, dvx, dvy, pc)
        ref_traj = _coast_forward(x1, y1, vx1, vy1, t1, OUTBOUND_HORIZON - DT, pc, watch='moon')
        _STATE['initialized'] = True
        _STATE['call_count'] = 0
        _STATE['ref_traj'] = ref_traj
        _STATE['return_planned'] = False
        _STATE['return_call_count'] = 0
        _STATE['return_ref_traj'] = None
        _STATE['t'] = 0.0
        # Apply the whole delta-v as a one-step impulsive burn (a = dv/dt).
        a_x, a_y = dvx / DT, dvy / DT
        # NOTE: call_count is intentionally left at 0 here. It indexes into
        # ref_traj[idx] on the *next* call (the first trim step), which
        # should read ref_traj[0] -- the state one step after this burn.
        # A pre-existing version of this code incremented call_count here
        # too, on the burn-triggering call itself, which silently skipped
        # ref_traj[0] and left the trim permanently reading one step ahead
        # of where it should be. That one-step lag was harmless for the
        # outbound leg's small burns and generous target band, but combined
        # with the much larger return burns now in use it was enough extra
        # error, amplified by a close lunar pass, to occasionally send the
        # real trajectory diverging by millions of km even when the planner
        # correctly predicted success.
        _STATE['t'] += DT
        return float(a_x), float(a_y)

    _STATE['t'] = _STATE.get('t', 0.0) + DT

    # --- once the Moon has been reached, plan the return burn once --------
    if moon_reached and not _STATE['return_planned']:
        # _STATE['t'] was already advanced by DT above, so it now holds the
        # time AFTER this step's integration -- but the x, y, vx, vy, xm, ym
        # arguments to this call describe the state BEFORE that integration
        # (main.py computed xm, ym and called us prior to advancing time).
        # t_true is that pre-integration instant; using _STATE['t'] directly
        # here (as an earlier version of this function did) fed every burn
        # evaluation and the resulting reference trajectory a Moon position
        # one full DT further along than the real one -- a small, constant
        # phase offset that gets chaotically amplified by any subsequent
        # close lunar pass, which is what was producing "the planner's own
        # simulation predicts success" but "the real trajectory ends up
        # millions of km away" on several of the harder cases.
        t_true = _STATE['t'] - DT
        remaining = max(1.0 * DT, 10 * 24 * 3600.0 - _STATE['t'])
        dv_cap = _return_burn_dv_cap(fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST)
        dvx, dvy = _plan_return_burn_grid(x, y, vx, vy, t_true, pc, remaining, dv_cap)
        x1, y1, vx1, vy1, t1 = _advance_one_burn_step(x, y, vx, vy, t_true, dvx, dvy, pc)
        return_ref = _coast_forward(x1, y1, vx1, vy1, t1, remaining - DT, pc, watch='earth')
        _STATE['return_planned'] = True
        _STATE['return_call_count'] = 0
        _STATE['return_ref_traj'] = return_ref
        a_x, a_y = dvx / DT, dvy / DT
        # See the matching note in the outbound branch above: return_call_count
        # must stay at 0 here so the next call's trim lookup reads
        # return_ref_traj[0] (the state one step after this burn), not [1].
        return float(a_x), float(a_y)

    # --- otherwise: PD trim tracking of whichever reference is active -----
    if _STATE['return_planned']:
        traj = _STATE['return_ref_traj']
        idx = _STATE['return_call_count']
        _STATE['return_call_count'] += 1
    else:
        traj = _STATE['ref_traj']
        idx = _STATE['call_count']
        _STATE['call_count'] += 1

    if traj and idx < len(traj):
        _, rx, ry, rvx, rvy, _, _ = traj[idx]
        a_x = KP_TRIM * (rx - x) + KD_TRIM * (rvx - vx)
        a_y = KP_TRIM * (ry - y) + KD_TRIM * (rvy - vy)
    else:
        a_x, a_y = 0.0, 0.0

    return float(a_x), float(a_y)