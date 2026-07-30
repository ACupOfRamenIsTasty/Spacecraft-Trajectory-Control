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


def _objective_outbound_locate(dv, x0, y0, vx0, vy0, t0, pc, dt=SEARCH_DT, max_steps=SEARCH_MAX_STEPS):
    """Coarse, quadratic-pull objective used only to locate the right
    region of burn-space (aims at a single target miss distance, which
    gives the optimizer a much clearer gradient than a flat safe band)."""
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


def _objective_outbound(dv, x0, y0, vx0, vy0, t0, pc, dt=SEARCH_DT, max_steps=SEARCH_MAX_STEPS):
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


def _objective_return(dv, x0, y0, vx0, vy0, t0, pc, horizon=RETURN_HORIZON, dt=SEARCH_DT, max_steps=SEARCH_MAX_STEPS):
    dvx, dvy = dv
    traj = _coast_forward(x0, y0, vx0 + dvx, vy0 + dvy, t0, horizon, pc,
                           watch='earth', dt=dt, max_steps=max_steps)
    if not traj:
        return 1e12
    d_e_vals = np.array([row[5] for row in traj])
    reg = 1e-8 * (dvx**2 + dvy**2)
    return d_e_vals.min() + reg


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


def compute_control_action(x, y, vx, vy, xe, ye, xm, ym, fuel_used, TOTAL_FUEL,
                            ACCEL_FUEL_CONST, moon_reached, physics_constants):
    pc = physics_constants

    # --- detect the start of a brand-new 10-day run -----------------------
    if abs(xm - pc['D_EM']) < 1.0 and abs(ym) < 1.0:
        dvx, dvy = _plan_burn(_objective_outbound, x, y, vx, vy, 0.0, pc, target_xy=(xm, ym),
                               locate_objective=_objective_outbound_locate)
        ref_traj = _coast_forward(x, y, vx + dvx, vy + dvy, DT, OUTBOUND_HORIZON, pc, watch='moon')
        _STATE['initialized'] = True
        _STATE['call_count'] = 0
        _STATE['ref_traj'] = ref_traj
        _STATE['return_planned'] = False
        _STATE['return_call_count'] = 0
        _STATE['return_ref_traj'] = None
        _STATE['t'] = 0.0
        # Apply the whole delta-v as a one-step impulsive burn (a = dv/dt).
        a_x, a_y = dvx / DT, dvy / DT
        _STATE['call_count'] += 1
        _STATE['t'] += DT
        return float(a_x), float(a_y)

    _STATE['t'] = _STATE.get('t', 0.0) + DT

    # --- once the Moon has been reached, plan the return burn once --------
    if moon_reached and not _STATE['return_planned']:
        remaining = max(1.0 * DT, 10 * 24 * 3600.0 - _STATE['t'])
        dvx, dvy = _plan_burn(_objective_return, x, y, vx, vy, _STATE['t'], pc, target_xy=(0.0, 0.0), horizon=remaining)
        return_ref = _coast_forward(x, y, vx + dvx, vy + dvy, _STATE['t'] + DT, remaining, pc, watch='earth')
        _STATE['return_planned'] = True
        _STATE['return_call_count'] = 0
        _STATE['return_ref_traj'] = return_ref
        a_x, a_y = dvx / DT, dvy / DT
        _STATE['return_call_count'] += 1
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