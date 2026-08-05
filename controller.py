import numpy as np
import matplotlib.pyplot as plt

_STATE = {
    'initialized': False,
    'call_count': 0,
    'ref_traj': None,
    'return_planned': False,
    'return_call_count': 0,
    'return_ref_traj': None,
}

DT = 60.0
OUTBOUND_HORIZON = 8 * 24 * 3600.0
RETURN_HORIZON = 9 * 24 * 3600.0

KP_TRIM = 2.0e-9
KD_TRIM = 4.0e-5


def _advance_one_burn_step(x, y, vx, vy, t, dvx, dvy, pc, dt=DT):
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
    D_EM, OMEGA_M = pc['D_EM'], pc['OMEGA_M']
    R_E = pc['R_E']
    n_steps = int(duration / dt)
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)
    t = t0
    traj = []
    best = np.inf
    worse_count = 0
    patience_steps = max(20, int(6 * 3600.0 / dt))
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
        if worse_count > patience_steps or d_e < R_E:
            break
    return traj


SEARCH_DT = 180.0
SEARCH_MAX_STEPS = 2000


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

    low, high = 1000.0, 5000.0
    if miss < low:
        core = ((low - miss) / 1000.0)**2
    elif miss > high:
        core = ((miss - high) / 1000.0)**2
    else:
        core = 0.0

    min_d_e = d_e_vals.min()
    safety_margin = pc['R_E'] + 300.0
    penalty = 0.0
    if min_d_e < safety_margin:
        penalty = 1e3 * ((safety_margin - min_d_e) / 100.0)**2
    reg = 1e-8 * (dvx**2 + dvy**2)
    return core + reg + penalty


def _objective_return(dv, x0, y0, vx0, vy0, t0, pc, horizon=RETURN_HORIZON, dt=SEARCH_DT, max_steps=None):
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


MAX_BURN_DV = 4.5


def _plan_burn(objective, x0, y0, vx0, vy0, t0, pc, target_xy=(0.0, 0.0), horizon=None,
               locate_objective=None):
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
    return res_fine.x

# Return-burn planning
RETURN_GRID_STEP = 0.05
RETURN_GRID_MIN_POINTS = 60
RETURN_GRID_MAX_POINTS = 400
RETURN_FINE_POINTS = 80
FUEL_SAFETY_FACTOR = 0.85
ABS_DV_CEILING = 15.0


def _return_burn_dv_cap(fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST):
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
        base_angle = np.arctan2(-vy0, -vx0) # retrograde
        for offset_deg in (0, -20, -10, 10, 20):
            ang = base_angle + np.radians(offset_deg)
            directions.append(np.array([np.cos(ang), np.sin(ang)]))
    if r > 1e-9:
        directions.append(np.array([-x0, -y0]) / r) # straight at Earth

    n_coarse = int(np.clip(dv_cap / RETURN_GRID_STEP, RETURN_GRID_MIN_POINTS, RETURN_GRID_MAX_POINTS))

    for d in directions:
        mag, val = _grid_refine_magnitude(d, x0, y0, vx0, vy0, t0, pc, horizon, dv_cap, n_coarse, obj)
        if val < best_val:
            best_val = val
            best_dv = tuple(d * mag)

    if best_val > 0.5 * baseline + 1.0 and speed > 1e-9:
        wider_cap = min(ABS_DV_CEILING, dv_cap * 2.0)
        n_coarse_wide = int(np.clip(wider_cap / (RETURN_GRID_STEP * 0.6), RETURN_GRID_MIN_POINTS, 600))
        base_angle = np.arctan2(-vy0, -vx0)
        for offset_deg in range(-60, 61, 5):
            if offset_deg in (0, -20, -10, 10, 20):
                continue
            ang = base_angle + np.radians(offset_deg)
            d = np.array([np.cos(ang), np.sin(ang)])
            mag, val = _grid_refine_magnitude(d, x0, y0, vx0, vy0, t0, pc, horizon, wider_cap, n_coarse_wide, obj)
            if val < best_val:
                best_val = val
                best_dv = tuple(d * mag)

    return best_dv


def compute_control_action(x, y, vx, vy, xe, ye, xm, ym, fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST, moon_reached, physics_constants):
    pc = physics_constants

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
        # Apply the whole delta-v as a one-step impulsive burn (a = dv/dt)
        a_x, a_y = dvx / DT, dvy / DT
        _STATE['t'] += DT
        return float(a_x), float(a_y)

    _STATE['t'] = _STATE.get('t', 0.0) + DT

    # Plan return burn once Moon reached
    if moon_reached and not _STATE['return_planned']:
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

        return float(a_x), float(a_y)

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