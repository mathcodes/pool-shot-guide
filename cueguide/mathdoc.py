"""'Show the math' for one suggested shot.

Rebuilds every number behind an option from the session's balls and the values the engine stored on the option,
using the same formulas as engine.py / vision.py, and re-runs the simulation with event logging on. The result is a
JSON document of sections; the browser renders it as-is (no maths happens in the page).

All lengths are in pixels of the top-down (rectified) picture. Time is in simulation steps; speeds in px per step.
"""
from __future__ import annotations

import math

import numpy as np

from . import engine as E
from . import vision as V


# ---------------------------------------------------------------- formatting

def f(x, d=2):
    x = float(x)
    if abs(x) >= 1e4 or (0 < abs(x) < 1e-3):
        return f"{x:.4g}"
    return f"{x:.{d}f}".rstrip("0").rstrip(".") if d else f"{x:.0f}"


def pf(x, d=2):
    """Number for use inside a product or square: negatives get brackets."""
    return f(x, d) if float(x) >= 0 else f"({f(x, d)})"


def vec(p, d=1):
    return f"({f(p[0], d)}, {f(p[1], d)})"


def step(label, formula="", work="", result=""):
    return {"label": label, "formula": formula, "work": work, "result": result}


def _ball(sess, bid):
    return next((b for b in sess.balls if b.id == bid), None)


def _seg_detail(a, b, balls, ignore, clearance):
    """Same test as vision.segment_clear, but returns one row per ball with the numbers."""
    a, b = np.array(a, float), np.array(b, float)
    ab = b - a
    L2 = float(np.dot(ab, ab)) + 1e-9
    rows, ok = [], True
    for i, ball in enumerate(balls):
        if i in ignore:
            continue
        p = np.array(ball.center, float)
        t = min(1.0, max(0.0, float(np.dot(p - a, ab)) / L2))
        q = a + t * ab
        dd = float(np.linalg.norm(p - q))
        need = clearance + float(ball.radius)
        clear = dd >= need
        ok = ok and clear
        rows.append([ball.id, f(t, 3), vec(q), f(dd), f(need), "clear" if clear else "BLOCKED"])
    return ok, rows


SEG_COLS = ["Ball", "t (clamped 0..1)", "Closest point Q = A + t(B-A)", "|ball - Q|", "Needed = clearance + r", "Result"]


def _inputs(sess, R, bounds):
    x0, y0, x1, y1 = bounds
    rows = [[b.id, b.label, f(b.center[0], 1), f(b.center[1], 1), f(b.radius, 1)] for b in sess.balls]
    prow = [[str(k), E._pocket_name(sess, k), f(p[0], 1), f(p[1], 1)] for k, p in enumerate(sess.pockets)]
    cap = 1.5 * max(sess.pocket_r or 0, 1.5 * R)
    return [
        {"title": "1. Inputs",
         "text": "Everything below starts from these numbers. Positions are pixel coordinates in the top-down picture "
                 "(x to the right, y downward). R is the median ball radius, used as the radius of every ball in the maths.",
         "steps": [
             step("Ball radius R", "R = median(radius of every ball)", "", f"{f(R, 3)} px  (ball diameter D = 2R = {f(2 * R)} px)"),
             step("Cushion bounds (where a ball centre bounces)", "x0 = min(pocket x) + R, y0 = min(pocket y) + R, x1 = max(pocket x) - R, y1 = max(pocket y) - R",
                  "", f"x0 = {f(x0)}, y0 = {f(y0)}, x1 = {f(x1)}, y1 = {f(y1)}"),
             step("Pocket capture radius", "cap = 1.5 x max(pocket radius, 1.5R)", f"1.5 x max({f(sess.pocket_r or 0)}, {f(1.5 * R)})", f"{f(cap)} px"),
             step("Constants", "", f"rolling deceleration a = {E.A_ROLL} px/step²,  ball restitution e_b = {E.E_BALL},  "
                                   f"cushion restitution e_r = {E.E_RAIL},  maximum stroke speed v_max = {E.V_MAX} px/step", ""),
         ],
         "tables": [{"caption": "Balls", "cols": ["Ball", "Label", "x", "y", "Detected radius"], "rows": rows},
                    {"caption": "Pockets", "cols": ["#", "Name", "x", "y"], "rows": prow}]},
    ]


# ---------------------------------------------------------------- offense pieces

def _aim_offense(sess, o, R):
    C = np.array(next(b for b in sess.balls if b.label == "cue").center, float)
    B = np.array(o["ball"], float)
    P = np.array(o["pocket"], float)
    G = np.array(o["ghost"], float)
    h, w = sess.rect.shape[:2]
    d = B - P
    G_direct = B + d / (np.linalg.norm(d) + 1e-9) * 2 * R
    target_pt, bank = P, None
    if np.linalg.norm(G_direct - G) > 0.5:
        rails = [("top edge y = 0", np.array([0, 0.]), np.array([w, 0.])), ("bottom edge y = h", np.array([0, h * 1.]), np.array([w, h * 1.])),
                 ("left edge x = 0", np.array([0, 0.]), np.array([0, h * 1.])), ("right edge x = w", np.array([w * 1., 0]), np.array([w * 1., h]))]
        for name, a, b in rails:
            Pr = V.reflect_point_across_line(P.astype(np.float32), a.astype(np.float32), b.astype(np.float32)).astype(float)
            dr = B - Pr
            Gr = B + dr / (np.linalg.norm(dr) + 1e-9) * 2 * R
            if np.linalg.norm(Gr - G) < 0.5:
                target_pt, bank = Pr, (name, Pr)
                break
    steps = []
    if bank:
        steps.append(step("Bank: mirror the pocket across the picture edge",
                          "P' = P reflected across the edge line", f"P = {vec(P)} across the {bank[0]}", f"P' = {vec(bank[1])}"))
    tp = "P'" if bank else "P"
    dv = B - target_pt
    L = float(np.linalg.norm(dv))
    n = dv / (L + 1e-9)
    steps += [
        step("Object ball B, pocket P, cue ball C", "", f"B = {vec(B)},  P = {vec(P)},  C = {vec(C)}", ""),
        step(f"Direction from the {'mirrored ' if bank else ''}pocket through the ball", f"d = B - {tp}",
             f"{vec(B)} - {vec(target_pt)}", f"d = {vec(dv, 2)},  |d| = sqrt({pf(dv[0])}² + {pf(dv[1])}²) = {f(L)}"),
        step("Unit vector", "n = d / |d|", f"{vec(dv, 2)} / {f(L)}", f"n = ({f(n[0], 4)}, {f(n[1], 4)})"),
        step("Ghost ball (where the cue ball's centre must be at contact)", "G = B + 2R·n",
             f"{vec(B)} + {f(2 * R)} x ({f(n[0], 4)}, {f(n[1], 4)})", f"G = {vec(G)}"),
        step("Aim line", "aim direction = unit(G - C)", f"{vec(G)} - {vec(C)} = {vec(G - C, 2)}",
             f"({f(E._unit(G - C)[0], 4)}, {f(E._unit(G - C)[1], 4)})"),
    ]
    sec = {"title": "2. Aiming point (ghost ball)",
           "text": "The object ball goes in the direction of the line through both centres at contact. For it to travel "
                   "toward the pocket, the cue ball's centre must touch it at the point two radii behind it, on the line "
                   "from the pocket through the ball." + (" This option is a one-rail bank, so the pocket is first mirrored "
                   "across the picture edge (the engine's bank approximation) and the ball is aimed at the mirror image." if bank else ""),
           "steps": steps}
    return sec, C, B, P, G, target_pt, bank


def _clearance_offense(sess, C, B, P, G, R, o):
    balls = sess.balls
    ci = next(i for i, b in enumerate(balls) if b.label == "cue")
    bi = next(i for i, b in enumerate(balls) if b.id == o["target"])
    ok1, r1 = _seg_detail(C, G, balls, [bi, ci], 0.9 * R)
    ok2, r2 = _seg_detail(B, P, balls, [bi, ci], 0.5 * R)
    return {"title": "3. Clear-path checks",
            "text": "A path A→B is clear when every other ball's centre is at least (clearance + its radius) away from the "
                    "segment. For each ball, t = ((ball - A)·(B - A)) / |B - A|², clamped to 0..1, gives the closest point Q "
                    f"on the segment. The cue ball's path uses clearance 0.9R = {f(0.9 * R)} px; the object ball's path uses "
                    f"0.5R = {f(0.5 * R)} px.",
            "tables": [{"caption": f"Cue ball C {vec(C)} → ghost G {vec(G)}: {'clear' if ok1 else 'blocked'}", "cols": SEG_COLS, "rows": r1},
                       {"caption": f"Object ball B {vec(B)} → pocket P {vec(P)}: {'clear' if ok2 else 'blocked'}", "cols": SEG_COLS, "rows": r2}]}


def _score_offense(C, B, P, G, label, bank, o):
    a1, a2 = G - C, P - B
    d1, d2 = float(np.linalg.norm(G - C)), float(np.linalg.norm(P - B))
    if bank:
        s2 = 0.8 * (1.0 / (d1 + 1e-3) + 0.5 / (d2 + 1e-3))
        return {"title": "4. Path score (before simulation)",
                "text": "Bank shots get a weaker score than direct shots: shorter is better.",
                "steps": [step("Distances", "d1 = |G - C|,  d2 = |P - B|", "", f"d1 = {f(d1)},  d2 = {f(d2)}"),
                          step("Bank score", "score = 0.8 x (1/(d1 + 0.001) + 0.5/(d2 + 0.001))",
                               f"0.8 x (1/{f(d1 + 1e-3, 3)} + 0.5/{f(d2 + 1e-3, 3)})", f"{f(s2, 5)}")]}
    cosv = float(np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2) + 1e-9))
    ang = (cosv + 1) / 2
    pen = 0.5 if label == "eight" else 1.0
    sc = pen * (1.5 * ang + 0.7 / (d1 + 1e-3) + 0.3 / (d2 + 1e-3))
    return {"title": "4. Path score (before simulation)",
            "text": "Straighter and shorter shots score higher. This decides which candidates are simulated (the best 8).",
            "steps": [
                step("Vectors", "a1 = G - C (cue travel),  a2 = P - B (object travel)", "", f"a1 = {vec(a1, 2)},  a2 = {vec(a2, 2)}"),
                step("Angle between them", "cos θ = (a1·a2) / (|a1||a2|)",
                     f"({pf(a1[0])} x {pf(a2[0])} + {pf(a1[1])} x {pf(a2[1])}) / ({f(np.linalg.norm(a1))} x {f(np.linalg.norm(a2))})",
                     f"cos θ = {f(cosv, 4)}  (θ = {f(math.degrees(math.acos(max(-1, min(1, cosv)))), 1)}°)"),
                step("Angle score", "s_angle = (cos θ + 1) / 2", f"({f(cosv, 4)} + 1) / 2", f(ang, 4)),
                step("Distances", "d1 = |G - C|,  d2 = |P - B|", "", f"d1 = {f(d1)},  d2 = {f(d2)}"),
                step("8-ball factor", "k = 0.5 for the 8-ball, else 1", "", f(pen)),
                step("Path score", "score = k x (1.5·s_angle + 0.7/(d1 + 0.001) + 0.3/(d2 + 0.001))",
                     f"{f(pen)} x (1.5 x {f(ang, 4)} + 0.7/{f(d1 + 1e-3, 3)} + 0.3/{f(d2 + 1e-3, 3)})",
                     f"{f(sc, 5)}  (stored: {f(o.get('path_score', sc), 5)})"),
            ]}


def _cut_section(sess, o, C, n_title):
    sim, tb = o.get("sim") or {}, _ball(sess, o["target"])
    if not sim.get("ghost") or tb is None:
        return None
    g = np.array(sim["ghost"], float)
    T = np.array(tb.center, float)
    cd, od = E._unit(g - C), E._unit(T - g)
    cosv = float(np.clip(np.dot(cd, od), -1, 1))
    deg = math.degrees(math.acos(cosv))
    cross = cd[0] * od[1] - cd[1] * od[0]
    frac = 1 - math.sin(math.radians(deg))
    steps = [
        step("Cue ball position at the moment of contact (from the simulation)", "", "", f"G_sim = {vec(g)}"),
        step("Cue travel direction", "u = unit(G_sim - C)", f"{vec(g - C, 2)} / {f(np.linalg.norm(g - C))}", f"({f(cd[0], 4)}, {f(cd[1], 4)})"),
        step("Line of centres at contact (object ball's direction)", "m = unit(T - G_sim)",
             f"{vec(T - g, 2)} / {f(np.linalg.norm(T - g))}", f"({f(od[0], 4)}, {f(od[1], 4)})"),
        step("Cut angle", "cut = arccos(u·m)", f"arccos({f(cosv, 4)})", f"{f(deg, 1)}°"),
        step("Side", "sign of u_x·m_y - u_y·m_x  (+ = object ball goes right of the cue line)", f(cross, 4),
             "right" if cross > 0 else "left"),
        step("Ball-hit fraction (overlap seen along the cue line)", "fraction = 1 - sin(cut)",
             f"1 - sin({f(deg, 1)}°) = 1 - {f(math.sin(math.radians(deg)), 4)}", f"{f(frac, 3)} of a ball ({f(100 * frac, 1)}%)"),
        step("Why", "centres are 2R·sin(cut) apart sideways, so the overlap is 2R - 2R·sin(cut) = 2R(1 - sin(cut))", "", ""),
    ]
    ph = o.get("physics") or {}
    if ph.get("cut_angle_degrees") is not None:
        B = np.array(o["ball"], float)
        P = np.array(o["pocket"], float)
        steps.append(step("Cut used in the written summary (a quick estimate from centres, not the ghost ball)",
                          "angle between (B - C) and (P - B);  direction: 'left' when (B - C) x (P - B) > 0",
                          f"angle({vec(B - C, 1)}, {vec(P - B, 1)})",
                          f"{f(ph['cut_angle_degrees'], 1)}° {ph.get('cut_direction', '')}  (note: this older estimate names "
                          "the sides the opposite way to the diagram above, because y points down in the picture)"))
    return {"title": n_title, "text": "This is the number on the ball-hit diagram on the card.", "steps": steps}


def _speed_offense(C, B, P, G, o):
    d1, d2 = float(np.linalg.norm(G - C)), float(np.linalg.norm(P - B))
    raw_cos = float(np.dot(E._unit(G - C), E._unit(P - B)))
    cosv = max(0.25, raw_cos)
    vo = math.sqrt(2 * E.A_ROLL * d2 * 1.35)
    vc = vo / (0.98 * cosv)
    v0 = min(E.V_MAX, math.sqrt(vc * vc + 2 * E.A_ROLL * d1))
    return {"title": "6. Stroke speed",
            "text": "Speed is chosen so the object ball just reaches the pocket with a 35% margin. With constant rolling "
                    "deceleration a, a ball starting at speed v rolls v²/(2a) before stopping, so the speed needed to roll "
                    "a distance d is sqrt(2ad). A cut passes only cos(cut) of the cue ball's speed to the object ball.",
            "steps": [
                step("Distances", "d1 = |G - C| (cue ball to contact),  d2 = |P - B| (object ball to pocket)", "", f"d1 = {f(d1)},  d2 = {f(d2)}"),
                step("Object ball speed needed", "v_o = sqrt(2 · a · d2 · 1.35)", f"sqrt(2 x {E.A_ROLL} x {f(d2)} x 1.35)", f"{f(vo, 3)} px/step"),
                step("Share of speed transferred", "c = max(0.25, unit(G - C)·unit(P - B))", f"max(0.25, {f(raw_cos, 4)})", f(cosv, 4)),
                step("Cue ball speed needed at contact", "v_c = v_o / (0.98 · c)", f"{f(vo, 3)} / (0.98 x {f(cosv, 4)})", f"{f(vc, 3)} px/step"),
                step("Stroke speed (add the roll from C to G, cap at v_max)", "v0 = min(v_max, sqrt(v_c² + 2 · a · d1))",
                     f"min({E.V_MAX}, sqrt({f(vc, 3)}² + 2 x {E.A_ROLL} x {f(d1)}))", f"{f(v0, 3)} px/step  (stored: {f(o.get('v0', v0), 3)})"),
            ]}


def _advice(o):
    ph = o.get("physics") or {}
    if not ph:
        return None
    fo, en, df, sp = ph.get("force", {}), ph.get("english", {}), ph.get("draw_follow", {}), ph.get("spin_estimates", {})
    return {"title": "7. Stroke advice (heuristics shown in the summary)",
            "text": "These are rule-of-thumb labels, not simulated quantities.",
            "steps": [
                step("Speed label", "ratio = (d1 + d2) / picture width;  < 0.6 low, < 1.2 medium, else high",
                     f"{f(fo.get('path_length_px', 0))} / width = {f(fo.get('norm_to_table_width', 0), 3)}",
                     f"{fo.get('category', '')} (≈ {fo.get('linear_speed_mps', '')} m/s)"),
                step("Side spin (outside english against throw)", "cut ≥ 40°: 0.75 tips, ≥ 20°: 0.5, ≥ 8°: 0.25, else 0",
                     f"cut = {f(ph.get('cut_angle_degrees', 0), 1)}°", f"{en.get('type', '')}, {en.get('tips', 0)} tips"),
                step("Draw / follow label", "d1 ≤ 8R and cut ≤ 12°: follow 0.25; cut ≥ 35°: stun/delayed draw 0.25; else stun", "",
                     f"{df.get('type', '')}, {df.get('tips', 0)} tips"),
                step("Spin estimate", "ω = 18 · tips · v / 0.028575 m;  rpm = ω · 60 / 2π;  object ball ≈ 0.15 x top/bottom rpm", "",
                     f"top/bottom {f(sp.get('cue_ball_rpm_top_bottom', 0), 0)} rpm, side {f(sp.get('cue_ball_rpm_side', 0), 0)} rpm, "
                     f"object ≈ {f(sp.get('object_ball_rpm_estimate', 0), 0)} rpm"),
            ]}


def _pos_detail(sess, end, R):
    x0, y0, x1, y1 = E._bounds(sess, R)
    rail = min(end[0] - x0, x1 - end[0], end[1] - y0, y1 - end[1])
    pk = min(math.hypot(end[0] - p[0], end[1] - p[1]) for p in sess.pockets)
    return rail, pk, 0.5 * min(1.0, rail / (4 * R)) + 0.5 * min(1.0, pk / (6 * R))


def _trials(sess, o, R):
    rows = []
    for t in o.get("trials", []):
        rows.append([t["name"], f(t["spin"]), t["result"], vec(t["cue_end"]) if t.get("cue_end") else "",
                     f(t["pos"], 4) if "pos" in t else "", ", ".join(t.get("bad", [])) if "pos" in t else "",
                     str(t.get("extra", "")) if "pos" in t else "", f(t["score"], 4) if "score" in t else ""])
    chosen = next((t for t in o.get("trials", []) if t["name"] == o.get("spin_name")), None)
    steps = []
    if chosen and chosen.get("cue_end"):
        rail, pk, pos = _pos_detail(sess, chosen["cue_end"], R)
        steps = [
            step("Distance from the cue ball's end to the nearest cushion", "rail = min(x - x0, x1 - x, y - y0, y1 - y)", vec(chosen["cue_end"]), f(rail)),
            step("Distance to the nearest pocket", "pk = min |end - pocket|", "", f(pk)),
            step("Position score", "pos = 0.5 · min(1, rail / 4R) + 0.5 · min(1, pk / 6R)",
                 f"0.5 x min(1, {f(rail)} / {f(4 * R)}) + 0.5 x min(1, {f(pk)} / {f(6 * R)})", f(pos, 4)),
            step("Trial score", "score = pos - 0.6 (if any illegal ball is pocketed) + 0.1 (if another legal ball also drops)",
                 f"{f(pos, 4)} - {0.6 if chosen.get('bad') else 0} + {0.1 * chosen.get('extra', 0)}", f(chosen["score"], 4)),
        ]
    return {"title": "8. Spin trials",
            "text": "The same stroke (direction and speed) is simulated three times: with follow (spin +0.35), stun (0) and "
                    "draw (-0.3). A trial is kept only if the cue ball hits the target first, the target drops and the cue "
                    f"ball doesn't scratch. The highest trial score wins: here {o.get('spin_name', '')}.",
            "steps": steps,
            "tables": [{"caption": "Trials", "cols": ["Spin", "Value", "Result", "Cue ball ends", "Position score", "Illegal pots", "Extra legal pot", "Trial score"], "rows": rows}]}


# ---------------------------------------------------------------- simulation pieces

def _sim_model(sess, v0, spin, cue_dir, R):
    sub = max(1, int(math.ceil(v0 / 5.0)))
    cd = np.array(cue_dir, float)
    u = cd / (np.linalg.norm(cd) + 1e-9)
    return {"title": "Simulation model",
            "text": "The stroke is replayed in small time steps. Each step is split into sub-steps so no ball moves more "
                    "than 5 px at once (so collisions aren't skipped). Only the cue ball starts moving.",
            "steps": [
                step("Initial cue ball velocity", "v = v0 · unit(G - C)", f"{f(v0, 3)} x ({f(u[0], 4)}, {f(u[1], 4)})",
                     f"({f(v0 * u[0], 3)}, {f(v0 * u[1], 3)}) px/step"),
                step("Sub-steps per step", "s = ceil(v0 / 5),  Δt = 1/s", f"ceil({f(v0, 3)} / 5)", f"s = {sub},  Δt = {f(1 / sub, 4)}"),
                step("Rolling friction (each sub-step, each moving ball)", "|v| ← max(0, |v| - a·Δt),  direction unchanged", "", ""),
                step("Move", "p ← p + v·Δt", "", ""),
                step("Pocket capture", "if |p - pocket| < cap: the ball drops (removed, stops at the pocket centre)", "", ""),
                step("Cushion bounce", "if x < x0: x ← 2x0 - x,  v_x ← |v_x|·e_r   (same idea for x1, y0, y1)",
                     f"e_r = {E.E_RAIL}", ""),
                step("Ball-ball collision", "if |p_j - p_i| < 2R and they approach (rel = (v_i - v_j)·n > 0, n = unit(p_j - p_i)):",
                     f"J = (1 + e_b)/2 · rel = {f((1 + E.E_BALL) / 2, 3)} · rel;  v_i ← v_i - J·n,  v_j ← v_j + J·n;  "
                     "then both are pushed apart by half the overlap", "equal masses, frictionless contact"),
                step("Cue ball spin at the first contact", "v_cue ← v_cue + spin · |v_cue,before · n| · n",
                     f"spin = {f(spin)} ({'follow' if spin > 0 else 'draw' if spin < 0 else 'stun'})",
                     "follow pushes the cue ball on through the object ball's line, draw pulls it back"),
                step("End", "stops when every ball has speed 0 (or after 6000 steps)", "", ""),
            ]}


def _event_rows(sess, log):
    rows = []
    for e in log:
        t = e["type"]
        if t == "collision":
            rows.append([f(e["t"]), "collision", f"{e['a']} ↔ {e['b']}",
                         f"{e['a']} at {vec(e['pa'])}, {e['b']} at {vec(e['pb'])}, distance {f(e['dist'])} < 2R; "
                         f"n = ({f(e['n'][0], 3)}, {f(e['n'][1], 3)}), rel = {f(e['rel'], 3)}, J = {f(e['imp'], 3)}; "
                         f"{e['a']}: {vec(e['va_before'], 2)} → {vec(e['va_after'], 2)};  {e['b']}: {vec(e['vb_before'], 2)} → {vec(e['vb_after'], 2)}"])
        elif t == "spin":
            rows.append([f(e["t"]), "spin", e["ball"],
                         f"added {f(e['spin'])} x {f(e['vn'], 3)} = {f(e['add'], 3)} along n; velocity now {vec(e['v_after'], 2)}"])
        elif t == "rail":
            rows.append([f(e["t"]), "cushion", e["ball"],
                         f"{e['rail']} cushion at {vec(e['at'])}; v {vec(e['v_before'], 2)} → {vec(e['v_after'], 2)}"])
        elif t == "pocket":
            rows.append([f(e["t"]), "pocketed", e["ball"],
                         f"{E._pocket_name(sess, e['pocket'])}: {f(e['dist'])} px from its centre (< cap {f(e['cap'])}), speed {f(e['speed'], 3)}"])
        elif t == "stop":
            rows.append([f(e["t"]), "stops", e["ball"], f"at {vec(e['at'])}"])
    return rows


def _final_rows(sim):
    rows = []
    for m in sim["moves"]:
        P = np.array(m["path"], float)
        L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0
        rows.append([m["id"], m["label"], vec(m["start"]), "in the pocket" if m["pocketed"] else vec(m["end"]),
                     f(L), str(m["rails"]), "yes" if m["pocketed"] else "no"])
    return rows


def _simulation(sess, o, R, title_n):
    cue = next(b for b in sess.balls if b.label == "cue")
    cue_dir = np.array(o["ghost"], float) - np.array(cue.center, float)
    spin = dict(E.SPINS).get(o.get("spin_name"), 0.0) if o["kind"] == "offense" else 0.0
    v0 = float(o.get("v0") or 0.0)
    log = []
    sim = E.simulate(sess, cue_dir, v0, spin, log=log)
    model = _sim_model(sess, v0, spin, cue_dir, R)
    model["title"] = f"{title_n}. Simulation model"
    rows = _event_rows(sess, log)
    note = " (log capped at 120 events)" if len(log) >= 120 else ""
    events = {"title": f"{title_n + 1}. What happens, event by event",
              "text": "Every contact, cushion bounce, pocketing and stop in the replay, in time order. t is in steps; "
                      "velocities are (v_x, v_y) in px/step." + note,
              "tables": [{"caption": "Events", "cols": ["t", "Event", "Ball(s)", "Numbers"], "rows": rows}]}
    final = {"title": f"{title_n + 2}. Where every ball ends up",
             "text": "Distance is the length of the ball's path (sum of its straight pieces). Balls that don't move are not listed.",
             "tables": [{"caption": "Resulting movement", "cols": ["Ball", "Label", "Start", "End", "Distance travelled (px)", "Cushions", "Pocketed"],
                         "rows": _final_rows(sim)}]}
    return [model, events, final], sim


# ---------------------------------------------------------------- defense pieces

def _defense_geometry(sess, o, R):
    c = o.get("cand") or {}
    C = np.array(next(b for b in sess.balls if b.label == "cue").center, float)
    T = np.array(o["ball"], float)
    G = np.array(o["ghost"], float)
    deg = c.get("deg", 0)
    a = math.radians(deg)
    base = np.array(c.get("base", E._unit(T - C)), float)
    n = np.array(c.get("n", [0, 0]), float)
    vd = E._unit(G - C)
    tang = np.array(c.get("tang", [0, 0]), float)
    w = c.get("w", sess.rect.shape[1])
    return {"title": "2. Safety geometry",
            "text": "A safety sends the object ball off at an angle and leaves the cue ball where the opponent's balls are "
                    "hard to see. The engine tries object-ball directions rotated ±25°, ±40° and ±55° from the straight-on "
                    f"line and keeps the best one. This option uses {deg:+d}°.",
            "steps": [
                step("Cue ball C, target T", "", f"C = {vec(C)},  T = {vec(T)}", ""),
                step("Straight-on direction", "b = unit(T - C)", f"{vec(T - C, 2)} / {f(np.linalg.norm(T - C))}", f"({f(base[0], 4)}, {f(base[1], 4)})"),
                step("Rotate it", "n = [[cos α, -sin α], [sin α, cos α]] · b", f"α = {deg}°: cos = {f(math.cos(a), 4)}, sin = {f(math.sin(a), 4)}",
                     f"n = ({f(n[0], 4)}, {f(n[1], 4)})  (object ball's direction)"),
                step("Ghost ball", "G = T - 2R·n", f"{vec(T)} - {f(2 * R)} x ({f(n[0], 4)}, {f(n[1], 4)})", f"G = {vec(G)}"),
                step("Cue ball direction after contact (tangent line)", "v = unit(G - C);  t = v - (v·n)·n",
                     f"v = ({f(vd[0], 4)}, {f(vd[1], 4)}), v·n = {f(np.dot(vd, n), 4)}", f"|t| = sin(cut) = {f(c.get('sin_t', 0), 4)}, unit t = ({f(tang[0], 4)}, {f(tang[1], 4)})"),
                step("Estimated cue ball travel", "travel = sin(cut) · 0.45 · width", f"{f(c.get('sin_t', 0), 4)} x 0.45 x {w}", f"{f(c.get('travel', 0))} px"),
                step("Estimated end points (kept inside the table)", "cue_end = G + t·travel;  object_end = T + n · 0.25 · width", "",
                     f"cue_end ≈ {vec(o.get('cue_end', (0, 0)))},  object_end ≈ {vec(o.get('object_end', (0, 0)))}"),
                step("Candidate score", "0.6 · blocked share + 0.3 · min(1, 2 · mean distance to opponents / diagonal) + 0.1 · (object ball within 3R of a cushion)",
                     f"0.6 x {f(c.get('blocked_frac', 0), 3)} + 0.3 x min(1, 2 x {f(c.get('dist_n', 0), 4)}) + 0.1 x {c.get('rail_bonus', 0)}",
                     f(o.get("cand_score", 0), 4)),
            ]}


def _defense_clear(sess, o, R):
    C = np.array(next(b for b in sess.balls if b.label == "cue").center, float)
    G = np.array(o["ghost"], float)
    ce = np.array(o.get("cue_end", G), float)
    ti = next(i for i, b in enumerate(sess.balls) if b.id == o["target"])
    ci = next(i for i, b in enumerate(sess.balls) if b.label == "cue")
    ok1, r1 = _seg_detail(C, G, sess.balls, [ti, ci], 0.9 * R)
    ok2, r2 = _seg_detail(G, ce, sess.balls, [ti, ci], 0.9 * R)
    return {"title": "3. Clear-path checks",
            "text": f"Same test as for pots (see the formula in the column titles), clearance 0.9R = {f(0.9 * R)} px.",
            "tables": [{"caption": f"Cue ball → ghost: {'clear' if ok1 else 'blocked'}", "cols": SEG_COLS, "rows": r1},
                       {"caption": f"Ghost → estimated cue ball end: {'clear' if ok2 else 'blocked'}", "cols": SEG_COLS, "rows": r2}]}


def _defense_speed(sess, o):
    C = np.array(next(b for b in sess.balls if b.label == "cue").center, float)
    G, T, oe = np.array(o["ghost"], float), np.array(o["ball"], float), np.array(o["object_end"], float)
    d1, d2 = float(np.linalg.norm(G - C)), float(np.linalg.norm(oe - T))
    rc = float(np.dot(E._unit(G - C), E._unit(oe - T)))
    cosv = max(0.25, rc)
    vo = math.sqrt(2 * E.A_ROLL * d2)
    v0 = min(E.V_MAX, math.sqrt((vo / (0.98 * cosv)) ** 2 + 2 * E.A_ROLL * d1))
    return {"title": "4. Stroke speed",
            "text": "Enough speed for the object ball to roll to its planned stopping place (no safety margin), using "
                    "the same rolling-distance formula d = v²/(2a).",
            "steps": [
                step("Distances", "d1 = |G - C|,  d2 = |object_end - T|", "", f"d1 = {f(d1)},  d2 = {f(d2)}"),
                step("Object ball speed", "v_o = sqrt(2 · a · d2)", f"sqrt(2 x {E.A_ROLL} x {f(d2)})", f(vo, 3)),
                step("Transfer share", "c = max(0.25, unit(G - C)·unit(object_end - T))", f"max(0.25, {f(rc, 4)})", f(cosv, 4)),
                step("Stroke speed", "v0 = min(v_max, sqrt((v_o / (0.98c))² + 2 · a · d1))", "", f"{f(v0, 3)} px/step"),
            ]}


def _defense_result(sess, o, sim, R):
    rows = []
    frac = 0.0
    cm = next(m for m in sim["moves"] if m["label"] == "cue")
    cue_end = np.array(cm["end"], float)
    only8 = E._group_cleared(sess, o.get("_group", "open"))
    group = o.get("_group", "open")
    opp = [b for b in sess.balls if b.label not in ("cue", "unknown") and not E._legal(b, group, only8) and b.id != o["target"]
           and not any(m["id"] == b.id and m["pocketed"] for m in sim["moves"])]
    if group == "open":
        opp = [b for b in opp if b.label != "eight"]
    final = []
    for b in sess.balls:
        mv = next((m for m in sim["moves"] if m["id"] == b.id), None)
        if mv and mv["pocketed"]:
            continue
        final.append((b, np.array(mv["end"] if mv else b.center, float)))
    blocked = 0
    for b in opp:
        c = next(cc for bb, cc in final if bb is b)
        d = c - cue_end
        L = float(np.linalg.norm(d)) or 1.0
        u = d / L
        by, dd_by = None, None
        for bb, cc in final:
            if bb.id == b.id or bb.label == "cue":
                continue
            t = float(np.dot(cc - cue_end, u))
            dd = float(np.linalg.norm(cue_end + u * t - cc))
            if 0 < t < L and dd < 1.9 * R:
                by, dd_by = bb.id, dd
                break
        blocked += 1 if by else 0
        rows.append([b.id, vec(c), f(L), f"blocked by {by} ({f(dd_by)} < 1.9R = {f(1.9 * R)})" if by else "open line"])
    frac = blocked / len(opp) if opp else 0.0
    x0, y0, x1, y1 = E._bounds(sess, R)
    diag = math.hypot(x1 - x0, y1 - y0)
    dist_n = float(np.mean([math.hypot(*(cue_end - np.array(b.center))) for b in opp])) / diag if opp else 0.5
    oe = next((np.array(m["end"]) for m in sim["moves"] if m["id"] == o["target"]), np.array([x0, y0]))
    rail = min(oe[0] - x0, x1 - oe[0], oe[1] - y0, y1 - oe[1])
    score = 0.6 * frac + 0.3 * min(1.0, dist_n * 2.0) + 0.1 * (1.0 if rail < 3 * R else 0.0)
    return {"title": "8. Safety score from the simulated layout",
            "text": f"From where the cue ball actually stops ({vec(cue_end)}), each opponent ball's line is checked: it is blocked "
                    "when another ball's centre lies within 1.9R of the straight line between them (between the two ends).",
            "steps": [
                step("Blocked share", "blocked / opponent balls", f"{blocked} / {len(opp)}", f(frac, 4)),
                step("Mean distance to opponent balls, as a share of the table diagonal", "dist_n = mean|cue_end - ball| / diagonal",
                     f"diagonal = {f(diag)}", f(dist_n, 4)),
                step("Object ball near a cushion?", "rail distance < 3R", f"{f(rail)} < {f(3 * R)}", "yes" if rail < 3 * R else "no"),
                step("Safety score", "0.6 · blocked share + 0.3 · min(1, 2 · dist_n) + 0.1 · cushion",
                     f"0.6 x {f(frac, 4)} + 0.3 x min(1, {f(2 * dist_n, 4)}) + 0.1 x {1 if rail < 3 * R else 0}",
                     f"{f(score, 4)}  (stored: {f((o.get('norm') or {}).get('raw', score), 4)})"),
            ],
            "tables": [{"caption": "Opponent lines from the cue ball", "cols": ["Opponent ball", "Its position", "Distance", "Line"], "rows": rows}]}


def _rating(o):
    nm = o.get("norm") or {}
    if o["kind"] == "offense":
        ps, ss = o.get("path_score", 0), o.get("sim_score", 0)
        raw = ps * (0.7 + 0.3 * ss)
        return {"title": "Rating",
                "text": "Pots are rated against the best pot on this table (it gets 95).",
                "steps": [step("Combined score", "raw = path score x (0.7 + 0.3 x trial score)", f"{f(ps, 5)} x (0.7 + 0.3 x {f(ss, 4)})", f(raw, 5)),
                          step("Rating", "rating = 100 x raw / best raw x 0.95", f"100 x {f(raw, 5)} / {f(nm.get('max', raw), 5)} x 0.95", f(o.get("rating", 0), 1))]}
    return {"title": "Rating",
            "text": "Safeties are rated against the best safety (capped at 80, and a weak best safety isn't inflated).",
            "steps": [step("Rating", "rating = 100 x min(1, raw / max(best raw, 0.5)) x 0.8",
                           f"100 x min(1, {f(nm.get('raw', 0), 4)} / max({f(nm.get('max', 0), 4)}, 0.5)) x 0.8", f(o.get("rating", 0), 1))]}


# ---------------------------------------------------------------- entry point

def shot_math(sess, o: dict, group: str = "open") -> dict:
    R = float(np.median([b.radius for b in sess.balls]))
    bounds = E._bounds(sess, R)
    secs = _inputs(sess, R, bounds)
    if o["kind"] == "offense":
        aim, C, B, P, G, tp, bank = _aim_offense(sess, o, R)
        secs += [aim, _clearance_offense(sess, C, B, P, G, R, o), _score_offense(C, B, P, G, o["target_label"], bank, o)]
        cut = _cut_section(sess, o, C, "5. Cut angle and ball-hit fraction")
        if cut:
            secs.append(cut)
        secs.append(_speed_offense(C, B, P, G, o))
        adv = _advice(o)
        if adv:
            secs.append(adv)
        secs.append(_trials(sess, o, R))
        sim_secs, sim = _simulation(sess, o, R, 9)
        secs += sim_secs
        rating = _rating(o)
        rating["title"] = "12. Rating"
        secs.append(rating)
    else:
        o = {**o, "_group": group}
        C = np.array(next(b for b in sess.balls if b.label == "cue").center, float)
        secs += [_defense_geometry(sess, o, R), _defense_clear(sess, o, R), _defense_speed(sess, o)]
        sim_secs, sim = _simulation(sess, o, R, 5)
        secs += sim_secs
        secs.append(_defense_result(sess, o, sim, R))
        cut = _cut_section(sess, o, C, "9. Cut angle and ball-hit fraction")
        if cut:
            secs.append(cut)
        rating = _rating(o)
        rating["title"] = "10. Rating"
        secs.append(rating)
    same = sim["moves"] == o["sim"]["moves"]
    return {"title": f"#{o.get('rank', '')} {'Safety' if o['kind'] == 'defense' else 'Pot'}: {o.get('summary', '')}",
            "units": "Lengths in pixels of the top-down picture; time in simulation steps; speeds in px per step.",
            "replay_matches": bool(same), "sections": secs}
