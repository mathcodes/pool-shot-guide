"""Play APA 8-ball against a bot on the current table.

The game starts from whatever layout is on the table (a random practice table or your photo); the break is not
simulated, so the table starts open unless you pick a group. Every shot is played by the simulator in engine.py and
then judged with the APA 8-ball rules (Official Team Manual / Rules Booklet):

* Ball-in-hand fouls: cue ball pocketed (scratch); failing to hit the correct ball first; no ball reaching a cushion
  after contact (unless a ball is pocketed); the cue ball touching no object ball at all.
* Open table: the 8-ball may not be hit first; a legally pocketed solid or stripe decides the groups (one of each keeps
  the table open).
* A turn continues only while you legally pocket one of your own balls; pocketing only an opponent's ball ends it.
* The 8-ball, once your group is cleared, must be hit first and pocketed in the called (marked) pocket. You lose if you
  pocket it early (including together with your last ball), in another pocket, on a foul, or if you scratch while
  shooting it. Missing it entirely is only a foul (ball-in-hand), not a loss.

Both players' shots can carry aim and speed error (the bot always, you optionally), so shots can miss like real ones.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import engine as E

LEVELS = {  # aim error (degrees, 1 sigma), speed error (fraction), how the bot picks among its options
    "easy": {"aim": 1.6, "speed": 0.18, "pick": "random"},
    "medium": {"aim": 0.7, "speed": 0.10, "pick": "weighted"},
    "hard": {"aim": 0.2, "speed": 0.04, "pick": "best"},
}
MY_MISSES = {"aim": 0.5, "speed": 0.08}
OTHER = {"solid": "stripe", "stripe": "solid"}
NAME = {"you": "You", "bot": "Bot"}


@dataclass
class Game:
    difficulty: str = "medium"
    my_misses: bool = True
    turn: str = "you"
    groups: dict = field(default_factory=lambda: {"you": None, "bot": None})
    ball_in_hand: Optional[str] = None
    over: bool = False
    winner: Optional[str] = None
    reason: str = ""
    log: list = field(default_factory=list)
    shots: int = 0
    rng: random.Random = field(default_factory=random.Random)


def public(g: Game, sess) -> dict:
    left = {}
    for who in ("you", "bot"):
        grp = g.groups[who]
        left[who] = None if grp is None else sum(1 for b in sess.balls if b.label == grp)
    return {"difficulty": g.difficulty, "my_misses": g.my_misses, "turn": g.turn, "groups": g.groups,
            "left": left, "ball_in_hand": g.ball_in_hand, "over": g.over, "winner": g.winner, "reason": g.reason,
            "log": g.log[-40:], "shots": g.shots}


def _group_for_options(g: Game, who: str) -> str:
    return g.groups[who] or "open"


def _cleared(sess, grp) -> bool:
    return grp is not None and not any(b.label == grp for b in sess.balls)


# ---------------------------------------------------------------- shots

def fallback(sess, grp: str) -> Optional[dict]:
    """No pot and no safety found: hit the nearest legal ball full in the face, firmly enough to reach a cushion."""
    cue = next((b for b in sess.balls if b.label == "cue"), None)
    if cue is None:
        return None
    only8 = E._group_cleared(sess, grp)
    legal = [b for b in sess.balls if E._legal(b, grp, only8)]
    if not legal:
        return None
    R = float(np.median([b.radius for b in sess.balls]))
    W = sess.rect.shape[1]
    best = None
    for t in sorted(legal, key=lambda b: float(np.linalg.norm(b.center - cue.center))):
        ci, ti = sess.balls.index(cue), sess.balls.index(t)
        if E.v.segment_clear(cue.center, t.center, sess.balls, [ci, ti], R * 0.9):
            best = t
            break
    t = best or min(legal, key=lambda b: float(np.linalg.norm(b.center - cue.center)))
    d = E._unit(np.array(t.center, float) - np.array(cue.center, float))
    ghost = np.array(t.center, float) - d * 2 * R
    d1 = float(np.linalg.norm(ghost - cue.center))
    v0 = min(E.V_MAX, math.sqrt(2 * E.A_ROLL * (d1 + 0.45 * W)))
    o = {"kind": "fallback", "target": t.id, "target_label": t.label, "ball": [float(t.center[0]), float(t.center[1])],
         "ghost": [float(ghost[0]), float(ghost[1])], "v0": v0, "spin_name": "stun", "spin": "", "rating": 0.0,
         "summary": f"No clear pot or safety: hit {t.id} ({t.label}) full and firm" +
                    ("" if best else " (the line is blocked, so expect to hit something else)")}
    o["sim"] = E.simulate(sess, ghost - cue.center, v0, 0.0)
    o["effects"] = E._effects(sess, o["sim"], R)
    o["cut"] = None
    o["legend"] = [{"id": m["id"], "label": m["label"], "pocketed": m["pocketed"]} for m in o["sim"]["moves"]]
    return o


def options_for(sess, g: Game, who: str) -> list:
    """The shot options for `who`, without any that would be a foul or lose the game if played as simulated
    (e.g. a safety where no ball reaches a cushion after contact)."""
    grp = _group_for_options(g, who)
    opts = []
    for o in E.top_shots(sess, grp, n=6):
        r = judge(g, who, sess, o["sim"], o)
        if r["foul"] or r["loss"]:
            continue
        opts.append(o)
    if any(o["kind"] == "defense" for o in opts[3:]) and not any(o["kind"] == "defense" for o in opts[:3]):
        opts = opts[:2] + [next(o for o in opts[3:] if o["kind"] == "defense")]
    opts = opts[:3]
    for i, o in enumerate(opts, 1):
        o["rank"] = i
    if not opts:
        fb = fallback(sess, grp)
        if fb:
            fb["rank"] = 1
            opts = [fb]
    return opts


def _execute(sess, o: dict, aim_deg: float, speed_frac: float, rng: random.Random):
    """Play option o with random aim/speed error. Returns (sim, aim error used, speed factor used)."""
    cue = next(b for b in sess.balls if b.label == "cue")
    d = np.array(o["ghost"], float) - np.array(cue.center, float)
    err = rng.gauss(0.0, aim_deg) if aim_deg else 0.0
    a = math.radians(err)
    d = np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a)])
    k = max(0.5, 1.0 + rng.gauss(0.0, speed_frac)) if speed_frac else 1.0
    v0 = float(o.get("v0") or o.get("speed") or 10.0)
    spin = dict(E.SPINS).get(o.get("spin_name"), 0.0) if o.get("kind") == "offense" else 0.0
    return E.simulate(sess, d, min(E.V_MAX, v0 * k), spin), err, k


# ---------------------------------------------------------------- rules

def _pocket_index(sess, pt) -> Optional[int]:
    if pt is None:
        return None
    P = np.array(sess.pockets, float)
    return int(np.argmin(np.linalg.norm(P - np.array(pt, float), axis=1)))


def judge(g: Game, who: str, sess, sim: dict, o: dict) -> dict:
    """Apply the APA 8-ball rules to one simulated shot (balls still in their pre-shot places)."""
    labels = {b.id: b.label for b in sess.balls}
    grp = g.groups[who]
    on8 = _cleared(sess, grp)               # shooting at the 8 this shot
    first = sim.get("first")
    first_label = labels.get(first)
    pocketed = [m for m in sim["moves"] if m["pocketed"] and m["label"] != "cue"]
    scratch = bool(sim.get("cue_scratch"))
    foul = None
    if not first:
        foul = "the cue ball didn't hit an object ball first" if sim["contacts"] else "the cue ball missed every ball"
    elif grp is None and first_label == "eight":
        foul = "hit the 8-ball first on an open table"
    elif on8 and first_label != "eight":
        foul = f"had to hit the 8-ball first but hit {first}"
    elif grp is not None and not on8 and first_label != grp:
        foul = f"hit {first} ({first_label}) first instead of a {grp}"
    if not foul and not pocketed and not sim.get("rail_after_contact"):
        foul = "no ball reached a cushion after contact"
    if scratch:
        foul = "scratch: the cue ball went in" + (f" (and {foul})" if foul and "scratch" not in foul else "")
    res = {"foul": foul, "pocketed": [m["id"] for m in pocketed], "first": first, "win": None, "loss": None,
           "assigned": None, "continue": False}
    eight = next((m for m in pocketed if m["label"] == "eight"), None)
    if eight:
        called = _pocket_index(sess, o.get("pocket")) if o.get("kind") == "offense" and o.get("target_label") == "eight" else None
        if not on8:
            last = grp is not None and sum(1 for b in sess.balls if b.label == grp) == sum(1 for m in pocketed if m["label"] == grp)
            res["loss"] = "pocketed the 8-ball " + ("together with the last ball of the group (it needs its own shot)"
                                                     if last else "before clearing the group")
        elif foul:
            res["loss"] = f"pocketed the 8-ball on a foul ({foul})"
        elif called is None or eight["pocket"] != called:
            res["loss"] = "pocketed the 8-ball in a pocket that wasn't called"
        else:
            res["win"] = f"pocketed the 8-ball in the called pocket ({E._pocket_name(sess, called)})"
        return res
    if on8 and scratch:
        res["loss"] = "scratched while shooting the 8-ball"
        return res
    if not foul:
        if grp is None:
            cats = {m["label"] for m in pocketed if m["label"] in ("solid", "stripe")}
            if len(cats) == 1:
                c = cats.pop()
                res["assigned"] = c
                grp = c
        own = [m for m in pocketed if (m["label"] in ("solid", "stripe") if grp is None else m["label"] == grp)]
        res["continue"] = bool(own)
    return res


# ---------------------------------------------------------------- applying a shot

def _apply(sess, sim: dict) -> None:
    """Move every ball to where the simulation left it; a pocketed cue ball is taken out for ball-in-hand."""
    if sess.clean is None:
        sess.clean = E._erase_balls(sess)
    for m in sim["moves"]:
        b = E._ball_by_id(sess, m["id"])
        if b is None:
            continue
        if m["pocketed"]:
            if b.label == "cue":
                b.center = np.array([-1000.0, -1000.0], np.float32)   # off the table until it is placed
            else:
                sess.balls.remove(b)
        else:
            b.center = np.array(m["end"], np.float32)
    sess.round += 1
    sess.played += 1


def _free(sess, p, R, cue) -> bool:
    x0, y0, x1, y1 = E._bounds(sess, R)
    if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1):
        return False
    if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 2.4 * R for q in sess.pockets):
        return False
    return all(math.hypot(p[0] - b.center[0], p[1] - b.center[1]) > 2.05 * R for b in sess.balls if b is not cue)


def place_cue(sess, x: float, y: float) -> bool:
    cue = next(b for b in sess.balls if b.label == "cue")
    R = float(np.median([b.radius for b in sess.balls]))
    if not _free(sess, (x, y), R, cue):
        return False
    cue.center = np.array([x, y], np.float32)
    sess.round += 1
    return True


def best_spot(sess, grp: str) -> tuple:
    """Ball in hand: put the cue ball straight behind the easiest legal ball for a pocket, a few balls back."""
    cue = next(b for b in sess.balls if b.label == "cue")
    R = float(np.median([b.radius for b in sess.balls if b is not cue] or [cue.radius]))
    only8 = E._group_cleared(sess, grp)
    legal = [b for b in sess.balls if E._legal(b, grp, only8)]
    cands = []
    for t in legal:
        for k, p in enumerate(sess.pockets):
            P = np.array(p, float)
            T = np.array(t.center, float)
            n = E._unit(T - P)
            ti = sess.balls.index(t)
            ci = sess.balls.index(cue)
            if not E.v.segment_clear(T, P, sess.balls, [ti, ci], R * 0.5):
                continue
            for back in (5.0, 7.0, 3.5):
                for ang in (0.0, 8.0, -8.0):   # a slight angle leaves room for the cue ball to roll on
                    a = math.radians(ang)
                    m = np.array([n[0] * math.cos(a) - n[1] * math.sin(a), n[0] * math.sin(a) + n[1] * math.cos(a)])
                    G = T + n * 2 * R
                    C = G + m * back * R
                    if not _free(sess, C, R, cue):
                        continue
                    if not E.v.segment_clear(C, G, sess.balls, [ti, ci], R * 0.9):
                        continue
                    cands.append((float(np.linalg.norm(T - P)) + 20 * abs(ang), (float(C[0]), float(C[1]))))
                    break
                else:
                    continue
                break
    cands.sort()
    old = cue.center.copy()
    best, best_r = None, -1.0
    for _, C in cands[:5]:                    # try the shortest few with the real shot ranking
        cue.center = np.array(C, np.float32)
        opts = E.top_shots(sess, grp)
        r = max([o["rating"] for o in opts if o["kind"] == "offense"], default=-1)
        if r > best_r:
            best, best_r = C, r
    if best is None:                          # nothing clean: anywhere free, starting from the middle
        x0, y0, x1, y1 = E._bounds(sess, R)
        for fx in (0.5, 0.35, 0.65, 0.25, 0.75):
            for fy in (0.5, 0.3, 0.7):
                C = (x0 + fx * (x1 - x0), y0 + fy * (y1 - y0))
                if _free(sess, C, R, cue):
                    best = C
                    break
            if best:
                break
    cue.center = np.array(best if best else old, np.float32)
    return tuple(cue.center.tolist())


# ---------------------------------------------------------------- turns

def _record(sess, who, o, sim, res, before, err, k) -> dict:
    return {"text": "", "by": who, "summary": o.get("summary", ""), "kind": o.get("kind"), "before": before,
            "moves": sim["moves"], "result": res, "aim_error": round(err, 2), "speed_factor": round(k, 3)}


def _snapshot(sess) -> list:
    return [{"id": b.id, "label": b.label, "x": round(float(b.center[0]), 1), "y": round(float(b.center[1]), 1),
             "r": round(float(b.radius), 1)} for b in sess.balls if b.center[0] > -500]


def _say(g, who, res) -> str:
    n = NAME[who]
    pot = ", ".join(res["pocketed"]) if res["pocketed"] else ""
    if res.get("win"):
        return f"{n} win{'s' if who == 'bot' else ''}: {res['win']}."
    if res.get("loss"):
        return f"{n} lose{'s' if who == 'bot' else ''}: {res['loss']}."
    parts = []
    if pot:
        parts.append(f"potted {pot}")
    if res.get("assigned"):
        parts.append(f"{'take' if who == 'you' else 'takes'} the {res['assigned']}s")
    if res["foul"]:
        parts.append(f"foul: {res['foul']} (ball in hand for {'the bot' if who == 'you' else 'you'})")
    elif not res["continue"]:
        parts.append("no own ball down, turn passes" if pot else "missed, turn passes")
    else:
        parts.append("keeps shooting" if who == "bot" else "keep shooting")
    return f"{n}: " + "; ".join(parts) + "."


def shoot(sess, g: Game, who: str, o: dict) -> dict:
    """One shot by `who` (option o), judged and applied. Updates turn, groups, ball-in-hand and the result."""
    if who == "bot":
        lv = LEVELS[g.difficulty]
        aim, spd = lv["aim"], lv["speed"]
    else:
        aim, spd = (MY_MISSES["aim"], MY_MISSES["speed"]) if g.my_misses else (0.0, 0.0)
    before = _snapshot(sess)
    sim, err, k = _execute(sess, o, aim, spd, g.rng)
    res = judge(g, who, sess, sim, o)
    _apply(sess, sim)
    g.shots += 1
    other = "bot" if who == "you" else "you"
    if sim.get("cue_scratch"):            # the cue ball comes back out for the next player (ball in hand)
        best_spot(sess, _group_for_options(g, other))
    if res.get("assigned"):
        g.groups[who] = res["assigned"]
        g.groups[other] = OTHER[res["assigned"]]
    g.log.append(_say(g, who, res))
    g.ball_in_hand = None
    if res.get("win") or res.get("loss"):
        g.over = True
        g.winner = who if res.get("win") else other
        g.reason = f"{NAME[who]} {res.get('win') or res.get('loss')}."
        return _record(sess, who, o, sim, res, before, err, k)
    if res["foul"]:
        g.turn = other
        g.ball_in_hand = other
        if not sim.get("cue_scratch"):
            best_spot(sess, _group_for_options(g, other))
    elif not res["continue"]:
        g.turn = other
    return _record(sess, who, o, sim, res, before, err, k)


def _record_text(rec, g):
    rec["text"] = g.log[-1] if g.log else ""
    return rec


def pick(g: Game, opts: list) -> dict:
    lv = LEVELS[g.difficulty]
    if lv["pick"] == "best" or len(opts) == 1:
        return opts[0]
    if lv["pick"] == "random":
        return g.rng.choice(opts)
    w = [max(1.0, float(o.get("rating") or 1.0)) ** 2 for o in opts]
    return g.rng.choices(opts, weights=w, k=1)[0]


def bot_turn(sess, g: Game, max_shots: int = 20) -> list:
    shots = []
    while not g.over and g.turn == "bot" and len(shots) < max_shots:
        if g.ball_in_hand == "bot":
            best_spot(sess, _group_for_options(g, "bot"))
        opts = options_for(sess, g, "bot")
        if not opts:
            g.log.append("Bot: no legal ball to play; turn passes.")
            g.turn = "you"
            break
        shots.append(_record_text(shoot(sess, g, "bot", pick(g, opts)), g))
    if not g.over and g.turn == "bot":
        g.turn = "you"
    return shots


def start(sess, difficulty: str = "medium", first: str = "you", my_misses: bool = True,
          group: str = "open", seed: Optional[int] = None) -> Game:
    g = Game(difficulty=difficulty if difficulty in LEVELS else "medium", my_misses=my_misses,
             turn="bot" if first == "bot" else "you", rng=random.Random(seed))
    if group in OTHER:
        g.groups = {"you": group, "bot": OTHER[group]}
    if sess.clean is None:
        sess.clean = E._erase_balls(sess)
    sess.snaps.clear()
    who = NAME[g.turn]
    g.log.append(f"Game on ({g.difficulty} bot). Open table." if group not in OTHER else
                 f"Game on ({g.difficulty} bot). You have the {group}s, the bot has the {OTHER[group]}s.")
    g.log.append(f"{who} shoot{'s' if g.turn == 'bot' else ''} first.")
    return g
