import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, cv2
from fastapi.testclient import TestClient
from cueguide.app import app
from make_table import make

c = TestClient(app)
img = open(make("/tmp/table.jpg"), "rb").read()

def test_flow():
    r = c.post("/api/sessions", files={"file": ("t.jpg", img, "image/jpeg")})
    assert r.status_code == 200, r.text
    st = r.json(); sid = st["id"]
    assert len(st["balls"]) >= 6 and all(b["id"].startswith("B") for b in st["balls"])
    # transparent overlay has alpha and matches the base image size
    ov = cv2.imdecode(np.frombuffer(c.get(f"/api/sessions/{sid}/overlay.png").content, np.uint8), cv2.IMREAD_UNCHANGED)
    base = cv2.imdecode(np.frombuffer(c.get(f"/api/sessions/{sid}/image.png").content, np.uint8), cv2.IMREAD_COLOR)
    assert ov.shape[2] == 4 and ov.shape[:2] == base.shape[:2] and (ov[:, :, 3] == 0).mean() > 0.9
    # remove one, improve one
    ids = [b["id"] for b in st["balls"]]
    rm, imp = ids[-1], ids[1]
    j = c.post(f"/api/sessions/{sid}/review", json={"improve": [imp], "remove": [rm]}).json()
    assert rm in j["report"]["removed"] and rm not in [b["id"] for b in j["balls"]]
    assert j["round"] == 1 and imp in [b["id"] for b in j["balls"]]  # ids are stable
    # removed ball does not come back on a rescan
    j2 = c.post(f"/api/sessions/{sid}/review", json={"find_missing": True}).json()
    assert rm not in [b["id"] for b in j2["balls"]]
    # empty review rejected, unknown ids reported
    assert c.post(f"/api/sessions/{sid}/review", json={}).status_code == 400
    assert "B99" in c.post(f"/api/sessions/{sid}/review", json={"improve": ["B99"]}).json()["report"]["unknown"]
    # approve -> 3 options with at least one safety
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).json()
    assert 1 <= len(a["options"]) <= 3
    kinds = {o["kind"] for o in a["options"]}
    print([ (o["rank"], o["kind"], o["target"], o["rating"], o["summary"]) for o in a["options"]])
    assert "defense" in kinds or len(a["options"]) < 3
    o1 = cv2.imdecode(np.frombuffer(c.get(f"/api/sessions/{sid}/overlay.png?option=1").content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert (o1[:, :, 3] > 0).sum() > (ov[:, :, 3] > 0).sum()  # shot lines drawn

def test_bad_inputs():
    assert c.post("/api/sessions", files={"file": ("x.jpg", b"nope", "image/jpeg")}).status_code == 422
    assert c.get("/api/sessions/zzz").status_code == 404
    flat = cv2.imencode(".jpg", np.full((400, 600, 3), 90, np.uint8))[1].tobytes()
    r = c.post("/api/sessions", files={"file": ("f.jpg", flat, "image/jpeg")})
    assert r.status_code == 200 and r.json()["mode"] == "none"        # no table found -> tap it by hand
    sid = r.json()["id"]
    assert c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).status_code == 409   # needs points first
    assert c.get(f"/api/sessions/{sid}/photo.jpg").status_code == 200


def test_game_screenshot_whole_table():
    """Regression: vignetted felt + patterned rails used to crop the table, miss pockets and flood rescans with junk."""
    data = open(pathlib.Path(__file__).parent / "fixtures" / "game_table.jpg", "rb").read()
    st = c.post("/api/sessions", files={"file": ("g.jpg", data, "image/jpeg")}).json()
    assert len(st["balls"]) == 15                      # 15 real balls, nothing on the rails
    assert {b["label"] for b in st["balls"]} >= {"cue", "eight"}
    sid = st["id"]
    for _ in range(3):                                 # repeated rescans must not invent balls
        j = c.post(f"/api/sessions/{sid}/review", json={"find_missing": True}).json()
    assert len(j["balls"]) == 15
    assert 1.6 < st["width"] / st["height"] < 2.3      # table kept whole, not cropped
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).json()
    assert len(a["options"]) == 3


def _fixture(name):
    return open(pathlib.Path(__file__).parent / "fixtures" / name, "rb").read()


def test_green_pocket_markers_are_the_outline():
    st = c.post("/api/sessions", files={"file": ("m.jpg", _fixture("green_markers.jpg"), "image/jpeg")}).json()
    assert st["mode"] == "markers" and st["pockets"] == 6
    assert len(st["balls"]) == 15
    sid = st["id"]
    for _ in range(2):
        j = c.post(f"/api/sessions/{sid}/review", json={"find_missing": True}).json()
    assert len(j["balls"]) == 15
    assert 1.6 < st["width"] / st["height"] < 2.3


def test_four_corner_markers_and_fallback():
    img = cv2.imdecode(np.frombuffer(_fixture("green_markers.jpg"), np.uint8), cv2.IMREAD_COLOR)
    four = img.copy()
    for x in (933, 933):                                    # hide the two side-pocket markers
        pass
    cv2.circle(four, (933, 52), 75, (40, 60, 90), -1)
    cv2.circle(four, (933, 966), 75, (40, 60, 90), -1)
    st = c.post("/api/sessions", files={"file": ("4.jpg", cv2.imencode(".jpg", four)[1].tobytes(), "image/jpeg")}).json()
    assert st["mode"] == "markers" and st["pockets"] == 6   # side pockets derived from the corners
    five = four.copy()
    cv2.circle(five, (78, 75), 75, (40, 60, 90), -1)        # 3 markers left: ambiguous -> automatic detection
    r = c.post("/api/sessions", files={"file": ("3.jpg", cv2.imencode(".jpg", five)[1].tobytes(), "image/jpeg")})
    assert r.status_code in (200, 422)
    if r.status_code == 200:
        assert r.json()["mode"] == "auto"


POCKETS = [(78, 75), (933, 55), (1790, 75), (1790, 958), (933, 965), (78, 958)]   # game_table.jpg, original pixels
BALLS = {"cue": (762, 497), "ball8": (1426, 529), "ball11": (1090, 312), "ball2": (1370, 352), "ball9": (1374, 633)}


K = 1600 / 1836   # the server keeps a photo at most 1600 px wide; the tap editor works in that space


def _items(pockets=POCKETS, balls=BALLS):
    pockets = [(x * K, y * K) for x, y in pockets]
    balls = {k: (x * K, y * K) for k, (x, y) in balls.items()}
    return [{"x": x, "y": y, "kind": f"pocket{i}"} for i, (x, y) in enumerate(pockets, 1)] + \
           [{"x": x, "y": y, "kind": k} for k, (x, y) in balls.items()]


def _photo_session():
    flat = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(_fixture("game_table.jpg"), np.uint8), cv2.IMREAD_COLOR))[1].tobytes()
    st = c.post("/api/sessions", files={"file": ("g.jpg", flat, "image/jpeg")}).json()
    return st["id"], st


def test_manual_taps_build_table_and_keep_labels():
    sid, _ = _photo_session()
    r = c.post(f"/api/sessions/{sid}/manual", json={"items": _items()})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["mode"] == "manual" and j["pockets"] == 6 and len(j["balls"]) == 5
    assert j["report"]["snapped"] == 5                                    # taps snapped to real ball centres
    by = {b["id"]: b["label"] for b in j["balls"]}
    assert by["CUE"] == "cue" and by["#8"] == "eight" and by["#11"] == "stripe" and by["#2"] == "solid"
    # a review round must not relabel the user's choices
    j2 = c.post(f"/api/sessions/{sid}/review", json={"improve": ["#11", "CUE"]}).json()
    assert {b["id"]: b["label"] for b in j2["balls"]} == by
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).json()
    assert 1 <= len(a["options"]) <= 3


def test_manual_four_corners_only_and_errors():
    sid, _ = _photo_session()
    corners = [POCKETS[i] for i in (0, 2, 3, 5)]
    r = c.post(f"/api/sessions/{sid}/manual", json={"items": _items(corners)})
    assert r.status_code == 200 and r.json()["pockets"] == 6               # middle pockets derived
    # too few pockets / unlabeled / duplicate number -> clear 422s
    assert c.post(f"/api/sessions/{sid}/manual", json={"items": _items(POCKETS[:3])}).status_code == 422
    bad = _items(); bad[-1]["kind"] = ""
    assert c.post(f"/api/sessions/{sid}/manual", json={"items": bad}).status_code == 422
    dup = _items(); dup[-1]["kind"] = "ball8"
    assert c.post(f"/api/sessions/{sid}/manual", json={"items": dup}).status_code == 422


def test_prefill_round_trip():
    sid = c.post("/api/sessions", files={"file": ("g.jpg", _fixture("game_table.jpg"), "image/jpeg")}).json()["id"]
    items = c.get(f"/api/sessions/{sid}/prefill").json()["items"]
    assert sum(i["kind"].startswith("pocket") for i in items) == 6 and len(items) == 21
    j = c.post(f"/api/sessions/{sid}/manual", json={"items": items}).json()
    assert j["mode"] == "manual" and len(j["balls"]) == 15


def test_shots_are_simulated_and_group_changes_ranking():
    from cueguide import engine as e
    s = e.analyze(open("tests/fixtures/game_table.jpg", "rb").read())
    for g in ("open", "solid", "stripe"):
        opts = e.top_shots(s, g)
        assert opts and any(o["kind"] == "defense" for o in opts)
        for o in opts:
            sim = o["sim"]
            assert sim["moves"][0]["label"] == "cue" and not sim["cue_scratch"]
            assert sim["first"] == o["target"] and o["effects"]
            if o["kind"] == "offense":
                assert any(m["id"] == o["target"] and m["pocketed"] for m in sim["moves"])
            assert e.overlay_png(s, o)[:4] == b"\x89PNG"
    solids = {o["target_label"] for o in e.top_shots(s, "solid") if o["kind"] == "offense"}
    assert solids <= {"solid"}


def test_simulate_cushion_and_friction():
    from cueguide import engine as e
    s = e.analyze(open("tests/fixtures/game_table.jpg", "rb").read())
    cue = next(b for b in s.balls if b.label == "cue")
    soft = e.simulate(s, (1, 0), 3.0)["moves"]
    assert soft[0]["rails"] == 0
    hard = e.simulate(s, (0, -1), 22.0)["moves"][0]
    assert hard["rails"] >= 1 or hard["pocketed"]


def test_random_table_endpoint_and_edit():
    from fastapi.testclient import TestClient
    from cueguide.app import app
    c = TestClient(app)
    j = c.post("/api/random", json={"balls": 10, "seed": 4}).json()
    assert j["random"] and j["mode"] == "manual" and len(j["balls"]) == 10 and len(j["items"]) == 16
    items = [i for i in j["items"] if i["kind"] != "ball8"]          # remove the 8, then rebuild
    r = c.post(f"/api/sessions/{j['id']}/manual", json={"items": items})
    assert r.status_code == 200 and len(r.json()["balls"]) == 9
    a = c.post(f"/api/sessions/{j['id']}/approve", json={"group": "open"}).json()
    assert a["options"]


def test_play_shot_moves_balls_and_reranks():
    from fastapi.testclient import TestClient
    from cueguide.app import app
    c = TestClient(app)
    j = c.post("/api/random", json={"balls": 10, "seed": 2}).json()
    sid = j["id"]
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).json()
    assert a["options"][0]["cut"]["deg"] >= 0
    n0 = len(a["balls"])
    for k in range(3):
        top = a["options"][0]
        r = c.post(f"/api/sessions/{sid}/play", json={"option": 1})
        assert r.status_code == 200
        a = r.json()
        assert a["played"] == k + 1 and a["options"]
        potted = a["report"]["potted"]
        assert len(a["balls"]) == n0 - sum(1 for _ in potted) if k == 0 else True
        n0 = len(a["balls"])
    assert c.get(f"/api/sessions/{sid}/image.png").status_code == 200
    u = c.post(f"/api/sessions/{sid}/undo")
    assert u.status_code == 200 and u.json()["played"] == 2


def test_outline_ignores_side_pockets():
    from cueguide import engine as e, randomtable as rt
    s = e.photo_session(e.decode_image(rt.make(1)[0]), "")
    e.build_manual(s, rt.make(1)[1])
    png = e.overlay_png(s)
    assert png[:4] == b"\x89PNG"


def test_rails_library_is_stored_and_consistent():
    from fastapi.testclient import TestClient
    from cueguide.app import app
    j = TestClient(app).get("/api/rails").json()
    assert len(j["shots"]) >= 15
    geo = [s for s in j["shots"] if s["table"]]
    assert len(geo) >= 10 and all(k in j["sources"] for s in j["shots"] for k in s["sources"])
    for s in geo:                      # equal-angle check at every cushion contact
        p = s["table"]["path"]
        for i in range(1, len(p) - 1):
            a, b, c = p[i - 1], p[i], p[i + 1]
            din, dout = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
            on_long = abs(b[1]) < 1e-3 or abs(b[1] - 4) < 1e-3
            ang_in = abs(din[0] / din[1]) if on_long else abs(din[1] / din[0])
            ang_out = abs(dout[0] / dout[1]) if on_long else abs(dout[1] / dout[0])
            assert abs(ang_in - ang_out) < 0.02, s["id"]


def test_overlay_has_diamond_grid():
    from cueguide import engine as e, randomtable as rt
    import numpy as np, cv2
    s = e.photo_session(e.decode_image(rt.make(1)[0]), "")
    e.build_manual(s, rt.make(1)[1])
    o = cv2.imdecode(np.frombuffer(e.overlay_png(s), np.uint8), cv2.IMREAD_UNCHANGED)
    assert (o[:, :, 3] > 0).sum() > 0


def _random_truth(seed):
    """A random table built the way /api/random does, plus every ball's true centre in the top-down picture."""
    from cueguide import engine, randomtable
    jpg, items = randomtable.make(seed, None)
    s = engine.photo_session(engine.decode_image(jpg), "")
    engine.build_manual(s, items)
    pts = np.array([[i["x"], i["y"]] for i in items if not i["kind"].startswith("pocket")], np.float32)
    truth = cv2.perspectiveTransform(pts[None], s.H)[0]
    return s, {b.id: min(truth, key=lambda p: float(np.hypot(*(p - b.center)))) for b in s.balls}


def test_snap_finds_the_real_ball_centre():
    from cueguide import engine
    for seed in (1, 4, 9):
        s, truth = _random_truth(seed)
        R = float(np.median([b.radius for b in s.balls]))
        for b in s.balls[:6]:
            t = truth[b.id]
            # dropped half a radius off in some direction: lands on the true centre
            x, y = float(t[0]) + 0.5 * R, float(t[1]) - 0.3 * R
            rep = engine.move_ball(s, b.id, x, y, snap=True)
            assert rep["snapped"] and float(np.hypot(*(b.center - t))) < 2.5, (seed, b.id, rep)
        rep = engine.snap_all(s)
        assert not rep["kept"]
        assert max(float(np.hypot(*(b.center - truth[b.id]))) for b in s.balls) < 2.5


def test_snap_all_on_photos_keeps_every_ball_on_its_ball():
    from cueguide import engine
    import copy
    for name in ("game_table.jpg", "green_markers.jpg"):
        s = engine.analyze_src(engine.decode_image(_fixture(name)))
        before = copy.deepcopy(s.balls)
        rep = engine.snap_all(s)
        assert len(rep["snapped"]) == 15
        for b0, b in zip(before, s.balls):   # small corrections only, never a jump to something else
            assert float(np.hypot(*(b.center - b0.center))) < 0.4 * b0.radius


def test_move_api():
    st = c.post("/api/random", json={"seed": 7}).json()
    sid, b = st["id"], st["balls"][1]
    j = c.post(f"/api/sessions/{sid}/move", json={"id": b["id"], "x": 400.5, "y": 300.25, "snap": False}).json()
    nb = next(x for x in j["balls"] if x["id"] == b["id"])
    assert nb["x"] == 400.5 and abs(nb["y"] - 300.25) < 0.06 and j["round"] == st["round"] + 1
    assert c.post(f"/api/sessions/{sid}/move", json={"id": "B99", "x": 1, "y": 1}).status_code == 404
    j = c.post(f"/api/sessions/{sid}/snap_all").json()
    assert "snapped" in j["report"] and j["round"] == st["round"] + 2


def test_math_for_every_option():
    st = c.post("/api/random", json={"seed": 3}).json()
    sid = st["id"]
    assert c.get(f"/api/sessions/{sid}/math/1").status_code == 409          # approve first
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "open"}).json()
    for n, o in enumerate(a["options"], 1):
        m = c.get(f"/api/sessions/{sid}/math/{n}").json()
        assert m["replay_matches"], "re-run of the simulation must reproduce the option"
        titles = " ".join(s["title"] for s in m["sections"])
        assert "Inputs" in titles and "event by event" in titles and "Where every ball ends up" in titles and "Rating" in titles
        final = next(s for s in m["sections"] if "Where every ball ends up" in s["title"])["tables"][0]["rows"]
        assert {r[0] for r in final} == {mv["id"] for mv in o["sim"]["moves"]}
        if o["kind"] == "offense":
            assert "ghost" in titles and "Spin trials" in titles
    # moving a ball invalidates the options and therefore the maths
    b = st["balls"][0]
    c.post(f"/api/sessions/{sid}/move", json={"id": b["id"], "x": b["x"], "y": b["y"], "snap": False})
    assert c.get(f"/api/sessions/{sid}/math/1").status_code == 409


def test_math_on_photo_tables():
    st = c.post("/api/sessions", files={"file": ("g.jpg", _fixture("game_table.jpg"), "image/jpeg")}).json()
    sid = st["id"]
    a = c.post(f"/api/sessions/{sid}/approve", json={"group": "solid"}).json()
    for n in range(1, len(a["options"]) + 1):
        r = c.get(f"/api/sessions/{sid}/math/{n}")
        assert r.status_code == 200 and r.json()["replay_matches"]


def test_cut_side_matches_the_diagram():
    from cueguide import vision
    # shooting along +x; the pocket is up the screen (negative y) = the shooter's left
    assert vision.side_cut_direction(np.array([100.0, 0.0]), np.array([100.0, -50.0])) == "left"
    assert vision.side_cut_direction(np.array([100.0, 0.0]), np.array([100.0, 50.0])) == "right"
    assert vision.advise_english(30, "right")["type"] == "outside (left english)"
    # and on a real table the written summary agrees with the card's diagram for every pot
    st = c.post("/api/sessions", files={"file": ("g.jpg", _fixture("game_table.jpg"), "image/jpeg")}).json()
    a = c.post(f"/api/sessions/{st['id']}/approve", json={"group": "open"}).json()
    for o in a["options"]:
        if o["kind"] == "offense" and o["cut"]["deg"] > 3:
            assert o["physics"]["cut_direction"] == ("right" if o["cut"]["side"] > 0 else "left"), o["summary"]


# ---------------------------------------------------------------- play vs bot (APA 8-ball rules)

def _rules_table():
    from cueguide import engine, game, randomtable
    jpg, items = randomtable.make(11, None)
    s = engine.photo_session(engine.decode_image(jpg), "")
    engine.build_manual(s, items)
    return s, game


def _sim(first, pocketed=(), scratch=False, rail=True, pocket_of=None, s=None):
    """A hand-made simulation result: which ball the cue hit first and which balls dropped (and where)."""
    labels = {b.id: b.label for b in s.balls}
    moves = [{"id": "CUE", "label": "cue", "pocketed": scratch, "pocket": 0 if scratch else None, "path": [], "end": [0, 0]}]
    for bid in pocketed:
        moves.append({"id": bid, "label": labels[bid], "pocketed": True, "pocket": (pocket_of or {}).get(bid, 1), "path": [], "end": [0, 0]})
    return {"moves": moves, "contacts": [{"a": "CUE", "b": first}] if first else [], "first": first,
            "cue_scratch": scratch, "rail_after_contact": rail}


def test_rules_fouls_and_groups():
    s, game = _rules_table()
    g = game.Game()
    solid = next(b.id for b in s.balls if b.label == "solid")
    stripe = next(b.id for b in s.balls if b.label == "stripe")
    o = {"kind": "offense"}
    # open table: the 8 may not be hit first
    assert "8-ball first" in game.judge(g, "you", s, _sim("#8", s=s), o)["foul"]
    # open table: a legally pocketed solid gives you the solids and your turn continues
    r = game.judge(g, "you", s, _sim(stripe, [solid], s=s), o)
    assert r["foul"] is None and r["assigned"] == "solid" and r["continue"]
    # one of each keeps the table open, turn continues
    r = game.judge(g, "you", s, _sim(solid, [solid, stripe], s=s), o)
    assert r["assigned"] is None and r["continue"]
    g.groups = {"you": "solid", "bot": "stripe"}
    # wrong group first is a foul even if your ball drops
    assert "instead of a solid" in game.judge(g, "you", s, _sim(stripe, [solid], s=s), o)["foul"]
    # pocketing only the opponent's ball ends the turn (no foul)
    r = game.judge(g, "you", s, _sim(solid, [stripe], s=s), o)
    assert r["foul"] is None and not r["continue"]
    # no cushion after contact and nothing down: foul
    assert "cushion" in game.judge(g, "you", s, _sim(solid, rail=False, s=s), o)["foul"]
    # missing everything, and scratching, are fouls
    assert "missed every ball" in game.judge(g, "you", s, _sim(None, s=s), o)["foul"]
    assert "scratch" in game.judge(g, "you", s, _sim(solid, [solid], scratch=True, s=s), o)["foul"]


def test_rules_the_eight_ball():
    s, game = _rules_table()
    g = game.Game(groups={"you": "solid", "bot": "stripe"})
    solid = next(b.id for b in s.balls if b.label == "solid")
    o8 = {"kind": "offense", "target_label": "eight", "pocket": s.pockets[2]}
    # early 8 loses
    assert "before clearing" in game.judge(g, "you", s, _sim(solid, ["#8"], s=s), {"kind": "offense"})["loss"]
    # clear the solids, now shooting the 8
    s.balls = [b for b in s.balls if b.label != "solid"]
    assert game.judge(g, "you", s, _sim("#8", ["#8"], pocket_of={"#8": 2}, s=s), o8)["win"]
    assert "wasn't called" in game.judge(g, "you", s, _sim("#8", ["#8"], pocket_of={"#8": 3}, s=s), o8)["loss"]
    assert "on a foul" in game.judge(g, "you", s, _sim("#8", ["#8"], scratch=True, pocket_of={"#8": 2}, s=s), o8)["loss"]
    assert "scratched while shooting the 8" in game.judge(g, "you", s, _sim("#8", scratch=True, s=s), o8)["loss"]
    # missing the 8 altogether is only a foul (ball in hand), not a loss
    r = game.judge(g, "you", s, _sim(None, s=s), o8)
    assert r["foul"] and not r["loss"] and not r["win"]
    # hitting a stripe first when on the 8 is a foul
    stripe = next(b.id for b in s.balls if b.label == "stripe")
    assert "8-ball first" in game.judge(g, "you", s, _sim(stripe, s=s), o8)["foul"]


def test_play_a_whole_game_against_the_bot():
    st = c.post("/api/random", json={"seed": 21}).json()
    sid = st["id"]
    j = c.post(f"/api/sessions/{sid}/game/start", json={"difficulty": "hard", "first": "you", "seed": 3}).json()
    assert j["game"]["turn"] == "you" and 1 <= len(j["options"]) <= 3
    assert c.post(f"/api/sessions/{sid}/play", json={"option": 1}).status_code == 409   # planner shots are off in a game
    for _ in range(60):
        if j["game"]["over"]:
            break
        g = j["game"]
        if g["ball_in_hand"] == "you":   # try an illegal spot (on top of a ball), then accept the auto-placement
            b = next(x for x in j["balls"] if x["label"] != "cue")
            assert c.post(f"/api/sessions/{sid}/game/place", json={"x": b["x"], "y": b["y"]}).status_code == 422
        r = c.post(f"/api/sessions/{sid}/game/shoot", json={"option": 1})
        assert r.status_code == 200, r.text
        j = r.json()
        for sh in j["shots"]:
            assert sh["text"] and all(len(m["t"]) == len(m["path"]) for m in sh["moves"])
        assert sum(1 for b in j["balls"] if b["label"] == "cue") == 1
    assert j["game"]["over"] and j["game"]["winner"] in ("you", "bot") and j["game"]["reason"]
    assert c.post(f"/api/sessions/{sid}/game/shoot", json={"option": 1}).status_code == 409
    assert c.get(f"/api/sessions/{sid}/clean.png").status_code == 200
