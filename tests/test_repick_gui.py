"""Re-pick with simulated input in a real window: a box with two fillets and a
push, the second fillet's picks stale (as in Blend Files/fillet change issue
.blend); Re-pick started from the sidebar, three clicks on the right end's
edges of the body as it was before the step, Enter (the fillet is back), Ctrl+Z
(the stale picks again), then Re-pick and Esc (nothing changes):
    blender -b --factory-startup --python tests/test_repick_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it, and reads back what that run found."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--repick-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_repick_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--repick-gui", out]
    try:
        r = subprocess.run(cmd, timeout=300, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print("FAIL the GUI run did not finish in 300 s")
        os._exit(1)
    if not os.path.isfile(out):
        print("FAIL the GUI run wrote no results\n" + (r.stdout or "")[-3000:] + (r.stderr or "")[-3000:])
        os._exit(1)
    res = json.load(open(out))
    ok = True
    for name, (good, extra) in res["checks"].items():
        print(("PASS " if good else "FAIL ") + name, extra)
        ok &= bool(good)
    if res.get("error"):
        print("FAIL the GUI run raised\n" + res["error"])
        ok = False
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    import numpy as np
    from mathutils import Euler, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import features, repick, steps, store, subsel

    out = sys.argv[sys.argv.index("--repick-gui") + 1]
    shots = os.path.dirname(out)
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    area.spaces.active.show_region_ui = True
    over = lambda: ctx.temp_override(window=win, area=area, region=region)

    def ui_region():
        return next(r for r in area.regions if r.type == 'UI')

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
        at[:] = p

    def key(t, **mod):
        win.event_simulate(t, 'PRESS', x=at[0], y=at[1], **mod)
        win.event_simulate(t, 'RELEASE', x=at[0], y=at[1], **mod)

    def click(**mod):
        win.event_simulate('LEFTMOUSE', 'PRESS', x=at[0], y=at[1], **mod)
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1], **mod)

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    IN = 0.0254
    WD, DP, HT = 0.335, 0.1529, 0.1005
    x, y, z = WD / 2, DP / 2, HT / 2
    ARC = (x, -y + 2 * IN * (1 - 0.7071), z - 2 * IN * (1 - 0.7071))
    RIGHT_END = [ARC, (x, -y, (-z + z - 2 * IN) / 2), (x, (-y + 2 * IN + y) / 2, z)]

    def edge_near(o, q):
        polys = subsel._edge_polys(o)
        return min(range(len(polys)),
                   key=lambda i: subsel._dist_poly(polys[i], np.array(q)) if polys[i] is not None else 1e9)

    def edge_px(o, i):
        P = subsel._edge_polys(o)[i]
        return wpx(o.matrix_world @ Vector(P[len(P) // 2]))

    def body():
        return bpy.data.objects.get("NURBS Box")

    def steps_gen():
        ctx.scene.nproto_settings.construction_history = True
        with over():
            bpy.ops.nproto.add_primitive(kind="BOX", width=WD, depth=DP, height=HT)
            B = ctx.active_object
            bpy.ops.nproto.edge_fillet(inputs=json.dumps([[B.name, f"E{edge_near(B, (0, -y, z))}"]]), radius=2 * IN)
            bpy.ops.nproto.edge_fillet(inputs=json.dumps([[B.name, f"E{edge_near(B, q)}"] for q in RIGHT_END]),
                                       radius=IN)
            bpy.ops.nproto.push_pull(faces=json.dumps([[B.name, [-x, 0.0, 0.0]]]), distance=9 * IN)
        B = body()
        good = store.get_brep(B).face_count()
        raw = json.loads(B[features.PROP_STACK])
        raw[1]["params"]["mids_local"] = [[m[0] + 4.5 * IN, m[1], m[2]] for m in raw[1]["params"]["mids_local"]]
        B[features.PROP_STACK] = json.dumps(raw)
        features.rebuild(B, ctx, force=True)
        stale = B[features.PROP_STACK]
        bad = store.get_brep(B).face_count()
        r3 = area.spaces.active.region_3d
        r3.view_perspective = 'PERSP'
        r3.view_rotation = Euler((1.0, 0.0, 0.65)).to_quaternion()     # from the front right, above
        r3.view_location = Vector((0.0, 0.05, 0.0))
        r3.view_distance = 0.9
        with over():
            bpy.ops.ed.undo_push(message="setup")
        yield 0.5
        check("setup: stale picks, the step marked", 1 in steps.doubtful_steps(B), (good, bad, steps.doubtful_steps(B)))
        with over():
            bpy.ops.nproto.tree_step(name=B.name, root=B.name, index=1)
        try:
            ui_region().active_panel_category = "NURBS Proto"       # the Active Object panel's tab
        except Exception:
            pass
        yield 0.4
        shot("0_step_open")
        # Re-pick from the sidebar button (the operator runs in the UI region)
        with ctx.temp_override(window=win, area=area, region=ui_region()):
            r = bpy.ops.nproto.repick_step('INVOKE_DEFAULT', name=B.name, index=1)
        yield 0.8
        temp = bpy.data.objects.get(repick.SESSION.get("temp", ""))
        check("Re-pick: running, the stand-in shown in Edge mode, the body hidden",
              r == {'RUNNING_MODAL'} and temp is not None and B.hide_get() and subsel.mode() == "EDGE"
              and subsel.RUN["on"] and any(op.bl_idname == "NPROTO_OT_repick_step" for op in win.modal_operators),
              (r, temp, B.hide_get(), subsel.mode(), [op.bl_idname for op in win.modal_operators]))
        shot("1_repick_started")
        want = [edge_near(temp, q) for q in RIGHT_END]
        for n, i in enumerate(want):
            move(edge_px(temp, i))
            yield 0.3
            click(shift=n > 0)
            yield 0.3
        try:
            ui_region().active_panel_category = "NURBS Proto"       # the Active Object panel's tab
        except Exception:
            pass
        yield 0.4
        got = sorted(subsel.picks(temp, "EDGE"))
        check("the hint line counts the picks", "3 edges picked" in repick.status_lines()[0], repick.status_lines())
        check("clicks: the right end's three edges picked", got == sorted(want), (got, want))
        shot("2_picked")
        key('RET')
        yield 2.5
        B = body()
        check("Enter: applied, the right end rounded again, stand-in gone, body shown",
              not repick.active() and B is not None and not B.hide_get() and store.get_brep(B).face_count() == good
              and not steps.doubtful_steps(B) and not any(repick.PROP_OF in o for o in bpy.data.objects),
              (repick.active(), store.get_brep(B).face_count() if B else None, steps.doubtful_steps(B) if B else None))
        check("Enter: the modal ended", not any(op.bl_idname == "NPROTO_OT_repick_step" for op in win.modal_operators),
              [op.bl_idname for op in win.modal_operators])
        shot("3_applied")
        with over():
            bpy.ops.ed.undo()
        yield 1.0
        B = body()
        check("Ctrl+Z: the step's stale picks back, no stand-in",
              B is not None and B[features.PROP_STACK] == stale and not any(repick.PROP_OF in o for o in bpy.data.objects),
              B[features.PROP_STACK][:80] if B else None)
        # Re-pick, a different click, Esc: nothing changes
        with ctx.temp_override(window=win, area=area, region=ui_region()):
            bpy.ops.nproto.repick_step('INVOKE_DEFAULT', name=B.name, index=1)
        yield 0.8
        temp = bpy.data.objects.get(repick.SESSION.get("temp", ""))
        move(edge_px(temp, want[0]))
        yield 0.3
        click()
        yield 0.3
        key('ESC')
        yield 1.0
        B = body()
        check("Esc: the step as it was, stand-in gone, body shown, Body mode",
              not repick.active() and B[features.PROP_STACK] == stale and not B.hide_get()
              and subsel.mode() == "BODY" and not any(repick.PROP_OF in o for o in bpy.data.objects),
              (repick.active(), subsel.mode()))

    def driver():
        try:
            for dt in steps_gen():
                yield dt
        except Exception:
            res["error"] = traceback.format_exc()
        with open(out, "w") as f:
            json.dump(res, f)
        bpy.ops.wm.quit_blender()

    gen = driver()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            return None

    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
