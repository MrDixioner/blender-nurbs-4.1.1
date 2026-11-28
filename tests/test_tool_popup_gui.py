"""The tools-for-the-selection menu with simulated input in a real window:
F over the 3D view opens it with the selection's columns, typing searches it,
Enter runs the found tool, and a tool started from it runs in the 3D view:
    blender -b --factory-startup --python tests/test_tool_popup_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~20 s), and reads back what
that run found. Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--popup-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_popup_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--popup-gui", out]
    try:
        r = subprocess.run(cmd, timeout=240, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print("FAIL the GUI run did not finish in 240 s")
        os._exit(1)
    if not os.path.isfile(out):
        print("FAIL the GUI run wrote no results\n" + (r.stdout or "")[-3000:] + (r.stderr or "")[-3000:])
        os._exit(1)
    res = json.load(open(out))
    ok = True
    for name, (good, extra) in res["checks"].items():
        print(("PASS " if good else "FAIL ") + name, extra if not good else "")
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
    from mathutils import Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import store, subsel, toolpopup
    from blender_nurbs.kernel import load

    out = sys.argv[sys.argv.index("--popup-gui") + 1]
    shots = os.path.dirname(out)
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    over = lambda: ctx.temp_override(window=win, area=area, region=region)

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
        at[:] = p

    def key(k, **kw):
        win.event_simulate(k, 'PRESS', x=at[0], y=at[1], **kw)
        win.event_simulate(k, 'RELEASE', x=at[0], y=at[1], **kw)

    def type_text(s):
        for ch in s:
            k = {" ": 'SPACE', "/": 'SLASH'}.get(ch, ch.upper())
            win.event_simulate(k, 'PRESS', x=at[0], y=at[1], unicode=ch)
            win.event_simulate(k, 'RELEASE', x=at[0], y=at[1])

    def click():
        win.event_simulate('LEFTMOUSE', 'PRESS', x=at[0], y=at[1])
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1])

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    drawn = []
    real_draw = toolpopup.VIEW3D_MT_nproto_context.draw

    def spy(self, context):
        drawn.append([l for l, _t in toolpopup.columns(context)[1]])
        return real_draw(self, context)

    toolpopup.VIEW3D_MT_nproto_context.draw = spy

    def select(*objs):
        for o in bpy.data.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        ctx.view_layer.objects.active = objs[0] if objs else None

    def nurbs_curve(name, y):
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        s = cu.splines.new('NURBS')
        s.points.add(3)
        for i, p in enumerate(s.points):
            p.co = (i - 1.5, y, 0.3 * (i % 2), 1)
        s.order_u = 4
        s.use_endpoint_u = True
        o = bpy.data.objects.new(name, cu)
        ctx.scene.collection.objects.link(o)
        return o

    def steps():
        sm = load()
        tmp = os.path.join(shots, "box.sm")
        sm.create_box((2.5, -1, 0), 1.5, 1.5, 1).write_to_file(tmp, ascii=True)
        with open(tmp) as f:
            box = store.new_object_text(ctx, "Box", f.read(), None)
        a, b = nurbs_curve("A", -1.5), nurbs_curve("B", 1.5)
        r3 = area.spaces.active.region_3d
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Vector((0, 0, 1)).to_track_quat('Z', 'Y')
        r3.view_location = Vector((0.5, 0, 0))
        r3.view_distance = 12.0
        select(a, b)
        yield 0.5

        # two curves: F opens the menu with the curve columns
        move(wpx((-3.0, 0.0, 0.0)))
        yield 0.2
        key('F')
        yield 0.6
        check("F over the view opens the menu", drawn, drawn)
        check("two curves: Surfaces and Curves columns", drawn and drawn[-1] == ["Surfaces", "Curves"],
              drawn[-1:] if drawn else None)
        shot("1_two_curves")
        key('ESC')
        yield 0.4

        # faces picked on the box
        select(box)
        subsel.set_picks(box, "FACE", [0, 1])
        drawn.clear()
        key('F')
        yield 0.6
        check("two faces picked: the face columns", drawn and drawn[-1][:2] == ["Faces", "Edit Faces"],
              drawn[-1:] if drawn else None)
        shot("2_faces_picked")
        # typing searches the menu (and its All Tools submenus)
        type_text("rebuild s")
        yield 0.6
        shot("3_search")
        key('ESC')
        yield 0.3
        key('ESC')
        yield 0.4
        subsel.set_picks(box, "FACE", [])

        # nothing selected: search CV Curve, Enter starts it, and it draws in the view
        select()
        drawn.clear()
        key('F')
        yield 0.6
        check("nothing selected: the draw columns", drawn and drawn[-1] == ["Draw Curves", "Draw Surfaces"],
              drawn[-1:] if drawn else None)
        shot("4_nothing")
        type_text("cv curve")
        yield 0.5
        key('RET')
        yield 0.6
        mods = [o.bl_idname for o in win.modal_operators]
        check("Enter on the search result starts CV Curve", any("draw_curve" in m.lower() for m in mods), mods)
        before = {o.name for o in bpy.data.objects}
        for P in ((-4, -3, 0), (-2, -2, 0), (0, -3, 0), (2, -2, 0)):
            move(wpx(P))
            yield 0.15
            click()
            yield 0.15
        shot("5_drawing")
        key('RET')
        yield 0.6
        new = [o for o in bpy.data.objects if o.name not in before]
        check("CV Curve started from the menu draws in the 3D view", any(o.type == 'CURVE' for o in new),
              [(o.name, o.type) for o in new])

        # two curves again: Enter on Loft runs it on the selection
        select(a, b)
        before = {o.name for o in bpy.data.objects}
        move(wpx((-3.0, 0.0, 0.0)))
        key('F')
        yield 0.6
        type_text("loft")
        yield 0.5
        shot("6_search_loft")
        key('RET')
        yield 1.5
        new = [o for o in bpy.data.objects if o.name not in before]
        mods = [o.bl_idname for o in win.modal_operators]
        check("Loft from the menu lofts the two selected curves",
              any(store.is_nurbs(o) for o in new) or any("loft" in m.lower() for m in mods),
              ([o.name for o in new], mods))
        shot("7_after_loft")

    g = steps()

    def tick():
        try:
            return next(g)
        except StopIteration:
            pass
        except Exception:
            res["error"] = traceback.format_exc()
        json.dump(res, open(out, "w"), indent=1, default=str)
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
