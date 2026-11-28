"""The NURBS pie with simulated input in a real window: holding Shift+F and
flicking up opens Surface Edit, a flick right opens Create Surfaces, a tool
run from the F menu shows up as Repeat, and a flick to Repeat runs it again:
    blender -b --factory-startup --python tests/test_tool_pie_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~20 s), and reads back what
that run found. Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--pie-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_pie_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--pie-gui", out]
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
    from blender_nurbs import store, toolpie

    out = sys.argv[sys.argv.index("--pie-gui") + 1]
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

    def move(p, steps=1):
        x0, y0 = at
        for i in range(1, steps + 1):
            x, y = x0 + (p[0] - x0) * i // steps, y0 + (p[1] - y0) * i // steps
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=x, y=y)
        at[:] = p

    def key(k, **kw):
        win.event_simulate(k, 'PRESS', x=at[0], y=at[1], **kw)
        win.event_simulate(k, 'RELEASE', x=at[0], y=at[1], **kw)

    def type_text(s):
        for ch in s:
            k = {" ": 'SPACE'}.get(ch, ch.upper())
            win.event_simulate(k, 'PRESS', x=at[0], y=at[1], unicode=ch)
            win.event_simulate(k, 'RELEASE', x=at[0], y=at[1])

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    pies, slots = [], []
    real_pie = toolpie.VIEW3D_MT_nproto_pie.draw
    real_slot = toolpie._SlotMenu.draw

    def spy_pie(self, context):
        last = toolpie.last_tool(context)
        pies.append(last[1] if last else None)
        return real_pie(self, context)

    def spy_slot(self, context):
        slots.append(self.slot[2])
        return real_slot(self, context)

    toolpie.VIEW3D_MT_nproto_pie.draw = spy_pie
    toolpie._SlotMenu.draw = spy_slot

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

    def flick(dx, dy):
        """Hold Shift+F, move toward a slot, let go of F."""
        c = list(at)
        win.event_simulate('LEFT_SHIFT', 'PRESS', x=c[0], y=c[1])
        win.event_simulate('F', 'PRESS', x=c[0], y=c[1], shift=True)
        yield 0.4
        move((c[0] + dx, c[1] + dy), steps=8)
        yield 0.2
        win.event_simulate('F', 'RELEASE', x=at[0], y=at[1], shift=True)
        win.event_simulate('LEFT_SHIFT', 'RELEASE', x=at[0], y=at[1])
        yield 0.6
        move(c)

    def steps():
        a, b = nurbs_curve("A", -1.5), nurbs_curve("B", 1.5)
        r3 = area.spaces.active.region_3d
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Vector((0, 0, 1)).to_track_quat('Z', 'Y')
        r3.view_location = Vector((0.5, 0, 0))
        r3.view_distance = 12.0
        select(a, b)
        yield 0.5
        centre = wpx((0.5, 0.0, 0.0))
        move(centre)
        yield 0.2

        # a tap: the pie stays open, Repeat has nothing yet
        key('F', shift=True)
        yield 0.6
        check("Shift+F opens the pie", pies, pies)
        check("Repeat: nothing before a tool ran", pies and pies[-1] is None, pies[-1:])
        shot("1_pie")
        key('ESC')
        yield 0.4

        # flick up: Surface Edit; flick right: Create Surfaces
        slots.clear()
        yield from flick(0, 180)
        check("a flick up opens Surface Edit", slots and slots[-1] == "Surface Edit", slots)
        shot("2_surface_edit")
        key('ESC')
        yield 0.4
        slots.clear()
        yield from flick(180, 0)
        check("a flick right opens Create Surfaces", slots and slots[-1] == "Create Surfaces", slots)
        shot("3_create_surfaces")
        # typing searches the slot menu: Loft, Enter lofts the two curves
        before = {o.name for o in bpy.data.objects}
        type_text("loft")
        yield 0.5
        key('RET')
        yield 1.5
        new = [o for o in bpy.data.objects if o.name not in before]
        check("Loft found by typing in Create Surfaces lofts the curves", any(store.is_nurbs(o) for o in new),
              [o.name for o in new])

        # Repeat: the pie names Loft; a flick to Repeat (down left) lofts again
        select(a, b)
        move(centre)
        pies.clear()
        before = {o.name for o in bpy.data.objects}
        yield from flick(-130, -130)
        check("the pie names the last tool: Repeat Loft", pies and pies[0] == "Loft", pies)
        yield 1.0
        new = [o for o in bpy.data.objects if o.name not in before]
        check("a flick to Repeat lofts again", any(store.is_nurbs(o) for o in new), [o.name for o in new])
        shot("4_repeat")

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
