"""The tools-for-the-selection menu (F, toolpopup.py): which columns a
selection gets, every listed tool found in the tool table, the F key bound.
    blender -b --factory-startup --python tests/test_tool_popup.py
Headless: the menu's contents, not its drawing (tests/test_tool_popup_gui.py)."""
import os, sys, tempfile
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store, subsel, toolgroups as tg, toolpopup as tp
from blender_nurbs.kernel import load

sm = load()
ok = True
ctx = bpy.context
TMP = tempfile.mkdtemp(prefix="nproto_popup_")


def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, "" if cond else extra)
    ok &= bool(cond)


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)


def body(name, b):
    p = os.path.join(TMP, name + ".sm")
    b.write_to_file(p, ascii=True)
    with open(p) as f:
        return store.new_object_text(ctx, name, f.read(), None)


def curve(name, n=1):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    for k in range(n):
        s = cu.splines.new('NURBS')
        s.points.add(2)
        for i, p in enumerate(s.points):
            p.co = (i, k, 0, 1)
    o = bpy.data.objects.new(name, cu)
    ctx.scene.collection.objects.link(o)
    return o


def select(*objs):
    for o in bpy.data.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[0] if objs else None


def ops(cols):
    return [(t[0], tuple(sorted((t[3] or {}).items()))) if not isinstance(t, tg.Dropdown) else t.menu
            for _l, ts in cols for t in ts]


def labels(cols):
    return [l for l, _ts in cols]


view = ctx.window_manager.nproto_view

# every tool the table names is in toolgroups (or an extra), once per column
for key, cols in tp.SUGGEST.items():
    for label, refs in cols:
        miss = [r for r in refs if tp.find(r) is None]
        check(f"{key} / {label}: every tool found", not miss, miss)
        check(f"{key} / {label}: no tool twice", len(set(map(str, refs))) == len(refs))
        check(f"{key} / {label}: short enough for a menu column", len(refs) <= 10, len(refs))
check("a tool with properties finds its own entry (Boolean Difference)",
      tp.find(("nproto.boolean", {"operation": "DIFFERENCE"}))[1] == "Difference")

# nothing selected: the draw tools
clear()
select()
summary, cols = tp.columns(ctx)
check("nothing selected: Draw Curves, Draw Surfaces", labels(cols) == ["Draw Curves", "Draw Surfaces"], labels(cols))
check("nothing selected: the summary says so", summary == "nothing selected", summary)
check("nothing selected: the primitives dropdown", "VIEW3D_MT_nproto_primitives" in ops(cols))

# one curve / several
c1 = curve("One")
select(c1)
summary, cols = tp.columns(ctx)
check("one curve: Extrude first", ops(cols)[0][0] == "nproto.extrude", ops(cols)[:3])
check("one curve: no Loft", "nproto.loft" not in [o[0] for o in ops(cols)])
check("one curve: summary", summary == "1 curve", summary)
c2 = curve("Two", 2)
select(c1, c2)
summary, cols = tp.columns(ctx)
check("three splines: Loft first", ops(cols)[0][0] == "nproto.loft", ops(cols)[:3])
check("three splines: summary counts splines", summary == "3 curves", summary)
check("three splines: Blend Curve listed", "nproto.blend_curve" in [o[0] for o in ops(cols)])

# open surface, solid, two solids
clear()
plane = body("Plane", sm.create_box((0, 0, 0), 1, 1, 1))
select(plane)
summary, cols = tp.columns(ctx)
check("a box: the Solid columns", labels(cols) == ["Solid", "Copy and Shape"], labels(cols))
b2 = body("Box2", sm.create_box((2, 0, 0), 1, 1, 1))
select(plane, b2)
summary, cols = tp.columns(ctx)
check("two boxes: Between Bodies first, Union first", labels(cols)[0] == "Between Bodies"
      and ops(cols)[0] == ("nproto.boolean", (("operation", "UNION"),)), (labels(cols), ops(cols)[:2]))
check("two boxes: summary", summary == "2 NURBS bodies", summary)
bpy.ops.nproto.add_primitive(kind="PLANE")
sheet = ctx.active_object
select(sheet)
summary, cols = tp.columns(ctx)
check("an open surface: Surface columns, Edit CVs first", labels(cols)[0] == "Surface"
      and ops(cols)[0][0] == "nproto.edit_cvs", (labels(cols), ops(cols)[:2]))
check("an open surface: Thicken, not Shell", "nproto.thicken" in [o[0] for o in ops(cols)]
      and "nproto.shell" not in [o[0] for o in ops(cols)])

# curves with a surface
c = curve("OnIt")
select(sheet, c)
_s, cols = tp.columns(ctx)
check("curve + surface: Curves on Surfaces first", labels(cols)[0] == "Curves on Surfaces", labels(cols))
check("curve + surface: at most MAX_COLUMNS", len(cols) <= tp.MAX_COLUMNS, len(cols))

# picks: faces, then edges
select(plane)
subsel.set_picks(plane, "FACE", [0, 1])
summary, cols = tp.columns(ctx)
check("two faces picked: Faces columns, Push / Pull first", labels(cols)[:2] == ["Faces", "Edit Faces"]
      and ops(cols)[0][0] == "nproto.push_pull", (labels(cols), ops(cols)[:2]))
check("two faces picked: summary", summary.startswith("2 faces picked"), summary)
check("faces picked: no body columns", "Solid" not in labels(cols), labels(cols))
subsel.set_picks(plane, "FACE", [])
subsel.set_picks(plane, "EDGE", [3])
summary, cols = tp.columns(ctx)
check("an edge picked: Edges first, Edge Fillet first", labels(cols)[0] == "Edges"
      and ops(cols)[0][0] == "nproto.edge_fillet", (labels(cols), ops(cols)[:2]))
check("an edge picked: summary", summary.startswith("1 edge picked"), summary)
subsel.set_picks(plane, "EDGE", [])

# Face mode with nothing picked yet: the face tools (they ask for a face)
view.sel_mode = {"FACE"}
_s, cols = tp.columns(ctx)
check("Face mode, nothing picked: Faces first", labels(cols)[0] == "Faces", labels(cols))
view.sel_mode = {"BODY"}

# a tool listed in two columns is shown once (Extrude: faces and edges)
subsel.set_picks(plane, "FACE", [0])
subsel.set_picks(plane, "EDGE", [3])
_s, cols = tp.columns(ctx)
names = [o[0] for o in ops(cols)]
check("faces and edges picked: Extrude once", names.count("nproto.extrude") == 1, names)
subsel.set_picks(plane, "FACE", [])
subsel.set_picks(plane, "EDGE", [])

# a mesh
bpy.ops.mesh.primitive_cube_add()
m = ctx.active_object
select(m)
_s, cols = tp.columns(ctx)
check("a mesh: Mesh to BREP", ops(cols)[0][0] == "nproto.mesh_to_brep", ops(cols)[:2])
m.modifiers.new("S", 'SUBSURF')
_s, cols = tp.columns(ctx)
check("a SubD: SubD to BREP first", ops(cols)[0][0] == "nproto.subd_to_brep", ops(cols)[:2])

# F is bound to the menu in Object Mode
kc = ctx.window_manager.keyconfigs.addon
km = kc.keymaps.get("Object Mode") if kc else None
bound = [k for k in (km.keymap_items if km else ()) if k.idname == "wm.call_menu" and k.type == 'F'
         and getattr(k.properties, "name", "") == tp.MENU]
check("F calls the menu in Object Mode", bool(bound) or kc is None, [k.idname for k in km.keymap_items] if km else None)
check("the header menu has it", "VIEW3D_MT_nproto_context" in open(tg.__file__).read())

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
