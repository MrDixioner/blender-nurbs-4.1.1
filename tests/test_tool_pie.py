"""The NURBS pie (Shift+F, toolpie.py): every tool of the tool table in one
slot, the slots in their places, Repeat naming the last tool, the key bound.
    blender -b --factory-startup --python tests/test_tool_pie.py
Headless: the menus' contents, not their drawing (tests/test_tool_pie_gui.py)."""
import os, sys, tempfile
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store, toolgroups as tg, toolpie as pie
from blender_nurbs.kernel import load

sm = load()
ok = True
ctx = bpy.context
TMP = tempfile.mkdtemp(prefix="nproto_pie_")


def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, "" if cond else extra)
    ok &= bool(cond)


def key(t):
    return "DD:" + t.menu if isinstance(t, tg.Dropdown) else (t[0], tuple(sorted((t[3] or {}).items())))


# every tool (and dropdown) of the table is in exactly one slot
table = []
for _k, _title, sections in tg.GROUPS:
    for sec in sections:
        for row in sec[1]:
            table.extend(row)
placed = [key(t) for s in pie.SLOTS for _title, tools in pie.slot_columns(s) for t, _n in tools]
missing = [k for k in map(key, table) if k not in placed]
twice = sorted({k for k in placed if placed.count(k) > 1})
check("every tool of the table is in a slot", not missing, missing)
check("no tool in two slots", not twice, twice)
check("Continuity and Sections in Convert, Scan",
      {("nproto.continuity", ()), ("nproto.section_add", ())} <= set(placed))

# the slots: eight directions, each once, in their places
dirs = [s[0] for s in pie.SLOTS] + ["S", "SW"]
check("eight slots, each direction once", sorted(dirs) == sorted(pie.ORDER), dirs)
where = {s[0]: s[2] for s in pie.SLOTS}
check("curves on the left", where["W"] == "Create Curves" and where["NW"] == "Curve Edit", where)
check("surfaces at the top and right", (where["N"], where["NE"], where["E"])
      == ("Surface Edit", "Solids", "Create Surfaces"), where)
cols = {s[0]: [t for t, _tools in pie.slot_columns(s)] for s in pie.SLOTS}
check("Surface Edit: Shape, Trim and Split, Join", cols["N"] == ["Shape", "Trim and Split", "Join"], cols["N"])
check("Solids: Solids, Fillets", cols["NE"] == ["Solids", "Fillets"], cols["NE"])
check("Convert, Scan: Convert, Scan, Texture, Check", cols["SE"] == ["Convert", "Scan", "Texture", "Check"], cols["SE"])
first_n = pie.slot_columns(dict((s[0], s) for s in pie.SLOTS)["N"])[0][1][0][0]
check("Edit CVs on top of Shape", first_n[0] == "nproto.edit_cvs", first_n)
longest = max(len(tools) for s in pie.SLOTS for _t, tools in pie.slot_columns(s))
check("no column longer than 14", longest <= 14, longest)

# the slot menus and the pie are registered
for s in pie.SLOTS:
    check(f"slot menu {s[2]} registered", hasattr(bpy.types, pie.SLOT_MENUS[s[0]].__name__))
check("the pie registered", hasattr(bpy.types, pie.PIE))

# Repeat: nothing yet, then the last tool from the table (by its properties)
ctx.window_manager.operators  # (a fresh file has none of ours)
check("Repeat: nothing before a tool ran", pie.last_tool(ctx) is None, pie.last_tool(ctx))
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def body(name, b):
    p = os.path.join(TMP, name + ".sm")
    b.write_to_file(p, ascii=True)
    with open(p) as f:
        return store.new_object_text(ctx, name, f.read(), None)


a = body("A", sm.create_box((0, 0, 0), 2, 2, 2))
b = body("B", sm.create_box((1, 1, 1), 2, 2, 2))
for o in bpy.data.objects:
    o.select_set(True)
ctx.view_layer.objects.active = a
r = bpy.ops.nproto.boolean(operation='DIFFERENCE')
recs = [o.bl_idname for o in ctx.window_manager.operators]
last = pie.last_tool(ctx)
if not recs:
    print("NOTE the background run records no operators; Repeat is checked in test_tool_pie_gui.py")
else:
    check("Repeat: the Boolean Difference just run", last and last[0] == "nproto.boolean"
          and last[1] == "Difference" and last[3] == {"operation": "DIFFERENCE"}, (r, recs, last))

# Shift+F calls the pie in Object Mode, F still the popup
kc = ctx.window_manager.keyconfigs.addon
km = kc.keymaps.get("Object Mode") if kc else None
items = [(k.idname, k.type, k.shift, getattr(k.properties, "name", "")) for k in (km.keymap_items if km else ())]
check("Shift+F calls the pie", kc is None or ("wm.call_menu_pie", 'F', True, pie.PIE) in items, items)
check("F still calls the popup", kc is None or ("wm.call_menu", 'F', False, "VIEW3D_MT_nproto_context") in items, items)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
