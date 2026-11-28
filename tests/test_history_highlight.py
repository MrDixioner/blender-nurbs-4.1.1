"""The blue highlight of a feature / step picked in the History list follows
the pick: it goes when the pick ends (another row, the viewport, nothing
selected, an undo) and shows even when faces are picked on the body:
    blender -b --factory-startup --python tests/test_history_highlight.py"""
import json, os, sys, types
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store, subsel

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.nproto_settings.construction_history = True

def edge_near(o, p):
    pl = subsel._edge_polys(o)
    return int(np.argmin([subsel._dist_poly(P, np.array(p, float)) if P is not None else 1e9 for P in pl]))

def viewport_select(o):
    """A click in the viewport: o alone selected and active (None: nothing selected)."""
    for x in ctx.selected_objects:
        x.select_set(False)
    if o is not None:
        o.select_set(True)
        ctx.view_layer.objects.active = o
    ctx.view_layer.update()
    subsel._tree_pick_watch(ctx.scene)

# what draw_view draws blue (step colour) and orange (pick colour), with gpu stubbed out
_drawn = []
def _draw_tris(tris, col):
    _drawn.append(("tris", tuple(col), len(tris)))
def _draw_lines(lines, col, width):
    _drawn.append(("lines", tuple(col), len(lines)))
def drawn_colours():
    _drawn.clear()
    real = sys.modules.get("gpu")
    stub = types.ModuleType("gpu")
    stub.state = types.SimpleNamespace(depth_test_set=lambda *a: None, blend_set=lambda *a: None)
    sys.modules["gpu"] = stub
    try:
        subsel.draw_view(ctx, _draw_lines, _draw_tris, lambda *a: None)
    finally:
        if real is not None:
            sys.modules["gpu"] = real
        else:
            del sys.modules["gpu"]
    return {c for kind, c, n in _drawn if kind == "tris" and n}

# a box with two fillet steps; a sketch to pick in the list as "another row"
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=2, height=2, degree="0")
B = ctx.active_object; ctx.view_layer.update()
bpy.ops.nproto.edge_fillet(inputs=json.dumps([[B.name, f"E{edge_near(B, (1, 0, 1))}"]]), shape="CIRCULAR", radius=0.5)
B = ctx.active_object; ctx.view_layer.update()
bpy.ops.nproto.edge_fillet(inputs=json.dumps([[B.name, f"E{edge_near(B, (-1, 0, 1))}"]]), shape="CIRCULAR", radius=0.3)
B = ctx.active_object; ctx.view_layer.update()
bpy.ops.curve.primitive_bezier_curve_add(location=(0, 5, 0)); C = ctx.active_object
viewport_select(B)

# --- open a step, pick another row, come back to the body in the viewport, deselect everything ---
bpy.ops.nproto.tree_step(name=B.name, root=B.name, index=1)
opened = B.nproto_step.focus and len(subsel.step_faces(B)) == 1
bpy.ops.nproto.history_focus(name=C.name, root=B.name)
moved = not B.nproto_step.focus and subsel.TREE_PICK["name"] == C.name
viewport_select(B)
back = not B.nproto_step.focus and subsel.step_faces(B) == [] and subsel.TREE_PICK["name"] is None
viewport_select(None)
none = subsel.step_faces(B) == [] and subsel.step_edges(B) == [] and subsel.tree_pick(ctx) is None
check("an open step closes when another History row is picked; back on the body, then nothing selected: "
      "no blue faces", opened and moved and back and none, f"{opened} {moved} {back} {none}")

# --- a step left open with nothing picked in the list (as an undo brings it back) draws nothing and closes ---
viewport_select(B)
B.nproto_step.index = 1
B.nproto_step.focus = True                    # (TREE_PICK is None: the list has nothing picked)
stale_hidden = subsel.step_faces(B) == [] and subsel.step_edges(B) == []
subsel._tree_pick_watch(ctx.scene)
check("a step open without its History pick draws nothing and is closed by the next update",
      stale_hidden and not B.nproto_step.focus, f"{stale_hidden} focus={B.nproto_step.focus}")

# --- deselecting with the step still picked in the list ends the pick ---
bpy.ops.nproto.tree_step(name=B.name, root=B.name, index=0)
lit = len(subsel.step_faces(B)) == 1
viewport_select(None)
check("deselecting everything ends the History pick: the step closes, no blue faces",
      lit and not B.nproto_step.focus and subsel.step_faces(B) == [] and subsel.TREE_PICK["name"] is None)

# --- a face picked on the body, then a step opened: the step's face is drawn blue, the pick orange ---
viewport_select(B)
bpy.ops.nproto.tree_step(name=B.name, root=B.name, index=1)
sf = subsel.step_faces(B)
other = next(i for i in range(len(store.get_brep(B).faces())) if i not in sf)     # a face not the step's
subsel.set_picks(B, "FACE", [other])
cols = drawn_colours()
check("faces picked on the body, then a step opened: its face is drawn blue as well as the orange pick",
      len(sf) == 1 and subsel.COL_STEP in cols and subsel.COL_PICK in cols, f"faces {sf} colours {cols}")

# --- the picked face is the step's own face: drawn orange only (no blue fill under it) ---
subsel.set_picks(B, "FACE", sf)
cols = drawn_colours()
check("a picked face that is the step's own face is drawn orange, not blue under it",
      subsel.COL_PICK in cols and subsel.COL_STEP not in cols, str(cols))

# --- the body row picked in the list with a face picked: the body is drawn blue too ---
subsel.set_picks(B, "FACE", [other])
bpy.ops.nproto.history_focus(name=B.name, root=B.name)
cols = drawn_colours()
check("the body row picked in the list with a face picked on it: the body is drawn blue under the pick",
      subsel.tree_pick(ctx) is B and subsel.COL_STEP in cols and subsel.COL_PICK in cols, str(cols))
subsel.set_picks(B, "FACE", [])

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
