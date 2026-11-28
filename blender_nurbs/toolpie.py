"""The NURBS pie (Shift+F in Object Mode): eight slots that never move, each
opening a group of tools as columns at the mouse.

Curves on the left, surfaces on the top and right, shortcuts at the bottom:

            NW Curve Edit      N Surface Edit      NE Solids
        W Create Curves                                E Create Surfaces
            SW Repeat          S For the Selection  SE Convert, Scan

Hold Shift+F, flick toward a slot and let go (a tap leaves the pie open for a
click). A slot opens a menu, not a second pie: a pie opened from a pie wants
a second click in Blender, and a group holds more tools than a pie has slots.
The slot menus are Blender menus, so typing searches them.

Repeat runs the last NURBS tool again, as its panel button would (Blender's
last-used settings); For the Selection is the F menu (toolpopup.py). Which
sections a slot shows is SLOTS below; the tools come from toolgroups.GROUPS."""

import bpy

from . import toolgroups as tg
from . import toolpopup as tp

PIE = "VIEW3D_MT_nproto_pie"

# (direction, menu suffix, label, icon, columns); a column is (group key,
# section label) from toolgroups.GROUPS or ("EXTRA", label, op ids). A section
# with no label joins the next column (Edit CVs above Shape).
SLOTS = (
    ("W", "curves", "Create Curves", 'CURVE_NCURVE', (
        ("CURVES", "Draw"), ("CURVES", "Shapes"), ("CURVES", "Between Curves"),
        ("CURVES", "From Curves"), ("CURVES", "From Surfaces"))),
    ("NW", "curve_edit", "Curve Edit", 'CURVE_DATA', (
        ("CURVE_EDIT", "Shape"), ("CURVE_EDIT", "Trim and Split"), ("CURVE_EDIT", "Join"))),
    ("N", "surface_edit", "Surface Edit", 'SURFACE_DATA', (
        ("SURFACE_EDIT", ""), ("SURFACE_EDIT", "Shape"), ("SURFACE_EDIT", "Trim and Split"),
        ("SURFACE_EDIT", "Join"))),
    ("NE", "solids", "Solids", 'MESH_CUBE', (
        ("SURFACE_EDIT", "Solids"), ("SURFACE_EDIT", "Fillets"))),
    ("E", "surfaces", "Create Surfaces", 'SURFACE_NSURFACE', (
        ("SURFACES", "Draw"), ("SURFACES", "Through Curves"), ("SURFACES", "Extrude and Fill"),
        ("SURFACES", "From Surfaces"))),
    ("SE", "more", "Convert, Scan", 'MESH_DATA', (
        ("CONVERT", "To Mesh"), ("CONVERT", "To BREP"), ("CONVERT", ""),
        ("SCAN", "SubD Cage"), ("SCAN", ""), ("SCAN", "NURBS Patch"),
        ("TEXTURE", ""), ("EXTRA", "Check", ("nproto.continuity", "nproto.section_add")))),
)
SECTION_TITLE = {("CONVERT", "To Mesh"): "Convert", ("SCAN", "SubD Cage"): "Scan", ("TEXTURE", ""): "Texture"}
ORDER = ("W", "E", "S", "N", "NW", "NE", "SW", "SE")      # the order Blender fills a pie's slots


def _section(key, label):
    for sec in tg.GROUP[key][2]:
        if sec[0] == label:
            return sec
    raise KeyError((key, label))


def slot_columns(slot):
    """[(title, [(tool, needs)])] for a slot's menu: one column per section; an
    unlabelled section joins the next one (or its group's column before it), and
    the small groups (Convert, Scan) are one column each."""
    out, carry = [], []                                    # out: [title, group key, [(tool, needs)]]
    for ref in slot[4]:
        if ref[0] == "EXTRA":
            out.append([ref[1], "EXTRA", [(tp.EXTRA[op], ()) for op in ref[2]]])
            continue
        sec = _section(*ref)
        needs = sec[2] if len(sec) > 2 else ()
        tools = [(t, tg.tool_needs(t, needs)) for row in sec[1] for t in row]
        if not ref[1] and ref not in SECTION_TITLE:
            if out and out[-1][1] == ref[0]:
                out[-1][2].extend(tools)                   # Convert's SubD to BREP, Scan's Fit Cage
            else:
                carry.extend(tools)                        # Edit CVs: on top of Shape
            continue
        if out and out[-1][1] == ref[0] and ref[0] in ("CONVERT", "SCAN"):
            out[-1][2].extend(tools)                       # a small group stays one column
            continue
        out.append([SECTION_TITLE.get(ref, ref[1]), ref[0], carry + tools])
        carry = []
    return [(title, tools) for title, _key, tools in out]


def _draw_columns(lay, context, cols):
    have = tg.selected_kinds(context)
    row = lay.row()
    for title, tools in cols:
        col = row.column()
        col.label(text=title)
        for tool, needs in tools:
            sub = col.row()
            sub.active = tg.fits(needs, have)              # dimmed, not disabled: it still runs
            tg._button(sub, tool)


class _SlotMenu:
    bl_options = {'SEARCH_ON_KEY_PRESS'}
    slot = None

    def draw(self, context):
        lay = self.layout
        lay.operator_context = 'INVOKE_REGION_WIN'         # the tools run in the 3D view, not in the menu
        _draw_columns(lay, context, slot_columns(self.slot))


def _slot_menu(slot):
    name = f"VIEW3D_MT_nproto_pie_{slot[1]}"
    return type(name, (_SlotMenu, bpy.types.Menu), {"bl_label": slot[2], "slot": slot,
                                                      "__doc__": f"{slot[2]}: the pie's slot menu"})


SLOT_MENUS = {s[0]: _slot_menu(s) for s in SLOTS}


# --------------------------------------------------------------------------
# Repeat: the last NURBS tool
# --------------------------------------------------------------------------

def _table_ops():
    return {t[0] for t in tg.tools()} | set(tp.EXTRA)


def last_tool(context):
    """(op id, button text, icon) of the last tool run from the tool table, or None.
    The text names the table's entry when its properties match the run
    (Boolean Difference: "Difference")."""
    ops = _table_ops()
    for rec in reversed(list(context.window_manager.operators)):
        op = rec.bl_idname.split("_OT_")
        if len(op) != 2:
            continue
        op = op[0].lower() + "." + op[1]
        if op not in ops:
            continue
        best = None
        for t in tg.tools():
            if t[0] != op:
                continue
            props = t[3] or {}
            if all(getattr(rec.properties, k, None) == v for k, v in props.items()):
                if best is None or len(props) > len(best[3] or {}):
                    best = t
        best = best or tp.EXTRA.get(op)
        text = (best[1] if best and best[1] else None) or rec.name
        return op, text, (best[2] if best else 'NONE'), (best[3] if best else None) or {}
    return None


# --------------------------------------------------------------------------
# the pie
# --------------------------------------------------------------------------

class VIEW3D_MT_nproto_pie(bpy.types.Menu):
    """The NURBS tools in eight slots: flick toward one to open its tools"""
    bl_label = "NURBS"

    def draw(self, context):
        lay = self.layout
        lay.operator_context = 'INVOKE_REGION_WIN'
        pie = lay.menu_pie()
        slots = {s[0]: s for s in SLOTS}
        for d in ORDER:
            if d == "S":
                pie.operator("wm.call_menu", text="For the Selection", icon='RESTRICT_SELECT_OFF').name = tp.MENU
            elif d == "SW":
                last = last_tool(context)
                if last is None:
                    box = pie.box()
                    box.label(text="Repeat: nothing yet", icon='RECOVER_LAST')
                else:
                    op, text, _icon, props = last
                    ptr = pie.operator(op, text=f"Repeat: {text}", icon='RECOVER_LAST')
                    for k, v in props.items():                 # the table's own properties (Difference);
                        setattr(ptr, k, v)                     # the rest: Blender's last-used settings
            else:
                s = slots[d]
                pie.operator("wm.call_menu", text=s[2], icon=s[3]).name = SLOT_MENUS[d].__name__


classes = (VIEW3D_MT_nproto_pie,) + tuple(SLOT_MENUS[s[0]] for s in SLOTS)
_keymaps = []


def register():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        km = kc.keymaps.new(name="Object Mode", space_type='EMPTY')
        kmi = km.keymap_items.new("wm.call_menu_pie", 'F', 'PRESS', shift=True)
        kmi.properties.name = PIE
        _keymaps.append((km, kmi))


def unregister():
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()
