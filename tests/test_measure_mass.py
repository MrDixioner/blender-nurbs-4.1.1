"""Mass, inertia, a measurement as a value:  blender -b --factory-startup --python tests/test_measure_mass.py"""
import math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import measurefield as mf, measureinfo as mi, measurepin as pn, store, subsel
from blender_nurbs.drawtools import parse_length, parse_number

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

def only(*objs):
    for o in ctx.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[0] if objs else None
    ctx.view_layer.update()

def near(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))

def box_I(m, a, b, c):
    return np.array([m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12])

def info():
    mi._cache.clear()
    return mi.gather(ctx)

# --- a box: no material, no mass; Steel: its mass and inertia ------------------------------------
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1, height=0.5); B = ctx.active_object
only(B)
check("no material: no Mass row", mi.mass(ctx, info()) is None and not any(a == "Mass" for a, _ in mi.rows(ctx, info())))
B.nproto_material = "STEEL"
check("Steel: density 7850", B.nproto_density == 7850.0)
m = mi.mass(ctx, info())
check("mass 7850 kg (1 m³)", near(m["mass"], 7850.0), m["mass"])
check("inertia at the centre of mass: m(b²+c²)/12 ...", np.allclose(np.diag(m["inertia"]), box_I(7850, 2, 1, 0.5), rtol=1e-6),
      np.diag(m["inertia"]))
R = dict(mi.rows(ctx, info()))
check("the readout: Mass 7850 kg · Steel", R.get("Mass") == "7850 kg  ·  Steel", R.get("Mass"))
check("the view readout has no inertia, the panel does", "Inertia" not in R and "Inertia" in dict(mi.rows(ctx, info(), detail=True)))

B.rotation_euler = (0, 0, math.radians(30)); ctx.view_layer.update()
m = mi.mass(ctx, info())
I0 = box_I(7850, 2, 1, 0.5)
c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
check("turned 30°: Ixx = Ix c² + Iy s², a product appears", near(m["inertia"][0, 0], I0[0] * c * c + I0[1] * s * s)
      and abs(m["inertia"][0, 1]) > 1.0, m["inertia"])
check("turned: the principal moments stay", np.allclose(np.linalg.eigvalsh(m["inertia"]), np.sort(I0), rtol=1e-6))
B.rotation_euler = (0, 0, 0); B.scale = (2, 2, 2); ctx.view_layer.update()
m = mi.mass(ctx, info())
check("scaled x2: mass x8, inertia x32", near(m["mass"], 8 * 7850) and np.allclose(np.diag(m["inertia"]), 32 * I0, rtol=1e-6))
B.scale = (1, 1, 2); ctx.view_layer.update()
m = mi.mass(ctx, info())
check("scaled x2 along its height (a moved copy): 2x1x1", near(m["mass"], 2 * 7850)
      and np.allclose(np.diag(m["inertia"]), box_I(2 * 7850, 2, 1, 1), rtol=1e-6), np.diag(m["inertia"]))
B.scale = (1, 1, 1); ctx.view_layer.update()

# --- density typed: custom; 0: no material ----------------------------------------------------------
B.nproto_density = 1000.0
check("a typed density: Custom", B.nproto_material == "CUSTOM")
check("custom: Mass 1000 kg · custom density", dict(mi.rows(ctx, info())).get("Mass") == "1000 kg  ·  custom density")
B.nproto_density = 0.0
check("density 0: No Material", B.nproto_material == "NONE" and mi.mass(ctx, info()) is None)

# --- two solids: total mass, the centre of mass, the parallel axis theorem ---------------------------
B.nproto_material = "ALUMINIUM"
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1, height=0.5); B2 = ctx.active_object
B2.location = (0, 0, 3); ctx.view_layer.update()
only(B, B2)
R = dict(mi.rows(ctx, info()))
check("one without a material: said so", R.get("Mass") == "2700 kg  ·  1 solid without a material", R.get("Mass"))
B2.nproto_material = "STEEL"
m = mi.mass(ctx, info())
ma, ms = 2700.0, 7850.0
z = ms * 3 / (ma + ms)
Ixx = box_I(ma, 2, 1, .5)[0] + box_I(ms, 2, 1, .5)[0] + ma * z * z + ms * (3 - z) ** 2
check("two materials: the centre of mass towards the steel", np.allclose(m["com"], [0, 0, z], atol=1e-9), m["com"])
check("Ixx about it by the parallel axis theorem", near(m["inertia"][0, 0], Ixx), (m["inertia"][0, 0], Ixx))
check("the panel adds the centre of mass when it is off the centroid",
      "Centre of mass" in dict(mi.rows(ctx, info(), detail=True)))
txt = mi.text(ctx, info())
check("Copy: inertia, principal, products", all(k in txt for k in ("Inertia:", "Principal:", "Products (∫xy dm):")), txt)

# --- units: a part in mm; adaptive grams; kg·mm² -----------------------------------------------------
us = ctx.scene.unit_settings
us.scale_length, us.length_unit = 0.001, 'MILLIMETERS'
bpy.ops.nproto.add_primitive(kind="BOX", width=100, depth=50, height=20); P = ctx.active_object
P.location = (500, 0, 0); P.nproto_material = "ALUMINIUM"; only(P)
m = mi.mass(ctx, info())
check("100x50x20 mm aluminium: 0.27 kg (Blender's Mass unit: kg)", near(m["mass"], 0.27)
      and dict(mi.rows(ctx, info())).get("Mass") == "0.27 kg  ·  Aluminium", dict(mi.rows(ctx, info())).get("Mass"))
Ix = box_I(0.27, 0.1, 0.05, 0.02)
row = dict(mi.rows(ctx, info(), detail=True))["Inertia"]
check("inertia in kg·mm²", row.startswith(f"Ixx {mi._num(Ix[0] * 1e6)} kg·mm²"), row)
us.mass_unit = 'ADAPTIVE'
check("Mass unit Adaptive: 270 g, g·mm²", dict(mi.rows(ctx, info())).get("Mass", "").startswith("270 g")
      and dict(mi.rows(ctx, info(), detail=True))["Inertia"].startswith(f"Ixx {mi._num(Ix[0] * 1e9)} g·mm²"))
us.mass_unit = 'GRAMS'
check("Mass unit g: 270 g", dict(mi.rows(ctx, info())).get("Mass", "").startswith("270 g"))
us.mass_unit = 'KILOGRAMS'
us.scale_length, us.length_unit = 1.0, 'ADAPTIVE'
bpy.data.objects.remove(P)

# --- a pin's value: typed (=M1), in a field -----------------------------------------------------------
def fnear(o, q):
    fs = store.get_brep(o).faces()
    return min(range(len(fs)), key=lambda k: fs[k].closest_point(tuple(map(float, q)))[1])
top, bot = fnear(B, [0.3, 0.2, 0.25]), fnear(B, [0.3, 0.2, -0.25])
side = fnear(B, [0.3, -0.5, 0.0])
m1 = pn.add(ctx.scene, pn.element_ref(("F", B.name, top)), pn.element_ref(("F", B.name, bot))).label
m2 = pn.add(ctx.scene, pn.element_ref(("F", B.name, top)), pn.element_ref(("F", B.name, side))).label
def P_(l):
    return next(q for q in ctx.scene.nproto_pins if q.label == l)
check("pin values: faces 0.5 apart, 90° between top and side", near(mf.pin_value(P_(m1)), 0.5)
      and near(mf.pin_value(P_(m2), "ANGLE"), 90.0), (mf.pin_value(P_(m1)), mf.pin_value(P_(m2), "ANGLE")))
check("typed =M1: 0.5", near(parse_length(ctx, "=M1"), 0.5))
check("typed =m1/2, 2*M1, =M1+1: names not case sensitive", near(parse_length(ctx, "=m1/2"), 0.25)
      and near(parse_length(ctx, "2*M1"), 1.0) and near(parse_length(ctx, "=M1+1"), 1.5))
check("an angle field: =M2/3 is 30°", near(parse_number(ctx, "=M2/3"), 30.0))
try:
    parse_number(ctx, "=M1"); no_angle = False
except ValueError:
    no_angle = True
check("M1 has no angle: refused", no_angle)
us.scale_length, us.length_unit = 0.001, 'MILLIMETERS'
check("in mm: =M1+5 is the pin's 0.5 plus 5 mm", near(parse_length(ctx, "=M1+5"), 5.5, 1e-6), parse_length(ctx, "=M1+5"))
check("in mm: =M1+1cm, =M1 exact", near(parse_length(ctx, "=M1+1cm"), 10.5, 1e-6) and parse_length(ctx, "=M1") == mf.pin_value(P_(m1)))
us.system = 'IMPERIAL'; us.length_unit = 'INCHES'; us.scale_length = 0.0254
check("in inches: =M1*2+1 is 2 pins plus 1 inch", near(parse_length(ctx, "=M1*2+1"), 2.0, 1e-6), parse_length(ctx, "=M1*2+1"))
us.system, us.length_unit, us.scale_length = 'METRIC', 'MILLIMETERS', 0.001
check("plain 25 still 25 mm (in Blender units)", near(parse_length(ctx, "25"), 25.0, 1e-6))
us.scale_length, us.length_unit = 1.0, 'ADAPTIVE'

bpy.ops.nproto.add_primitive(kind="CIRCLE", radius=0.7); CI = ctx.active_object
CI.location = (0, -10, 0); ctx.view_layer.update()
c1 = pn.add(ctx.scene, pn.element_ref(("S", CI.name, "S0")), comb=True).label
d1 = pn.add(ctx.scene, pn.element_ref(("S", CI.name, "S0")), diameter=True).label
check("a comb pin: its R min; a Ø pin: the diameter", near(mf.pin_value(P_(c1)), 0.7, 1e-6)
      and near(mf.pin_value(P_(d1)), 1.4, 1e-6), (mf.pin_value(P_(c1)), mf.pin_value(P_(d1))))

prop = bpy.types.Object.bl_rna.properties["location"]
only(B)
ch = mf.choices(ctx, mf.field_kind(prop))
check("a length field's choices: the pins with a length (not M2: its faces meet)",
      [s for s, _, _ in ch][:2] == [m1, c1] and m2 not in [s for s, _, _ in ch], [t for _, t, _ in ch])
rot = bpy.types.Object.bl_rna.properties["rotation_euler"]
check("an angle field: only M2", [s for s, _, _ in mf.choices(ctx, mf.field_kind(rot))] == [m2])
mass_prop = bpy.types.RigidBodyObject.bl_rna.properties["mass"]
check("a mass field: the selection's mass", [s for s, _, _ in mf.choices(ctx, mf.field_kind(mass_prop))] == ["Selection mass"])
mf.set_field(ctx, CI, prop, 2, mf.pin_value(P_(m1)), "LENGTH")
check("set into location Z: 0.5", near(CI.location.z, 0.5) and near(CI.location.y, -10))
mf.set_field(ctx, CI, rot, 1, 90.0, "ANGLE")
check("an angle goes in as radians", near(CI.rotation_euler.y, math.pi / 2))

bpy.data.objects.remove(CI); ctx.view_layer.update()
check("the circle gone: its pins have no value", mf.pin_value(P_(c1)) is None and mf.pin_value(P_(d1)) is None)
try:
    parse_length(ctx, f"={d1}"); refused = False
except ValueError:
    refused = True
check("typing a stale pin's name: refused", refused)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
