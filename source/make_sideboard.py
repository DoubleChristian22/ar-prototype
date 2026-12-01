"""
Mid-century oak sideboard -> model.glb (+ optional preview renders)

Generated with Claude (Anthropic) as a "general AI assistant" route for
XR I Exercise 05. Everything (geometry, wood texture, door animation) is
built procedurally here, so there are no third-party assets or licences.

Units: 1 Blender unit = 1 m (glTF uses metres too).
Size:  1.22 m wide x 0.785 m high x 0.48 m deep (incl. top overhang).

Run (Windows):
  "C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe" -b -P make_sideboard.py -- <out_dir> [--render]
"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = os.path.abspath(argv[0]) if argv else os.getcwd()
DO_RENDER = "--render" in argv
RENDER_DIR = os.path.join(OUT_DIR, "..", "screenshots", "blender-renders") if DO_RENDER else None
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_start = 1
scene.frame_end = 37
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1.0

# --------------------------------------------------------------------------
# Procedural oak texture (tileable, 1024 px, grain runs along U)
# --------------------------------------------------------------------------
def value_noise(h, w, gh, gw, rng):
    g = rng.random((gh + 1, gw + 1))
    g[:, -1] = g[:, 0]          # wrap -> tileable
    g[-1, :] = g[0, :]
    ys = np.linspace(0, gh, h, endpoint=False)
    xs = np.linspace(0, gw, w, endpoint=False)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    fy = ys - y0; fx = xs - x0
    fy = (fy * fy * (3 - 2 * fy))[:, None]
    fx = (fx * fx * (3 - 2 * fx))[None, :]
    a = g[y0][:, x0]; b = g[y0][:, x0 + 1]
    c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

def make_oak(path, size=1024, seed=7):
    rng = np.random.default_rng(seed)
    H = W = size
    y = (np.arange(H) / H)[:, None] * np.ones((1, W))
    warp = value_noise(H, W, 6, 2, rng) * 0.035 + value_noise(H, W, 24, 4, rng) * 0.008
    t = y + warp
    rings = np.sin(t * 2 * np.pi * 34) * 0.5 + 0.5
    rings = rings ** 3                                   # thin darker late-wood lines
    fine = value_noise(H, W, 320, 6, rng)                # long fibres along U
    blotch = value_noise(H, W, 5, 3, rng)
    pores = (value_noise(H, W, 640, 40, rng) > 0.80) * 0.35
    m = np.clip(rings * 0.45 + fine * 0.38 + blotch * 0.12 + pores * 0.4, 0, 1)
    light = np.array([0.80, 0.67, 0.50])                 # sRGB
    dark = np.array([0.60, 0.46, 0.31])
    rgb = light[None, None, :] * (1 - m[..., None]) + dark[None, None, :] * m[..., None]
    rgba = np.concatenate([rgb, np.ones((H, W, 1))], axis=2).astype(np.float32)
    img = bpy.data.images.new("oak_tmp", W, H, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = 'JPEG'
    img.save()
    bpy.data.images.remove(img)
    return bpy.data.images.load(path)

tex_dir = os.path.join(OUT_DIR, "source")
os.makedirs(tex_dir, exist_ok=True)
oak_img = make_oak(os.path.join(tex_dir, "oak_texture.jpg"))

# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def wood_material(name, image, roughness=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    return m

def plain_material(name, rgba, metallic=0.0, roughness=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    m.diffuse_color = rgba
    return m

MAT_BODY = wood_material("Body", oak_img, 0.6)         # carcass, top, doors (colour variants)
MAT_INTERIOR = wood_material("Interior", oak_img, 0.6)  # shelf (stays oak in every finish)
MAT_LEGS = wood_material("Legs", oak_img, 0.6)          # legs (follow wood variants)
MAT_BRASS = plain_material("Brass", (0.80, 0.60, 0.28, 1.0), metallic=1.0, roughness=0.28)

# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def link(ob):
    scene.collection.objects.link(ob)
    return ob

def add_bevel(ob, width=0.0018):
    mod = ob.modifiers.new("Bevel", 'BEVEL')
    mod.width = width
    mod.segments = 2
    mod.limit_method = 'ANGLE'

def box(name, mn, mx, mat, origin=(0, 0, 0), bevel=0.0018):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    c = [(mn[i] + mx[i]) / 2 - origin[i] for i in range(3)]
    s = [mx[i] - mn[i] for i in range(3)]
    for v in bm.verts:
        v.co = Vector((v.co.x * s[0] + c[0], v.co.y * s[1] + c[1], v.co.z * s[2] + c[2]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me))
    ob.location = origin
    me.materials.append(mat)
    if bevel:
        add_bevel(ob, bevel)
    return ob

def world_box_uv(ob, vertical_grain=False, scale=1.0):
    """Box-project UVs in world space so the grain is continuous and to scale."""
    me = ob.data
    bm = bmesh.new(); bm.from_mesh(me)
    uv = bm.loops.layers.uv.verify()
    mw = ob.matrix_world
    rot = mw.to_3x3()
    h = sum(ord(ch) for ch in ob.name)
    off = ((h * 0.137) % 1.0, (h * 0.071) % 1.0)
    for f in bm.faces:
        n = (rot @ f.normal).normalized()
        ax = max(range(3), key=lambda i: abs(n[i]))
        for l in f.loops:
            p = mw @ l.vert.co
            if vertical_grain:
                u, v = {2: (p.x, p.y), 1: (p.z, p.x), 0: (p.z, p.y)}[ax]
            else:
                u, v = {2: (p.x, p.y), 1: (p.x, p.z), 0: (p.y, p.z)}[ax]
            l[uv].uv = (u * scale + off[0], v * scale + off[1])
    bm.to_mesh(me); bm.free()

# --------------------------------------------------------------------------
# Dimensions (front of the sideboard faces -Y in Blender = +Z in glTF)
# --------------------------------------------------------------------------
W2 = 0.60          # half carcass width
D0, D1 = -0.225, 0.225
Z0, Z1 = 0.20, 0.76   # carcass bottom / top
T = 0.02              # panel thickness

parts = []
parts.append(box("Bottom", (-W2, D0, Z0), (W2, D1, Z0 + T), MAT_BODY))
parts.append(box("SideL", (-W2, D0, Z0), (-W2 + T, D1, Z1), MAT_BODY))
parts.append(box("SideR", (W2 - T, D0, Z0), (W2, D1, Z1), MAT_BODY))
parts.append(box("Back", (-W2 + T, D1 - 0.012, Z0 + T), (W2 - T, D1, Z1), MAT_BODY))
parts.append(box("Shelf", (-W2 + T, D0 + 0.015, 0.47), (W2 - T, D1 - 0.012, 0.488), MAT_INTERIOR))
parts.append(box("Top", (-0.61, -0.247, Z1), (0.61, 0.235, 0.785), MAT_BODY, bevel=0.004))

# Doors (overlay), origin at the hinge (back-outer edge) so they swing out
DOOR_Y0, DOOR_Y1 = -0.245, -0.225
DZ0, DZ1 = 0.205, 0.755
doorL = box("DoorL", (-0.598, DOOR_Y0, DZ0), (-0.0025, DOOR_Y1, DZ1), MAT_BODY,
            origin=(-W2, DOOR_Y1, DZ0))
doorR = box("DoorR", (0.0025, DOOR_Y0, DZ0), (0.598, DOOR_Y1, DZ1), MAT_BODY,
            origin=(W2, DOOR_Y1, DZ0))

# Tapered, splayed legs
def leg(name, sx, sy, height=0.215, top=0.046, bottom=0.026, splay_deg=6.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        w = top if v.co.z > 0 else bottom
        v.co = Vector((v.co.x * w, v.co.y * w, (v.co.z - 0.5) * height))  # top at z=0
    a = math.radians(splay_deg)
    R = Matrix.Rotation(-a * sx, 3, 'Y') @ Matrix.Rotation(a * sy, 3, 'X')
    for v in bm.verts:
        v.co = R @ v.co
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = link(bpy.data.objects.new(name, me))
    min_z = min(v.co.z for v in me.vertices)
    ob.location = (sx * 0.53, sy * 0.165, -min_z)     # lowest corner on the floor
    me.materials.append(MAT_LEGS)
    add_bevel(ob, 0.0015)
    return ob

legs = [leg(f"Leg{i}", sx, sy) for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)])]

# Brass mushroom knobs, parented to the doors
def knob(name, x, door):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=14, radius=0.017)
    for v in bm.verts:
        v.co.y *= 0.55
        v.co.y -= 0.028
    bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.007, radius2=0.009,
                          depth=0.026, matrix=Matrix.Translation((0, -0.013, 0)) @ Matrix.Rotation(math.radians(90), 4, 'X'))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = link(bpy.data.objects.new(name, me))
    me.materials.append(MAT_BRASS)
    ob.location = (x, DOOR_Y0, 0.50)
    ob.parent = door
    ob.matrix_parent_inverse = door.matrix_world.inverted()
    return ob

bpy.context.view_layer.update()
knobs = [knob("KnobL", -0.06, doorL), knob("KnobR", 0.06, doorR)]

# UVs (computed at rest pose, doors closed)
bpy.context.view_layer.update()
for ob in parts + [doorL, doorR]:
    world_box_uv(ob)
for ob in legs:
    world_box_uv(ob, vertical_grain=True, scale=1.4)

# --------------------------------------------------------------------------
# Door animation: closed (frame 1) -> open 100 deg (frame 37), merged into one glTF clip
# --------------------------------------------------------------------------
for door, sign in ((doorL, -1), (doorR, 1)):
    door.rotation_mode = 'XYZ'
    door.rotation_euler = (0, 0, 0)
    door.keyframe_insert("rotation_euler", index=2, frame=1)
    door.rotation_euler = (0, 0, math.radians(100) * sign)
    door.keyframe_insert("rotation_euler", index=2, frame=37)
    door.animation_data.action.name = "DoorsOpen_" + door.name
    door.rotation_euler = (0, 0, 0)
scene.frame_set(1)

# --------------------------------------------------------------------------
# Report true size
# --------------------------------------------------------------------------
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for ob in scene.objects:
    if ob.type != 'MESH':
        continue
    oe = ob.evaluated_get(dg)
    pts += [oe.matrix_world @ Vector(c) for c in oe.bound_box]
mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
size = mx - mn
print(f"SIZE  width {size.x:.3f} m  depth {size.y:.3f} m  height {size.z:.3f} m  (min z {mn.z:.4f})")

# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
glb = os.path.join(OUT_DIR, "model.glb")
bpy.ops.export_scene.gltf(
    filepath=glb,
    export_format='GLB',
    export_apply=True,
    export_animations=True,
    export_animation_mode='ACTIVE_ACTIONS',
    export_yup=True,
    export_cameras=False,
    export_lights=False,
)
print(f"EXPORTED {glb}  {os.path.getsize(glb)/1024:.0f} KB")

# --------------------------------------------------------------------------
# Optional preview renders (not part of the glb)
# --------------------------------------------------------------------------
if DO_RENDER:
    os.makedirs(RENDER_DIR, exist_ok=True)
    scene.render.engine = 'CYCLES'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for dev_type in ('OPTIX', 'CUDA'):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                if any(d.type == dev_type for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = True
                    scene.cycles.device = 'GPU'
                    break
            except Exception:
                pass
    except Exception:
        pass
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 900
    try:
        scene.view_settings.view_transform = 'Khronos PBR Neutral'
    except Exception:
        scene.view_settings.view_transform = 'Standard'

    # floor + soft light
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.data.materials.append(plain_material("Floor", (0.82, 0.80, 0.77, 1), roughness=0.9))
    world = bpy.data.worlds.new("World"); scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.9, 0.92, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    bpy.ops.object.light_add(type='AREA', location=(-1.5, -2.0, 2.4))
    key = bpy.context.active_object
    key.data.energy = 450; key.data.size = 2.5
    key.rotation_euler = (math.radians(50), 0, math.radians(-35))
    bpy.ops.object.light_add(type='AREA', location=(2.2, -1.0, 1.6))
    fill = bpy.context.active_object
    fill.data.energy = 150; fill.data.size = 2.0
    fill.rotation_euler = (math.radians(60), 0, math.radians(65))

    cam_data = bpy.data.cameras.new("Cam"); cam_data.lens = 45
    cam = link(bpy.data.objects.new("Cam", cam_data)); scene.camera = cam

    def shoot(name, loc, target=(0, 0, 0.42), frame=1):
        scene.frame_set(frame)
        cam.location = loc
        d = Vector(target) - Vector(loc)
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(RENDER_DIR, name)
        bpy.ops.render.render(write_still=True)
        print("RENDERED", scene.render.filepath)

    shoot("01_front_closed.png", (-1.35, -2.35, 1.15))
    shoot("02_doors_open.png", (0.35, -2.7, 1.25), frame=37)
    shoot("03_side_back.png", (2.2, 1.6, 1.3))
    shoot("04_low_underside.png", (-1.6, -1.6, 0.12), target=(0, 0, 0.3))
