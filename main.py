from dataclasses import dataclass
import time
from PIL import Image
import numpy as np
import slangpy as spy
from scene import Scene, Sphere, Material
from camera import Camera
from settings import RenderSettings
import shutil
import subprocess
from datetime import datetime

def choose_save_path() -> str | None:
    default_name = f"render_{frame_index}spp.png"

    if shutil.which("kdialog"):
        res = subprocess.run(
            ["kdialog", "--getsavefilename", default_name, "*.png | PNG Image"],
            capture_output=True,
            text=True,
        )
        return res.stdout.strip() or None

    if shutil.which("zenity"):
        res = subprocess.run(
            [
                "zenity",
                "--file-selection",
                "--save",
                "--confirm-overwrite",
                f"--filename={default_name}",
                "--file-filter=PNG Image | *.png",
            ],
            capture_output=True,
            text=True,
        )
        return res.stdout.strip() or None

    # Fallback if no system dialog binary is installed
    return f"render_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{frame_index}spp.png"


def save_render_to_png(tex: spy.Texture, path: str) -> None:
    data = tex.to_numpy()

    rgb = np.clip(data[..., :3], 0.0, 1.0)
    srgb = np.power(rgb, 1.0 / 2.2)

    img_u8 = (srgb * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(img_u8, mode="RGB").save(path)
    print(f"Saved render ({frame_index} samples) to: {path}")


render_settings = RenderSettings(max_bounces=5, accumulate=True)

WIDTH = 1280
HEIGHT = 720

device = spy.create_device(include_paths=["."])
window = spy.Window(width=WIDTH, height=HEIGHT, title="RayTracing Sandbox", resizable=True)
surface = device.create_surface(window)
surface.configure(width=WIDTH, height=HEIGHT)
frame_index = 1

ui_ctx = spy.ui.Context(device)

module = device.load_module("raytrace.slang")
program = device.link_program([module], [module.entry_point("computeMain")])
kernel = device.create_compute_kernel(program)

camera = Camera(vertical_fov=45.0, near_clip=0.1, far_clip=100.0, window=window)
camera.on_resize(WIDTH, HEIGHT)

def on_keyboard_event(e: spy.KeyboardEvent):
    if not ui_ctx.handle_keyboard_event(e):
        camera.on_keyboard_event(e)


def on_mouse_event(e: spy.MouseEvent):
    if not ui_ctx.handle_mouse_event(e):
        camera.on_mouse_event(e)


window.on_keyboard_event = on_keyboard_event
window.on_mouse_event = on_mouse_event

scene = Scene(
    materials=[
        Material(albedo=[1.0, 0.0, 1.0], roughness=0.0),
        Material(albedo=[0.2, 0.3, 1.0], roughness=0.1),
        Material(albedo=[0.8, 0.5, 0.2], roughness=0.1, emission_color=[0.8, 0.5, 0.2], emission_power=2.0),
    ],
    spheres=[
        Sphere(position=[0.0, 0.0, 0.0], radius=1.0, material_index=0),
        Sphere(position=[0.0, -101.0, 0.0], radius=100.0, material_index=1),
        Sphere(position=[2.0, 0.0, 0.0], radius=1.0, material_index=2),
    ],
)
sphere_buffer, material_buffer = scene.sync_buffers(device)
scene_dirty = False

panel = spy.ui.Window(ui_ctx.screen, "Scene", position=spy.float2(15, 15), size=spy.float2(320, 480))
fps_text = spy.ui.Text(panel, "FPS: 0.0")

save_requested = False

def rebuild_scene_ui():
    global scene_dirty, fps_text
    panel.remove_all_children()
    fps_text = spy.ui.Text(panel, "FPS: 0.0")

    def on_save_png():
        global save_requested
        save_requested = True

    spy.ui.Button(panel, "Save as PNG", callback=on_save_png)

    def on_add_sphere():
        global scene_dirty
        scene.spheres.append(Sphere(position=[0.0, 1.0, 0.0], radius=0.5, material_index=0))
        scene_dirty = True
        rebuild_scene_ui()

    def on_add_material():
        global scene_dirty
        scene.materials.append(Material(albedo=[1.0, 1.0, 1.0], roughness=0.5, metallic=0.0))
        scene_dirty = True
        rebuild_scene_ui()

    spy.ui.Button(panel, "Add Sphere", callback=on_add_sphere)
    spy.ui.Button(panel, "Add Material", callback=on_add_material)

    # --- Spheres ---
    for idx, sphere in enumerate(scene.spheres):
        spy.ui.Text(panel, f"--- Sphere {idx} ---")

        def make_pos_cb(s: Sphere):
            def cb(val: spy.float3):
                global scene_dirty
                s.position = [val.x, val.y, val.z]
                scene_dirty = True
            return cb

        def make_rad_cb(s: Sphere):
            def cb(val: float):
                global scene_dirty
                s.radius = val
                scene_dirty = True
            return cb

        def make_mat_idx_cb(s: Sphere):
            def cb(val: int):
                global scene_dirty
                s.material_index = max(0, min(val, len(scene.materials) - 1))
                scene_dirty = True
            return cb

        spy.ui.DragFloat3(panel, f"Position##s{idx}", value=spy.float3(*sphere.position), callback=make_pos_cb(sphere), speed=0.05)
        spy.ui.DragFloat(panel, f"Radius##s{idx}", value=sphere.radius, callback=make_rad_cb(sphere), speed=0.02, min=0.01, max=500.0)
        spy.ui.DragInt(panel, f"Material Index##s{idx}", value=sphere.material_index, callback=make_mat_idx_cb(sphere), min=0, max=max(0, len(scene.materials) - 1))

    # --- Materials ---
    for idx, mat in enumerate(scene.materials):
        spy.ui.Text(panel, f"--- Material {idx} ---")

        def make_col_cb(m: Material):
            def cb(val: spy.float3):
                global scene_dirty
                m.albedo = [val.x, val.y, val.z]
                scene_dirty = True
            return cb

        def make_rough_cb(m: Material):
            def cb(val: float):
                global scene_dirty
                m.roughness = val
                scene_dirty = True
            return cb

        def make_metal_cb(m: Material):
            def cb(val: float):
                global scene_dirty
                m.metallic = val
                scene_dirty = True
            return cb

        def make_emit_col_cb(m: Material):
            def cb(val: spy.float3):
                global scene_dirty
                m.emission_color = [val.x, val.y, val.z]
                scene_dirty = True
            return cb

        def make_emit_pow_cb(m: Material):
            def cb(val: float):
                global scene_dirty
                m.emission_power = val
                scene_dirty = True
            return cb

        def make_trans_cb(m: Material):
            def cb(val: float):
                global scene_dirty
                m.transmission = val
                scene_dirty = True
            return cb

        def make_ior_cb(m: Material):
            def cb(val: float):
                global scene_dirty
                m.ior = val
                scene_dirty = True
            return cb

        spy.ui.SliderFloat(panel, f"Transmission##m{idx}", value=mat.transmission, callback=make_trans_cb(mat), min=0.0, max=1.0)
        spy.ui.DragFloat(panel, f"IOR##m{idx}", value=mat.ior, callback=make_ior_cb(mat), speed=0.01, min=1.0, max=2.5)
        spy.ui.SliderFloat3(panel, f"Emission Color##m{idx}", value=spy.float3(*mat.emission_color), callback=make_emit_col_cb(mat), min=0.0, max=1.0)
        spy.ui.DragFloat(panel, f"Emission Power##m{idx}", value=mat.emission_power, callback=make_emit_pow_cb(mat), speed=0.1, min=0.0, max=100.0)
        spy.ui.SliderFloat3(panel, f"Albedo##m{idx}", value=spy.float3(*mat.albedo), callback=make_col_cb(mat), min=0.0, max=1.0)
        spy.ui.SliderFloat(panel, f"Roughness##m{idx}", value=mat.roughness, callback=make_rough_cb(mat), min=0.0, max=1.0)
        spy.ui.SliderFloat(panel, f"Metallic##m{idx}", value=mat.metallic, callback=make_metal_cb(mat), min=0.0, max=1.0)

    spy.ui.Text(panel, "--- Render Settings ---")

    def on_bounces_cb(val: int):
        global scene_dirty
        render_settings.max_bounces = max(1, min(32, val))
        scene_dirty = True

    def on_accumulate_cb(val: bool):
        global scene_dirty
        render_settings.accumulate = val
        scene_dirty = True

    def on_sky_cb(val: spy.float3):
        global scene_dirty
        render_settings.sky_color = [val.x, val.y, val.z]
        scene_dirty = True

    def on_reset_accum():
        global frame_index
        frame_index = 1

    spy.ui.DragInt(panel, "Max Bounces", value=render_settings.max_bounces, callback=on_bounces_cb, min=1, max=32)
    spy.ui.CheckBox(panel, "Accumulate", value=render_settings.accumulate, callback=on_accumulate_cb)
    spy.ui.SliderFloat3(panel, "Sky Color", value=spy.float3(*render_settings.sky_color), callback=on_sky_cb, min=0.0, max=1.0)
    spy.ui.Button(panel, "Reset Accumulation", callback=on_reset_accum)


rebuild_scene_ui()


def on_resize(w: int, h: int):
    if w > 0 and h > 0:
        surface.configure(width=w, height=h)
        camera.on_resize(w, h)


window.on_resize = on_resize

render_tex = None
accumulation_tex = None
last_time = time.perf_counter()

while not window.should_close():
    window.process_events()

    now = time.perf_counter()
    ts = now - last_time
    last_time = now

    moved = camera.on_update(ts)

    tex = surface.acquire_next_image()
    if tex is None:
        continue

    w, h = tex.width, tex.height
    resized = render_tex is None or render_tex.width != w or render_tex.height != h
    if resized:
        render_tex = device.create_texture(
            width=w,
            height=h,
            format=spy.Format.rgba32_float,
            usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
        )
        accumulation_tex = device.create_texture(
            width=w,
            height=h,
            format=spy.Format.rgba32_float,
            usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
        )

    frame_time_ms = ts * 1000.0
    fps = 1.0 / max(ts, 1e-6)
    fps_text.text = f"Last render: {frame_time_ms:.2f} ms ({fps:.1f} FPS) | Samples: {frame_index}"
    ui_ctx.begin_frame(w, h)

    if scene_dirty:
        sphere_buffer, material_buffer = scene.sync_buffers(device, sphere_buffer, material_buffer)

    if moved or scene_dirty or resized:
        frame_index = 1
        scene_dirty = False

    pos = camera.get_position()
    inv_proj = np.ascontiguousarray(np.array(camera.get_inverse_projection(), dtype=np.float32))
    inv_view = np.ascontiguousarray(np.array(camera.get_inverse_view(), dtype=np.float32))

    cmd = device.create_command_encoder()
    kernel.dispatch(
        thread_count=[w, h, 1],
        vars={
            "outputTexture": render_tex,
            "accumulationTexture": accumulation_tex,
            "inverseProjection": inv_proj,
            "inverseView": inv_view,
            "rayOrigin": spy.float3(pos.x, pos.y, pos.z),
            "settings": render_settings.to_slang_dict(),
            "scene": {
                "spheres": sphere_buffer,
                "materials": material_buffer,
                "sphereCount": len(scene.spheres),
                "materialCount": len(scene.materials),
            },
            "seed": np.uint32(np.random.randint(0, 2**32 - 1)),
            "frameIndex": frame_index,
        },
        command_encoder=cmd,
    )

    frame_index += 1

    cmd.blit(tex, render_tex)
    ui_ctx.end_frame(tex, cmd)
    device.submit_command_buffer(cmd.finish())
    surface.present()

    if save_requested:
        save_requested = False
        save_path = choose_save_path()
        if save_path:
            if not save_path.lower().endswith(".png"):
                save_path += ".png"
            save_render_to_png(render_tex, save_path)
        # Reset last_time so the time spent in the file dialog doesn't cause a huge camera dt spike
        last_time = time.perf_counter()
