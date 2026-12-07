import math
import numpy as np
import slangpy as spy
from pyglm import glm


class Camera:
    def __init__(
        self,
        vertical_fov: float,
        near_clip: float,
        far_clip: float,
        window: spy.Window | None = None,
    ):
        self._projection: glm.mat4 = glm.mat4(1.0)
        self._view: glm.mat4 = glm.mat4(1.0)
        self._inverse_projection: glm.mat4 = glm.mat4(1.0)
        self._inverse_view: glm.mat4 = glm.mat4(1.0)

        self._vertical_fov: float = vertical_fov
        self._near_clip: float = near_clip
        self._far_clip: float = far_clip

        self._position: glm.vec3 = glm.vec3(0.0, 0.0, 6.0)
        self._yaw: float = -90.0
        self._pitch: float = 0.0
        self._forward_direction: glm.vec3 = glm.vec3(0.0, 0.0, -1.0)

        self._ray_directions: np.ndarray = np.empty((0, 4), dtype=np.float32)

        self._window = window
        self._keys_down: set[spy.KeyCode] = set()
        self._right_mouse_down: bool = False
        self._ignore_next_delta: bool = True
        self._mouse_position: glm.vec2 = glm.vec2(0.0, 0.0)
        self._last_mouse_position: glm.vec2 = glm.vec2(0.0, 0.0)

        self._viewport_width: int = 0
        self._viewport_height: int = 0

        self._update_forward_direction()
        self._recalculate_view()

    def _update_forward_direction(self) -> None:
        yaw_rad = math.radians(self._yaw)
        pitch_rad = math.radians(self._pitch)

        fx = math.cos(yaw_rad) * math.cos(pitch_rad)
        fy = math.sin(pitch_rad)
        fz = math.sin(yaw_rad) * math.cos(pitch_rad)
        self._forward_direction = glm.normalize(glm.vec3(fx, fy, fz))

    def on_keyboard_event(self, event: spy.KeyboardEvent) -> None:
        if event.is_key_press():
            self._keys_down.add(event.key)
        elif event.is_key_release():
            self._keys_down.discard(event.key)

    def on_mouse_event(self, event: spy.MouseEvent) -> None:
        if event.is_move():
            self._mouse_position = glm.vec2(event.pos.x, event.pos.y)
            if self._ignore_next_delta:
                self._last_mouse_position = glm.vec2(self._mouse_position)
                self._ignore_next_delta = False
        elif event.is_button_down() and event.button == spy.MouseButton.right:
            self._right_mouse_down = True
            self._ignore_next_delta = True
            if self._window is not None:
                self._window.cursor_mode = spy.CursorMode.disabled
        elif event.is_button_up() and event.button == spy.MouseButton.right:
            self._right_mouse_down = False
            self._ignore_next_delta = True
            if self._window is not None:
                self._window.cursor_mode = spy.CursorMode.normal

    def on_update(self, ts: float) -> bool:
        if not self._right_mouse_down:
            return False

        if self._ignore_next_delta:
            delta = glm.vec2(0.0, 0.0)
        else:
            delta = self._mouse_position - self._last_mouse_position
            self._last_mouse_position = glm.vec2(self._mouse_position)

        moved = False

        # 1. Rotation
        if delta.x != 0.0 or delta.y != 0.0:
            sensitivity = self.get_rotation_speed()
            self._yaw += delta.x * sensitivity
            self._pitch -= delta.y * sensitivity

            self._pitch = max(-89.0, min(89.0, self._pitch))
            self._update_forward_direction()
            moved = True

        # 2. Movement
        world_up = glm.vec3(0.0, 1.0, 0.0)
        right_direction = glm.normalize(glm.cross(self._forward_direction, world_up))
        speed = 5.0

        if spy.KeyCode.w in self._keys_down:
            self._position += self._forward_direction * speed * ts
            moved = True
        elif spy.KeyCode.s in self._keys_down:
            self._position -= self._forward_direction * speed * ts
            moved = True

        if spy.KeyCode.a in self._keys_down:
            self._position -= right_direction * speed * ts
            moved = True
        elif spy.KeyCode.d in self._keys_down:
            self._position += right_direction * speed * ts
            moved = True

        if spy.KeyCode.q in self._keys_down:
            self._position -= world_up * speed * ts
            moved = True
        elif spy.KeyCode.e in self._keys_down:
            self._position += world_up * speed * ts
            moved = True

        if moved:
            self._recalculate_view()

        return moved

    def on_resize(self, width: int, height: int) -> None:
        if width == self._viewport_width and height == self._viewport_height:
            return
        self._viewport_width = width
        self._viewport_height = height
        self._recalculate_projection()

    def get_projection(self) -> glm.mat4:
        return self._projection

    def get_inverse_projection(self) -> glm.mat4:
        return self._inverse_projection

    def get_view(self) -> glm.mat4:
        return self._view

    def get_inverse_view(self) -> glm.mat4:
        return self._inverse_view

    def get_position(self) -> glm.vec3:
        return self._position

    def get_direction(self) -> glm.vec3:
        return self._forward_direction

    def get_ray_directions(self) -> np.ndarray:
        return self._ray_directions

    def get_rotation_speed(self) -> float:
        return 0.15

    def _recalculate_projection(self) -> None:
        if self._viewport_width == 0 or self._viewport_height == 0:
            return
        self._projection = glm.perspectiveFov(
            glm.radians(self._vertical_fov),
            float(self._viewport_width),
            float(self._viewport_height),
            self._near_clip,
            self._far_clip,
        )
        self._inverse_projection = glm.inverse(self._projection)

    def _recalculate_view(self) -> None:
        self._view = glm.lookAt(
            self._position,
            self._position + self._forward_direction,
            glm.vec3(0.0, 1.0, 0.0),
        )
        self._inverse_view = glm.inverse(self._view)
