from dataclasses import dataclass, field
import numpy as np
import slangpy as spy

MATERIAL_DTYPE = np.dtype([
    ("albedo", np.float32, (3,)),
    ("roughness", np.float32),
    ("emissionColor", np.float32, (3,)),
    ("emissionPower", np.float32),
    ("metallic", np.float32),
    ("transmission", np.float32),
    ("ior", np.float32),
    ("_pad", np.float32),  # Total = 48 bytes (3 x float4)
])

SPHERE_DTYPE = np.dtype([
    ("position", np.float32, (3,)),
    ("radius", np.float32),
    ("materialIndex", np.uint32),
    ("_pad", np.uint32, (3,)),  # Total = 32 bytes (2 x float4)
])


@dataclass
class Material:
    albedo: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    roughness: float = 0.0
    metallic: float = 0.0
    emission_color: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    emission_power: float = 0.0
    transmission: float = 0.0  # 0.0 = solid, 1.0 = glass
    ior: float = 1.5           # 1.5 = standard glass


@dataclass
class Sphere:
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 0.5
    material_index: int = 0


@dataclass
class Scene:
    spheres: list[Sphere] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)

    def spheres_to_numpy(self) -> np.ndarray:
        count = max(1, len(self.spheres))
        arr = np.zeros(count, dtype=SPHERE_DTYPE)
        max_mat_idx = max(0, len(self.materials) - 1)
        for i, s in enumerate(self.spheres):
            arr[i]["position"] = s.position
            arr[i]["radius"] = s.radius
            arr[i]["materialIndex"] = min(max(0, s.material_index), max_mat_idx)
        return np.ascontiguousarray(arr)

    def materials_to_numpy(self) -> np.ndarray:
        count = max(1, len(self.materials))
        arr = np.zeros(count, dtype=MATERIAL_DTYPE)
        for i, m in enumerate(self.materials):
            arr[i]["albedo"] = m.albedo
            arr[i]["roughness"] = m.roughness
            arr[i]["emissionColor"] = m.emission_color
            arr[i]["emissionPower"] = m.emission_power
            arr[i]["metallic"] = m.metallic
            arr[i]["transmission"] = m.transmission
            arr[i]["ior"] = m.ior
        return np.ascontiguousarray(arr)

    def _create_or_update(self, device: spy.Device, buffer: spy.Buffer | None, data: np.ndarray, stride: int) -> spy.Buffer:
        raw = data.view(np.uint8)
        if buffer is None or buffer.size != raw.nbytes:
            return device.create_buffer(
                element_count=len(data),
                struct_size=stride,
                usage=spy.BufferUsage.shader_resource,
                data=raw,
            )
        buffer.copy_from_numpy(raw)
        return buffer

    def sync_buffers(
        self,
        device: spy.Device,
        sphere_buffer: spy.Buffer | None = None,
        material_buffer: spy.Buffer | None = None,
    ) -> tuple[spy.Buffer, spy.Buffer]:
        sphere_buffer = self._create_or_update(
            device, sphere_buffer, self.spheres_to_numpy(), SPHERE_DTYPE.itemsize
        )
        material_buffer = self._create_or_update(
            device, material_buffer, self.materials_to_numpy(), MATERIAL_DTYPE.itemsize
        )
        return sphere_buffer, material_buffer
