from dataclasses import dataclass, field
import slangpy as spy


@dataclass
class RenderSettings:
    max_bounces: int = 5
    accumulate: bool = True
    sky_color: list[float] = field(default_factory=lambda: [0.6, 0.7, 0.9])

    def to_slang_dict(self) -> dict:
        return {
            "maxBounces": int(self.max_bounces),
            "accumulate": 1 if self.accumulate else 0,
            "skyColor": spy.float3(*self.sky_color),
        }
