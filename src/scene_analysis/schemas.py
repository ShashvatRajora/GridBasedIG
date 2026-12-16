from dataclasses import dataclass, asdict
from typing import List


@dataclass
class SceneObject:
    object_id: str
    label: str
    confidence: float
    bbox: List[float]
    mask_file: str
    mask_pixels: int

    def to_dict(self):
        return asdict(self)