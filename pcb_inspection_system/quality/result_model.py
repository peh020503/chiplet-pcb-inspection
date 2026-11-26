from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class QualityResult:
    source_path: Path
    mode: str
    judgement: str
    elapsed_sec: float
    rule_result_dir: Optional[Path] = None
    ai_result_dir: Optional[Path] = None
    rule_images: list = field(default_factory=list)
    ai_images: list = field(default_factory=list)
    ai_detections: list = field(default_factory=list)
    display_images: list = field(default_factory=list)
    summary: str = ""

    @property
    def is_ng(self):
        return self.judgement.upper() == "NG"
