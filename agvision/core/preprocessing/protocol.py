from typing import Protocol, List, Dict, Any, Callable, Optional, TypedDict
import numpy as np

Image = Dict[str, Any]  # {"id": str, "image": np.ndarray, "meta": dict}
ImageBatch = List[Image]
ProgressCb = Callable[[int, int], None]  # processed, total

class RunnerResult(TypedDict):
    metrics: Dict[str, float]
    artifacts: Dict[str, str]
    items: Optional[List[Dict[str, Any]]]
    status: str
    errors: Optional[List[Dict[str, str]]]

class PreprocessingAlgorithm(Protocol):
    name: str
    version: str
    description: str

    def config_schema(self) -> Dict[str, Any]:
        ...

    def run(self,
            batch: ImageBatch,
            config: Dict[str, Any],
            cancel_token: Any,
            progress_cb: Optional[ProgressCb] = None
    ) -> RunnerResult:
        ...
