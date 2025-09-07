"""Holds cross-screen state: taskType, domain, benchmarkId, model config."""
class AppState:
    def __init__(self):
        self.task_type = None  # 'Detection' | 'Segmentation' | 'Classification'
        self.domain = None     # 'P1' | 'P2' | 'P3' | 'P4'
        self.benchmark_id = None
        self.model_config = {}
