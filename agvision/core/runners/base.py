from typing import Dict, Any, Tuple

class Runner:
    """Common runner interface."""
    def run(self, dataset, config: Dict[str, Any], cancel_token) -> Tuple[Dict, Dict]:
        """Run evaluation and return (metrics, artifacts)."""
        raise NotImplementedError
