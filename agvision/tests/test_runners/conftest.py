# tests/conftest.py
import os
import pytest
from pathlib import Path
from typing import Callable, Any

# מניעת פתיחת חלונות GUI
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# דגל לוגי לריצה בטסטים (אם יש קוד ב-ui/ שמגיב לסביבה)
os.environ.setdefault("AGVISION_TEST", "1")

@pytest.fixture
def create_test_script(tmp_path: Path) -> Callable[[str, str], str]:
    """Create a test detector script in a temporary directory.
    
    Args:
        content: The script content
        name: The script name (default: test_model.py)
        
    Returns:
        The absolute path to the created script
    """
    def _create(content: str, name: str = "test_model.py") -> str:
        model_dir = tmp_path / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        script_path = model_dir / name
        script_path.write_text(content)
        return str(script_path)
    
    return _create
