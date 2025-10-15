"""Settings panel for API vs local evaluation mode selection."""

from __future__ import annotations
import os
from typing import Optional

# Qt (prefer PyQt6; allow PyQt5)
try:  # pragma: no cover
    from PyQt6.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QRadioButton, 
        QLineEdit, QPushButton, QGroupBox, QMessageBox, QCheckBox
    )
    from PyQt6.QtCore import pyqtSignal
except Exception:  # pragma: no cover
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QLabel, QRadioButton,
        QLineEdit, QPushButton, QGroupBox, QMessageBox, QCheckBox
    )
    from PyQt5.QtCore import pyqtSignal


class SettingsPanel(QWidget):
    """Settings panel for evaluation mode and server configuration."""
    
    # Signals
    settings_changed = pyqtSignal()
    
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._build_ui()
        self._load_settings()
    
    def _build_ui(self) -> None:
        """Build the settings UI."""
        layout = QVBoxLayout(self)
        
        # Evaluation Mode Group
        mode_group = QGroupBox("Evaluation Mode")
        mode_layout = QVBoxLayout(mode_group)
        
        # Radio buttons for mode selection
        self.radio_api = QRadioButton("🌐 Server-based evaluation (API)")
        self.radio_local = QRadioButton("🏠 Local evaluation")
        self.radio_auto = QRadioButton("🔄 Automatic (try server, fallback to local)")
        
        mode_layout.addWidget(self.radio_api)
        mode_layout.addWidget(self.radio_local)
        mode_layout.addWidget(self.radio_auto)
        
        # Server URL configuration
        server_layout = QHBoxLayout()
        server_layout.addWidget(QLabel("Server URL:"))
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("http://localhost:8000")
        self.test_button = QPushButton("Test Connection")
        
        server_layout.addWidget(self.url_input)
        server_layout.addWidget(self.test_button)
        mode_layout.addLayout(server_layout)
        
        # Advanced options
        advanced_group = QGroupBox("Advanced Options")
        advanced_layout = QVBoxLayout(advanced_group)
        
        self.auto_upload_models = QCheckBox("Auto-upload models to server")
        self.auto_upload_models.setChecked(True)
        
        self.keep_local_cache = QCheckBox("Keep local cache of results")
        self.keep_local_cache.setChecked(True)
        
        advanced_layout.addWidget(self.auto_upload_models)
        advanced_layout.addWidget(self.keep_local_cache)
        
        # Buttons
        button_layout = QHBoxLayout()
        self.apply_button = QPushButton("Apply Settings")
        self.reset_button = QPushButton("Reset to Defaults")
        
        button_layout.addWidget(self.apply_button)
        button_layout.addWidget(self.reset_button)
        
        # Add all groups to main layout
        layout.addWidget(mode_group)
        layout.addWidget(advanced_group)
        layout.addLayout(button_layout)
        
        # Connect signals
        self.radio_api.toggled.connect(self._on_mode_changed)
        self.radio_local.toggled.connect(self._on_mode_changed)
        self.radio_auto.toggled.connect(self._on_mode_changed)
        self.url_input.textChanged.connect(self._on_url_changed)
        self.test_button.clicked.connect(self._test_connection)
        self.apply_button.clicked.connect(self._apply_settings)
        self.reset_button.clicked.connect(self._reset_settings)
    
    def _load_settings(self) -> None:
        """Load settings from environment variables."""
        
        # Load evaluation mode
        use_api = os.getenv("AGVISION_USE_API", "auto").lower()
        if use_api in ("true", "1", "yes", "api"):
            self.radio_api.setChecked(True)
        elif use_api in ("false", "0", "no", "local"):
            self.radio_local.setChecked(True)
        else:
            self.radio_auto.setChecked(True)
        
        # Load server URL
        server_url = os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")
        self.url_input.setText(server_url)
        
        # Load advanced options
        self.auto_upload_models.setChecked(
            os.getenv("AGVISION_AUTO_UPLOAD", "true").lower() in ("true", "1", "yes")
        )
        self.keep_local_cache.setChecked(
            os.getenv("AGVISION_KEEP_CACHE", "true").lower() in ("true", "1", "yes")
        )
    
    def _on_mode_changed(self) -> None:
        """Handle evaluation mode change."""
        # Enable/disable server URL input based on mode
        server_needed = self.radio_api.isChecked() or self.radio_auto.isChecked()
        self.url_input.setEnabled(server_needed)
        self.test_button.setEnabled(server_needed)
    
    def _on_url_changed(self) -> None:
        """Handle server URL change."""
        pass  # Could add real-time validation here
    
    def _test_connection(self) -> None:
        """Test connection to server."""
        server_url = self.url_input.text().strip()
        
        if not server_url:
            QMessageBox.warning(self, "Error", "Please enter a server URL")
            return
        
        try:
            from ui.api.client import create_api_client
            
            self.test_button.setText("Testing...")
            self.test_button.setEnabled(False)
            
            with create_api_client(server_url) as client:
                if client.test_connection():
                    health = client.health_check()
                    version = health.get("version", "unknown")
                    QMessageBox.information(
                        self, 
                        "Connection Successful", 
                        f"✅ Connected to AgVision server\nVersion: {version}\nURL: {server_url}"
                    )
                else:
                    QMessageBox.warning(
                        self, 
                        "Connection Failed", 
                        f"❌ Could not connect to server at {server_url}\n\nPlease check:\n• Server is running\n• URL is correct\n• Network connectivity"
                    )
        
        except ImportError:
            QMessageBox.warning(self, "Error", "HTTP client not available. Install with: pip install httpx")
        except Exception as e:
            QMessageBox.critical(self, "Connection Error", f"❌ Connection failed: {e}")
        finally:
            self.test_button.setText("Test Connection")
            self.test_button.setEnabled(True)
    
    def _apply_settings(self) -> None:
        """Apply current settings."""
        
        # Determine evaluation mode
        if self.radio_api.isChecked():
            mode = "api"
        elif self.radio_local.isChecked():
            mode = "local"
        else:
            mode = "auto"
        
        server_url = self.url_input.text().strip() or "http://localhost:8000"
        
        # Set environment variables (for current session)
        os.environ["AGVISION_USE_API"] = mode
        os.environ["AGVISION_SERVER_URL"] = server_url
        os.environ["AGVISION_AUTO_UPLOAD"] = "true" if self.auto_upload_models.isChecked() else "false"
        os.environ["AGVISION_KEEP_CACHE"] = "true" if self.keep_local_cache.isChecked() else "false"
        
        # Emit settings changed signal
        self.settings_changed.emit()
        
        QMessageBox.information(
            self, 
            "Settings Applied", 
            f"✅ Settings applied successfully!\n\nEvaluation Mode: {mode.title()}\nServer URL: {server_url}\n\nChanges will take effect for new evaluation runs."
        )
    
    def _reset_settings(self) -> None:
        """Reset settings to defaults."""
        
        # Reset to defaults
        self.radio_auto.setChecked(True)
        self.url_input.setText("http://localhost:8000")
        self.auto_upload_models.setChecked(True)
        self.keep_local_cache.setChecked(True)
        
        # Clear environment variables
        for key in ["AGVISION_USE_API", "AGVISION_SERVER_URL", "AGVISION_AUTO_UPLOAD", "AGVISION_KEEP_CACHE"]:
            os.environ.pop(key, None)
        
        QMessageBox.information(self, "Settings Reset", "✅ Settings reset to defaults")
    
    def get_current_mode(self) -> str:
        """Get current evaluation mode."""
        if self.radio_api.isChecked():
            return "api"
        elif self.radio_local.isChecked():
            return "local"
        else:
            return "auto"
    
    def get_server_url(self) -> str:
        """Get current server URL."""
        return self.url_input.text().strip() or "http://localhost:8000"
