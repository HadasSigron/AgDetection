from __future__ import annotations

from typing import Optional, Dict, Any
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QComboBox,
    QWidget, QVBoxLayout, QGroupBox, QLineEdit, QSpinBox,
    QDoubleSpinBox, QCheckBox, QLabel
)
from PyQt6.QtCore import Qt

from agvision.core.preprocessing.registry import list_algorithms, get_algorithm


class ImageProcessingDialog(QDialog):
    """
    Modal dialog for choosing an image-processing algorithm (preprocessor).

    This variant imports the registry functions by their real names:
      - list_algorithms()
      - get_algorithm(name)

    It maps the list_algorithms() output to the (key,label) shape the UI expects,
    and then uses get_algorithm() to load the plugin object/class and read its
    config_schema() if available.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Image Processing")
        self._selected_algorithm_key: Optional[str] = None
        self._selected_config: Dict[str, Any] = {}
        self._config_fields: Dict[str, QWidget] = {}

        outer_layout = QVBoxLayout(self)

        form = QFormLayout()
        outer_layout.addLayout(form)

        # Combo box with a single 'None' option by default (no processing).
        self.combo = QComboBox(self)
        self.combo.addItem("None", userData=None)  # None == no processing
        form.addRow("Algorithm:", self.combo)

        # Config area (group box with form inside) — filled dynamically
        self.config_group = QGroupBox("Parameters", self)
        self.config_layout = QFormLayout(self.config_group)
        self.config_group.setVisible(False)  # hidden when None selected / no params
        outer_layout.addWidget(self.config_group)

        # Help/placeholder label when no params
        self._no_params_label = QLabel("No parameters.", self.config_group)
        self._no_params_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.config_layout.addRow(self._no_params_label)

        # Apply/Cancel buttons; Apply disabled while 'None' is selected.
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.buttons.accepted.connect(self._on_apply)
        self.buttons.rejected.connect(self.reject)
        outer_layout.addWidget(self.buttons)

        # Connect combo change handler
        self.combo.currentIndexChanged.connect(self._on_combo_changed)

        # Populate algorithms from registry (if available)
        self._populate_algorithms()

    # ---------------------------
    # registry / UI population
    # ---------------------------
    def _populate_algorithms(self) -> None:
        """
        Fill the combo with algorithms from registry (list_algorithms).
        list_algorithms() is expected to return a list of dicts like:
          {"name": "...", "version": "...", "description": "..."}
        We map that to combo items with userData == name.
        """
        try:
            items = list_algorithms() or []
        except Exception:
            items = []

        # clear existing items except the first "None"
        while self.combo.count() > 1:
            self.combo.removeItem(1)

        # Support both shapes: list of dicts or list of strings
        for it in items:
            if isinstance(it, dict):
                key = it.get("name") or it.get("label") or it.get("key")
                label = it.get("description") or it.get("label") or key
            else:
                key = str(it)
                label = key
            if key is None:
                continue
            if self.combo.findData(key) == -1:
                self.combo.addItem(label, userData=key)

    # ---------------------------
    # combo change — render params
    # ---------------------------
    def _on_combo_changed(self, _index: int) -> None:
        data = self.combo.currentData()
        is_none = data is None
        # enable Apply only when a "real" algorithm selected
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not is_none)
        # clear previous config widgets
        self._clear_config_ui()
        if is_none:
            self.config_group.setVisible(False)
            self._selected_algorithm_key = None
            return

        # try to load algorithm and its schema using get_algorithm(name)
        try:
            alg = get_algorithm(data)
            # if registry returned a class, try to instantiate (no-arg constructor)
            if isinstance(alg, type):
                try:
                    alg = alg()
                except Exception:
                    # leave as-is; may require constructor args — then we can't read schema
                    pass

            schema = {}
            try:
                if isinstance(alg, dict):
                    # some registries may return metadata dicts including a schema
                    schema = alg.get("config_schema", {}) or {}
                else:
                    cs = getattr(alg, "config_schema", None)
                    if callable(cs):
                        schema = cs() or {}
                    elif isinstance(cs, dict):
                        schema = cs
                    else:
                        schema = {}
            except Exception:
                schema = {}
        except Exception:
            # algorithm not found or registry error — show disabled state
            self.config_group.setTitle("Parameters (unavailable)")
            self.config_group.setVisible(True)
            self.config_layout.addRow(QLabel("Configuration not available for selected algorithm."))
            self._selected_algorithm_key = data
            return

        # render schema fields (basic JSON schema supported: properties with types)
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if not properties:
            self.config_group.setVisible(False)
            self._selected_algorithm_key = data
            return

        self._render_config_ui(properties)
        self.config_group.setVisible(True)
        self._selected_algorithm_key = data

    def _clear_config_ui(self) -> None:
        # remove existing widgets from config_layout
        self._config_fields.clear()
        while self.config_layout.count():
            item = self.config_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _render_config_ui(self, properties: Dict[str, Dict]) -> None:
        """
        Given properties mapping from JSON schema, create simple widgets:
        supported types: boolean, integer, number (float), string.
        Accepts optional 'default' and 'title' keys.
        """
        for key, spec in properties.items():
            title = spec.get("title", key)
            typ = spec.get("type", "string")
            default = spec.get("default", None)

            if typ == "boolean":
                w = QCheckBox(self.config_group)
                if isinstance(default, bool):
                    w.setChecked(default)
                self.config_layout.addRow(title, w)
                self._config_fields[key] = w

            elif typ == "integer":
                w = QSpinBox(self.config_group)
                if isinstance(default, int):
                    w.setValue(default)
                # optional min/max
                if "minimum" in spec:
                    w.setMinimum(int(spec["minimum"]))
                if "maximum" in spec:
                    w.setMaximum(int(spec["maximum"]))
                self.config_layout.addRow(title, w)
                self._config_fields[key] = w

            elif typ == "number":
                w = QDoubleSpinBox(self.config_group)
                w.setRange(-1e9, 1e9)
                w.setSingleStep(float(spec.get("multipleOf", 0.1) or 0.1))
                if isinstance(default, (int, float)):
                    w.setValue(float(default))
                self.config_layout.addRow(title, w)
                self._config_fields[key] = w

            else:  # fallback to string
                w = QLineEdit(self.config_group)
                if default is not None:
                    w.setText(str(default))
                self.config_layout.addRow(title, w)
                self._config_fields[key] = w

    # ---------------------------
    # collect config + accept
    # ---------------------------
    def _on_apply(self) -> None:
        """
        Called when Apply/OK clicked. Collect config values, set attributes and accept dialog.
        """
        key = self.combo.currentData()
        if key is None:
            # shouldn't happen as Apply disabled, but guard anyway
            self._selected_algorithm_key = None
            self._selected_config = {}
            self.accept()
            return

        self._selected_algorithm_key = key
        self._selected_config = self._collect_config()
        self.accept()

    def _collect_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        for k, widget in self._config_fields.items():
            if isinstance(widget, QCheckBox):
                cfg[k] = bool(widget.isChecked())
            elif isinstance(widget, QSpinBox):
                cfg[k] = int(widget.value())
            elif isinstance(widget, QDoubleSpinBox):
                cfg[k] = float(widget.value())
            elif isinstance(widget, QLineEdit):
                cfg[k] = widget.text()
            else:
                # unknown widget type - skip or try generic
                try:
                    if hasattr(widget, "text"):
                        cfg[k] = widget.text()
                except Exception:
                    cfg[k] = None
        return cfg

    # ---------------------------
    # public getters for caller
    # ---------------------------
    def selected_algorithm(self) -> Optional[str]:
        """Return the algorithm key (name from registry), or None when 'None' is selected."""
        return self._selected_algorithm_key

    def selected_config(self) -> Dict[str, Any]:
        """Return collected config (only valid after Apply)."""
        return dict(self._selected_config)
