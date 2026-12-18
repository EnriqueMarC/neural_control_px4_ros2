#!/usr/bin/env python3
"""Interfaz gráfica ROS 2 para control neuronal (Altura y Yaw), perturbaciones
virtuales (masa e inercia en psi) y trayectoria en Yaw.
"""

import math
import signal
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import rclpy
from rcl_interfaces.msg import Parameter as RosParameter
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node

from PyQt5 import QtCore, QtGui, QtWidgets


# Rangos físicos definidos en los nodos C++
MASS_SCALE_MIN = 0.50
MASS_SCALE_MAX = 1.50
INERTIA_PSI_SCALE_MIN = 0.40
INERTIA_PSI_SCALE_MAX = 2.50


class ToggleSwitch(QtWidgets.QAbstractButton):
    """Switch deslizante animado para conmutar estados booleanos."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        active_color: str = "#10b981",
        inactive_color: str = "#475569",
    ) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFixedSize(58, 30)

        self._active_color = QtGui.QColor(active_color)
        self._inactive_color = QtGui.QColor(inactive_color)
        self._disabled_color = QtGui.QColor("#334155")
        self._offset = 1.0 if self.isChecked() else 0.0

        self._anim = QtCore.QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QtCore.QEasingCurve.InOutQuad)

    @QtCore.pyqtProperty(float)
    def offset(self) -> float:
        return self._offset

    @offset.setter
    def offset(self, value: float) -> None:
        self._offset = value
        self.update()

    def setChecked(self, checked: bool) -> None:
        if self.isChecked() == checked:
            return
        super().setChecked(checked)
        target = 1.0 if checked else 0.0
        if self.isVisible():
            self._anim.stop()
            self._anim.setStartValue(self._offset)
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._offset = target
            self.update()

    def nextCheckState(self) -> None:
        super().nextCheckState()
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if self.isChecked() else 0.0)
        self._anim.start()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        rect = QtCore.QRectF(1, 1, self.width() - 2, self.height() - 2)
        radius = rect.height() / 2.0

        if not self.isEnabled():
            bg = self._disabled_color
        else:
            r = int(
                self._inactive_color.red() * (1.0 - self._offset)
                + self._active_color.red() * self._offset
            )
            g = int(
                self._inactive_color.green() * (1.0 - self._offset)
                + self._active_color.green() * self._offset
            )
            b = int(
                self._inactive_color.blue() * (1.0 - self._offset)
                + self._active_color.blue() * self._offset
            )
            bg = QtGui.QColor(r, g, b)

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, radius, radius)

        margin = 3.0
        knob_d = rect.height() - 2.0 * margin
        x_min = rect.left() + margin
        x_max = rect.right() - margin - knob_d
        knob_x = x_min + (x_max - x_min) * self._offset
        knob_rect = QtCore.QRectF(knob_x, rect.top() + margin, knob_d, knob_d)

        painter.setBrush(
            QtGui.QColor("#f8fafc") if self.isEnabled() else QtGui.QColor("#94a3b8")
        )
        painter.drawEllipse(knob_rect)


class StatusBadge(QtWidgets.QWidget):
    """Indicador compacto de conexión de un nodo ROS 2."""

    def __init__(self, label: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)

        self._dot = QtWidgets.QLabel("●")
        self._dot.setStyleSheet("color: #64748b; font-size: 13px;")
        self._text = QtWidgets.QLabel(label)
        self._text.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: 600;")

        layout.addWidget(self._dot)
        layout.addWidget(self._text)
        self.setStyleSheet(
            "background-color: #1e293b; border: 1px solid #334155; border-radius: 6px;"
        )

    def set_status(self, online: bool, text: Optional[str] = None) -> None:
        color = "#22c55e" if online else "#ef4444"
        self._dot.setStyleSheet(f"color: {color}; font-size: 13px; border: none;")
        if text is not None:
            self._text.setText(text)


class GuiParameterClient(Node):
    """Nodo ROS 2 ligero para consultar y modificar parámetros de forma asíncrona."""

    def __init__(self) -> None:
        super().__init__("neural_control_gui")
        self._set_clients: Dict[str, Any] = {}
        self._get_clients: Dict[str, Any] = {}

    @staticmethod
    def _normalize_node(node_name: str) -> str:
        node_name = node_name.strip()
        if not node_name.startswith("/"):
            node_name = "/" + node_name
        return node_name

    def get_active_nodes(self) -> List[str]:
        result: List[str] = []
        for name, namespace in self.get_node_names_and_namespaces():
            if namespace == "/":
                result.append(f"/{name}")
            else:
                result.append(f"{namespace.rstrip('/')}/{name}")
        return result

    def _get_set_client(self, node_name: str):
        target = self._normalize_node(node_name)
        if target not in self._set_clients:
            self._set_clients[target] = self.create_client(
                SetParameters, f"{target}/set_parameters"
            )
        return self._set_clients[target]

    def _get_get_client(self, node_name: str):
        target = self._normalize_node(node_name)
        if target not in self._get_clients:
            self._get_clients[target] = self.create_client(
                GetParameters, f"{target}/get_parameters"
            )
        return self._get_clients[target]

    @staticmethod
    def make_bool_param(name: str, value: bool) -> RosParameter:
        msg = RosParameter()
        msg.name = name
        msg.value.type = ParameterType.PARAMETER_BOOL
        msg.value.bool_value = bool(value)
        return msg

    @staticmethod
    def make_double_param(name: str, value: float) -> RosParameter:
        msg = RosParameter()
        msg.name = name
        msg.value.type = ParameterType.PARAMETER_DOUBLE
        msg.value.double_value = float(value)
        return msg

    def set_parameters_async(
        self,
        node_name: str,
        params: List[RosParameter],
        callback: Callable[[bool, str], None],
    ) -> None:
        target = self._normalize_node(node_name)
        client = self._get_set_client(target)
        if not client.service_is_ready():
            callback(
                False,
                f"Servicio {target}/set_parameters no disponible (¿está corriendo el nodo?).",
            )
            return

        req = SetParameters.Request()
        req.parameters = params
        future = client.call_async(req)

        def _on_done(fut) -> None:
            try:
                resp = fut.result()
            except Exception as exc:  # noqa: BLE001
                callback(False, f"Error al llamar a {target}: {exc}")
                return

            reasons: List[str] = []
            all_ok = True
            for p, res in zip(params, resp.results):
                if not res.successful:
                    all_ok = False
                    reasons.append(f"{p.name}: {res.reason or 'rechazado'}")

            if all_ok:
                summary = ", ".join(self._format_param(p) for p in params)
                callback(True, f"{target} -> {summary}")
            else:
                callback(False, f"{target} rechazó cambio ({'; '.join(reasons)})")

        future.add_done_callback(_on_done)

    def get_parameters_async(
        self,
        node_name: str,
        names: List[str],
        callback: Callable[[bool, Dict[str, Any]], None],
    ) -> None:
        target = self._normalize_node(node_name)
        client = self._get_get_client(target)
        if not client.service_is_ready():
            callback(False, {})
            return

        req = GetParameters.Request()
        req.names = names
        future = client.call_async(req)

        def _on_done(fut) -> None:
            try:
                resp = fut.result()
            except Exception:  # noqa: BLE001
                callback(False, {})
                return

            parsed: Dict[str, Any] = {}
            for name, val in zip(names, resp.values):
                if val.type == ParameterType.PARAMETER_BOOL:
                    parsed[name] = val.bool_value
                elif val.type == ParameterType.PARAMETER_DOUBLE:
                    parsed[name] = val.double_value
                elif val.type == ParameterType.PARAMETER_INTEGER:
                    parsed[name] = val.integer_value
                elif val.type == ParameterType.PARAMETER_DOUBLE_ARRAY:
                    parsed[name] = list(val.double_array_value)
                elif val.type == ParameterType.PARAMETER_STRING:
                    parsed[name] = val.string_value
            callback(True, parsed)

        future.add_done_callback(_on_done)

    @staticmethod
    def _format_param(param: RosParameter) -> str:
        if param.value.type == ParameterType.PARAMETER_BOOL:
            return f"{param.name}={'true' if param.value.bool_value else 'false'}"
        if param.value.type == ParameterType.PARAMETER_DOUBLE:
            return f"{param.name}={param.value.double_value:.4g}"
        return param.name


class NeuralControlWindow(QtWidgets.QMainWindow):
    """Ventana principal del panel de control neuronal y perturbaciones."""

    def __init__(self, ros_node: GuiParameterClient) -> None:
        super().__init__()
        self.ros = ros_node

        self.setWindowTitle("Panel de Control Neuronal PX4 (Altura, Yaw y Perturbaciones)")
        self.setMinimumWidth(820)

        # Estado nominal leído de los nodos para mostrar unidades físicas reales
        self._base_mass_kg = 2.0
        self._base_inertia_zz = 0.04
        self._active_traj_node = "/trajectory_setpoint_nn"
        self._synced_nodes = {"pos": False, "att": False, "traj": False}
        self._updating_ui = False

        self._apply_stylesheet()
        self._build_ui()

        # Timer para procesar callbacks de ROS 2 sin bloquear Qt
        self._ros_timer = QtCore.QTimer(self)
        self._ros_timer.timeout.connect(self._spin_ros)
        self._ros_timer.start(20)

        # Timer para monitorear nodos activos en el grafo ROS 2
        self._discovery_timer = QtCore.QTimer(self)
        self._discovery_timer.timeout.connect(self._refresh_node_status)
        self._discovery_timer.start(1000)

        QtCore.QTimer.singleShot(200, self._refresh_node_status)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget#centralWidget {
                background-color: #0f172a;
                color: #f1f5f9;
                font-family: "Ubuntu", "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 10px;
                margin-top: 14px;
                padding: 14px 12px 12px 12px;
                font-weight: 700;
                font-size: 14px;
                color: #38bdf8;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
            QLabel {
                color: #e2e8f0;
            }
            QPushButton {
                background-color: #2563eb;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #3b82f6;
            }
            QPushButton:pressed {
                background-color: #1d4ed8;
            }
            QPushButton#secondaryBtn {
                background-color: #334155;
                color: #e2e8f0;
            }
            QPushButton#secondaryBtn:hover {
                background-color: #475569;
            }
            QPushButton#presetBtn {
                background-color: #0f172a;
                color: #cbd5e1;
                border: 1px solid #334155;
                padding: 4px 10px;
                font-size: 12px;
            }
            QPushButton#presetBtn:hover {
                background-color: #334155;
                color: #ffffff;
            }
            QPushButton#yawStartBtn {
                background-color: #059669;
                font-size: 13px;
                padding: 8px 16px;
            }
            QPushButton#yawStartBtn:hover {
                background-color: #10b981;
            }
            QPushButton#yawStopBtn {
                background-color: #dc2626;
                font-size: 13px;
                padding: 8px 16px;
            }
            QPushButton#yawStopBtn:hover {
                background-color: #ef4444;
            }
            QDoubleSpinBox, QComboBox {
                background-color: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 6px;
                padding: 5px 8px;
                font-weight: 600;
            }
            QDoubleSpinBox:focus, QComboBox:focus {
                border: 1px solid #38bdf8;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #0f172a;
                border-radius: 3px;
                border: 1px solid #334155;
            }
            QSlider::sub-page:horizontal {
                background: #38bdf8;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #f8fafc;
                border: 2px solid #0284c7;
                width: 16px;
                margin: -6px 0;
                border-radius: 9px;
            }
            QPlainTextEdit {
                background-color: #090e17;
                color: #94a3b8;
                border: 1px solid #1e293b;
                border-radius: 8px;
                font-family: "Ubuntu Mono", "Consolas", monospace;
                font-size: 12px;
                padding: 6px;
            }
            QCheckBox {
                color: #cbd5e1;
                spacing: 6px;
            }
            """
        )

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # 1. Barra superior de estado y sincronización
        root.addLayout(self._build_header_bar())

        # 2. Panel de conmutación Base <-> Neuronal (Altura y Yaw)
        root.addWidget(self._build_controllers_group())

        # 3. Panel de perturbaciones virtuales (Masa e Inercia en psi)
        root.addWidget(self._build_perturbations_group())

        # 4. Panel de trayectoria en Yaw
        root.addWidget(self._build_yaw_trajectory_group())

        # 5. Bitácora compacta de comandos enviados
        log_header = QtWidgets.QHBoxLayout()
        lbl_log = QtWidgets.QLabel("Registro de comandos ROS 2:")
        lbl_log.setStyleSheet("color: #94a3b8; font-size: 12px; font-weight: 600;")
        btn_clear = QtWidgets.QPushButton("Limpiar")
        btn_clear.setObjectName("presetBtn")
        btn_clear.setFixedWidth(75)
        log_header.addWidget(lbl_log)
        log_header.addStretch()
        log_header.addWidget(btn_clear)
        root.addLayout(log_header)

        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(200)
        self.log_box.setFixedHeight(105)
        btn_clear.clicked.connect(self.log_box.clear)
        root.addWidget(self.log_box)

    def _build_header_bar(self) -> QtWidgets.QHBoxLayout:
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(8)

        self.badge_pos = StatusBadge("Posición: desconectado")
        self.badge_att = StatusBadge("Actitud: desconectado")
        self.badge_traj = StatusBadge("Trayectoria: desconectado")

        bar.addWidget(self.badge_pos)
        bar.addWidget(self.badge_att)
        bar.addWidget(self.badge_traj)
        bar.addStretch()

        lbl_pos_target = QtWidgets.QLabel("Nodo Z:")
        lbl_pos_target.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.pos_node_combo = QtWidgets.QComboBox()
        self.pos_node_combo.addItems(
            ["/position_control_rhonn", "/position_control_rvfl"]
        )
        self.pos_node_combo.currentTextChanged.connect(self._on_pos_node_changed)

        self.btn_sync = QtWidgets.QPushButton("Sincronizar estado")
        self.btn_sync.setObjectName("secondaryBtn")
        self.btn_sync.clicked.connect(self.sync_all_parameters)

        bar.addWidget(lbl_pos_target)
        bar.addWidget(self.pos_node_combo)
        bar.addWidget(self.btn_sync)
        return bar

    def _build_controllers_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("1. Conmutación de Ley de Control (Base PD  ↔  Neuronal)")
        grid = QtWidgets.QGridLayout(group)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)

        # --- Fila 1: Control de Altura (Z) ---
        lbl_z_title = QtWidgets.QLabel("Control de Altura (Z)")
        lbl_z_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #f8fafc;")

        self.lbl_z_mode = QtWidgets.QLabel("MODO: BASE (PD)")
        self._style_mode_pill(self.lbl_z_mode, False)

        self.sw_z_nn = ToggleSwitch(active_color="#10b981")
        self.sw_z_nn.clicked.connect(self._on_toggle_z_nn)

        btn_z_base = QtWidgets.QPushButton("Base PD")
        btn_z_base.setObjectName("secondaryBtn")
        btn_z_base.clicked.connect(lambda: self._set_z_nn_mode(False))

        btn_z_nn = QtWidgets.QPushButton("Neuronal")
        btn_z_nn.clicked.connect(lambda: self._set_z_nn_mode(True))

        self.chk_z_freeze = QtWidgets.QCheckBox("Congelar pesos EKF")
        self.chk_z_freeze.clicked.connect(self._on_toggle_z_freeze)

        grid.addWidget(lbl_z_title, 0, 0)
        grid.addWidget(self.lbl_z_mode, 0, 1)
        grid.addWidget(self.sw_z_nn, 0, 2)
        grid.addWidget(btn_z_base, 0, 3)
        grid.addWidget(btn_z_nn, 0, 4)
        grid.addWidget(self.chk_z_freeze, 0, 5)

        #Separador visual
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet("color: #334155; background-color: #334155; max-height: 1px;")
        grid.addWidget(sep, 1, 0, 1, 6)

        # --- Fila 2: Control de Yaw (psi) ---
        lbl_yaw_title = QtWidgets.QLabel("Control de Actitud en Yaw (ψ)")
        lbl_yaw_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #f8fafc;")

        self.lbl_yaw_mode = QtWidgets.QLabel("MODO: BASE (PD)")
        self._style_mode_pill(self.lbl_yaw_mode, False)

        self.sw_yaw_nn = ToggleSwitch(active_color="#10b981")
        self.sw_yaw_nn.clicked.connect(self._on_toggle_yaw_nn)

        btn_yaw_base = QtWidgets.QPushButton("Base PD")
        btn_yaw_base.setObjectName("secondaryBtn")
        btn_yaw_base.clicked.connect(lambda: self._set_yaw_nn_mode(False))

        btn_yaw_nn = QtWidgets.QPushButton("Neuronal")
        btn_yaw_nn.clicked.connect(lambda: self._set_yaw_nn_mode(True))

        self.chk_yaw_freeze = QtWidgets.QCheckBox("Congelar pesos EKF")
        self.chk_yaw_freeze.clicked.connect(self._on_toggle_yaw_freeze)

        grid.addWidget(lbl_yaw_title, 2, 0)
        grid.addWidget(self.lbl_yaw_mode, 2, 1)
        grid.addWidget(self.sw_yaw_nn, 2, 2)
        grid.addWidget(btn_yaw_base, 2, 3)
        grid.addWidget(btn_yaw_nn, 2, 4)
        grid.addWidget(self.chk_yaw_freeze, 2, 5)

        grid.setColumnStretch(0, 1)
        return group

    def _build_perturbations_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox(
            "2. Perturbaciones Virtuales en Ley de Control (Masa e Inercia en ψ)"
        )
        vbox = QtWidgets.QVBoxLayout(group)
        vbox.setSpacing(12)

        # --- Subpanel Masa ---
        mass_layout = QtWidgets.QGridLayout()
        mass_layout.setHorizontalSpacing(10)
        mass_layout.setVerticalSpacing(6)

        lbl_mass = QtWidgets.QLabel(
            f"Escala de Masa (mass_scale)  [{MASS_SCALE_MIN:.2f} – {MASS_SCALE_MAX:.2f}]:"
        )
        lbl_mass.setStyleSheet("font-weight: 600;")

        self.lbl_mass_effective = QtWidgets.QLabel("m_nom = 2.000 kg (100%)")
        self.lbl_mass_effective.setStyleSheet("color: #38bdf8; font-weight: 700;")

        self.slider_mass = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_mass.setRange(int(round(MASS_SCALE_MIN * 100)), int(round(MASS_SCALE_MAX * 100)))
        self.slider_mass.setValue(100)

        self.spin_mass = QtWidgets.QDoubleSpinBox()
        self.spin_mass.setRange(MASS_SCALE_MIN, MASS_SCALE_MAX)
        self.spin_mass.setDecimals(2)
        self.spin_mass.setSingleStep(0.05)
        self.spin_mass.setValue(1.00)
        self.spin_mass.setSuffix(" ×")
        self.spin_mass.setFixedWidth(95)

        self.slider_mass.valueChanged.connect(self._on_mass_slider_changed)
        self.spin_mass.valueChanged.connect(self._on_mass_spin_changed)

        btn_apply_mass = QtWidgets.QPushButton("Aplicar Masa")
        btn_apply_mass.clicked.connect(self.apply_mass_scale)

        btn_reset_mass = QtWidgets.QPushButton("Nominal (1.0)")
        btn_reset_mass.setObjectName("secondaryBtn")
        btn_reset_mass.clicked.connect(lambda: self._apply_mass_preset(1.0))

        mass_layout.addWidget(lbl_mass, 0, 0, 1, 2)
        mass_layout.addWidget(self.lbl_mass_effective, 0, 2, 1, 3, QtCore.Qt.AlignRight)
        mass_layout.addWidget(self.slider_mass, 1, 0, 1, 2)
        mass_layout.addWidget(self.spin_mass, 1, 2)
        mass_layout.addWidget(btn_apply_mass, 1, 3)
        mass_layout.addWidget(btn_reset_mass, 1, 4)

        mass_presets = QtWidgets.QHBoxLayout()
        mass_presets.setSpacing(6)
        lbl_mp = QtWidgets.QLabel("Escalones rápidos:")
        lbl_mp.setStyleSheet("color: #94a3b8; font-size: 12px;")
        mass_presets.addWidget(lbl_mp)
        for val in (0.50, 0.75, 1.00, 1.25, 1.50):
            b = QtWidgets.QPushButton(f"{val:.2f}×")
            b.setObjectName("presetBtn")
            b.clicked.connect(lambda _checked=False, v=val: self._apply_mass_preset(v))
            mass_presets.addWidget(b)
        mass_presets.addStretch()
        mass_layout.addLayout(mass_presets, 2, 0, 1, 5)

        vbox.addLayout(mass_layout)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet("color: #334155; background-color: #334155; max-height: 1px;")
        vbox.addWidget(sep)

        # --- Subpanel Inercia en Psi ---
        inertia_layout = QtWidgets.QGridLayout()
        inertia_layout.setHorizontalSpacing(10)
        inertia_layout.setVerticalSpacing(6)

        lbl_in = QtWidgets.QLabel(
            f"Escala de Inercia en ψ (inertia_psi_scale)  "
            f"[{INERTIA_PSI_SCALE_MIN:.2f} – {INERTIA_PSI_SCALE_MAX:.2f}]:"
        )
        lbl_in.setStyleSheet("font-weight: 600;")

        self.lbl_inertia_effective = QtWidgets.QLabel("J_zz = 0.04000 kg·m² (100%)")
        self.lbl_inertia_effective.setStyleSheet("color: #a78bfa; font-weight: 700;")

        self.slider_inertia = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_inertia.setRange(
            int(round(INERTIA_PSI_SCALE_MIN * 100)),
            int(round(INERTIA_PSI_SCALE_MAX * 100)),
        )
        self.slider_inertia.setValue(100)

        self.spin_inertia = QtWidgets.QDoubleSpinBox()
        self.spin_inertia.setRange(INERTIA_PSI_SCALE_MIN, INERTIA_PSI_SCALE_MAX)
        self.spin_inertia.setDecimals(2)
        self.spin_inertia.setSingleStep(0.05)
        self.spin_inertia.setValue(1.00)
        self.spin_inertia.setSuffix(" ×")
        self.spin_inertia.setFixedWidth(95)

        self.slider_inertia.valueChanged.connect(self._on_inertia_slider_changed)
        self.spin_inertia.valueChanged.connect(self._on_inertia_spin_changed)

        btn_apply_in = QtWidgets.QPushButton("Aplicar Inercia ψ")
        btn_apply_in.clicked.connect(self.apply_inertia_scale)

        btn_reset_in = QtWidgets.QPushButton("Nominal (1.0)")
        btn_reset_in.setObjectName("secondaryBtn")
        btn_reset_in.clicked.connect(lambda: self._apply_inertia_preset(1.0))

        inertia_layout.addWidget(lbl_in, 0, 0, 1, 2)
        inertia_layout.addWidget(
            self.lbl_inertia_effective, 0, 2, 1, 3, QtCore.Qt.AlignRight
        )
        inertia_layout.addWidget(self.slider_inertia, 1, 0, 1, 2)
        inertia_layout.addWidget(self.spin_inertia, 1, 2)
        inertia_layout.addWidget(btn_apply_in, 1, 3)
        inertia_layout.addWidget(btn_reset_in, 1, 4)

        in_presets = QtWidgets.QHBoxLayout()
        in_presets.setSpacing(6)
        lbl_ip = QtWidgets.QLabel("Escalones rápidos:")
        lbl_ip.setStyleSheet("color: #94a3b8; font-size: 12px;")
        in_presets.addWidget(lbl_ip)
        for val in (0.40, 0.65, 1.00, 1.50, 2.00, 2.50):
            b = QtWidgets.QPushButton(f"{val:.2f}×")
            b.setObjectName("presetBtn")
            b.clicked.connect(lambda _checked=False, v=val: self._apply_inertia_preset(v))
            in_presets.addWidget(b)
        in_presets.addStretch()
        inertia_layout.addLayout(in_presets, 2, 0, 1, 5)

        vbox.addLayout(inertia_layout)
        return group

    def _build_yaw_trajectory_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("3. Trayectoria Senoidal en Yaw (ψ_d)")
        vbox = QtWidgets.QVBoxLayout(group)
        vbox.setSpacing(12)

        # Fila superior: Switch y botones Iniciar / Detener
        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)

        lbl_state_title = QtWidgets.QLabel("Movimiento en Yaw (yaw_enable):")
        lbl_state_title.setStyleSheet("font-weight: 700; font-size: 14px;")

        self.lbl_yaw_traj_state = QtWidgets.QLabel("DETENIDA")
        self._style_traj_pill(self.lbl_yaw_traj_state, False)

        self.sw_yaw_traj = ToggleSwitch(active_color="#059669")
        self.sw_yaw_traj.clicked.connect(self._on_toggle_yaw_traj)

        btn_start_yaw = QtWidgets.QPushButton("Iniciar Trayectoria Yaw")
        btn_start_yaw.setObjectName("yawStartBtn")
        btn_start_yaw.clicked.connect(lambda: self._set_yaw_trajectory_enabled(True))

        btn_stop_yaw = QtWidgets.QPushButton("Detener Yaw (Rampa a 0)")
        btn_stop_yaw.setObjectName("yawStopBtn")
        btn_stop_yaw.clicked.connect(lambda: self._set_yaw_trajectory_enabled(False))

        top_row.addWidget(lbl_state_title)
        top_row.addWidget(self.lbl_yaw_traj_state)
        top_row.addWidget(self.sw_yaw_traj)
        top_row.addStretch()
        top_row.addWidget(btn_start_yaw)
        top_row.addWidget(btn_stop_yaw)
        vbox.addLayout(top_row)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet("color: #334155; background-color: #334155; max-height: 1px;")
        vbox.addWidget(sep)

        # Fila inferior: Parámetros psi_max_angle, T_psi, T_yaw
        params_grid = QtWidgets.QGridLayout()
        params_grid.setHorizontalSpacing(16)
        params_grid.setVerticalSpacing(6)

        # 1) Amplitud máxima psi_max_angle
        lbl_amp = QtWidgets.QLabel("Amplitud máx. (psi_max_angle):")
        self.spin_psi_max = QtWidgets.QDoubleSpinBox()
        self.spin_psi_max.setRange(0.0, math.pi)
        self.spin_psi_max.setDecimals(3)
        self.spin_psi_max.setSingleStep(0.05)
        self.spin_psi_max.setValue(0.500)
        self.spin_psi_max.setSuffix(" rad")
        self.lbl_psi_deg = QtWidgets.QLabel("≈ 28.6°")
        self.lbl_psi_deg.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: 600;")
        self.spin_psi_max.valueChanged.connect(self._update_yaw_helper_labels)

        # 2) Periodo T_psi (> 0)
        lbl_tpsi = QtWidgets.QLabel("Periodo senoidal (T_psi):")
        self.spin_t_psi = QtWidgets.QDoubleSpinBox()
        self.spin_t_psi.setRange(0.50, 120.0)
        self.spin_t_psi.setDecimals(2)
        self.spin_t_psi.setSingleStep(0.50)
        self.spin_t_psi.setValue(5.00)
        self.spin_t_psi.setSuffix(" s")
        self.lbl_f_psi = QtWidgets.QLabel("f = 0.200 Hz")
        self.lbl_f_psi.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: 600;")
        self.spin_t_psi.valueChanged.connect(self._update_yaw_helper_labels)

        # 3) Rampa quíntica T_yaw (>= 0)
        lbl_tyaw = QtWidgets.QLabel("Tiempo de rampa suave (T_yaw):")
        self.spin_t_yaw = QtWidgets.QDoubleSpinBox()
        self.spin_t_yaw.setRange(0.00, 60.0)
        self.spin_t_yaw.setDecimals(2)
        self.spin_t_yaw.setSingleStep(0.50)
        self.spin_t_yaw.setValue(5.00)
        self.spin_t_yaw.setSuffix(" s")
        lbl_ramp_note = QtWidgets.QLabel("Entrada / salida quíntica")
        lbl_ramp_note.setStyleSheet("color: #94a3b8; font-size: 12px;")

        btn_apply_yaw_params = QtWidgets.QPushButton("Enviar Parámetros de Yaw")
        btn_apply_yaw_params.setMinimumHeight(36)
        btn_apply_yaw_params.clicked.connect(self.apply_yaw_trajectory_params)

        params_grid.addWidget(lbl_amp, 0, 0)
        params_grid.addWidget(self.spin_psi_max, 1, 0)
        params_grid.addWidget(self.lbl_psi_deg, 2, 0)

        params_grid.addWidget(lbl_tpsi, 0, 1)
        params_grid.addWidget(self.spin_t_psi, 1, 1)
        params_grid.addWidget(self.lbl_f_psi, 2, 1)

        params_grid.addWidget(lbl_tyaw, 0, 2)
        params_grid.addWidget(self.spin_t_yaw, 1, 2)
        params_grid.addWidget(lbl_ramp_note, 2, 2)

        params_grid.addWidget(btn_apply_yaw_params, 1, 3, 2, 1)

        vbox.addLayout(params_grid)
        return group

    # ------------------------------------------------------------------
    # Helpers de estilo y registro
    # ------------------------------------------------------------------
    @staticmethod
    def _style_mode_pill(label: QtWidgets.QLabel, neuronal: bool) -> None:
        if neuronal:
            label.setText("MODO: NEURONAL")
            label.setStyleSheet(
                "background-color: #064e3b; color: #34d399; border: 1px solid #10b981;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 12px;"
            )
        else:
            label.setText("MODO: BASE (PD)")
            label.setStyleSheet(
                "background-color: #1e293b; color: #cbd5e1; border: 1px solid #475569;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 12px;"
            )

    @staticmethod
    def _style_traj_pill(label: QtWidgets.QLabel, active: bool) -> None:
        if active:
            label.setText("ACTIVA")
            label.setStyleSheet(
                "background-color: #064e3b; color: #34d399; border: 1px solid #10b981;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 12px;"
            )
        else:
            label.setText("DETENIDA")
            label.setStyleSheet(
                "background-color: #3f1d24; color: #fca5a5; border: 1px solid #b91c1c;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 12px;"
            )

    def _log(self, ok: bool, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        prefix = "OK  " if ok else "WARN"
        self.log_box.appendPlainText(f"[{stamp}] [{prefix}] {message}")

    def _spin_ros(self) -> None:
        if rclpy.ok():
            rclpy.spin_once(self.ros, timeout_sec=0.0)

    # ------------------------------------------------------------------
    # Descubrimiento y sincronización de nodos
    # ------------------------------------------------------------------
    def _current_pos_node(self) -> str:
        return self.pos_node_combo.currentText()

    def _on_pos_node_changed(self, node_name: str) -> None:
        is_rvfl = "rvfl" in node_name
        self.chk_z_freeze.setEnabled(not is_rvfl)
        self._synced_nodes["pos"] = False
        self._refresh_node_status()

    def _refresh_node_status(self) -> None:
        if not rclpy.ok():
            return

        nodes = set(self.ros.get_active_nodes())

        # Autodetectar si solo está corriendo RVFL o RHONN
        selected_pos = self._current_pos_node()
        if selected_pos not in nodes:
            if "/position_control_rhonn" in nodes:
                self.pos_node_combo.setCurrentText("/position_control_rhonn")
                selected_pos = "/position_control_rhonn"
            elif "/position_control_rvfl" in nodes:
                self.pos_node_combo.setCurrentText("/position_control_rvfl")
                selected_pos = "/position_control_rvfl"

        pos_online = selected_pos in nodes
        att_online = "/attitude_control" in nodes

        if "/trajectory_setpoint_nn" in nodes:
            self._active_traj_node = "/trajectory_setpoint_nn"
            traj_online = True
        elif "/trajectory_setpoint" in nodes:
            self._active_traj_node = "/trajectory_setpoint"
            traj_online = True
        else:
            traj_online = False

        pos_short = selected_pos.lstrip("/")
        self.badge_pos.set_status(
            pos_online,
            f"Posición ({pos_short}): {'activo' if pos_online else 'desconectado'}",
        )
        self.badge_att.set_status(
            att_online,
            f"Actitud: {'activo' if att_online else 'desconectado'}",
        )
        self.badge_traj.set_status(
            traj_online,
            f"Trayectoria ({self._active_traj_node.lstrip('/')}): "
            f"{'activo' if traj_online else 'desconectado'}",
        )

        # Sincronizar automáticamente la primera vez que un nodo aparece
        if pos_online and not self._synced_nodes["pos"]:
            self._sync_pos_node()
        elif not pos_online:
            self._synced_nodes["pos"] = False

        if att_online and not self._synced_nodes["att"]:
            self._sync_att_node()
        elif not att_online:
            self._synced_nodes["att"] = False

        if traj_online and not self._synced_nodes["traj"]:
            self._sync_traj_node()
        elif not traj_online:
            self._synced_nodes["traj"] = False

    def sync_all_parameters(self) -> None:
        self._log(True, "Consultando parámetros actuales de los nodos activos...")
        self._sync_pos_node()
        self._sync_att_node()
        self._sync_traj_node()

    def _sync_pos_node(self) -> None:
        pos_node = self._current_pos_node()
        is_rvfl = "rvfl" in pos_node
        names = (
            ["nn.u_nn_s", "mass"]
            if is_rvfl
            else ["nn.u_nn_s", "nn.freeze_weights", "mass_scale", "mass"]
        )

        def _cb(ok: bool, vals: Dict[str, Any]) -> None:
            if not ok or not vals:
                return
            self._synced_nodes["pos"] = True
            self._updating_ui = True
            try:
                if "mass" in vals and vals["mass"] > 0.0:
                    if not is_rvfl:
                        self._base_mass_kg = float(vals["mass"])
                if "nn.u_nn_s" in vals:
                    nn_on = bool(vals["nn.u_nn_s"])
                    self.sw_z_nn.setChecked(nn_on)
                    self._style_mode_pill(self.lbl_z_mode, nn_on)
                if "nn.freeze_weights" in vals:
                    self.chk_z_freeze.setChecked(bool(vals["nn.freeze_weights"]))
                if "mass_scale" in vals:
                    scale = max(
                        MASS_SCALE_MIN, min(MASS_SCALE_MAX, float(vals["mass_scale"]))
                    )
                    self.spin_mass.setValue(scale)
                    self.slider_mass.setValue(int(round(scale * 100)))
                    self._update_mass_label(scale)
            finally:
                self._updating_ui = False

        self.ros.get_parameters_async(pos_node, names, _cb)

    def _sync_att_node(self) -> None:
        names = ["nn.u_nn_s", "nn.freeze_weights", "inertia_psi_scale", "inertia"]

        def _cb(ok: bool, vals: Dict[str, Any]) -> None:
            if not ok or not vals:
                return
            self._synced_nodes["att"] = True
            self._updating_ui = True
            try:
                if "inertia" in vals and len(vals["inertia"]) == 3:
                    self._base_inertia_zz = float(vals["inertia"][2])
                if "nn.u_nn_s" in vals:
                    nn_on = bool(vals["nn.u_nn_s"])
                    self.sw_yaw_nn.setChecked(nn_on)
                    self._style_mode_pill(self.lbl_yaw_mode, nn_on)
                if "nn.freeze_weights" in vals:
                    self.chk_yaw_freeze.setChecked(bool(vals["nn.freeze_weights"]))
                if "inertia_psi_scale" in vals:
                    scale = max(
                        INERTIA_PSI_SCALE_MIN,
                        min(INERTIA_PSI_SCALE_MAX, float(vals["inertia_psi_scale"])),
                    )
                    self.spin_inertia.setValue(scale)
                    self.slider_inertia.setValue(int(round(scale * 100)))
                    self._update_inertia_label(scale)
            finally:
                self._updating_ui = False

        self.ros.get_parameters_async("/attitude_control", names, _cb)

    def _sync_traj_node(self) -> None:
        names = ["yaw_enable", "psi_max_angle", "T_psi", "T_yaw"]

        def _cb(ok: bool, vals: Dict[str, Any]) -> None:
            if not ok or not vals:
                return
            self._synced_nodes["traj"] = True
            self._updating_ui = True
            try:
                if "yaw_enable" in vals:
                    en = bool(vals["yaw_enable"])
                    self.sw_yaw_traj.setChecked(en)
                    self._style_traj_pill(self.lbl_yaw_traj_state, en)
                if "psi_max_angle" in vals:
                    self.spin_psi_max.setValue(float(vals["psi_max_angle"]))
                if "T_psi" in vals and float(vals["T_psi"]) > 0.0:
                    self.spin_t_psi.setValue(float(vals["T_psi"]))
                if "T_yaw" in vals and float(vals["T_yaw"]) >= 0.0:
                    self.spin_t_yaw.setValue(float(vals["T_yaw"]))
                self._update_yaw_helper_labels()
            finally:
                self._updating_ui = False

        self.ros.get_parameters_async(self._active_traj_node, names, _cb)

    # ------------------------------------------------------------------
    # Acciones: Conmutación de controladores
    # ------------------------------------------------------------------
    def _on_toggle_z_nn(self, checked: bool) -> None:
        if self._updating_ui:
            return
        self._set_z_nn_mode(checked)

    def _set_z_nn_mode(self, enable_nn: bool) -> None:
        pos_node = self._current_pos_node()
        params = [self.ros.make_bool_param("nn.u_nn_s", enable_nn)]
        if "rvfl" in pos_node:
            params.append(self.ros.make_bool_param("nn.enable_compensation", enable_nn))

        prev_state = not enable_nn
        self.sw_z_nn.setChecked(enable_nn)
        self._style_mode_pill(self.lbl_z_mode, enable_nn)

        def _cb(ok: bool, msg: str) -> None:
            self._log(ok, msg)
            if not ok:
                self.sw_z_nn.setChecked(prev_state)
                self._style_mode_pill(self.lbl_z_mode, prev_state)

        self.ros.set_parameters_async(pos_node, params, _cb)

    def _on_toggle_z_freeze(self, checked: bool) -> None:
        if self._updating_ui:
            return
        pos_node = self._current_pos_node()
        params = [self.ros.make_bool_param("nn.freeze_weights", checked)]

        def _cb(ok: bool, msg: str) -> None:
            self._log(ok, msg)
            if not ok:
                self.chk_z_freeze.setChecked(not checked)

        self.ros.set_parameters_async(pos_node, params, _cb)

    def _on_toggle_yaw_nn(self, checked: bool) -> None:
        if self._updating_ui:
            return
        self._set_yaw_nn_mode(checked)

    def _set_yaw_nn_mode(self, enable_nn: bool) -> None:
        params = [self.ros.make_bool_param("nn.u_nn_s", enable_nn)]
        prev_state = not enable_nn
        self.sw_yaw_nn.setChecked(enable_nn)
        self._style_mode_pill(self.lbl_yaw_mode, enable_nn)

        def _cb(ok: bool, msg: str) -> None:
            self._log(ok, msg)
            if not ok:
                self.sw_yaw_nn.setChecked(prev_state)
                self._style_mode_pill(self.lbl_yaw_mode, prev_state)

        self.ros.set_parameters_async("/attitude_control", params, _cb)

    def _on_toggle_yaw_freeze(self, checked: bool) -> None:
        if self._updating_ui:
            return
        params = [self.ros.make_bool_param("nn.freeze_weights", checked)]

        def _cb(ok: bool, msg: str) -> None:
            self._log(ok, msg)
            if not ok:
                self.chk_yaw_freeze.setChecked(not checked)

        self.ros.set_parameters_async("/attitude_control", params, _cb)

    # ------------------------------------------------------------------
    # Acciones: Perturbaciones virtuales (Masa e Inercia en psi)
    # ------------------------------------------------------------------
    def _update_mass_label(self, scale: float) -> None:
        m_eff = self._base_mass_kg * scale
        self.lbl_mass_effective.setText(
            f"m_nom = {m_eff:.3f} kg ({scale * 100.0:.0f}%)"
        )

    def _update_inertia_label(self, scale: float) -> None:
        j_eff = self._base_inertia_zz * scale
        self.lbl_inertia_effective.setText(
            f"J_zz = {j_eff:.5f} kg·m² ({scale * 100.0:.0f}%)"
        )

    def _on_mass_slider_changed(self, slider_val: int) -> None:
        if self._updating_ui:
            return
        scale = slider_val / 100.0
        self._updating_ui = True
        self.spin_mass.setValue(scale)
        self._updating_ui = False
        self._update_mass_label(scale)

    def _on_mass_spin_changed(self, scale: float) -> None:
        if self._updating_ui:
            return
        self._updating_ui = True
        self.slider_mass.setValue(int(round(scale * 100)))
        self._updating_ui = False
        self._update_mass_label(scale)

    def _apply_mass_preset(self, scale: float) -> None:
        self.spin_mass.setValue(scale)
        self.apply_mass_scale()

    def apply_mass_scale(self) -> None:
        scale = float(self.spin_mass.value())
        pos_node = self._current_pos_node()
        if "rvfl" in pos_node:
            params = [self.ros.make_double_param("mass", self._base_mass_kg * scale)]
        else:
            params = [self.ros.make_double_param("mass_scale", scale)]
        self.ros.set_parameters_async(pos_node, params, self._log)

    def _on_inertia_slider_changed(self, slider_val: int) -> None:
        if self._updating_ui:
            return
        scale = slider_val / 100.0
        self._updating_ui = True
        self.spin_inertia.setValue(scale)
        self._updating_ui = False
        self._update_inertia_label(scale)

    def _on_inertia_spin_changed(self, scale: float) -> None:
        if self._updating_ui:
            return
        self._updating_ui = True
        self.slider_inertia.setValue(int(round(scale * 100)))
        self._updating_ui = False
        self._update_inertia_label(scale)

    def _apply_inertia_preset(self, scale: float) -> None:
        self.spin_inertia.setValue(scale)
        self.apply_inertia_scale()

    def apply_inertia_scale(self) -> None:
        scale = float(self.spin_inertia.value())
        params = [self.ros.make_double_param("inertia_psi_scale", scale)]
        self.ros.set_parameters_async("/attitude_control", params, self._log)

    # ------------------------------------------------------------------
    # Acciones: Trayectoria en Yaw
    # ------------------------------------------------------------------
    def _update_yaw_helper_labels(self) -> None:
        deg = math.degrees(self.spin_psi_max.value())
        self.lbl_psi_deg.setText(f"≈ {deg:.1f}°")
        t_psi = self.spin_t_psi.value()
        freq = (1.0 / t_psi) if t_psi > 0.0 else 0.0
        self.lbl_f_psi.setText(f"f = {freq:.3f} Hz")

    def _on_toggle_yaw_traj(self, checked: bool) -> None:
        if self._updating_ui:
            return
        self._set_yaw_trajectory_enabled(checked)

    def _set_yaw_trajectory_enabled(self, enabled: bool) -> None:
        prev_state = not enabled
        self.sw_yaw_traj.setChecked(enabled)
        self._style_traj_pill(self.lbl_yaw_traj_state, enabled)

        # Al iniciar Yaw, enviamos también los parámetros actuales configurados en la GUI
        if enabled:
            params: List[RosParameter] = [
                self.ros.make_double_param("psi_max_angle", self.spin_psi_max.value()),
                self.ros.make_double_param("T_psi", self.spin_t_psi.value()),
                self.ros.make_double_param("T_yaw", self.spin_t_yaw.value()),
                self.ros.make_bool_param("yaw_enable", True),
            ]
        else:
            params = [self.ros.make_bool_param("yaw_enable", False)]

        def _cb(ok: bool, msg: str) -> None:
            self._log(ok, msg)
            if not ok:
                self.sw_yaw_traj.setChecked(prev_state)
                self._style_traj_pill(self.lbl_yaw_traj_state, prev_state)

        self.ros.set_parameters_async(self._active_traj_node, params, _cb)

    def apply_yaw_trajectory_params(self) -> None:
        params = [
            self.ros.make_double_param("psi_max_angle", self.spin_psi_max.value()),
            self.ros.make_double_param("T_psi", self.spin_t_psi.value()),
            self.ros.make_double_param("T_yaw", self.spin_t_yaw.value()),
        ]
        self.ros.set_parameters_async(self._active_traj_node, params, self._log)


def main(args: Optional[List[str]] = None) -> int:
    rclpy.init(args=args)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("NeuralControlGUI")

    ros_node = GuiParameterClient()
    window = NeuralControlWindow(ros_node)
    window.show()

    # Permitir cierre limpio con Ctrl+C desde terminal
    signal.signal(signal.SIGINT, lambda *_a: app.quit())

    exit_code = 0
    try:
        exit_code = app.exec_()
    finally:
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
