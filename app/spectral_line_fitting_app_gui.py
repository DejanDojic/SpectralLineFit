import os
import numpy as np

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtCore import QSettings

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from app.spectral_line_fitting_GUI import Ui_MainWindow

from matplotlib.widgets import RectangleSelector, SpanSelector

from matplotlib.ticker import ScalarFormatter

import re
import numpy as np


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None):
        fig = Figure(facecolor="black")  # figure background
        self.ax = fig.add_subplot(111)

        # # Scientific notation formatter
        # formatter_x = ScalarFormatter(useMathText=True)
        # formatter_x.set_scientific(True)
        # formatter_x.set_powerlimits((3, 3))   # activate at 10^3

        # formatter_y = ScalarFormatter(useMathText=True)
        # formatter_y.set_scientific(True)
        # formatter_y.set_powerlimits((4, 4)) # activate at 10^3

        # self.ax.xaxis.set_major_formatter(formatter_x)
        # self.ax.yaxis.set_major_formatter(formatter_y)

        # # Force exponent text to be visible
        # self.ax.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))
        # self.ax.ticklabel_format(axis='y', style='sci', scilimits=(4, 4))

        # # Make exponent white (important on black background)
        # self.ax.xaxis.get_offset_text().set_color("white")
        # self.ax.yaxis.get_offset_text().set_color("white")

        # axes background
        self.ax.set_facecolor("black")

        # white axes styling
        self.ax.minorticks_on()
        self.ax.tick_params(axis='x', which='major', color='white', labelcolor='white', labelrotation=0, direction='in', length=7)
        self.ax.tick_params(axis='y', which='major', color='white', labelcolor='white', labelrotation=0, direction='in', length=7)
        self.ax.tick_params(axis='x', which='minor', color='white', labelcolor='white', labelrotation=0, direction='in', length=4)
        self.ax.tick_params(axis='y', which='minor', color='white', labelcolor='white', labelrotation=0, direction='in', length=4)

        # self.ax.set_xlabel('x', font='Times New Roman', fontstyle='italic', fontsize=10, fontweight='light')
        # self.ax.set_ylabel('Intensity (a.u.)', font='Times New Roman', fontstyle='normal', fontsize=14, fontweight='light')

        # color of the axis
        for spine in self.ax.spines.values():
            spine.set_color("white")
        
        # use almost whole frame (no big margins)
        fig.subplots_adjust(left=0.06, right=0.995, bottom=0.08, top=0.995)

        super().__init__(fig)
        self.setParent(parent)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        from PyQt5.QtWidgets import QButtonGroup

        self.emitter_group = QButtonGroup(self)
        self.emitter_group.setExclusive(True)
        self.emitter_group.addButton(self.ui.Neutral_point)
        self.emitter_group.addButton(self.ui.Charged_point)

        def _bind_fix(check, entry):
            entry.setEnabled(check.isChecked())
            def _on_toggle(checked):
                entry.setEnabled(checked)
                if not checked:
                    entry.clear()

            check.toggled.connect(_on_toggle)

        _bind_fix(self.ui.FixBase_check, self.ui.EnterFixBase_entry)
        _bind_fix(self.ui.FixHeight_check, self.ui.EnterFixHeight_entry)
        _bind_fix(self.ui.FixCenter_check, self.ui.EnterFixCenter_entry)
        _bind_fix(self.ui.FixElectronWidth_check, self.ui.EnterFixElecWidth_entry)
        _bind_fix(self.ui.FixGaussWidth_check, self.ui.EnterFixGaussWidth_entry)
        _bind_fix(self.ui.FixR_check, self.ui.EnterFixR_entry)
        _bind_fix(self.ui.FixA_check, self.ui.EnterFixA_entry)


        # Persist settings (last import folder, etc.)
        self.settings = QSettings("SpectralLineFit", "LineFitGUI")

        # Data storage:
        # {full_path: {"x":..., "y":..., "dy":..., "has_dy": bool}}
        self.data = {}
        self.current_path = None

        # Put matplotlib canvas inside graph_frame
        self.canvas = MplCanvas(self.ui.graph_frame)
        layout = QtWidgets.QVBoxLayout(self.ui.graph_frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas)

        # Connect menu + combo
        self.ui.actionImport_Data_2.triggered.connect(self.import_data)
        self.ui.all_files_combo.currentIndexChanged.connect(self.on_file_selected)

        self.ui.actionSave_Fit_Data_As.triggered.connect(self.save_fit_data_as)

        self.ui.actionSave_Fitted_Points_As.triggered.connect(self.save_fitted_points_as)

        self.ui.actionExit_3.triggered.connect(self.close)

        self.setWindowTitle("Spectral Line Fitting")

        # --- Keep original view for reset ---
        self._home_xlim = None
        self._home_ylim = None

        # --- Zoom mode: "x" or "xy" ---
        self.zoom_mode = None

        # --- ZoomX: select X-range only (no XY rectangle) ---
        self.zoom_x_selector = SpanSelector(
            self.canvas.ax,
            onselect=self._on_zoom_x_select,
            direction="horizontal",   # X-range selection
            useblit=True,
            props=dict(
                facecolor="none",
                edgecolor="white",
                linewidth=1.0,
                alpha=1.0,
            ),
        )
        self.zoom_x_selector.set_active(False)

        # --- ZoomXY: select both X and Y (rectangle) ---
        self.zoom_xy_selector = RectangleSelector(
            self.canvas.ax,
            onselect=self._on_zoom_xy_select,
            useblit=True,
            button=[1],               # left mouse
            interactive=False,        # no handles
            props=dict(
                facecolor="none",
                edgecolor="white",
                linewidth=1.0,
                linestyle="-",
                alpha=1.0,
            ),
            spancoords="pixels",
        )
        self.zoom_xy_selector.set_active(False)


        # Connect radio buttons
        self.ui.ZoomX.toggled.connect(self._set_zoom_x)
        self.ui.ZoomXY.toggled.connect(self._set_zoom_xy)

        # --- View history system (for Back/Forward/Home navigation) ---
        self.view_history = []     # list of (xlim, ylim)
        self.view_index = -1       # pointer to current view

        # Connect navigation buttons
        self.ui.house_icon.clicked.connect(self.reset_view)
        self.ui.Bakward_icon.clicked.connect(self.go_backward)
        self.ui.Forward_icon.clicked.connect(self.go_forward)

        # --- Pan mode state ---
        self.pan_active = False
        self._pan_press_event = None
        self._pan_start_xlim = None
        self._pan_start_ylim = None
        self._pan_start_xy_disp = None  # (x, y) in display/pixel coords

        # Connect pan toggle button
        self.ui.All_Directions_icon.toggled.connect(self._set_pan_mode)

        # Connect matplotlib mouse events (once)
        self._cid_press = self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self._cid_release = self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self._cid_motion = self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        # Connect "Save Figure" tool button
        self.ui.Save_Figure_icon.clicked.connect(self.save_figure)

        #Initialize rectangle selection tool for choosing fit points.
        self.select_mode_active = False

        # Rectangle selector for selecting points
        self.fit_points_selector = SpanSelector(
            self.canvas.ax,
            onselect=self._on_select_points_x,
            direction="horizontal",
            useblit=True,
            props=dict(
                facecolor=(1.0, 0.0, 0.0, 0.20),   # transparent red
                edgecolor=(1.0, 1.0, 1.0, 1.0),
                linewidth=1.0,
            ),
        )
        self.fit_points_selector.set_active(False)


        # Connect "line_button"
        self.ui.line_button.toggled.connect(self._set_select_points_mode)

        # Connect "clear_line_button"
        self.ui.clear_line_button.clicked.connect(self.clear_selected_points)

        # Initialize selection tool for choosing baseline points (green)
        self.baseline_selector = SpanSelector(
            self.canvas.ax,
            onselect=self._on_select_baseline_points_x,
            direction="horizontal",
            useblit=True,
            props=dict(
                facecolor=(0.0, 1.0, 0.0, 0.20),   # transparent green
                edgecolor=(1.0, 1.0, 1.0, 1.0),
                linewidth=1.0,
            ),
        )
        self.baseline_selector.set_active(False)


        self.ui.base_line_button.toggled.connect(self._set_baseline_mode)
        self.ui.clear_base_line_button.clicked.connect(self.clear_baseline_points)

        # Center/Width tool
        self.ui.center_width_button.toggled.connect(self._set_center_width_mode)
        self.ui.clear_center_width_button.clicked.connect(self.clear_center_width_clicks)

        # Height tool
        self.ui.height_button.toggled.connect(self._set_height_mode)
        self.ui.clear_height_button.clicked.connect(self.clear_height_click)

        # --- ClearPartial: drag to UNSELECT fit points in X-range ---
        self.clear_partial_selector = SpanSelector(
            self.canvas.ax,
            onselect=self._on_clear_partial_points_x,
            direction="horizontal",
            useblit=True,
            props=dict(
                facecolor=(1.0, 1.0, 1.0, 0.15),   # light transparent overlay
                edgecolor=(1.0, 1.0, 1.0, 1.0),
                linewidth=1.0,
            ),
        )
        self.clear_partial_selector.set_active(False)

        # Connect clear_partial_button (assumed checkable)
        self.ui.clear_partial_data_button.toggled.connect(self._set_clear_partial_mode)

        # Connect unmark_button
        self.ui.unmark_button.clicked.connect(self.unmark_all)

        # --- Fit engine + last fit state ---
        self.fit_engine = None
        self.last_fit_result = None
        self.last_fit_model = None
        self.last_fit_npoints = None
        self._fit_line = None
        self._fit_lines = []   # keep all drawn fits

        # --- Connect Gaussian Fit button ---
        self.ui.GaussFut_button.clicked.connect(self.run_gaussian_fit)

        self.ui.poly_fit_button.clicked.connect(self.run_poly_fit)

        self.ui.LorentzFit_button.clicked.connect(self.run_lorentz_fit)

        self.ui.Voigt_button.clicked.connect(self.run_voigt_fit)

        self.ui.K_profile_button.clicked.connect(self.run_k_profile_fit)

        self.ui.j_profile_button.clicked.connect(self.run_j_profile_fit)

        # --- Connect Fit Color button ---
        # default fit color
        self.fit_color = "#ffffff"
        
        self.ui.FitColor_button.clicked.connect(self.choose_fit_color)

        # --- Connect Fit Report button ---
        self.ui.FitReport_button.clicked.connect(self.show_fit_report)
        self._fit_report_window = None
        # --- Connect Replot button ---
        self.ui.replot_button.clicked.connect(self.replot_reset)

        self.ui.replot_button.clicked.connect(self.replot_reset)


# Import external handlers and attach them as MainWindow methods
from app.spectral_line_fitting_app_import_files_and_tools import (
    import_data,
    load_xy,
    on_file_selected,
    plot_xy,
    _update_coordinate_label,
    _set_zoom_x,
    _set_zoom_xy,
    _on_zoom_x_select,
    _on_zoom_xy_select,
    _push_view,
    _set_pan_mode,
    _on_mouse_press,
    _on_mouse_move,
    _on_mouse_release,
    reset_view,
    go_backward,
    go_forward,
    save_figure,
    set_tool,
)

MainWindow.import_data = import_data
MainWindow.load_xy = load_xy
MainWindow.on_file_selected = on_file_selected
MainWindow.plot_xy = plot_xy

MainWindow._update_coordinate_label = _update_coordinate_label
MainWindow._set_zoom_x = _set_zoom_x
MainWindow._set_zoom_xy = _set_zoom_xy
MainWindow._on_zoom_x_select = _on_zoom_x_select
MainWindow._on_zoom_xy_select = _on_zoom_xy_select

MainWindow._push_view = _push_view

MainWindow._set_pan_mode = _set_pan_mode
MainWindow._on_mouse_press = _on_mouse_press
MainWindow._on_mouse_move = _on_mouse_move
MainWindow._on_mouse_release = _on_mouse_release

MainWindow.reset_view = reset_view
MainWindow.go_backward = go_backward
MainWindow.go_forward = go_forward

MainWindow.save_figure = save_figure
MainWindow.set_tool = set_tool

from app.spectral_line_fitting_app_initialize_parameters import (
    _set_select_points_mode,
    _on_select_points_x,
    clear_selected_points,
    _set_baseline_mode,
    _on_select_baseline_points_x,
    clear_baseline_points,
    _update_fit_arrays_from_selection,
    _apply_point_colors,
    _update_baseline_arrays_from_selection,
    _set_center_width_mode,
    _on_center_width_click,
    clear_center_width_clicks,
    _set_height_mode,
    _on_height_click,
    clear_height_click,
    _set_clear_partial_mode,
    _on_clear_partial_points_x,
    unmark_all
)

MainWindow._set_select_points_mode = _set_select_points_mode
MainWindow._on_select_points_x = _on_select_points_x
MainWindow.clear_selected_points = clear_selected_points

MainWindow._set_baseline_mode = _set_baseline_mode
MainWindow._on_select_baseline_points_x = _on_select_baseline_points_x
MainWindow.clear_baseline_points = clear_baseline_points

MainWindow._set_center_width_mode = _set_center_width_mode
MainWindow._on_center_width_click = _on_center_width_click
MainWindow.clear_center_width_clicks = clear_center_width_clicks

MainWindow._set_height_mode = _set_height_mode
MainWindow._on_height_click = _on_height_click
MainWindow.clear_height_click = clear_height_click

MainWindow._update_fit_arrays_from_selection = _update_fit_arrays_from_selection
MainWindow._apply_point_colors = _apply_point_colors
MainWindow._update_baseline_arrays_from_selection = _update_baseline_arrays_from_selection

MainWindow._set_clear_partial_mode = _set_clear_partial_mode
MainWindow._on_clear_partial_points_x = _on_clear_partial_points_x

MainWindow.unmark_all = unmark_all

# --- Fit actions ---
from app.spectral_line_fitting_app_fit_actions import ( 
    run_poly_fit,
    run_gaussian_fit,
    run_lorentz_fit,
    run_voigt_fit,
    run_k_profile_fit,
    run_j_profile_fit,
    show_fit_report,
    replot_reset,
    choose_fit_color,
    save_fit_data_as,
    save_fitted_points_as
)

MainWindow.run_poly_fit = run_poly_fit
MainWindow.run_gaussian_fit = run_gaussian_fit
MainWindow.run_lorentz_fit = run_lorentz_fit
MainWindow.run_voigt_fit = run_voigt_fit
MainWindow.run_k_profile_fit = run_k_profile_fit
MainWindow.run_j_profile_fit = run_j_profile_fit
MainWindow.show_fit_report = show_fit_report
MainWindow.replot_reset = replot_reset
MainWindow.choose_fit_color = choose_fit_color
MainWindow.save_fit_data_as = save_fit_data_as
MainWindow.save_fitted_points_as = save_fitted_points_as