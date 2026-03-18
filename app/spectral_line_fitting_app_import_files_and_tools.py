import os
import numpy as np

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from matplotlib.figure import Figure

from matplotlib.ticker import ScalarFormatter

def import_data(self):
    last_dir = self.settings.value("last_dir", "")

    paths, _ = QFileDialog.getOpenFileNames(
        self,
        "Import Data (x,y or x,y,dy columns)",
        last_dir,
        "Data files (*.txt *.dat *.csv);;All files (*.*)"
    )
    if not paths:
        return
    
    # --- RESET EVERYTHING on each import ---
    self.data.clear()
    self.current_path = None
    self.ui.all_files_combo.blockSignals(True)
    self.ui.all_files_combo.clear()
    self.ui.all_files_combo.blockSignals(False)

    loaded_any = False
    for p in paths:
        try:
            x, y, dy, has_dy = self.load_xy(p)
            self.data[p] = {"x": x, "y": y, "dy": dy, "has_dy": has_dy}
            loaded_any = True
        except Exception as e:
            QMessageBox.warning(
                self,
                "Import error",
                f"Could not load:\n{p}\n\nReason:\n{e}"
            )

    if not loaded_any:
        return

    # Remember folder
    folder = os.path.dirname(paths[0])
    self.settings.setValue("last_dir", folder)

    # Refresh combo with basenames (keep full paths as itemData)
    self.ui.all_files_combo.blockSignals(True)
    self.ui.all_files_combo.clear()
    for p in self.data.keys():
        self.ui.all_files_combo.addItem(os.path.basename(p), p)
    self.ui.all_files_combo.blockSignals(False)

    # Auto-select first file
    self.ui.all_files_combo.setCurrentIndex(0)
    self.on_file_selected(0)


def load_xy(self, path: str):
    """
    Header-safe loader:
    - Supports 2 or 3 columns: x y [dy]
    - Skips header/garbage lines automatically
    - Auto-detects delimiter: whitespace, comma, semicolon
    - If dy missing -> ones and has_dy=False
    """

    # --- delimiter autodetect from first non-empty, non-comment line
    delim = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # If it contains comma or semicolon, treat it as delimiter
            if "," in s:
                delim = ","
            elif ";" in s:
                delim = ";"
            else:
                delim = None  # whitespace/tab
            break

    # --- read everything, "invalid" becomes NaN
    arr = np.genfromtxt(
        path,
        delimiter=delim,
        comments="#",
        dtype=float,
        invalid_raise=False
    )

    # genfromtxt returns 1D if only one numeric row; force 2D
    if arr.ndim == 1:
        arr = np.atleast_2d(arr)

    if arr.shape[1] < 2:
        raise ValueError("File must contain at least 2 numeric columns: x y (optional 3rd: dy).")

    # --- drop rows with NaN in first two columns (headers / bad lines)
    mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    arr = arr[mask]

    if arr.size == 0:
        raise ValueError("No numeric data found (after skipping header/invalid lines).")

    x = arr[:, 0]
    y = arr[:, 1]

    if arr.shape[1] >= 3 and np.isfinite(arr[:, 2]).any():
        dy = arr[:, 2]
        # if some dy are NaN, replace with 1
        dy = np.where(np.isfinite(dy) & (dy > 0), dy, 1.0)
        has_dy = True
    else:
        dy = np.ones_like(y, dtype=float)
        has_dy = False

    return x, y, dy, has_dy


def on_file_selected(self, index: int):
    if index < 0:
        return

    path = self.ui.all_files_combo.itemData(index)
    if not path or path not in self.data:
        return

    self.current_path = path
    d = self.data[path]

    self.plot_xy(d["x"], d["y"], d["dy"], d["has_dy"])

    # Window title = current filename
    self.setWindowTitle(os.path.basename(path))

def plot_xy(self, x, y, dy, has_dy: bool):
    ax = self.canvas.ax
    ax.clear()

    # # Scientific notation formatter
    # formatter_x = ScalarFormatter(useMathText=True)
    # formatter_x.set_scientific(True)
    # formatter_x.set_powerlimits((4, 4))   # activate at 10^3

    # formatter_y = ScalarFormatter(useMathText=True)
    # formatter_y.set_scientific(True)
    # formatter_y.set_powerlimits((4, 4)) # activate at 10^3

    # ax.xaxis.set_major_formatter(formatter_x)
    # ax.yaxis.set_major_formatter(formatter_y)

    # # # Force exponent text to be visible
    # # ax.ticklabel_format(axis='x', style='sci', scilimits=(4, 4))
    # # ax.ticklabel_format(axis='y', style='sci', scilimits=(4, 4))

    # # Make exponent white (important on black background)
    # ax.xaxis.get_offset_text().set_color("white")
    # ax.yaxis.get_offset_text().set_color("white")

    # ax.yaxis.get_offset_text().set_visible(True)
    # ax.yaxis.set_offset_position('left')

    ax.set_facecolor("black")
    ax.minorticks_on()
    ax.tick_params(axis='x', which='major', color='white', labelcolor='white', labelrotation=0, direction='in', length=7)
    ax.tick_params(axis='y', which='major', color='white', labelcolor='white', labelrotation=0, direction='in', length=7)
    ax.tick_params(axis='x', which='minor', color='white', labelcolor='white', labelrotation=0, direction='in', length=4)
    ax.tick_params(axis='y', which='minor', color='white', labelcolor='white', labelrotation=0, direction='in', length=4)

    ax.set_xlabel('wavelength (nm)', font='Times New Roman', fontstyle='normal', fontsize=12, fontweight='light', loc='right')
    ax.xaxis.label.set_color("white")
    ax.set_ylabel('Intensity', font='Times New Roman', fontstyle='normal', fontsize=12, fontweight='light', loc='top')
    ax.yaxis.label.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("white")

    cyan = (0.0, 1.0, 1.0)

    # --- Store current data for selection tools ---
    self._x_current = x
    self._y_current = y
    self._dy_current = dy
    self._has_dy_current = has_dy

    # --- Create per-point facecolors (default = cyan) ---
    n = len(x)
    self._point_colors = np.zeros((n, 4), dtype=float)
    self._point_colors[:, :] = (cyan[0], cyan[1], cyan[2], 1.0)

    # --- Draw error bars only as lines (no markers), then draw points as scatter ---
    if has_dy:
        ax.errorbar(
            x, y, yerr=dy,
            fmt="none",          # IMPORTANT: no markers here
            capsize=2,
            elinewidth=0.6,
            ecolor=cyan,
            zorder=1
        )

    # Points as scatter so we can recolor individual points
    self._points_scatter = ax.scatter(
        x, y,
        s=3**2,
        facecolors=self._point_colors,
        edgecolors=self._point_colors,
        linewidths=0.5,
        zorder=2
    )


    self.canvas.draw()

    # Refresh selector backgrounds for blitting after redraw
    if hasattr(self, "zoom_x_selector"):
        self.zoom_x_selector.update_background(None)
    if hasattr(self, "zoom_xy_selector"):
        self.zoom_xy_selector.update_background(None)

    # Initialize view history AFTER a new plot (important for reset/back)
    self.view_history = []
    self.view_index = -1
    self._push_view()

    # Reset selection state for the newly plotted file
    self.fit_selected_mask = np.zeros(n, dtype=bool)

    # Initialize arrays used later for fitting (empty selection at start)
    self._update_fit_arrays_from_selection()

    self.baseline_selected_mask = np.zeros(n, dtype=bool)
    self._apply_point_colors()
    self._update_baseline_arrays_from_selection()


def _update_coordinate_label(self, event):
    """Update coordinate label with current mouse position over the axes."""
    # If the mouse is not over the plot, show default text
    if event.inaxes != self.canvas.ax or event.xdata is None or event.ydata is None:
        self.ui.coordinates_label.setText("X:    Y:")
        return

    # Format numbers (adjust decimals if you want)
    self.ui.coordinates_label.setText(f"X: {event.xdata:.6g}       Y: {event.ydata:.6g}")


def _set_zoom_x(self, checked: bool):
    self.set_tool("zoomx" if checked else None)


def _set_zoom_xy(self, checked: bool):
    self.set_tool("zoomxy" if checked else None)


def _on_zoom_x_select(self, xmin, xmax):
    """Zoom to the selected X-range (SpanSelector callback)."""
    if xmin is None or xmax is None:
        return

    ax = self.canvas.ax
    x0, x1 = sorted([xmin, xmax])

    # Ignore extremely small selections (optional, prevents accidental clicks)
    if abs(x1 - x0) < 1e-12:
        return

    ax.set_xlim(x0, x1)

    # Full redraw is more reliable than draw_idle with blitting
    self.canvas.draw()

    # Save view to history if available
    if hasattr(self, "_push_view"):
        self._push_view()

def _on_zoom_xy_select(self, eclick, erelease):
    """Zoom to the selected rectangle (RectangleSelector callback)."""
    if eclick.xdata is None or erelease.xdata is None:
        return
    if eclick.ydata is None or erelease.ydata is None:
        return

    ax = self.canvas.ax

    x0, x1 = sorted([eclick.xdata, erelease.xdata])
    y0, y1 = sorted([eclick.ydata, erelease.ydata])

    # Ignore extremely small selections (optional)
    if abs(x1 - x0) < 1e-12 or abs(y1 - y0) < 1e-12:
        return

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    self.canvas.draw()

    # Hide the selection artist so it does not remain visible after mouse release
    # (This prevents "sticking" artifacts with blitting.)
    try:
        self.zoom_xy_selector._selection_artist.set_visible(False)
    except Exception:
        pass

    self.canvas.draw_idle()

    if hasattr(self, "_push_view"):
        self._push_view()



def _push_view(self):
    """Save current axes limits into navigation history."""
    ax = self.canvas.ax
    view = (ax.get_xlim(), ax.get_ylim())

    # Do not store duplicates (prevents "stuck" feeling on Back)
    if self.view_history and self.view_history[-1] == view:
        return

    # If user changed view after going backward, drop forward history
    if self.view_index < len(self.view_history) - 1:
        self.view_history = self.view_history[:self.view_index + 1]

    self.view_history.append(view)
    self.view_index = len(self.view_history) - 1



def _set_pan_mode(self, checked: bool):
    self.set_tool("pan" if checked else None)

def _on_mouse_press(self, event):
    """Start panning on left mouse press when pan mode is active."""
    # --- center width tool click handling ---
    if getattr(self, "active_tool", None) == "centerwidth":
        if event.button == 1 and event.inaxes == self.canvas.ax and event.xdata is not None:
            if hasattr(self, "_on_center_width_click"):
                self._on_center_width_click(event)
        return
    
    # --- height tool click handling ---
    if getattr(self, "active_tool", None) == "height":
        if event.button == 1 and event.inaxes == self.canvas.ax and event.xdata is not None and event.ydata is not None:
            if hasattr(self, "_on_height_click"):
                self._on_height_click(event)
        return


    # existing pan logic
    if not self.pan_active:
        return
    if event.button != 1:
        return
    if event.inaxes != self.canvas.ax:
        return
    if event.x is None or event.y is None:
        return

    ax = self.canvas.ax
    self._pan_press_event = event
    self._pan_start_xlim = ax.get_xlim()
    self._pan_start_ylim = ax.get_ylim()
    self._pan_start_xy_disp = (event.x, event.y)



def _on_mouse_move(self, event):
    """Pan the axes while dragging the mouse."""
    # Update coordinate label on every mouse move
    if hasattr(self, "_update_coordinate_label"):
        self._update_coordinate_label(event)

    # Existing pan logic below (unchanged)
    if not self.pan_active:
        return
    """Pan the axes while dragging the mouse."""
    if not self.pan_active:
        return
    if self._pan_press_event is None:
        return
    if event.inaxes != self.canvas.ax:
        return
    if event.x is None or event.y is None:
        return

    ax = self.canvas.ax

    # Convert display (pixel) movement into data-space movement
    x0_disp, y0_disp = self._pan_start_xy_disp
    x1_disp, y1_disp = event.x, event.y

    inv = ax.transData.inverted()
    x0_data, y0_data = inv.transform((x0_disp, y0_disp))
    x1_data, y1_data = inv.transform((x1_disp, y1_disp))

    dx = x1_data - x0_data
    dy = y1_data - y0_data

    # Move in opposite direction so the plot follows the drag naturally
    xlim0, xlim1 = self._pan_start_xlim
    ylim0, ylim1 = self._pan_start_ylim

    ax.set_xlim(xlim0 - dx, xlim1 - dx)
    ax.set_ylim(ylim0 - dy, ylim1 - dy)

    self.canvas.draw_idle()


def _on_mouse_release(self, event):
    """Finish panning and store the new view in history."""
    if not self.pan_active:
        self._pan_press_event = None
        return
    if self._pan_press_event is None:
        return
    if event.button != 1:
        return

    self._pan_press_event = None

    # Save the new view into history (so Back/Forward works)
    if hasattr(self, "_push_view"):
        self._push_view()


def reset_view(self):
    """Reset to original view (first entry in history)."""
    if not self.view_history:
        return

    ax = self.canvas.ax
    xlim, ylim = self.view_history[0]

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    self.view_index = 0
    self.canvas.draw_idle()

def go_backward(self):
    """Go one step back in view history."""
    if self.view_index <= 0:
        return

    self.view_index -= 1

    ax = self.canvas.ax
    xlim, ylim = self.view_history[self.view_index]

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    self.canvas.draw_idle()

def go_forward(self):
    """Go one step forward in view history."""
    if self.view_index >= len(self.view_history) - 1:
        return

    self.view_index += 1

    ax = self.canvas.ax
    xlim, ylim = self.view_history[self.view_index]

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    self.canvas.draw_idle()

def save_figure(self):
    """Save the current Matplotlib figure exactly as shown on the canvas."""
    default_dir = self.settings.value("last_fig_dir", self.settings.value("last_dir", ""))
    default_name = "figure.png"
    if self.current_path:
        base = os.path.splitext(os.path.basename(self.current_path))[0]
        default_name = f"{base}.png"

    path, filt = QFileDialog.getSaveFileName(
        self,
        "Save Figure As",
        os.path.join(default_dir, default_name),
        "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff);;All files (*.*)"
    )
    if not path:
        return

    # Remember the folder for next time
    self.settings.setValue("last_fig_dir", os.path.dirname(path))

    fig = self.canvas.figure

    try:
        # Ensure the latest view is rendered before saving
        self.canvas.draw()

        # Save with the same background colors as the canvas
        fig.savefig(
            path,
            dpi=300,
            facecolor=fig.get_facecolor(),
            edgecolor=fig.get_edgecolor(),
            bbox_inches="tight"
        )
    except Exception as e:
        QMessageBox.warning(self, "Save error", f"Could not save figure:\n{path}\n\nReason:\n{e}")

def set_tool(self, mode: str | None):
    """
    Activate exactly one tool at a time.

    mode:
      None, "pan", "zoomx", "zoomxy", "select", "baseline", "centerwidth"
    """
    # --- remember active tool ---
    self.active_tool = mode

    # --- Disable all tools ---
    self.pan_active = False

    if hasattr(self, "zoom_x_selector"):
        self.zoom_x_selector.set_active(False)
    if hasattr(self, "zoom_xy_selector"):
        self.zoom_xy_selector.set_active(False)
    if hasattr(self, "fit_points_selector"):
        self.fit_points_selector.set_active(False)
    if hasattr(self, "baseline_selector"):
        self.baseline_selector.set_active(False)
    if hasattr(self, "clear_partial_selector"):
        self.clear_partial_selector.set_active(False)


    # --- Sync UI buttons (avoid recursive toggles) ---
    self.ui.All_Directions_icon.blockSignals(True)
    self.ui.ZoomX.blockSignals(True)
    self.ui.ZoomXY.blockSignals(True)
    self.ui.line_button.blockSignals(True)
    self.ui.base_line_button.blockSignals(True)
    self.ui.center_width_button.blockSignals(True)
    self.ui.height_button.blockSignals(True)
    self.ui.clear_partial_data_button.blockSignals(True)
    

    self.ui.All_Directions_icon.setChecked(mode == "pan")
    self.ui.ZoomX.setChecked(mode == "zoomx")
    self.ui.ZoomXY.setChecked(mode == "zoomxy")
    self.ui.line_button.setChecked(mode == "select")
    self.ui.base_line_button.setChecked(mode == "baseline")
    self.ui.center_width_button.setChecked(mode == "centerwidth")
    self.ui.height_button.setChecked(mode == "height")
    self.ui.clear_partial_data_button.setChecked(mode == "clearpartial")

    self.ui.All_Directions_icon.blockSignals(False)
    self.ui.ZoomX.blockSignals(False)
    self.ui.ZoomXY.blockSignals(False)
    self.ui.line_button.blockSignals(False)
    self.ui.base_line_button.blockSignals(False)
    self.ui.center_width_button.blockSignals(False)
    self.ui.height_button.blockSignals(False)
    self.ui.clear_partial_data_button.blockSignals(False)
    

    # --- Enable the chosen tool ---
    if mode == "pan":
        self.pan_active = True
    elif mode == "zoomx":
        self.zoom_x_selector.set_active(True)
    elif mode == "zoomxy":
        self.zoom_xy_selector.set_active(True)
    elif mode == "select":
        self.fit_points_selector.set_active(True)
    elif mode == "baseline":
        self.baseline_selector.set_active(True)
    elif mode == "centerwidth":
        # nothing to activate here; we handle clicks in _on_mouse_press
        pass
    elif mode == "height":
    # handled by click in _on_mouse_press
        pass

    elif mode == "clearpartial":
        self.clear_partial_selector.set_active(True)





