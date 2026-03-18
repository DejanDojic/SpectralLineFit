import os
import numpy as np

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import QFileDialog, QMessageBox

def smart_format(x, threshold=1e-3, sig=6):
    """Smart number formatting for GUI display."""
    try:
        x = float(x)
    except Exception:
        return ""

    if x != 0.0 and abs(x) < threshold:
        return format(x, f".{sig}e")
    return format(x, f".{sig}g")


def set_lineedit_value(lineedit, value, threshold=1e-3, sig=3):
    """Write a numeric value into a QLineEdit using smart formatting."""
    lineedit.setText(smart_format(value, threshold=threshold, sig=sig))


def _set_select_points_mode(self, checked: bool):
    self.set_tool("select" if checked else None)


def _on_select_points_x(self, xmin, xmax):
    """Select fit points by X-range only (SpanSelector callback)."""
    x = getattr(self, "_x_current", None)
    if x is None:
        return

    x0, x1 = sorted([xmin, xmax])
    inside = (x >= x0) & (x <= x1)

    if not hasattr(self, "fit_selected_mask") or self.fit_selected_mask is None:
        self.fit_selected_mask = np.zeros(len(x), dtype=bool)

    # Additive selection
    self.fit_selected_mask = self.fit_selected_mask | inside

    self._apply_point_colors()
    self._update_fit_arrays_from_selection()


def clear_selected_points(self):
    """Clear all selected fit points and restore cyan colors."""
    # Nothing plotted yet
    if not hasattr(self, "_points_scatter") or self._points_scatter is None:
        return

    x = getattr(self, "_x_current", None)
    if x is None:
        return

    n = len(x)

    # Reset selection mask
    self.fit_selected_mask = np.zeros(n, dtype=bool)

    # Apply colors using the single color-manager (keeps baseline green if present)
    self._apply_point_colors()

    self._update_fit_arrays_from_selection()

def _set_clear_partial_mode(self, checked: bool):
    """Enable/disable partial-clear tool (SpanSelector subtract)."""
    self.set_tool("clearpartial" if checked else None)


def _on_clear_partial_points_x(self, xmin, xmax):
    """UNselect fit points by X-range only (SpanSelector callback)."""
    x = getattr(self, "_x_current", None)
    if x is None:
        return

    x0, x1 = sorted([xmin, xmax])
    inside = (x >= x0) & (x <= x1)

    if not hasattr(self, "fit_selected_mask") or self.fit_selected_mask is None:
        # nothing to unselect
        return

    # SUBTRACT selection only for already-selected points
    self.fit_selected_mask = self.fit_selected_mask & (~inside)

    self._apply_point_colors()
    self._update_fit_arrays_from_selection()



def _set_baseline_mode(self, checked: bool):
    """Enable/disable baseline selection tool."""
    self.set_tool("baseline" if checked else None)


def _on_select_baseline_points_x(self, xmin, xmax):
    """Select baseline points by X-range only (SpanSelector callback)."""
    x = getattr(self, "_x_current", None)
    if x is None:
        return

    x0, x1 = sorted([xmin, xmax])
    inside = (x >= x0) & (x <= x1)

    if not hasattr(self, "baseline_selected_mask") or self.baseline_selected_mask is None:
        self.baseline_selected_mask = np.zeros(len(x), dtype=bool)

    # Additive selection
    self.baseline_selected_mask = self.baseline_selected_mask | inside

    self._apply_point_colors()
    self._update_baseline_arrays_from_selection()

def clear_baseline_points(self):
    """Clear all selected baseline points and restore colors."""
    if not hasattr(self, "_points_scatter") or self._points_scatter is None:
        return

    x = getattr(self, "_x_current", None)
    if x is None:
        return

    n = len(x)
    self.baseline_selected_mask = np.zeros(n, dtype=bool)

    self._apply_point_colors()
    self._update_baseline_arrays_from_selection()

def _set_center_width_mode(self, checked: bool):
    """Enable/disable center-width tool (3 clicks)."""
    self.set_tool("centerwidth" if checked else None)


def _on_center_width_click(self, event):
    """
    Click 1: draw purple vline, write x into init_Height_entry
    Click 2: draw purple vline
    Click 3: draw purple vline, compute |x3-x2| -> write into
            init_ElectWidth_entry and init_GaussWidth_entry
    Further clicks ignored until cleared.
    """
    ax = self.canvas.ax

    # init storage
    if not hasattr(self, "_center_width_clicks"):
        self._center_width_clicks = []
    if not hasattr(self, "_center_width_lines"):
        self._center_width_lines = []

    # stop after 3 clicks
    if len(self._center_width_clicks) >= 3:
        return

    x = float(event.xdata)

    # draw vertical purple line
    line = ax.axvline(x, color=(0.6, 0.0, 0.8), linewidth=1.2, zorder=5)  # purple-ish
    self._center_width_lines.append(line)
    self._center_width_clicks.append(x)

    # Click 1 -> height entry
    if len(self._center_width_clicks) == 1:
        # write x coordinate
        # if your widget name is init_Height_entry (without underscore), use that:
        self.ui.init_Center_entry.setText(smart_format(x))

    # Click 3 -> width between click2 and click3
    if len(self._center_width_clicks) == 3:
        x2 = self._center_width_clicks[1]
        x3 = self._center_width_clicks[2]
        width = abs(x3 - x2)

        # write into both entries
        self.ui.init_ElectWidth_entry.setText(smart_format(width))
        self.ui.init_GaussWidth_entry.setText(smart_format(width))

    self.canvas.draw_idle()


def clear_center_width_clicks(self):
    """Remove purple vlines and clear stored clicks + related line edits."""
    # remove lines from axes
    if hasattr(self, "_center_width_lines"):
        for ln in self._center_width_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self._center_width_lines = []

    self._center_width_clicks = []

    # clear UI fields (optional, but usually wanted)

    self.ui.init_Height_entry.setText("")
    self.ui.init_Center_entry.setText("")

    self.ui.init_ElectWidth_entry.setText("")
    self.ui.init_GaussWidth_entry.setText("")

    self.canvas.draw_idle()



def _set_height_mode(self, checked: bool):
    """Enable/disable height tool (single click)."""
    self.set_tool("height" if checked else None)


def _on_height_click(self, event):
    """
    One click:
      - draw white cross at (x,y)
      - write y into init_Height entry
    """
    ax = self.canvas.ax
    x = float(event.xdata)
    y = float(event.ydata)

    # get baseline value from UI
    try:
        base = float(self.ui.init_Base_entry.text())
    except Exception:
        base = 0.0

    height = y - base

    # remove previous marker if exists
    if hasattr(self, "_height_marker") and self._height_marker is not None:
        try:
            self._height_marker.remove()
        except Exception:
            pass
        self._height_marker = None

    # draw white cross
    self._height_marker = ax.plot(
        [x], [y],
        marker="+",
        markersize=50,
        markeredgewidth=1,
        linestyle="None",
        color="white",
        zorder=6
    )[0]

    # write y into UI
    self.ui.init_Height_entry.setText(smart_format(height))

    self.canvas.draw_idle()

def clear_height_click(self):
    """Remove white cross and clear init_Height entry."""
    if hasattr(self, "_height_marker") and self._height_marker is not None:
        try:
            self._height_marker.remove()
        except Exception:
            pass
        self._height_marker = None

    self.ui.init_Height_entry.setText("")

    self.canvas.draw_idle()



def _update_fit_arrays_from_selection(self):
    # Build x_fit, y_fit, dy_fit arrays from the current selection mask.
    x = getattr(self, "_x_current", None)
    y = getattr(self, "_y_current", None)
    dy = getattr(self, "_dy_current", None)
    mask = getattr(self, "fit_selected_mask", None)

    if x is None or y is None or dy is None or mask is None:
        self.x_fit = None
        self.y_fit = None
        self.dy_fit = None
        return

    # If nothing selected, keep empty arrays (or None if you prefer)
    if mask.sum() == 0:
        self.x_fit = x[:0].copy()
        self.y_fit = y[:0].copy()
        self.dy_fit = dy[:0].copy()
        return

    self.x_fit = x[mask].copy()
    self.y_fit = y[mask].copy()
    self.dy_fit = dy[mask].copy()

def _apply_point_colors(self):
    """Apply per-point colors based on selection masks (fit=red, baseline=green)."""
    if not hasattr(self, "_points_scatter") or self._points_scatter is None:
        return

    x = getattr(self, "_x_current", None)
    if x is None:
        return

    n = len(x)
    cyan  = (0.0, 1.0, 1.0, 1.0)
    red   = (1.0, 0.0, 0.0, 1.0)
    green = (0.0, 1.0, 0.0, 1.0)

    fit_mask = getattr(self, "fit_selected_mask", None)
    base_mask = getattr(self, "baseline_selected_mask", None)

    if fit_mask is None:
        fit_mask = np.zeros(n, dtype=bool)
    if base_mask is None:
        base_mask = np.zeros(n, dtype=bool)

    colors = np.zeros((n, 4), dtype=float)
    colors[:, :] = cyan

    # Apply fit first, baseline second (baseline has priority if overlap)
    colors[base_mask, :] = green
    colors[fit_mask, :] = red      # fit has priority if overlap


    self._point_colors = colors
    self._points_scatter.set_facecolors(colors)
    self._points_scatter.set_edgecolors(colors)

    self.canvas.draw_idle()

def _update_baseline_arrays_from_selection(self):
    """Build x_base, y_base, dy_base arrays and update baseline mean in the UI."""
    x = getattr(self, "_x_current", None)
    y = getattr(self, "_y_current", None)
    dy = getattr(self, "_dy_current", None)
    mask = getattr(self, "baseline_selected_mask", None)

    if x is None or y is None or dy is None or mask is None:
        self.x_base = None
        self.y_base = None
        self.dy_base = None
        return

    if mask.sum() == 0:
        self.x_base = x[:0].copy()
        self.y_base = y[:0].copy()
        self.dy_base = dy[:0].copy()

        # Clear or set default in the line edit
        self.ui.init_Base_entry.setText("")
        return

    self.x_base = x[mask].copy()
    self.y_base = y[mask].copy()
    self.dy_base = dy[mask].copy()

    # Mean of selected baseline Y values
    base_mean = float(np.mean(self.y_base))

    set_lineedit_value(self.ui.init_Base_entry, base_mean)

def unmark_all(self):
    """
    One-click reset:
    - clear fit selection (line_button)
    - clear baseline selection (base_line_button)
    - clear center width marks (center_width_button)
    - clear height mark (height_button)
    - turn off any active tool/toggles
    """

    # 1) turn off active tool (also unchecks the known toggle buttons via set_tool)
    if hasattr(self, "set_tool"):
        self.set_tool(None)

    # 2) clear fit + baseline selections
    if hasattr(self, "clear_selected_points"):
        self.clear_selected_points()
    if hasattr(self, "clear_baseline_points"):
        self.clear_baseline_points()

    # 3) clear center-width + height (if those features exist)
    if hasattr(self, "clear_center_width_clicks"):
        self.clear_center_width_clicks()
    else:
        # fallback: remove possible stored center-width vlines
        if hasattr(self, "_center_width_lines"):
            for ln in self._center_width_lines:
                try:
                    ln.remove()
                except Exception:
                    pass
            self._center_width_lines = []
        if hasattr(self, "_center_width_clicks"):
            self._center_width_clicks = []

    if hasattr(self, "clear_height_click"):
        self.clear_height_click()
    else:
        # fallback: remove possible stored height marker
        if hasattr(self, "_height_marker") and self._height_marker is not None:
            try:
                self._height_marker.remove()
            except Exception:
                pass
            self._height_marker = None

    # 4) force redraw if needed
    if hasattr(self, "canvas"):
        self.canvas.draw_idle()






    


