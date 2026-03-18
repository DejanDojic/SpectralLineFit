spectral_line_fitting_GUI.py je Python file generisan iz istoimenog spectral_line_fitting_GUI.ui file kreiranog u PyQt5 dizajneru. 
spectral_line_fitting_GUI.py sadrzi klasu class Ui_MainWindow(object) koja sadrzi sve widgete kreirane sa PyQt5 dizajneru
spectral_line_fitting_app_gui.py je Python file koji sadrzi dve klase class MplCanvas(FigureCanvas) koji sluzi za crtanje osa grafika kao i klasu class MainWindow(QtWidgets.QMainWindow) koja sluzi za aktivacju widgeta
kojima su dodeljenje funkcije iz spectral_line_fitting_app_import_files_and_tools.py, spectral_line_fitting_app_initialize_parameters.py i spectral_line_fitting_app_fit_actions

spectral_line_fitting_app_import_files_and_tools.py je .py file koji sadrzi:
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

spectral_line_fitting_app_initialize_parameters.py je .py file koji sadrzi:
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

main.py pokrece aplikaciju kroz cmd