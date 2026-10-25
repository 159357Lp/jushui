"""Light theme stylesheet: a string.Template body filled from palette tokens."""

# ------------------------------------------------------------- light theme
# Design spec: light canvas, white cards (12px radius), blue accent #2E6BE6,
# dark rail sidebar (#151A2C) with a blue active pill.

LIGHT_QSS = r"""
QMainWindow {
    background-color: ${bg};
}

QWidget {
    color: ${fg};
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}

/* ---- dark rail sidebar (stays dark on purpose) ---- */
QSidebar, #sidebar {
    background-color: ${sidebar};
    border: none;
}

#sidebar QLabel {
    color: ${sidebar_fg};
    background: transparent;
}

#sidebar QPushButton {
    background-color: transparent;
    color: ${sidebar_fg};
    border: none;
    border-radius: 10px;
    padding: 10px 14px;
    text-align: left;
    font-size: 14px;
}

#sidebar QPushButton:hover {
    background-color: ${sidebar_hover};
    color: ${sidebar_fg_hover};
}

#sidebar QPushButton[active="true"] {
    background-color: ${sidebar_active};
    color: ${sidebar_active_fg};
    border: none;
}

/* Collapsed rail: centered glyphs, no side padding */
#sidebar QPushButton[rail="true"] {
    padding: 10px 0;
    text-align: center;
    font-size: 15px;
}

#sidebar QPushButton#sidebarToggle {
    background-color: transparent;
    color: ${sidebar_fg};
    border: none;
    border-radius: 10px;
    font-size: 17px;
    text-align: left;
    padding: 4px 14px;
}

#sidebar QPushButton#sidebarToggle:hover {
    background-color: ${sidebar_hover};
    color: ${sidebar_fg_hover};
}

#sidebar QPushButton#sidebarToggle[rail="true"] {
    padding: 4px 0;
    text-align: center;
}

/* ---- cards ---- */
QGroupBox {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 12px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: ${title};
}

#modelCard {
    background-color: ${surface_solid};
    border: 1px solid ${border};
    border-radius: 12px;
}

#modelCard:hover {
    background-color: ${surface_solid};
    border-color: ${accent_border};
}

/* Generic white card used by pages that group controls outside a QGroupBox
   (e.g. the download page's manual-fetch panel). */
QFrame#card {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 12px;
}

/* ---- buttons ---- */
QPushButton {
    background-color: ${btn};
    color: ${fg};
    border: 1px solid ${control_border};
    border-radius: 10px;
    padding: 0 14px;
    min-height: 32px;
    font-size: 13px;
}

QPushButton:hover {
    background-color: ${btn_hover};
    border-color: ${accent_border};
}

QPushButton:pressed {
    background-color: ${btn_press};
}

QPushButton:disabled {
    color: ${dim};
    border-color: ${border};
    background-color: ${surface_hover};
}

QPushButton#primary {
    background-color: ${accent};
    border-color: ${accent};
    color: ${on_accent};
    font-weight: bold;
}

QPushButton#primary:hover {
    background-color: ${accent_hover};
    border-color: ${accent_hover};
}

QPushButton#primary:disabled {
    background-color: ${accent_border};
    border-color: ${accent_border};
    color: ${on_accent_disabled};
}

QPushButton#danger {
    background-color: ${red_btn};
    border-color: ${red_btn};
    color: ${on_accent};
}

QPushButton#danger:hover {
    background-color: ${red_btn_hover};
    border-color: ${red_btn_hover};
}

/* ---- inputs ----
   Horizontal padding only. Fusion + QSS *vertical* padding mis-computes the
   text rect after a window resize and long text (e.g. a binary path) gets
   its glyphs clipped/overlapped; min-height keeps the height instead. */
QLineEdit {
    background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 10px;
    padding: 0 12px;
    min-height: 34px;
    color: ${fg};
    selection-background-color: ${accent_border};
}

/* Complex widgets: keep background/border, drop padding (see DARK_THEME). */
QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 10px;
    min-height: 34px;
    color: ${fg};
    selection-background-color: ${accent_border};
}

QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QComboBox QLineEdit {
    color: ${fg};
    selection-background-color: ${accent_border};
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    background-color: ${surface_hover};
    border: 1px solid ${control_border};
    border-top-right-radius: 9px;
    width: 18px;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: ${surface_hover};
    border: 1px solid ${control_border};
    border-bottom-right-radius: 9px;
    width: 18px;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: ${btn_hover};
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: ${accent};
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 10px;
    selection-background-color: ${accent_soft};
    selection-color: ${title};
    color: ${fg};
}

/* ---- tables ---- */
QTableWidget {
    background-color: ${surface};
    alternate-background-color: ${surface_hover};
    border: 1px solid ${border};
    border-radius: 12px;
    gridline-color: ${grid};
    selection-background-color: ${accent_soft};
    selection-color: ${title};
}

QTableWidget::item {
    padding: 6px;
}

QTableWidget::item:selected {
    background-color: ${accent_soft};
}

QHeaderView::section {
    background-color: ${surface_hover};
    color: ${muted};
    border: none;
    border-bottom: 1px solid ${border};
    padding: 10px 8px;
    font-weight: bold;
}

/* ---- text / scroll ---- */
QTextEdit, QTextEdit[readonly="true"] {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 12px;
    color: ${fg};
    selection-background-color: ${accent_border};
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: transparent;
}

QScrollBar:vertical {
    background-color: transparent;
    width: 10px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background-color: ${scroll_handle};
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: ${scroll_handle_hover};
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background-color: transparent;
    height: 10px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal {
    background-color: ${scroll_handle};
    border-radius: 5px;
    min-width: 30px;
}

/* ---- tabs ---- */
QTabWidget::pane {
    border: 1px solid ${border};
    border-radius: 12px;
    background-color: ${surface};
    top: -1px;
}

QTabBar::tab {
    background-color: transparent;
    color: ${muted};
    border: none;
    padding: 8px 16px;
    border-bottom: 2px solid transparent;
}

QTabBar::tab:selected {
    color: ${accent};
    border-bottom-color: ${accent};
}

QTabBar::tab:hover {
    color: ${title};
}

/* ---- progress ---- */
QProgressBar {
    background-color: ${border};
    border: none;
    border-radius: 4px;
    text-align: center;
    color: ${muted};
    height: 8px;
}

QProgressBar::chunk {
    background-color: ${green_btn};
    border-radius: 4px;
}

/* ---- labels ---- */
QLabel#title {
    font-size: 18px;
    font-weight: bold;
    color: ${title};
}

QLabel#subtitle {
    font-size: 12px;
    color: ${muted};
}

QLabel#status-loaded {
    color: ${green};
    font-weight: bold;
}

QLabel#status-unloaded {
    color: ${muted};
}

QLabel#status-loading {
    color: ${warn};
}

QLabel#status-failed {
    color: ${red};
}

QSplitter::handle {
    background-color: ${border};
}

QSplitter::handle:horizontal {
    width: 1px;
}

/* ---- chat ---- */
#chat_input {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 14px;
    padding: 12px;
    color: ${fg};
}

#chat_input:focus {
    border-color: ${accent};
}

#message_user {
    background-color: ${bubble_user};
    border: none;
    border-radius: 14px;
    padding: 12px;
}

#message_assistant {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 14px;
    padding: 12px;
}

/* 壁纸分页纪律：表单密集型页置 solidPanel=true 后沿用同一档面板不透明度（见深色主题同款）。 */
*[solidPanel="true"] {
    background-color: ${bg_forms};
}

*[solidPanel="true"] QGroupBox {
    background-color: ${surface_forms};
}

*[solidPanel="true"] QLineEdit,
*[solidPanel="true"] QSpinBox,
*[solidPanel="true"] QDoubleSpinBox,
*[solidPanel="true"] QComboBox,
*[solidPanel="true"] QTableWidget,
*[solidPanel="true"] QTextEdit {
    background-color: ${surface_forms};
}

*[solidPanel="true"] QScrollArea,
*[solidPanel="true"] QScrollArea > QWidget > QWidget {
    background-color: ${bg_forms};
}
"""
