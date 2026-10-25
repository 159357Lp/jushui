"""Dark theme stylesheet: a string.Template body filled from palette tokens."""

DARK_QSS = r"""
QMainWindow {
    background-color: ${bg};
}

QWidget {
    color: ${fg};
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}

QSidebar, #sidebar {
    background-color: ${surface};
    border: none;
}

#sidebar QPushButton {
    background-color: transparent;
    color: ${sidebar_fg};
    border: none;
    border-radius: 6px;
    padding: 10px 16px;
    text-align: left;
    font-size: 14px;
}

#sidebar QPushButton:hover {
    background-color: ${btn};
    color: ${sidebar_fg_hover};
}

#sidebar QPushButton[active="true"] {
    background-color: ${accent_soft};
    color: ${sidebar_active_fg};
    border-left: 3px solid ${accent};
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
    border-radius: 6px;
    font-size: 17px;
    text-align: left;
    padding: 4px 14px;
}

#sidebar QPushButton#sidebarToggle:hover {
    background-color: ${btn};
    color: ${sidebar_fg_hover};
}

#sidebar QPushButton#sidebarToggle[rail="true"] {
    padding: 4px 0;
    text-align: center;
}

QGroupBox {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: ${accent};
}

#modelCard {
    background-color: ${surface_solid};
    border: 1px solid ${border};
    border-radius: 8px;
}

#modelCard:hover {
    background-color: ${surface_solid};
    border-color: ${muted};
}

QFrame#card {
    background-color: ${surface};
    border: 1px solid ${border};
    border-radius: 8px;
}

QPushButton {
    background-color: ${btn};
    color: ${fg};
    border: 1px solid ${control_border};
    border-radius: 6px;
    padding: 0 12px;
    min-height: 30px;
    font-size: 13px;
}

QPushButton:hover {
    background-color: ${btn_hover};
    border-color: ${muted};
}

QPushButton:pressed {
    background-color: ${btn_press};
}

QPushButton:disabled {
    color: ${dim};
    border-color: ${btn};
}

QPushButton#primary {
    background-color: ${green_btn};
    border-color: ${green_btn_hover};
    color: ${on_accent};
    font-weight: bold;
}

QPushButton#primary:hover {
    background-color: ${green_btn_hover};
}

QPushButton#primary:disabled {
    background-color: ${btn};
    color: ${on_accent_disabled};
}

QPushButton#danger {
    background-color: ${red_btn};
    border-color: ${red};
    color: ${on_accent};
}

QPushButton#danger:hover {
    background-color: ${red_btn_hover};
}

/* Horizontal padding only. Fusion + QSS *vertical* padding mis-computes the
   text rect after a window resize and long text (e.g. a binary path) gets
   its glyphs clipped/overlapped; min-height keeps the height instead. */
QLineEdit {
    background-color: ${bg};
    border: 1px solid ${control_border};
    border-radius: 6px;
    padding: 0 8px;
    min-height: 30px;
    color: ${fg};
    selection-background-color: ${sidebar_active};
}

/* QSpinBox/QComboBox are complex widgets (border + editor + buttons). A QSS
   padding on the whole widget makes the Fusion style mis-compute the inner
   editor rect; after a window resize the value text is then painted into a
   wrong/clipped rect and its glyphs come out corrupted (999 -> "uuu").
   So: keep background/border, drop the padding. */
QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: ${bg};
    border: 1px solid ${control_border};
    border-radius: 6px;
    min-height: 30px;
    color: ${fg};
    selection-background-color: ${sidebar_active};
}

/* On Windows the native style can override the text color of the line
   edit embedded inside QSpinBox/QComboBox (values become black on the dark
   background and invisible). With the Fusion style the top-level color rule
   is honoured, and overriding the inner editor's background/border is
   harmful: Qt's documented widget-rendering issue with sub-control
   backgrounds makes the inner text vanish after a window resize. So we only
   pin the color here. */
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QComboBox QLineEdit {
    color: ${fg};
    selection-background-color: ${sidebar_active};
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    background-color: ${btn};
    border: 1px solid ${control_border};
    border-top-right-radius: 5px;
    width: 18px;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: ${btn};
    border: 1px solid ${control_border};
    border-bottom-right-radius: 5px;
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
    selection-background-color: ${sidebar_active};
    color: ${fg};
}

QTableWidget {
    background-color: ${bg};
    alternate-background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 8px;
    gridline-color: ${btn};
    selection-background-color: ${accent_hover};
}

QTableWidget::item {
    padding: 6px;
}

QTableWidget::item:selected {
    background-color: ${accent_hover};
}

QHeaderView::section {
    background-color: ${surface};
    color: ${muted};
    border: none;
    border-bottom: 1px solid ${border};
    padding: 8px 6px;
    font-weight: bold;
}

QTextEdit, QTextEdit[readonly="true"] {
    background-color: ${bg};
    border: 1px solid ${control_border};
    border-radius: 8px;
    color: ${fg};
    selection-background-color: ${sidebar_active};
}

QScrollArea {
    background-color: ${bg};
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: transparent;
}

QScrollBar:vertical {
    background-color: ${bg};
    width: 8px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background-color: ${scroll_handle};
    border-radius: 4px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: ${scroll_handle_hover};
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background-color: ${bg};
    height: 8px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background-color: ${scroll_handle};
    border-radius: 4px;
    min-width: 30px;
}

QTabWidget::pane {
    border: 1px solid ${control_border};
    border-radius: 8px;
    background-color: ${bg};
}

QTabBar::tab {
    background-color: ${surface};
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
    color: ${fg};
    background-color: ${btn};
}

QProgressBar {
    background-color: ${btn};
    border: none;
    border-radius: 4px;
    text-align: center;
    color: ${fg};
    height: 8px;
}

QProgressBar::chunk {
    background-color: ${green_btn};
    border-radius: 4px;
}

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
    background-color: ${btn};
}

QSplitter::handle:horizontal {
    width: 1px;
}

#chat_input {
    background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 8px;
    padding: 10px;
    color: ${fg};
}

#chat_input:focus {
    border-color: ${accent};
}

#message_user {
    background-color: ${bubble_user};
    border: 1px solid ${bubble_border};
    border-radius: 8px;
    padding: 10px;
}

#message_assistant {
    background-color: ${surface};
    border: 1px solid ${control_border};
    border-radius: 8px;
    padding: 10px;
}

/* 壁纸分页纪律：表单密集型页置 solidPanel=true 后沿用同一档面板不透明度
   （surface_forms/bg_forms 不再有下限）；浏览型页不受影响。 */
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
