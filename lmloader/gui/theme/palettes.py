"""Palette data and theme constants shared by the GUI stylesheets."""

# ---------------------------------------------------------------- palettes

PALETTES = {
    "dark": {
        "bg": "#0d1117",            # window / input background
        "surface": "#161b22",       # cards, groups, sidebar
        # Never washed by the wallpaper slider below — forms pages (settings/
        # logs) force these so the picture never bleeds through dense form fields.
        "surface_solid": "#161b22",
        "bg_solid": "#0d1117",
        "surface_hover": "#1c2129",
        "btn": "#21262d",
        "btn_hover": "#30363d",
        "border": "#30363d",
        "dim": "#484f58",           # disabled / placeholder
        "muted": "#8b949e",         # secondary text
        "fg": "#c9d1d9",
        "title": "#f0f6fc",
        "accent": "#58a6ff",
        # Tints are pre-composited onto `bg`, never "#RRGGBBAA": QColor reads an
        # 8-digit colour as #AARRGGBB, so "#1f6feb22" silently paints a 12%-alpha
        # *green* (#6FEB22). Anything translucent has to be mixed at authoring time.
        "accent_soft": "#0F1E33",         # bg + 13% #1f6feb
        "accent_surface": "#17283b",
        "accent_hover": "#112441",        # bg + 20% #1f6feb
        "accent_border": "#13305E",       # bg + 33% #1f6feb
        "green": "#3fb950",
        "green_bg": "#14271F",            # bg + 13% #3fb950
        "green_btn": "#238636",
        "green_btn_hover": "#2ea043",
        "red": "#f85149",
        "red_btn": "#da3633",
        "red_btn_hover": "#f85149",
        "red_bg": "#28161B",              # bg + 13% #da3633
        "red_border": "#441B1E",          # bg + 27% #da3633
        "warn": "#d29922",
        # memory-breakdown segments (monitor page): weights/kv/state reuse
        # accent/green/warn, these two have no existing semantic token.
        "mem_compute": "#a371f7",
        "mem_other": "#484f58",
        "mem_system": "#6E7681",
        "log_bg": "#0d1117",        # terminal log panel
        "log_fg": "#c9d1d9",
        # sidebar (dark rail) — dark theme keeps the same near-black rail
        "sidebar": "#0d1117",
        "sidebar_hover": "#21262d",
        "sidebar_fg": "#8b949e",
        "sidebar_active": "#1f6feb",
        "chip_bg": "#21262d",
        "chip_border": "#30363d",
        "btn_press": "#0d1117",           # pressed control fill
        "control_border": "#30363d",  # form-control outline
        "scroll_handle": "#30363d",
        "scroll_handle_hover": "#484f58",
        "bubble_user": "#0F1E33",         # bg + 13% #1f6feb
        "bubble_border": "#122A50",       # bg + 27% #1f6feb
        "sidebar_active_fg": "#58a6ff",
        "sidebar_fg_hover": "#c9d1d9",
        "grid": "#21262d",                       # gridlines / groove fill
        "on_accent": "#FFFFFF",             # text drawn on a filled accent
        "on_accent_disabled": "#484f58",
    },
    "light": {
        "bg": "#F5F6FA",            # app canvas
        "surface": "#FFFFFF",       # cards / panels
        # Never washed by the wallpaper slider — forms pages force these solid.
        "surface_solid": "#FFFFFF",
        "bg_solid": "#F5F6FA",
        "surface_hover": "#F8F9FC",
        "btn": "#FFFFFF",
        "btn_hover": "#F1F3F9",
        "border": "#E9ECF4",        # card + input border
        "dim": "#B3BAC8",           # placeholder / disabled
        "muted": "#5A6478",         # secondary text
        "fg": "#3A4154",            # body text
        "title": "#1A2032",         # headings
        "accent": "#2E6BE6",        # primary blue
        "accent_soft": "#EAF2FF",
        "accent_surface": "#F1F5FF",
        "accent_hover": "#4A82F0",
        "accent_border": "#C7DAFF",
        "green": "#1F9763",
        "green_bg": "#EAF7F0",
        "green_btn": "#22A06B",
        "green_btn_hover": "#1F9763",
        "red": "#E5484D",
        "red_btn": "#E5484D",
        "red_btn_hover": "#F0666A",
        "red_bg": "#FDECEC",
        "red_border": "#F7CDCF",
        "warn": "#E5853D",
        "mem_compute": "#7C3AED",
        "mem_other": "#B3BAC8",
        "mem_system": "#E4E8F1",
        "log_bg": "#0F1420",        # console-style log panel
        "log_fg": "#A9B1C6",
        # dark rail sidebar (design spec: sidebar stays dark in light theme)
        "sidebar": "#151A2C",
        "sidebar_hover": "#232A42",
        "sidebar_fg": "#8A93A8",
        "sidebar_active": "#2E6BE6",
        "chip_bg": "#F1F3F9",
        "chip_border": "#E4E8F1",
        "btn_press": "#E4E8F1",           # pressed control fill
        "control_border": "#E4E8F1",  # form-control outline
        "scroll_handle": "#DDE3EE",
        "scroll_handle_hover": "#C6CBD8",
        "bubble_user": "#E9F0FF",         # user message fill
        "bubble_border": "#D6E4FF",
        "sidebar_active_fg": "#FFFFFF",
        "sidebar_fg_hover": "#FFFFFF",
        "grid": "#F1F3F9",                       # gridlines / groove fill
        "on_accent": "#FFFFFF",             # text drawn on a filled accent
        "on_accent_disabled": "#FFFFFF",
    },
}

WALLPAPER_ROLES = ("bg", "surface", "surface_hover", "bubble_user", "chip_bg")
"""Tokens the 面板不透明度 slider washes while a background picture is painted.

These are the cards: bubbles, the composer, inputs, chips, hovers. Sliding them
down is the frosted look; at 100% they are solid and the picture is only
visible where nothing covers it. Text colours, borders and accents never wash.
"""

CANVAS_ROLES = ("bg", "surface")
"""Container fills that go fully see-through so the picture reads as the page.

Which widget is a *container* is not something a token can say — ``bg`` is also
the QLineEdit/QComboBox/QTableWidget fill — so pages ask :func:`canvas` for
their own backgrounds instead of ``c()``.
"""

FORMS_PANEL_FLOOR = 0.0
"""表单页（solidPanel=true）面板不透明度下限——现在不再钳制。

上一版把它设成 0.85 保文字对比度，但用户要的是"滑杆说多少就是多少"，
所以下限归零：表单页与浏览页用同一个 alpha。文字可读性交给用户自己权衡。
"""

TEXT_CONTRAST_FLOOR = 4.5
"""WCAG's body-text bar. Anything below it is what "字看不清" actually measures."""

SOFT_TEXT_FLOOR = 3.0
"""Secondary ink. Over a mid-grey painting, 4.5:1 forces body and secondary text
onto the same near-black, so the hierarchy is paid for with legibility it never
needed; 3.0 keeps 次要文字 visibly 次要."""

INK_FLOORS = {"muted": SOFT_TEXT_FLOOR, "dim": SOFT_TEXT_FLOOR}

# How much of the wallpaper the paint layer dims before any panel is drawn on
# top of it. A picture at strength 100 is composited as
#   mix(bg, picture, strength * (1 - WALLPAPER_SCRIM))
# so even a near-white photograph can never lift the real background above the
# surface colour the text tokens were balanced against. Without this, a bright
# wallpaper shows through the 50%-opaque cards and quietly breaks every 4.5:1
# guarantee the theme extractor made against the solid surface colour.
WALLPAPER_SCRIM = 0.5
