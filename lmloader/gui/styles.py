"""Theme stylesheets for LM Loader GUI — dark + light, switchable at runtime.

Both stylesheets are ``string.Template`` bodies filled from a palette, so
`render_theme` / `apply_theme` can recolour the whole window from a token map
alone — that is how an image-derived theme gets injected. Add a colour to a
palette and reference it as ``${token}``; never paste a hex into the QSS, the
test suite fails on a hard-coded colour.

Pages that embed colors inside inline QSS should pull them from `c(name)`
instead of hard-coding, so a theme switch recolors them without rebuilding.

Design tokens follow the "LM Loader UI 重设计" spec:
  * light theme = light canvas (#F5F6FA) + white cards + blue accent (#2E6BE6)
    + DARK rail sidebar (#151A2C), 12px card radius, 10px control radius.
"""

from string import Template

from lmloader.gui.theme.palettes import (
    CANVAS_ROLES,
    FORMS_PANEL_FLOOR,
    INK_FLOORS,
    PALETTES as _PALETTES,
    SOFT_TEXT_FLOOR,
    TEXT_CONTRAST_FLOOR,
    WALLPAPER_ROLES,
    WALLPAPER_SCRIM,
)
from lmloader.gui.theme.qss_dark import DARK_QSS as _DARK_QSS
from lmloader.gui.theme.qss_light import LIGHT_QSS as _LIGHT_QSS


current_theme = "dark"


def c(name: str) -> str:
    """Theme-aware color lookup for inline QSS in pages."""
    return _PALETTES[current_theme].get(name, _PALETTES["dark"].get(name, "#000000"))


def canvas(role: str) -> str:
    """`role`'s colour, or a translucent wash while a picture is painted behind it.

    The wash follows the panel-opacity slider instead of being either fully
    transparent or fully solid: at 100% the canvas is the solid palette colour
    (an opaque panel really does cover the picture), at 30% the picture shows
    through 70%. Earlier this returned a flat ``transparent`` whenever a
    wallpaper was active, which made the slider look dead on pages whose
    backdrop is a canvas (chat: display / composer / sidebar).
    """
    if not (_wallpaper and role in CANVAS_ROLES):
        return c(role)
    alpha = float(_wallpaper.get("panel_alpha", 1.0))
    if alpha >= 1.0:
        return c(role)
    solid = hexify(c(role))
    r, g, b = (int(solid[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha:g})"


def hexify(value: str) -> str:
    """`rgba(r, g, b, a)` / `#RGB` / `#RRGGBB` → `#RRGGBB`, alpha dropped."""
    if value.startswith("rgba("):
        r, g, b = (int(part) for part in value[5:-1].split(",")[:3])
        return f"#{r:02X}{g:02X}{b:02X}"
    if value.startswith("#") and len(value) == 4:
        return "#" + "".join(ch * 2 for ch in value[1:])
    return value


def _rgb(value: str) -> tuple[int, int, int]:
    """Hex, ``rgba()`` or a token name as three channels."""
    value = value if value.startswith(("#", "rgba(")) else c(value)
    value = hexify(value)
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def mix(under: str, over: str, alpha: float) -> str:
    """`over` laid on top of `under` at `alpha`, returned as a solid #RRGGBB."""
    base, top = _rgb(under), _rgb(over)
    return "#{:02X}{:02X}{:02X}".format(
        *(round(base[i] + (top[i] - base[i]) * alpha) for i in range(3)))


def luminance(value: str) -> float:
    """WCAG relative luminance of a colour (sRGB, gamma-expanded)."""
    def channel(u8: int) -> float:
        v = u8 / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = _rgb(value)
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(ink: str, behind: str) -> float:
    """WCAG contrast ratio, 1.0 (invisible) to 21.0 (black on white)."""
    a, b = luminance(ink), luminance(behind)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def with_panel_alpha(tokens: dict, alpha: float) -> dict:
    """The paint view of a palette: the page canvas at `alpha`, every card solid.

    QSS gets the ``rgba()`` **function** form on purpose. An 8-digit hex would be
    read by Qt as ``#AARRGGBB`` — see ``tint`` — and the palette API can't carry
    alpha at all, so this dict is for stylesheets only.
    """
    if alpha >= 1.0:
        return dict(tokens)
    out = dict(tokens)
    for role in WALLPAPER_ROLES:
        value = out.get(role)
        if not value:
            continue
        r, g, b = (int(value[i:i + 2], 16) for i in (1, 3, 5))
        out[role] = f"rgba({r}, {g}, {b}, {alpha:g})"
    return out


def tint(colour: str, alpha: float, over: str = "bg") -> str:
    """`colour` washed over palette colour `over`, returned as a solid #RRGGBB.

    A "#RRGGBBAA" suffix is not usable in QSS: QColor reads the leading pair as
    alpha, so "#58a6ff22" paints a lime badge instead of a blue one. Washes are
    therefore mixed here, which also keeps them following a custom palette.
    `colour` may be a token name, a literal hex, or an ``rgba()`` value.
    """
    return mix(over, colour, alpha)


_QSS_TEMPLATES = {"dark": Template(_DARK_QSS), "light": Template(_LIGHT_QSS)}


def theme_tokens(name: str = "dark", overrides: dict | None = None) -> dict:
    """A complete token map: the palette of `name` with `overrides` on top."""
    tokens = dict(_PALETTES.get(name, _PALETTES["dark"]))
    if overrides:
        tokens.update({k: v for k, v in overrides.items() if v})
    return tokens


def render_theme(name: str = "dark", overrides: dict | None = None,
                 panel_alpha: float = 1.0) -> str:
    """Fill the stylesheet template with a palette.

    Raises KeyError if a token the template needs is missing, so a half-built
    custom palette fails loudly instead of shipping a half-coloured UI.
    """
    template = _QSS_TEMPLATES.get(name, _QSS_TEMPLATES["dark"])
    washed = with_panel_alpha(theme_tokens(name, overrides), panel_alpha)
    return template.substitute(forms_tokens(washed, panel_alpha))


def forms_tokens(tokens: dict, panel_alpha: float) -> dict:
    """表单页专用的 surface_forms / bg_forms。

    与 with_panel_alpha 洗出来的值一致；保留独立令牌只是为了 QSS 里
    solidPanel 规则还能单独覆盖（将来若要再引入下限，只改这里）。
    """
    out = dict(tokens)
    alpha = max(float(panel_alpha), FORMS_PANEL_FLOOR)
    if alpha >= 1.0:
        out["surface_forms"] = out["surface_solid"]
        out["bg_forms"] = out["bg_solid"]
        return out
    for src, dst in (("surface_solid", "surface_forms"), ("bg_solid", "bg_forms")):
        r, g, b = (int(out[src][i:i + 2], 16) for i in (1, 3, 5))
        out[dst] = f"rgba({r}, {g}, {b}, {alpha:g})"
    return out


DARK_THEME = render_theme("dark")
LIGHT_THEME = render_theme("light")
THEMES = {"dark": DARK_THEME, "light": LIGHT_THEME}


def build_palette(tokens: dict):
    """The token map as a ``QPalette`` — the stylesheet's blind spot.

    QSS only reaches the classes it names, and ``QDialog``/``QMessageBox``/``QMenu``/
    ``QToolTip`` are not in either template, so they fall back to the platform
    palette: a warning dialog painted #f3f3f3 in the dark theme. Whatever the
    stylesheet does not claim, the palette now covers.
    """
    from PySide6.QtGui import QColor, QPalette

    role, group = QPalette.ColorRole, QPalette.ColorGroup

    def colour(name: str):
        return QColor(tokens[name])

    palette = QPalette()
    pairs = (
        (role.Window, "bg"), (role.Base, "bg"), (role.Button, "btn"),
        (role.WindowText, "fg"), (role.Text, "fg"), (role.ButtonText, "fg"),
        (role.ToolTipBase, "surface"), (role.ToolTipText, "fg"),
        (role.Highlight, "accent"), (role.HighlightedText, "on_accent"),
        (role.Link, "accent"), (role.LinkVisited, "accent"),
        (role.PlaceholderText, "dim"), (role.BrightText, "red"),
    )
    for target, token in pairs:
        palette.setColor(target, colour(token))
    # A disabled control must not read as enabled: the shipped themes all have a
    # dedicated "dim" token for exactly this.
    for target in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(group.Disabled, target, colour("dim"))
    return palette


_wallpaper: dict | None = None


def set_wallpaper(state: dict | None):
    """Remember the active background picture for the paint layer and the sliders."""
    global _wallpaper
    _wallpaper = None if not state or not state.get("enabled") or not state.get("source") else {
        "source": str(state["source"]),
        "strength": min(max(float(state.get("strength", 0.55)), 0.0), 1.0),
        "panel_alpha": min(max(float(state.get("panel_alpha", 0.72)), 0.0), 1.0),
    }
    return _wallpaper


def wallpaper_state() -> dict | None:
    return _wallpaper


def ink_for(colour: str, behind: str, floor: float = TEXT_CONTRAST_FLOOR) -> str:
    """`colour` moved toward whichever extreme `behind` leaves room for.

    Only the colour itself moves, so a theme that already reads stays
    byte-identical and light ink over a pale painting comes out as its dark
    version — hue preserved, no new palette derived.
    """
    if contrast(colour, behind) >= floor:
        return colour
    best, best_ratio = colour, contrast(colour, behind)
    for target in ("#000000", "#FFFFFF"):
        for step in range(1, 21):
            candidate = mix(colour, target, step / 20)
            ratio = contrast(candidate, behind)
            if ratio >= floor:
                return candidate
            if ratio > best_ratio:
                best, best_ratio = candidate, ratio
    return best


def _visible(fill: str, art: str) -> str:
    """What a QSS background value actually leaves on screen over `art`."""
    if fill in ("transparent", "", "none"):
        return art
    if fill.startswith("rgba("):
        r, g, b, a = (part.strip() for part in fill[5:-1].split(","))
        return mix(art, "#{:02X}{:02X}{:02X}".format(int(r), int(g), int(b)), float(a))
    return fill


_artwork: str | None = None
_ink_cache: dict[tuple[str, str], str] = {}


def set_artwork(colour: str | None) -> None:
    """Publish the colour painted behind every panel; invalidates the ink cache."""
    global _artwork
    _artwork = colour
    _ink_cache.clear()


def artwork() -> str | None:
    return _artwork


def card_ink(fill: str, role: str = "fg") -> str:
    """`role`'s colour, resolved against what is *really* behind the glyphs.

    A token's hex is not the backdrop while a picture is painted: a container
    paints ``transparent`` (the picture is behind it) and a card paints
    ``rgba(r, g, b, .35)`` (its wash over the picture is). Text on a genuinely
    solid fill keeps the palette's ink untouched — that is the point: buttons,
    dialogs and menus do not sit on the painting and must not be recoloured by it.
    """
    colour = c(role)
    if _artwork is None:
        return colour
    key = (fill, role)
    if key not in _ink_cache:
        _ink_cache[key] = ink_for(colour, _visible(fill, _artwork),
                                  INK_FLOORS.get(role, TEXT_CONTRAST_FLOOR))
    return _ink_cache[key]


def canvas_ink(role: str = "fg") -> str:
    """Ink for text sitting on a :func:`canvas` container, i.e. on the picture."""
    return card_ink("transparent", role)


def artwork_colour(tokens: dict, state: dict | None) -> str | None:
    """The average colour the picture actually leaves on screen, or None.

    ``WallpaperHost`` fills with ``bg`` and then lays the painting on top at
    ``strength``, so the number text has to fight is that composite — not the
    file's own mean.
    """
    if not state:
        return None
    from lmloader.gui import wallpaper

    mean = wallpaper.average_colour(state["source"])
    if mean is None:
        return None
    # Mirror WallpaperHost.paintEvent: the picture is laid at `strength`, then a
    # bg-coloured scrim of WALLPAPER_SCRIM covers it, so the surviving picture
    # weight is strength * (1 - WALLPAPER_SCRIM). card_ink must model exactly
    # this composite or it will pick ink for a brighter background than reality.
    surviving = state["strength"] * (1.0 - WALLPAPER_SCRIM)
    return mix(tokens["bg"], mean, surviving)


def apply_theme(app, name: str, overrides: dict | None = None, wallpaper: dict | None = None,
                target=None):
    """Switch the running app's theme; safe to call anytime.

    `overrides` lets a custom palette ride on top of `name`'s base shape. The
    merged palette is published as "custom" so c() and the rail QSS in
    window.py resolve exactly the colours the stylesheet was rendered with.

    `wallpaper` turns on the background picture: the big surface tokens go
    translucent (``panel_alpha``) so the image painted by ``WallpaperHost`` reads
    through them, while text, borders and accents stay solid.

    `target` applies the stylesheet to ONE window instead of the whole app.
    Repolishing the app costs ~92ms (all top-levels, 400+ widgets); the same
    stylesheet on the window costs ~29ms. The wallpaper sliders use that for
    live preview and commit through the app-wide path once, so dialogs and
    menus end up themed too. A window left with a preview stylesheet must clear
    it (``setStyleSheet("")``) before the app-wide apply, or it keeps the stale
    preview QSS on top.
    """
    global current_theme
    state = set_wallpaper(wallpaper)
    panel = state["panel_alpha"] if state else 1.0
    hex_tokens = theme_tokens(name, overrides)
    set_artwork(artwork_colour(hex_tokens, state))
    if overrides or panel < 1.0:
        _PALETTES["custom"] = with_panel_alpha(hex_tokens, panel)
        current_theme = "custom"
    else:
        current_theme = name if name in THEMES else "dark"
    qss = render_theme(name, overrides, panel)
    if target is not None:
        target.setStyleSheet(qss)
    else:
        app.setStyleSheet(qss)
    # The QPalette can't carry alpha through QColor("#…"), and it only ever backs
    # dialogs/menus — those stay solid even when the main window is frosted.
    app.setPalette(build_palette(hex_tokens))
