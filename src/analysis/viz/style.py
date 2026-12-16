"""
Figure style shared by every figure in the paper.

Figures are drawn at the size they are printed: the full text width of the RatPress page
(150 mm), so text keeps its intended size instead of being scaled down when included.
Text is set in Inter, the label typeface of the RatPress style, at 6-8 pt. The font files
are bundled in viz/fonts (SIL Open Font License, see fonts/LICENSE.txt).

Colours come from the Okabe-Ito palette, which stays distinguishable with the common forms
of colour blindness, apart from the magenta mean marker; sequential data use viridis.

Use the style with ``plt.rc_context(STYLE)`` and size figures with :func:`figure_size`.
"""

import re
from pathlib import Path

import numpy as np
from cycler import cycler
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.category import StrCategoryFormatter
from matplotlib.cm import ScalarMappable
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedFormatter
from matplotlib.transforms import Bbox

# ============================================================================
# Size
# ============================================================================
FULL_WIDTH_MM = 150
"""The text width of the RatPress page; every paper figure spans it."""

DOUBLE_COLUMN_MM = FULL_WIDTH_MM
"""The same width as FULL_WIDTH_MM, under the name most figure scripts use."""


# ============================================================================
# Typeface
# ============================================================================
FONT_DIRECTORY = Path(__file__).parent / "fonts"
for _font in sorted(FONT_DIRECTORY.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_font))


# ============================================================================
# Colours
# ============================================================================
REST = "#0072B2"
"""Blue: the resting-state condition."""
MOVIE = "#E69F00"
"""Orange: the movie-watching condition."""
CONDITION_COLORS = {"rest": REST, "movie": MOVIE}

CONNECTIVITY_COLORS = {"correlation": "#009E73", "fisher": "#CC79A7"}
"""Bluish green for Pearson correlation, reddish purple for the Fisher-Lee coefficient."""

VARIANCE_COLORS = ["#56B4E9", "#F0E442", "#CC79A7"]
"""Participant, condition and run components of a variance decomposition (bottom to top)."""

MEAN_COLOR = "#EE3377"
"""Magenta (Paul Tol's vibrant set) for a mean and its standard deviation drawn over a box plot,
so it stands apart from the black median and the box's own whiskers."""

LIGHT_GREY = "#D9D9D9"
"""Fill for neutral boxes such as the whole-brain value; light enough to stay light in print."""

NEUTRAL = "#6B6A66"
"""Grey for reference lines, surrogates and other secondary marks."""

SEQUENTIAL_CMAP = "viridis"


# ============================================================================
# Matplotlib settings
# ============================================================================
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Inter",
    "mathtext.it": "Inter:italic",
    "mathtext.bf": "Inter:bold",
    "mathtext.bfit": "Inter:bold",  # no bold italic is bundled; unused, but set so matplotlib does not warn
    "mathtext.sf": "Inter",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.titleweight": "semibold",
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "figure.titlesize": 8,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "#202020",
    "axes.labelcolor": "#202020",
    "text.color": "#202020",
    "xtick.color": "#202020",
    "ytick.color": "#202020",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "lines.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(
        color=[REST, MOVIE, "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", NEUTRAL]
    ),
    "image.cmap": SEQUENTIAL_CMAP,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Return a figure size in inches from millimetres."""
    if width_mm <= 0 or height_mm <= 0:
        raise ValueError(
            f"Figure size must be positive, got {width_mm} x {height_mm} mm"
        )
    return width_mm / 25.4, height_mm / 25.4


def label_panels(axes: list[Axes], fontsize: float = 8) -> None:
    """Letter the panels a, b, c, ... in bold at their top-left corners."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    if len(axes) > len(letters):
        raise ValueError(f"At most {len(letters)} panels can be lettered, got {len(axes)}")

    for letter, panel in zip(letters, axes):
        panel.text(
            -0.02,
            1.02,
            letter,
            transform=panel.transAxes,
            fontsize=fontsize,
            fontweight="bold",
            ha="right",
            va="bottom",
        )


def style_box(artists: dict, colour: str, alpha: float = 0.72) -> None:
    """Colour one box plot (the dict ``Axes.boxplot`` returns): the box filled with ``colour``,
    its outline, whiskers and caps in a darker shade of the same colour, so light fills
    (such as LIGHT_GREY) keep a visible outline."""
    line = tuple(0.55 * channel for channel in mcolors.to_rgb(colour))
    for box in artists["boxes"]:
        box.set(facecolor=mcolors.to_rgba(colour, alpha), edgecolor=line)
    for key in ("whiskers", "caps"):
        for artist in artists[key]:
            artist.set_color(line)


# One style for every box in the figures: median line, interquartile box, whiskers at the
# 5th and 95th percentiles, and a mean +/- s.d. diamond.
MEDIAN_COLOR = "black"
MEAN_MARKER_SIZE = 2.0


def stat_box(axis: Axes, position: float, values, colour: str, width: float = 0.6) -> float:
    """Draw one box of ``values`` at ``position`` in the shared style and return the top of
    what it draws (the 95th-percentile whisker or the mean + s.d., whichever is higher)."""
    values = np.asarray(values, dtype=float)
    artists = axis.boxplot(
        [values], positions=[position], widths=width, patch_artist=True, showfliers=False,
        whis=(5, 95), medianprops={"color": MEDIAN_COLOR, "linewidth": 1.1},
        whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7},
    )
    style_box(artists, colour, alpha=0.75)
    axis.errorbar(
        [position], [values.mean()], yerr=[values.std()],
        fmt="D", markersize=MEAN_MARKER_SIZE, markerfacecolor=MEAN_COLOR, markeredgecolor=MEAN_COLOR,
        ecolor=MEAN_COLOR, elinewidth=0.7, capsize=1.5, linewidth=0, zorder=5,
    )
    whisker_top = float(artists["caps"][1].get_ydata()[0])
    return max(whisker_top, values.mean() + values.std())


def box_legend_handles() -> list:
    """Legend entries for stat_box: the median line and the mean +/- s.d. diamond."""
    from matplotlib.lines import Line2D

    return [
        Line2D([0], [0], color=MEDIAN_COLOR, linewidth=1.1, label="Median"),
        Line2D([0], [0], marker="D", color=MEAN_COLOR, markersize=MEAN_MARKER_SIZE + 0.5, linewidth=0, label="Mean $\\pm$ s.d."),
    ]


def bar_number(value: float, decimals: int | None = None) -> str:
    """A number for a label inside a narrow bar: ``decimals`` places if given, otherwise
    two significant figures (scientific below 0.001)."""
    return f"{value:.{decimals}f}" if decimals is not None else format_number(value)


def spread_markers(axis, x, y, marker_area: float, min_separation: float = 1.07, iterations: int = 500):
    """Positions (in data units) at which to draw circular scatter markers so that no two
    overlap by more than a sliver: centres at least ``min_separation`` marker diameters
    apart on the page. Only markers that are too close move, each pair pushed apart
    symmetrically along the line joining them, so the displacement is the smallest that
    separates them. Call after the figure's layout is final (after ``canvas.draw()``),
    since the separation is measured in display pixels."""
    points = axis.transData.transform(np.column_stack([x, y]).astype(float))
    target = min_separation * np.sqrt(marker_area) * axis.figure.dpi / 72
    for _ in range(iterations):
        moved = False
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                delta = points[j] - points[i]
                distance = np.hypot(*delta)
                if distance >= target:
                    continue
                direction = delta / distance if distance > 1e-9 else np.array([1.0, 0.0])
                push = (target - distance) / 2 + 1e-3
                points[i] -= direction * push
                points[j] += direction * push
                moved = True
        if not moved:
            break
    spread = axis.transData.inverted().transform(points)
    return spread[:, 0], spread[:, 1]


FOOTNOTE_FONTSIZE = 5.5
FOOTNOTE_GAP_MM = 1.5


def footnote(figure, entries, x: float = 0.5) -> None:
    """A one-line key such as "0: Global   1: Control ..." just below everything else in
    the figure, in small grey text, read as a footnote rather than a legend. Call it last,
    right before saving: it measures where the figure's lowest element ends (the saved
    figure is cropped to its contents, see "savefig.bbox")."""
    figure.canvas.draw()
    height_in = figure.get_size_inches()[1]
    lowest_in = figure.get_tightbbox(figure.canvas.get_renderer()).y0
    figure.text(
        x, (lowest_in - FOOTNOTE_GAP_MM / 25.4) / height_in, "   ".join(entries),
        ha="center", va="top", fontsize=FOOTNOTE_FONTSIZE, color="0.25", gid="footnote",
    )


def stacked_colourbars(figure, cmaps, axes_above, label: str, bar_mm: float = 3.0,
                       gap_mm: float = 1.0, clearance_mm: float = 3.0) -> None:
    """Thin horizontal colour bars (0 to 1), one per colour map, stacked below
    ``axes_above`` and spanning their width, ``clearance_mm`` below their lowest label.
    Only the bottom bar carries tick labels and ``label``. Sizes are in mm, so the bars
    look the same in every figure. Needs the layout frozen first
    (``figure.set_layout_engine(None)``)."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    height_mm = figure.get_size_inches()[1] * 25.4
    left = min(axis.get_position().x0 for axis in axes_above)
    right = max(axis.get_position().x1 for axis in axes_above)
    lowest = min(axis.get_tightbbox(renderer).y0 for axis in axes_above) / figure.dpi * 25.4
    top_mm = lowest - clearance_mm
    for index, cmap in enumerate(cmaps):
        bottom_mm = top_mm - (index + 1) * bar_mm - index * gap_mm
        bar_axis = figure.add_axes([left, bottom_mm / height_mm, right - left, bar_mm / height_mm])
        mappable = ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
        colourbar = figure.colorbar(mappable, cax=bar_axis, orientation="horizontal")
        if index < len(cmaps) - 1:
            colourbar.ax.tick_params(labelbottom=False, length=0)
        else:
            colourbar.set_label(label)


# White text with a thin dark outline, readable on any fill, for numbers written inside
# coloured elements (variance segments, heatmap cells, network nodes).
def white_text() -> dict:
    """Text keyword arguments for outlined white text."""
    from matplotlib import patheffects
    return {"color": "white", "path_effects": [patheffects.withStroke(linewidth=0.6, foreground="0.1")]}


# Stacked bar segments smaller than this fraction are drawn but left unlabelled; the
# figure captions state the threshold.
SEGMENT_LABEL_THRESHOLD = 0.05


def fit_segment_labels(figure, gap_pt: float = 0.6) -> None:
    """Fit the numbers written inside stacked bar segments (texts with gid "segment").
    A segment below SEGMENT_LABEL_THRESHOLD loses its label. Every other label in the
    figure is set to one size: the largest at which a label fits inside a segment of
    exactly SEGMENT_LABEL_THRESHOLD, and inside the width of its bar, so that every
    labelled segment holds its numbers."""
    labelled = [axis for axis in figure.axes if any(text.get_gid() == "segment" for text in axis.texts)]
    if not labelled:
        return
    figure.canvas.draw()
    scale = 1.0
    kept = []
    for axis in labelled:
        to_display = axis.transData
        smallest_segment = abs(to_display.transform((0, SEGMENT_LABEL_THRESHOLD))[1] - to_display.transform((0, 0))[1])
        for text in [text for text in axis.texts if text.get_gid() == "segment"]:
            x, y = text.get_position()
            # A label sits at its segment's middle; on a boundary (a zero segment), the
            # thinnest segment there is its own.
            segment = min(
                (patch for patch in axis.patches
                 if patch.get_x() <= x <= patch.get_x() + patch.get_width()
                 and patch.get_y() <= y <= patch.get_y() + patch.get_height()),
                key=lambda patch: patch.get_height(),
                default=None,
            )
            if segment is None or segment.get_height() < SEGMENT_LABEL_THRESHOLD:
                text.remove()
                continue
            bar_width = abs(to_display.transform((segment.get_width(), 0))[0] - to_display.transform((0, 0))[0])
            # The drawn glyphs, not the line box around them, are what has to fit.
            glyphs = TextPath((0, 0), text.get_text(), size=text.get_fontsize(), prop=text.get_fontproperties()).get_extents()
            points = 72 / figure.dpi
            scale = min(scale, (smallest_segment * points - gap_pt) / glyphs.height, (bar_width * points - 2 * gap_pt) / glyphs.width)
            kept.append(text)
    for text in kept:
        text.set_fontsize(text.get_fontsize() * scale)


def centre_keys(figure) -> None:
    """Centre every figure-level legend (the key along the top) and footnote (the key
    along the bottom) horizontally on the figure's drawn content, so that once the saved
    figure is cropped to its contents and centred on the page, both keys sit centred on
    the page too. Freezes the layout, so call it last, right before saving."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    footnotes = [text for text in figure.texts if text.get_gid() == "footnote"]
    keys = list(figure.legends) + footnotes
    if not keys:
        return
    for key in keys:
        key.set_visible(False)
    content = figure.get_tightbbox(renderer)
    for key in keys:
        key.set_visible(True)
    if figure.get_layout_engine() is not None:
        figure.set_layout_engine("none")
    width_in, height_in = figure.get_size_inches()
    centre_x = (content.x0 + content.x1) / 2 / width_in
    for legend in figure.legends:
        box = legend.get_window_extent(renderer)
        centre_y = (box.y0 + box.y1) / 2 / (height_in * figure.dpi)
        legend.set_loc("center")
        legend.set_bbox_to_anchor((centre_x, centre_y), transform=figure.transFigure)
    for text in footnotes:
        text.set_x(centre_x)


def sentence_case(text: str) -> str:
    """Capitalise the first letter of a label ("fraction of variance" -> "Fraction of
    variance"), leaving maths, symbols such as "r = 0.38" (a one-letter first word) and
    labels that already start with a capital or a digit unchanged."""
    first_word = re.match(r"[a-z]+", text)
    if first_word is None or len(first_word.group(0)) < 2:
        return text
    return text[0].upper() + text[1:]


def sentence_case_labels(figure) -> None:
    """Put every axis label, title, legend entry and word tick label in the figure in
    sentence case, so the convention holds across figures without relying on each
    script's own strings."""
    for axis in figure.axes:
        for text in (axis.xaxis.label, axis.yaxis.label, axis.title, axis._left_title, axis._right_title):
            text.set_text(sentence_case(text.get_text()))
        for ticks in (axis.xaxis, axis.yaxis):
            formatter = ticks.get_major_formatter()
            if isinstance(formatter, FixedFormatter):
                formatter.seq = [sentence_case(str(label)) for label in formatter.seq]
            elif isinstance(formatter, StrCategoryFormatter):
                formatter._units = {sentence_case(label): value for label, value in formatter._units.items()}
        legend = axis.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_text(sentence_case(text.get_text()))
    for legend in figure.legends:
        for text in legend.get_texts():
            text.set_text(sentence_case(text.get_text()))


def save_figure(figure, path, **kwargs) -> None:
    """Save a figure in the paper's conventions: labels in sentence case
    (sentence_case_labels), keys centred on the content (centre_keys), numbers in bar
    segments fitted to their bars (fit_segment_labels), and the saved
    page exactly FULL_WIDTH_MM wide with the content centred on it, so that every
    figure, included at the text width, appears at its true size (a 6 pt label prints
    at 6 pt). Content wider than that is reported, since it would then be scaled down."""
    sentence_case_labels(figure)
    centre_keys(figure)
    fit_segment_labels(figure)
    if "bbox_inches" not in kwargs:
        figure.canvas.draw()
        content = figure.get_tightbbox(figure.canvas.get_renderer())
        width_in = FULL_WIDTH_MM / 25.4
        if content.width > width_in + 1e-3:
            print(f"Warning: {Path(path).name} content is {content.width * 25.4:.1f} mm wide, "
                  f"more than the {FULL_WIDTH_MM} mm text width")
        pad = plt_rc_pad()
        centre_x = (content.x0 + content.x1) / 2
        kwargs["bbox_inches"] = Bbox.from_extents(
            centre_x - width_in / 2, content.y0 - pad, centre_x + width_in / 2, content.y1 + pad,
        )
    figure.savefig(path, **kwargs)


def plt_rc_pad() -> float:
    """The vertical margin (inches) kept around a saved figure's content."""
    return STYLE["savefig.pad_inches"]


def format_number(value: float, significant_figures: int = 2) -> str:
    """Format a number for in-figure annotation, switching to mathtext scientific notation below 0.001.

    Plain ``f"{value:.2g}"`` drops significant trailing zeros and renders tiny values as Python-style "1.2e-05",
    which is not publication quality; this renders them as "$1.2\\times10^{-5}$" instead.
    """
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        exponent = int(np.floor(np.log10(abs(value))))
        mantissa = value / 10**exponent
        return f"${mantissa:.{significant_figures - 1}f}\\times10^{{{exponent}}}$"
    # "#" keeps significant trailing zeros (0.10, not 0.1) so values in one
    # figure share a precision; it also leaves a bare trailing "." on whole
    # numbers (e.g. "12."), which is removed.
    return f"{value:#.{significant_figures}g}".rstrip(".")
