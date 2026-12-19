"""The framework figure: from regional phase to modes, and what the modes show across the cohort.

Paper figure: vmle_framework.pdf.

The top row follows one recording of the representative participant (design.SUBJECT, its
first rest run) through the method:

a. the phase of every cortical region at four moments, the measured brain state;
b. an illustration of the state space and the trajectory, not a step of the method: every
   moment as a point in the Euclidean embedding (cos phi, sin phi), where the von
   Mises affinity is a Gaussian kernel, along its first three principal directions, with
   the trail of the 30 TR shown in a, its fade given by a colour bar over time;
c. the affinity between every pair of moments at bandwidth kappa, with a dial for kappa;
d. the first eigenvalues, falling in pairs, and the two modes they give, drawn as a stack
   of discs, with the phase and radius of both over the trail's 30 TR.

The bottom row gives the main cohort result, as cohort means over 177 participants, where a
network's coupling with a mode is the mean of its radius correlation and phase-locking, each
taken relative to that network's chance level, so 0 is chance:

e. each network's coupling with mode 1 and mode 2 at rest, during movie-watching and the
   difference, mapped onto the cortex;
f. every network's coupling with mode 1 against that with mode 2, with the two clusters of
   the second-order analysis. Networks are numbered, with a one-line key at the bottom.

Reads the participant's parcellated run (local HCP data), results/second_order_example/
selections.csv, results/second_order_coupling_summary/summary.csv and
results/chance_levels/summary.csv. Brains are drawn on the fsLR 32k inflated template
surface from TemplateFlow, cached in data/processing/atlases/fsLR/.

Usage
-----
    python figure_framework.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import h5py
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib import colors as mcolors
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Wedge
from matplotlib.transforms import Bbox, ScaledTranslation

from analysis.hcp_data import ATLAS, find_runs, load
from analysis.narrowband import prepare
from analysis.networks import NETWORK_FULL_NAME, NETWORK_NUMBER, NETWORKS_NUMBERED
from analysis.paths import ATLASES, REPO, publish_figure
from analysis.viz.style import FOOTNOTE_FONTSIZE, MOVIE, NEUTRAL, REST, STYLE, figure_size, spread_markers, white_text
from analysis.vmle import vmle
from analyse_second_order_clusters import CLUSTER_CMAPS, draw_marker_hull
from design import SUBJECT

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "framework"
DLABEL = ATLASES / "schaefer_tian" / f"{ATLAS}.dlabel.nii"
SURFACES = ATLASES / "fsLR"
SURFACE_URL = "https://templateflow.s3.amazonaws.com/tpl-fsLR/tpl-fsLR_den-32k_hemi-{h}_inflated.surf.gii"

RUN = "R1"
# The layout is designed on a 150 mm wide sheet (DESIGN_*), then placed inside a margin
# on the printed figure, which keeps the paper's 150 mm width.
DESIGN_WIDTH, DESIGN_HEIGHT = 150.0, 142.5
MARGIN = 3.0
SCALE = (150.0 - 2 * MARGIN) / DESIGN_WIDTH
WIDTH_MM, HEIGHT_MM = 150.0, DESIGN_HEIGHT * SCALE + 2 * MARGIN

# The moment marked throughout the top row, and the moments before it shown in a.
MOMENT = 420
STEP = 10
MOMENTS = [MOMENT - 3 * STEP, MOMENT - 2 * STEP, MOMENT - STEP, MOMENT]
# The trail in b and d, in TR, covering the moments shown in a. Times in the top row are
# shown from the start of the trail, so they run from 0 to TRAIL.
TRAIL = 3 * STEP
ORIGIN = MOMENT - TRAIL
# The bandwidth shown in c and d. It lies inside this recording's stable interval for the
# second order (checked in _recording), so both modes shown are modes there.
KAPPA = 0.40
# The top and bottom of the top row's content, shared by panels a-d.
TOP, BOTTOM = 8.0, 66.0
# The two bandwidths whose neighbourhoods are drawn in c.
SMALL_KAPPA, LARGE_KAPPA = 0.15, 1.0

INK = "#202020"
STATE = "#D55E00"
LIGHT = "#BDB8AD"
PHASE_CMAP = "twilight_shifted"
COUPLING_CMAP = "RdGy_r"
COUPLING_LIMIT = 0.6
DIFFERENCE_CMAP = mcolors.LinearSegmentedColormap.from_list("difference", [MOVIE, "#F7F5F0", REST])
DIFFERENCE_LIMIT = 0.2
MODE_COLORS = {1: "#009E73", 2: "#CC79A7"}
MEDIAL_WALL = (0.86, 0.86, 0.85)

YEO = {
    "Vis": "Visual",
    "SomMot": "Somatomotor",
    "DorsAttn": "Dorsal attention",
    "SalVentAttn": "Salience/ventral attention",
    "Limbic": "Limbic",
    "Cont": "Control",
    "Default": "Default mode",
}
# The two clusters of the second-order analysis (Results), the same in both conditions.
CLUSTERS = {
    "Sensory/attention": ["Visual", "Somatomotor", "Dorsal attention", "Salience/ventral attention", "Subcortex"],
    "Transmodal": ["Control", "Limbic", "Default mode"],
}
# Each network's number, as in every other figure, shown in f and its key.
NUMBER = {NETWORK_FULL_NAME[network]: NETWORK_NUMBER[network] for network in NETWORKS_NUMBERED}
NODE_AREA = 38  # marker area (pt^2) in f
NODE_FONTSIZE = 5  # network number inside each marker
NODE_CAP_HEIGHT = 0.727  # Inter's digit height as a fraction of the font size
CLUSTER_COLOURS = {"Sensory/attention": CLUSTER_CMAPS[1](0.85), "Transmodal": CLUSTER_CMAPS[0](0.85)}


# ============================================================================
# Data
# ============================================================================
def _recording() -> dict:
    """Phase, affinity, eigenvalues and the first two modes of the shown run at KAPPA."""
    path = dict(find_runs(SUBJECT))[RUN]
    _, phase = prepare(load(path))
    with h5py.File(path, "r") as handle:
        names = [n.decode() if isinstance(n, bytes) else n for n in handle[ATLAS]["roi_names"][:]]
    selections = pd.read_csv(RESULTS / "second_order_example" / "selections.csv").set_index("run")
    start, end = selections.loc[RUN, ["interval_start", "interval_end"]].astype(float)
    assert start <= KAPPA <= end, (start, end)
    eigenvalues, embedding = vmle(phase, KAPPA, n_modes=4)
    modes = embedding[:, 0::2] + 1j * embedding[:, 1::2]
    # Every moment in the Euclidean embedding (cos phi, sin phi), along its first three
    # principal directions, each scaled to [-1, 1].
    embedded = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
    left, _, _ = np.linalg.svd(embedded - embedded.mean(axis=0), full_matrices=False)
    points = left[:, :3] / np.abs(left[:, :3]).max(axis=0)
    return {
        "names": names,
        "phase": phase,
        "points": points,
        "similarity": np.cos(phase - phase[MOMENT]).mean(axis=1),
        "eigenvalues": eigenvalues,
        "modes": modes[:, :2],
    }


def _coupling() -> pd.Series:
    """Each network's coupling with each mode, the paper's combined coupling
    (combined_coupling.py): radius correlation and phase-locking, each rescaled so that chance
    is 0 and perfect coupling 1, then averaged."""
    table = pd.read_csv(RESULTS / "second_order_coupling_summary" / "summary.csv")
    return table.set_index(["category", "condition", "mode"])["coupling_mean_mean"]


# ============================================================================
# Brains
# ============================================================================
def _surface() -> pv.PolyData:
    SURFACES.mkdir(parents=True, exist_ok=True)
    path = SURFACES / "tpl-fsLR_den-32k_hemi-L_inflated.surf.gii"
    if not path.exists():
        urllib.request.urlretrieve(SURFACE_URL.format(h="L"), path)
    surface = nib.load(path)
    vertices, faces = surface.darrays[0].data, surface.darrays[1].data
    return pv.PolyData(vertices, np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64))


def _vertex_regions(names: list[str]) -> np.ndarray:
    """Data column of every left-hemisphere vertex (-1 on the medial wall)."""
    image = nib.load(DLABEL)
    labels = image.get_fdata()[0].astype(int)
    table = image.header.get_axis(0).label[0]
    column = {name: index for index, name in enumerate(names)}
    regions = np.full(32492, -1)
    for structure, indices, model in image.header.get_axis(1).iter_structures():
        if structure == "CIFTI_STRUCTURE_CORTEX_LEFT":
            for vertex, key in zip(model.vertex, labels[indices]):
                regions[vertex] = column.get(table[key][0], -1)
    return regions


class Brains:
    """Renders the left hemisphere, lateral or medial, with one colour per region."""

    def __init__(self, names: list[str]) -> None:
        self.mesh = _surface()
        self.regions = _vertex_regions(names)

    def render(self, region_rgb: np.ndarray, view: str) -> np.ndarray:
        rgb = np.tile(np.array(MEDIAL_WALL), (len(self.regions), 1))
        inside = self.regions >= 0
        rgb[inside] = region_rgb[self.regions[inside]]
        mesh = self.mesh.copy()
        mesh["rgb"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        plotter = pv.Plotter(off_screen=True, window_size=(1400, 1000))
        plotter.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True,
                         ambient=0.28, diffuse=0.78, specular=0.06, specular_power=12)
        plotter.camera_position = "yz"
        plotter.camera.azimuth = 180 if view == "lateral" else 0
        plotter.enable_parallel_projection()
        plotter.reset_camera()
        image = plotter.screenshot(transparent_background=True, return_img=True)
        plotter.close()
        rows, cols = np.nonzero(image[..., 3] > 0)
        return image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


# ============================================================================
# Layout
# ============================================================================
class Sheet:
    """Places axes and text on the figure in millimetres from the top-left corner."""

    def __init__(self, figure: plt.Figure) -> None:
        self.figure = figure

    @staticmethod
    def point(x: float, y: float) -> tuple[float, float]:
        """Figure coordinates of a point given in design millimetres."""
        return (MARGIN + x * SCALE) / WIDTH_MM, 1 - (MARGIN + y * SCALE) / HEIGHT_MM

    def axes(self, x: float, y: float, w: float, h: float, **kwargs) -> plt.Axes:
        left, bottom = self.point(x, y + h)
        return self.figure.add_axes([left, bottom, w * SCALE / WIDTH_MM, h * SCALE / HEIGHT_MM], **kwargs)

    def text(self, x: float, y: float, text: str, **kwargs) -> None:
        kwargs.setdefault("fontsize", 6)
        self.figure.text(*self.point(x, y), text, **kwargs)

    def letter(self, x: float, y: float, letter: str) -> None:
        self.text(x, y, letter, fontsize=8, fontweight="bold", ha="left", va="top")

    def header(self, x: float, y: float, text: str, **kwargs) -> None:
        self.text(x, y, text, fontsize=8, fontweight="bold", ha="center", va="top", **kwargs)

    def arrow(self, x0: float, y0: float, x1: float, y1: float, **kwargs) -> None:
        style = dict(arrowstyle="-|>,head_length=2.2,head_width=1.1", color=INK, linewidth=0.6, shrinkA=0, shrinkB=0)
        style.update(kwargs)
        self.figure.add_artist(FancyArrowPatch(
            self.point(x0, y0), self.point(x1, y1),
            transform=self.figure.transFigure, **style,
        ))

    def image(self, image: np.ndarray, x: float, y: float, width: float, zorder: float = 1) -> float:
        height = width * image.shape[0] / image.shape[1]
        axis = self.axes(x, y, width, height, zorder=zorder)
        axis.imshow(image, interpolation="lanczos")
        axis.set_axis_off()
        return height

    def colourbar(self, mappable, x: float, y: float, w: float, ticks: list[float], labels: list[str], title: str) -> None:
        axis = self.axes(x, y, w, 1.1)
        bar = self.figure.colorbar(mappable, cax=axis, orientation="horizontal")
        bar.set_ticks(ticks)
        bar.set_ticklabels(labels)
        bar.ax.tick_params(length=1.5, pad=1.2, labelsize=6)
        bar.outline.set_linewidth(0.4)
        self.text(x + w / 2, y + 5.6, title, ha="center", va="top")


def _trail(axis: plt.Axes, xs: np.ndarray, ys: np.ndarray, colour, background, width: float = 1.0,
           zs: np.ndarray | None = None) -> None:
    """A line that fades from the background colour at the start of the trail to full colour at its end."""
    n = len(xs)
    fine_t = np.linspace(0, n - 1, 20 * n)
    steps = np.arange(n)
    fx, fy = np.interp(fine_t, steps, xs), np.interp(fine_t, steps, ys)
    fz = None if zs is None else np.interp(fine_t, steps, zs)
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    rgb, behind = np.array(mcolors.to_rgb(colour)), np.array(mcolors.to_rgb(background))
    vertices = np.column_stack([fx, fy] if fz is None else [fx, fy, fz])
    segments = np.stack([vertices[:-1], vertices[1:]], axis=1)
    # Opaque segments whose colour fades into the background behind them, so their overlaps
    # do not show; the newest segments are drawn last, on top.
    strength = (fine_t[:-1] / (n - 1)) ** 1.3
    colours = behind[None, :] + strength[:, None] * (rgb - behind)[None, :]
    style = dict(colors=colours, linewidths=width, capstyle="round", joinstyle="round", zorder=3)
    if fz is None:
        axis.add_collection(LineCollection(segments, **style))
    else:
        axis.add_collection3d(Line3DCollection(segments, **style))


# ============================================================================
# Panels
# ============================================================================
def _panel_a(sheet: Sheet, recording: dict, brains: Brains) -> None:
    sheet.letter(0, 1.0, "a")
    sheet.header(19.0, 1.4, "Phase state")
    cmap = plt.get_cmap(PHASE_CMAP)
    phase = recording["phase"]
    images = [brains.render(cmap((phase[moment] + np.pi) / (2 * np.pi))[:, :3], "lateral") for moment in MOMENTS]
    # Four brains one below the other, with a small gap, filling the row from TOP to BOTTOM.
    gap, dx = 1.6, 2.4
    aspect = images[0].shape[0] / images[0].shape[1]
    width = (BOTTOM - TOP - 3 * gap) / 4 / aspect
    x0 = 6.0
    for k, (moment, image) in enumerate(zip(MOMENTS, images)):
        x, y = x0 + k * dx, TOP + k * (width * aspect + gap)
        height = sheet.image(image, x, y, width)
        last = k == len(MOMENTS) - 1
        sheet.text(x + width + 1.0, y + 0.55 * height, f"{moment - ORIGIN}",
                   ha="left", va="center", color=INK if last else NEUTRAL)
    sheet.arrow(3.2, TOP + 1.0, 3.2 + 3 * dx, BOTTOM - 1.0)
    sheet.text(3.2 + 1.5 * dx - 3.0, (TOP + BOTTOM) / 2, "Time (TR)", rotation=-np.degrees(np.arctan2(BOTTOM - TOP - 2, 3 * dx)),
               ha="center", va="center", rotation_mode="anchor")

    wheel = sheet.axes(31.0, 7.5, 6.0, 6.0)
    angles = np.linspace(-np.pi, np.pi, 257)
    for a0, a1 in zip(angles[:-1], angles[1:]):
        wheel.add_patch(Wedge((0, 0), 1, np.degrees(a0), np.degrees(a1) + 0.6, width=0.4,
                              color=cmap((a0 + np.pi) / (2 * np.pi)), linewidth=0))
    wheel.text(0, 0, "φ", ha="center", va="center", fontsize=6.5)
    wheel.set_xlim(-1.05, 1.05)
    wheel.set_ylim(-1.05, 1.05)
    wheel.set_aspect("equal")
    wheel.set_axis_off()
    sheet.text(37.8, 10.5, "0", ha="left", va="center")
    sheet.text(30.2, 10.5, "π", ha="right", va="center")


def _state_space_surface(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The state space: a smooth surface enclosing every moment
    of the recording (a level of their smoothed density). Returns vertices and triangles."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    size, smoothing = 40, 2.6
    extent = 1.3 * np.abs(points).max()
    edges = np.linspace(-extent, extent, size + 1)
    counts, _ = np.histogramdd(points, bins=(edges, edges, edges))
    density = gaussian_filter(counts, sigma=smoothing)
    density /= density.max()
    coordinates = ((points + extent) / (2 * extent) * size - 0.5).T
    level = 0.8 * map_coordinates(density, coordinates, order=1).min()
    grid = pv.ImageData(dimensions=(size, size, size), spacing=(2 * extent / size,) * 3,
                        origin=(-extent + extent / size,) * 3)
    grid.point_data["density"] = density.ravel(order="F")
    surface = grid.contour([level], scalars="density").smooth(n_iter=80).triangulate().decimate(0.6)
    return np.asarray(surface.points), surface.faces.reshape(-1, 4)[:, 1:]


def _panel_b(sheet: Sheet, recording: dict) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    sheet.letter(40.5, 1.0, "b")
    sheet.header(58.5, 1.4, "State space")
    points = recording["points"]
    axis = sheet.axes(41.0, TOP + 2.0, 35.0, 44.0, projection="3d", computed_zorder=False)
    axis.set_proj_type("ortho")
    elevation, azimuth = 22, -58
    axis.view_init(elev=elevation, azim=azimuth)

    # The surface, shaded by a light from the upper left so it reads as a solid.
    vertices, faces = _state_space_surface(points)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    light = np.array([-0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.clip(normals @ light, 0, 1)
    base = np.array(mcolors.to_rgb("#9CC8BE"))
    colours = np.column_stack([np.clip(base[None, :] * shade[:, None] + 0.12, 0, 1), np.full(len(shade), 0.32)])
    axis.add_collection3d(Poly3DCollection(triangles, facecolors=colours, edgecolors="none", linewidths=0, zorder=1))

    axis.scatter(*points.T, s=0.5, color="#8E8A82", alpha=0.5, linewidth=0, depthshade=False, zorder=2)
    segment = points[MOMENT - TRAIL:MOMENT + 1]
    behind = (0.77, 0.84, 0.81)
    _trail(axis, segment[:, 0], segment[:, 1], STATE, behind, width=1.1, zs=segment[:, 2])
    axis.scatter(*points[MOMENT], s=14, color=STATE, depthshade=False, zorder=10)

    limit = np.abs(vertices).max() * 1.02
    for setter in (axis.set_xlim, axis.set_ylim, axis.set_zlim):
        setter(-limit, limit)
    for which in (axis.xaxis, axis.yaxis, axis.zaxis):
        which.set_pane_color((0.97, 0.96, 0.94, 1.0))
        which.pane.set_edgecolor("#D9D5CC")
        which.line.set_color(LIGHT)
        which.line.set_linewidth(0.5)
        which.set_ticks([])
    axis.grid(False)
    axis.set_box_aspect((1, 1, 0.9), zoom=1.08)
    # The two objects, named as in the text.
    sheet.text(45.7, 27.4, r"$\mathcal{M}_\phi$", ha="center", va="center", fontsize=7.5, color="#4F8A7D", zorder=20)
    sheet.text(71.5, 27.0, r"$\phi(t)$", ha="center", va="center", fontsize=6.5, color=STATE, zorder=20)
    # The trail's fade as a colour bar over time, from the background to the state colour.
    strength = np.linspace(0, 1, 256) ** 1.3
    rgb, base = np.array(mcolors.to_rgb(STATE)), np.array(behind)
    fade = mcolors.ListedColormap(base[None, :] + strength[:, None] * (rgb - base)[None, :])
    mappable = plt.cm.ScalarMappable(norm=mcolors.Normalize(0, TRAIL), cmap=fade)
    ticks = list(range(0, TRAIL + 1, STEP))
    sheet.colourbar(mappable, 47.5, 59.0, 22.0, ticks, [f"{t}" for t in ticks], "Time (TR)")


def _neighbours(axis: plt.Axes, recording: dict, kappa: float) -> None:
    """The current moment in the centre and others around it, each at its dissimilarity
    1 - S from it (at an arbitrary angle), linked as strongly as their affinity at
    bandwidth kappa, relative to the strongest."""
    dissimilarity = 1 - recording["similarity"]
    order = np.argsort(dissimilarity)
    # Moments within a few TR of t are left out, so the neighbours shown are close in state,
    # not merely in time.
    order = order[np.abs(order - MOMENT) > 8]
    # Sampled more densely among the nearest moments, so the closest neighbours are shown.
    others = order[np.unique((np.linspace(0, 1, 60) ** 2 * (len(order) - 1)).astype(int))]
    # Radius from the nearest moment shown (inner ring) to the farthest (edge).
    near, far = dissimilarity[others].min(), dissimilarity[others].max()
    radius = 0.25 + 0.75 * (dissimilarity[others] - near) / (far - near)
    angles = np.random.default_rng(1).uniform(0, 2 * np.pi, len(others))
    xs, ys = radius * np.cos(angles), radius * np.sin(angles)
    affinity = np.exp(-dissimilarity[others] / kappa)
    weight = affinity / affinity.max()
    for x, y, w in sorted(zip(xs, ys, weight), key=lambda item: item[2]):
        axis.plot([0, x], [0, y], color=INK, alpha=0.06 + 0.8 * w, linewidth=0.2 + 0.6 * w, zorder=1, solid_capstyle="round")
    axis.scatter(xs, ys, s=1.6, color="#8E8A82", linewidth=0, zorder=2)
    axis.scatter([0], [0], s=9, color=STATE, zorder=3, linewidth=0)
    axis.set_xlim(-1.08, 1.08)
    axis.set_ylim(-1.08, 1.08)
    axis.set_aspect("equal")
    axis.set_axis_off()


def _panel_c(sheet: Sheet, recording: dict) -> None:
    sheet.letter(80.0, 1.0, "c")
    sheet.header(92.0, 1.4, "Affinity")
    # The kappa dial, with the affinity it sets.
    dial = sheet.axes(83.5, TOP + 3.0, 17.0, 15.5)
    start, end = 215.0, -35.0

    def angle(kappa: float) -> float:
        return np.radians(start + (end - start) * kappa / 2)

    dial.add_patch(Arc((0, 0), 2.0, 2.0, theta1=end, theta2=start, color="#D9D5CC", linewidth=1.8))
    dial.add_patch(Arc((0, 0), 2.0, 2.0, theta1=np.degrees(angle(KAPPA)), theta2=start, color=INK, linewidth=1.8))
    for kappa in np.linspace(0, 2, 21):
        a = angle(kappa)
        major = abs(kappa - round(kappa)) < 1e-9
        inner = 1.2 if major else 1.13
        dial.plot([1.07 * np.cos(a), inner * np.cos(a)], [1.07 * np.sin(a), inner * np.sin(a)],
                  color=NEUTRAL, linewidth=0.5 if major else 0.3)
    for kappa in (0, 1, 2):
        a = angle(kappa)
        dial.text(1.45 * np.cos(a), 1.45 * np.sin(a), f"{kappa:g}", fontsize=6, ha="center", va="center", color=NEUTRAL)
    a = angle(KAPPA)
    dial.add_patch(Circle((0, 0), 0.5, facecolor="#F4F1EA", edgecolor="#8E8A82", linewidth=0.6))
    dial.plot([0, 0.9 * np.cos(a)], [0, 0.9 * np.sin(a)], color=INK, linewidth=1.1, solid_capstyle="round")
    dial.add_patch(Circle((0, 0), 0.12, color=INK))
    dial.text(0, -1.3, f"κ = {KAPPA:g}", fontsize=6.5, ha="center", va="center")
    dial.set_xlim(-1.65, 1.65)
    dial.set_ylim(-1.25, 1.6)
    dial.set_aspect("equal")
    dial.set_axis_off()
    sheet.text(92.0, 35.5, r"$A_{tt'} = e^{-(1-S_{tt'})/\kappa}$", ha="center", va="center", fontsize=6.5)

    # What kappa does: links from the current moment, at a small and a large bandwidth.
    for k, (kappa, label) in enumerate(((SMALL_KAPPA, "Small κ"), (LARGE_KAPPA, "Large κ"))):
        x = 80.5 + k * 12.0
        _neighbours(sheet.axes(x - 1.0, 44.0, 13.0, 13.0), recording, kappa)
        sheet.text(x + 5.5, BOTTOM - 3.3, label, ha="center", va="bottom")
        sheet.text(x + 5.5, BOTTOM, f"{kappa:g}", ha="center", va="bottom", color=NEUTRAL)


def _panel_d(sheet: Sheet, recording: dict) -> None:
    sheet.letter(105.0, 1.0, "d")
    sheet.header(127.5, 1.4, "Modes")

    # The first eigenvalues, the first two pairs being the two modes.
    eigenvalues = recording["eigenvalues"][:8]
    spectrum = sheet.axes(113.0, 9.5, 34.0, 4.5)
    ranks = np.arange(1, len(eigenvalues) + 1)
    colours = [MODE_COLORS[1]] * 2 + [MODE_COLORS[2]] * 2 + [LIGHT] * (len(eigenvalues) - 4)
    spectrum.scatter(ranks, eigenvalues, c=colours, s=6, zorder=3, linewidth=0)
    spectrum.set_xticks(ranks)
    spectrum.tick_params(labelsize=6, length=1.5, pad=1)
    spectrum.set_xlim(0.4, len(eigenvalues) + 0.6)
    spread = eigenvalues.max() - eigenvalues.min()
    spectrum.set_ylim(eigenvalues.min() - 0.15 * spread, eigenvalues.max() + 0.15 * spread)
    spectrum.set_yticks([])
    spectrum.spines["left"].set_visible(False)
    spectrum.set_ylabel("λ", rotation=0, labelpad=4, va="center")
    spectrum.set_xlabel("Eigenvalue", labelpad=1)

    # The two modes as tilted discs, drawn in millimetres.
    modes = recording["modes"]
    left, top, width, height = 105.0, 24.5, 45.0, 24.0
    stack = sheet.axes(left, top, width, height)
    stack.set_xlim(0, width)
    stack.set_ylim(height, 0)
    stack.set_aspect("equal")
    stack.set_axis_off()
    cx, rx, ry = 24.0, 13.0, 4.6
    centres = {1: 6.2, 2: 18.2}
    scale = 1.04 * np.abs(modes).max()
    ring = np.exp(1j * np.linspace(0, 2 * np.pi, 200))
    points = {}
    for k, mode in enumerate((1, 2)):
        colour = MODE_COLORS[mode]
        cy = centres[mode]
        stack.fill(cx + rx * ring.real, cy + ry * ring.imag, color=colour, alpha=0.12, linewidth=0, zorder=1)
        stack.plot(cx + rx * ring.real, cy + ry * ring.imag, color=colour, linewidth=0.8, zorder=2)
        for fraction in (1 / 3, 2 / 3):
            stack.plot(cx + fraction * rx * ring.real, cy + fraction * ry * ring.imag, color=colour, alpha=0.3, linewidth=0.4, zorder=2)
        for spoke in np.arange(6) * np.pi / 6:
            stack.plot([cx - rx * np.cos(spoke), cx + rx * np.cos(spoke)], [cy - ry * np.sin(spoke), cy + ry * np.sin(spoke)],
                       color=colour, alpha=0.3, linewidth=0.4, zorder=2)
        segment = modes[MOMENT - TRAIL:MOMENT + 1, k]
        disc = 0.12 * np.array(mcolors.to_rgb(colour)) + 0.88
        _trail(stack, cx + segment.real / scale * rx, cy - segment.imag / scale * ry, STATE, disc, width=1.0)
        z = modes[MOMENT, k]
        points[mode] = (cx + z.real / scale * rx, cy - z.imag / scale * ry)
        stack.text(cx - rx - 1.0, cy, f"Mode {mode}", ha="right", va="center", fontsize=6, fontweight="bold", color=colour)
    (x1, y1), (x2, y2) = points[1], points[2]
    stack.plot([x1, x2], [y1, y2], color=STATE, linewidth=0.6, zorder=5, linestyle=(0, (2, 1.2)))
    for x, y in points.values():
        stack.plot([x], [y], marker="o", markersize=2.8, color=STATE, markeredgecolor="white", markeredgewidth=0.5, zorder=6)
    bracket = cx + rx + 2.2
    stack.plot([bracket - 0.7, bracket, bracket, bracket - 0.7],
               [centres[1] - 2.6, centres[1] - 2.6, centres[2] + 2.6, centres[2] + 2.6], color=STATE, linewidth=0.6)
    stack.text(bracket + 0.6, (centres[1] + centres[2]) / 2, "Z(t)", ha="left", va="center", fontsize=6, color=STATE)

    # The phase and radius of both modes over the same TR as the trail.
    window = slice(ORIGIN, MOMENT + 1)
    time = np.arange(0, TRAIL + 1).astype(float)
    phase_axis = sheet.axes(115.0, 52.0, 31.0, 4.2)
    radius_axis = sheet.axes(115.0, 58.3, 31.0, 4.2)
    for k, mode in enumerate((1, 2)):
        shown = modes[window, k]
        angles = np.angle(shown)
        jumps = np.where(np.abs(np.diff(angles)) > np.pi)[0] + 1
        phase_axis.plot(np.insert(time, jumps, np.nan), np.insert(angles, jumps, np.nan), color=MODE_COLORS[mode], linewidth=0.6)
        radius_axis.plot(time, np.abs(shown), color=MODE_COLORS[mode], linewidth=0.6)
    phase_axis.set_ylim(-np.pi, np.pi)
    radius_axis.set_ylim(0, scale)
    for small, label in ((phase_axis, r"$\theta(t)$"), (radius_axis, r"$r(t)$")):
        small.set_xlim(0, TRAIL + 0.5)
        small.set_yticks([])
        small.set_ylabel(label, rotation=0, labelpad=9, va="center")
    phase_axis.set_xticks([])
    radius_axis.set_xticks(list(range(0, TRAIL + 1, STEP)))
    radius_axis.tick_params(labelsize=6, length=1.5, pad=1)


def _panel_e(sheet: Sheet, coupling: pd.Series, brains: Brains, names: list[str]) -> None:
    sheet.letter(0, 72.0, "e")
    network_of = np.array([YEO.get(name.split("_")[2], "Subcortex") if name.startswith("7Networks_") else "Subcortex" for name in names])
    coupling_cmap, coupling_norm = plt.get_cmap(COUPLING_CMAP), mcolors.Normalize(-COUPLING_LIMIT, COUPLING_LIMIT)
    difference_norm = mcolors.Normalize(-DIFFERENCE_LIMIT, DIFFERENCE_LIMIT)
    columns = (("Rest", "rest"), ("Movie", "movie"), ("Rest − movie", "difference"))
    x_start, cell_w, gap = 9.0, 26.0, 2.5
    y_top, cell_h = 80.5, 17.0
    for column, (title, _) in enumerate(columns):
        sheet.header(x_start + column * (cell_w + gap) + cell_w / 2, 72.5, title)
    def values_of(condition: str, mode: int) -> np.ndarray:
        return np.array([coupling[(network, condition, mode)] for network in network_of])

    rows = (
        ("Mode 1", values_of("rest", 1), values_of("movie", 1)),
        ("Mode 2", values_of("rest", 2), values_of("movie", 2)),
        ("Mode 1 − 2", values_of("rest", 1) - values_of("rest", 2), values_of("movie", 1) - values_of("movie", 2)),
    )
    for row, (label, rest, movie) in enumerate(rows):
        y = y_top + row * cell_h
        sheet.text(4.5, y + 4.2, label, fontsize=7, fontweight="bold", rotation=90, ha="center", va="center", linespacing=1.0)
        values = {
            "rest": coupling_cmap(coupling_norm(rest)),
            "movie": coupling_cmap(coupling_norm(movie)),
            "difference": DIFFERENCE_CMAP(difference_norm(rest - movie)),
        }
        for column, (_, key) in enumerate(columns):
            x = x_start + column * (cell_w + gap)
            half = (cell_w - 0.8) / 2
            sheet.image(brains.render(values[key][:, :3], "lateral"), x, y, half)
            sheet.image(brains.render(values[key][:, :3], "medial"), x + half + 0.8, y, half)
    bar_y = y_top + len(rows) * cell_h + 0.5
    sheet.colourbar(plt.cm.ScalarMappable(norm=coupling_norm, cmap=coupling_cmap), x_start + 6.0, bar_y, 2 * cell_w + gap - 12.0,
                    [-COUPLING_LIMIT, 0, COUPLING_LIMIT], [f"−{COUPLING_LIMIT:g}", "0", f"{COUPLING_LIMIT:g}"], "Coupling")
    sheet.colourbar(plt.cm.ScalarMappable(norm=difference_norm, cmap=DIFFERENCE_CMAP), x_start + 2 * (cell_w + gap) + 3.0, bar_y, cell_w - 6.0,
                    [-DIFFERENCE_LIMIT, 0, DIFFERENCE_LIMIT], [f"−{DIFFERENCE_LIMIT:g}", "0", f"{DIFFERENCE_LIMIT:g}"], "Difference")


def _panel_f(sheet: Sheet, coupling: pd.Series) -> None:
    sheet.letter(97.0, 72.0, "f")
    sheet.header(127.0, 72.5, "Two clusters")
    axis = sheet.axes(108.0, 80.5, 40.0, 53.0)
    position = {
        condition: pd.DataFrame({
            mode: {network: coupling[(network, condition, mode)] for members in CLUSTERS.values() for network in members}
            for mode in (1, 2)
        })
        for condition in ("rest", "movie")
    }
    axis.axhline(0, color=NEUTRAL, linewidth=0.5, linestyle=(0, (2, 2)), zorder=0)
    # Every network couples with mode 1 above chance, so the axis starts above 0, as in the
    # second-order networks figure, which leaves room for the numbered nodes.
    axis.set_xlim(0.165, 0.605)
    axis.set_ylim(-0.06, 0.26)

    # One numbered node per network and condition, as in the second-order networks figure.
    # Nodes that would overlap are moved apart by the smallest displacement that separates them.
    nodes = [(name, network, condition) for name, members in CLUSTERS.items() for network in members for condition in ("rest", "movie")]
    true = np.array([position[condition].loc[network] for _, network, condition in nodes])
    centres = dict(zip(nodes, np.column_stack(spread_markers(axis, true[:, 0], true[:, 1], NODE_AREA))))
    # Numbers are anchored at their baseline and lowered by half a digit, so each is centred.
    lowered = axis.transData + ScaledTranslation(0, -NODE_CAP_HEIGHT * NODE_FONTSIZE / 2 / 72, axis.figure.dpi_scale_trans)
    radius = np.sqrt(NODE_AREA) / 2
    for name, members in CLUSTERS.items():
        colour = CLUSTER_COLOURS[name]
        draw_marker_hull(axis, np.array([centre for node, centre in centres.items() if node[0] == name]), colour, radius + 2.5)
        for network in members:
            rest, movie = centres[(name, network, "rest")], centres[(name, network, "movie")]
            axis.annotate("", xy=movie, xytext=rest, zorder=2,
                          arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.1", color=NEUTRAL, linewidth=0.5,
                                          shrinkA=radius, shrinkB=radius))
            axis.scatter(*rest, s=NODE_AREA, facecolor=colour, edgecolor="black", linewidth=0.4, zorder=3)
            axis.scatter(*movie, s=NODE_AREA, facecolor="white", edgecolor=colour, linewidth=0.8, zorder=3)
            number = dict(s=f"{NUMBER[network]}", fontsize=NODE_FONTSIZE, fontweight="bold", ha="center", va="baseline", transform=lowered, zorder=4)
            axis.text(*rest, **number, **white_text())
            axis.text(*movie, **number, color=INK)
    axis.text(0.5, 0.045, "Sensory/\nattention", fontsize=6, fontweight="bold", color=CLUSTER_CMAPS[1](1.0), ha="center", va="bottom",
              linespacing=1.1)
    axis.text(0.35, 0.125, "Transmodal", fontsize=6, fontweight="bold", color=CLUSTER_CMAPS[0](1.0), ha="left", va="bottom")
    axis.set_xticks([0.2, 0.4, 0.6])
    axis.set_yticks([0, 0.1, 0.2])
    axis.tick_params(labelsize=6, length=1.5, pad=1)
    axis.set_xlabel("Coupling with mode 1", labelpad=1.5)
    axis.set_ylabel("Coupling with mode 2", labelpad=1.5)
    # Legend: filled at rest, open during movie-watching.
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=3.6, markerfacecolor=LIGHT, markeredgecolor="black", markeredgewidth=0.4, label="Rest"),
        Line2D([], [], marker="o", linestyle="", markersize=3.3, markerfacecolor="white", markeredgecolor=NEUTRAL, markeredgewidth=0.8, label="Movie"),
    ]
    axis.legend(handles=handles, loc="upper right", fontsize=6, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    # The network key, one line along the bottom of the figure.
    sheet.text(75.0, 142.0, "   ".join(f"{number}: {network}" for network, number in NUMBER.items()),
               ha="center", va="top", fontsize=FOOTNOTE_FONTSIZE, color="0.25")


def plot() -> Path:
    recording = _recording()
    coupling = _coupling()
    brains = Brains(recording["names"])
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figure_size(WIDTH_MM, HEIGHT_MM))
        sheet = Sheet(figure)
        _panel_a(sheet, recording, brains)
        _panel_b(sheet, recording)
        _panel_c(sheet, recording)
        _panel_d(sheet, recording)
        _panel_e(sheet, coupling, brains, recording["names"])
        _panel_f(sheet, coupling)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        output = OUTPUT / "framework.pdf"
        bounds = Bbox.from_bounds(0, 0, *figure.get_size_inches())
        figure.savefig(output, bbox_inches=bounds)
        figure.savefig(OUTPUT / "framework.png", bbox_inches=bounds, dpi=400)
        plt.close(figure)
    return output


def main() -> None:
    output = plot()
    print(f"Saved {output.relative_to(REPO)}")
    publish_figure(output, "vmle_framework.pdf")


if __name__ == "__main__":
    main()
