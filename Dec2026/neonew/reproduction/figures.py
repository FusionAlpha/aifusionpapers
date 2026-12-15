"""Plot analytic weights and the results of the fixed tokamak experiments."""

import argparse
import csv
from math import floor, log10

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FuncFormatter,
    MaxNLocator,
    NullLocator,
    StrMethodFormatter,
)

ORDERS = [1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 17]
GROUPS = ["Circular D", "Circular D+C", "Asymmetric D+T"]
QUANTITIES = ["particle", "energy", "current"]
BLUE, RED, DARK_GREY = "#5481B0", "#E45C3A", "#666666"
ENERGY_GREEN, LEVEL_AMBER, LEVEL_BLUE = "#2E9550", "#D78C26", "#4879AA"
REFERENCE_EDGE = "#94A2B1"
WIDTH = 468 / 72.27

mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.25,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
    }
)


def load(filename, axes):
    data = np.genfromtxt(filename, delimiter=",", names=True)
    dims = tuple(map(len, axes.values()))
    if data.size != np.prod(dims) or not np.isfinite(data.view(float)).all():
        raise ValueError(f"Missing or non-finite results in {filename}")
    data = data.reshape(dims)
    for name, expected in zip(axes, np.ix_(*axes.values())):
        if not np.all(data[name] == expected):
            raise ValueError(f"Check {name} ordering in {filename}")
    if np.any(data["ms"] <= 0) or np.any(np.ptp(data["ms"], axis=-1)):
        raise ValueError("Expected a single positive time per profile")
    return data


def summarize():
    grid = {"profile": range(1, 9), "radius_id": range(1, 10)}
    ref = load("reference.csv", dict(group=range(1, 4), **grid))
    scan = load("scan.csv", dict(group=range(1, 4), order=ORDERS, trial=range(1, 4), **grid))
    native = np.stack([ref[q] for q in QUANTITIES], axis=-1)
    runs = np.stack([scan[q] for q in QUANTITIES], axis=-1)
    if np.any(runs != runs[:, :, :1]):
        raise ValueError("Repeat trials disagree")
    values = runs[:, :, 0]
    scale = np.maximum(np.max(abs(native), axis=2), 1e-14)
    errors = np.max(abs(values - native[:, None]), axis=3) / scale[:, None]
    worst = np.max(errors, axis=2)
    flips = np.sum(np.sign(values) != np.sign(native[:, None]), axis=(2, 3))
    baseline = np.median(ref["ms"][:, :, 0], axis=1)
    elapsed = np.median(np.median(scan["ms"][..., 0], axis=2), axis=2)
    with open("summary.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "case",
                "order",
                "NEO_ms",
                "projected_ms",
                "speedup",
                "E_particle",
                "E_energy",
                "E_current",
                "sign_particle",
                "sign_energy",
                "sign_current",
            ]
        )
        for g, name in enumerate(GROUPS):
            for j, a in enumerate(ORDERS):
                time = elapsed[g, j]
                out.writerow(
                    [
                        name,
                        a,
                        baseline[g],
                        time,
                        baseline[g] / time,
                        *worst[g, j],
                        *flips[g, j],
                    ]
                )
    return ref, values, worst


def panel_top(fig, title_pad=6):
    """Reserve a fixed print height for a shared legend and the top row of titles."""
    return 1 - (24.5 + title_pad) / (72 * fig.get_figheight())


def figure_legend(fig, *args, center=0.5, **kwargs):
    """Anchor a single unframed legend in the common title margin."""
    return fig.legend(
        *args,
        loc="upper center",
        bbox_to_anchor=(center, 1 - 2.5 / (72 * fig.get_figheight())),
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        **kwargs,
    )


def style_axes(axes):
    for ax in axes:
        ax.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            length=3,
            width=0.7,
            labelsize=8,
        )
        ax.tick_params(which="minor", direction="in", top=True, right=True, length=1.6, width=0.55)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)


def profile_scale(ax, exponent):
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: FuncFormatter.fix_minus(f"{round(value / 10.0**exponent, 6) or 0:g}")
        )
    )
    ax.text(
        0,
        1.012,
        rf"$\times 10^{{{exponent}}}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
    )


def plot_profile_curves(ax, x, curves):
    for label, values, color, style in curves:
        if label == "NEO":
            ax.scatter(
                x,
                values,
                label=label,
                marker="o",
                facecolors="white",
                edgecolors=REFERENCE_EDGE,
                s=14 if ax in ax.figure.axes else 10,
                linewidths=0.92 if ax in ax.figure.axes else 0.8,
                zorder=5,
            )
        else:
            ax.plot(
                x,
                values,
                label=label,
                ls=style,
                color=color,
                lw=1.25,
                zorder=4 if style == "-" else 2,
            )
    ax.axhline(0, color=DARK_GREY, linestyle=(0, (2, 2)), lw=0.65, zorder=1.8)


def draw_pitch_weights():
    """Pitch factors at zero rotation, with speed and geometry factored out."""
    from fractions import Fraction

    from matplotlib.lines import Line2D
    from numpy.polynomial import Legendre, Polynomial

    fig, (weights, spectrum) = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * 0.315))
    fig.subplots_adjust(left=0.081, right=0.98, bottom=0.216, top=panel_top(fig), wspace=0.31)
    style_axes((weights, spectrum))
    weights.set_title("(a)  Pitch-angle weights", pad=6)
    spectrum.set_title("(b)  Legendre coefficients", pad=6)
    weights.set(
        xlabel=r"Pitch-angle cosine $\xi$",
        ylabel=r"$w(\xi)$",
        xlim=(-1, 1),
        ylim=(-1.1, 1.1),
        xticks=[-1, -0.5, 0, 0.5, 1],
        yticks=[-1, -0.5, 0, 0.5, 1],
    )
    spectrum.set(
        xlabel=r"Legendre degree $\ell$",
        ylabel=r"$w_\ell$",
        xticks=[0, 1, 2, 3],
        yticks=[0, 0.5, 1],
        ylim=(0, 1.28),
        xlim=(-0.45, 3.45),
    )
    for ax in (weights, spectrum):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE5E9", lw=0.45)
        ax.yaxis.set_major_formatter("{x:g}")
        ax.xaxis.labelpad = 2
    weights.xaxis.set_major_formatter("{x:g}")
    weights.axhline(0, color="#8995A0", lw=0.55)
    xi = Polynomial([0, 1])
    drift = (1 + xi**2) / 2
    x = np.linspace(-1, 1, 401)
    handles = []
    for kernel, color, marker, ls, name, offset in (
        (drift, LEVEL_BLUE, "o", "-", r"Particle and energy fluxes  $d$", 0),
        (xi, LEVEL_AMBER, "s", "--", r"Parallel current  $\xi$", -0.135),
        (xi * drift, ENERGY_GREEN, "^", "-.", r"Momentum flux  $\xi d$", 0.135),
    ):
        line = {"color": color, "ls": ls, "lw": 1.3}
        point = {"marker": marker, "ms": 4, "mec": color, "mfc": "white", "mew": 1}
        handles.append(Line2D([], [], **line, **point, label=name))
        weights.plot(x, kernel(x), **line)
        coeff = kernel.convert(kind=Legendre).coef
        for degree in np.nonzero(coeff)[0]:
            value = coeff[degree]
            pos = degree + (offset if degree == 1 else 0)
            spectrum.vlines(pos, 0, value, lw=1.25, color=color)
            spectrum.plot(pos, value, **point, ls="none")
            text = str(Fraction(float(value)).limit_denominator())
            spectrum.annotate(
                text,
                (pos, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#2B3948",
            )
    figure_legend(fig, handles=handles, ncols=3, handlelength=2.6, fontsize=7.8)
    fig.savefig("pitch-weights.pdf", metadata={"CreationDate": None})
    plt.close(fig)


@mpl.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
def draw_structure():
    """Show degrees 0 through 5 and the two steps of Schur elimination at a=3."""
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.2645))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 10), ylim=(2.645, 0))
    ax.set_axis_off()
    blue = "#386EAA"

    def label(x, y, text, size=9, color="black"):
        ax.text(x, y, text, va="center", ha="center", fontsize=size, color=color)

    def box(x, y, side, fill="none", edge="none", lw=0.45):
        ax.add_patch(
            Rectangle(
                (x, y),
                side,
                side,
                fc=fill,
                ec=edge,
                lw=lw,
                zorder=1 if edge == "none" else 3,
            )
        )

    species_first = [(s, degree) for s in range(3) for degree in range(6)]
    degree_first = sorted(species_first, key=lambda pair: pair[1])
    top, step = 0.43, 2 / 18
    for left, title, ticks, pairs, cutoff, color in [
        (0.30, r"$\mathbf{NEO}\quad(s,\ell)$", "eDT", species_first, 17, "#A0A8B1"),
        (2.80, r"$a=3\quad(\ell,s)$", "012345", degree_first, 3, blue),
    ]:
        label(left + 1, 0.21, title)
        width = 2 / len(ticks)
        for i, tick in enumerate(ticks):
            start = i * width
            box(
                left + start,
                top + start,
                width,
                "#F0F0F0" if cutoff == 17 else "#EAF0F6",
            )
            label(left - 0.13, top + start + width / 2, tick, 7.8)
            label(left + start + width / 2, top + 2.11, tick, 7.8)
            if i:
                ax.plot([left + start] * 2, [top, top + 2], lw=0.3, color="#BFBFBF")
                ax.plot([left, left + 2], [top + start] * 2, lw=0.3, color="#BFBFBF")
        for row, (s, degree) in enumerate(pairs):
            for col, (t, other) in enumerate(pairs):
                adjacent = s == t and abs(degree - other) <= 1
                coupled = degree == other and degree <= cutoff
                if adjacent or coupled:
                    box(
                        left + (col + 0.1) * step,
                        top + (row + 0.1) * step,
                        0.8 * step,
                        color,
                    )
        box(left, top, 2, edge="black")
        if cutoff == 3:
            box(left, top, 12 * step, edge="black", lw=0.85)

    y = 1.155
    arrow = {
        "arrowstyle": "->",
        "lw": 0.62,
        "mutation_scale": 6,
        "shrinkA": 0,
        "shrinkB": 0,
    }
    for x1, x2, text in [
        (4.88, 5.62, r"$\ell=L,\ldots,4$"),
        (7.38, 8.71, r"$\ell=3,2$"),
    ]:
        ax.annotate("", (x2, y), (x1, y), arrowprops=arrow)
        label((x1 + x2) / 2, y - 0.16, text, 7.8)
    label(8.045, y + 0.18, r"$g_2=z_2-T_2g_1$", 7.8)
    for center, n, formula in [
        (6.49, 4, r"$S_3=D_3-U_3T_4$"),
        (9.27, 2, r"$(g_0,g_1,g_2)\mapsto F$"),
    ]:
        for i in range(n):
            for j in range(max(0, i - 1), min(n, i + 2)):
                symbol = "S" if i == j == n - 1 else "LDU"[j - i + 1]
                label(
                    center + (j - (n - 1) / 2) * 0.34,
                    y + (i - (n - 1) / 2) * 0.28,
                    f"${symbol}_{i}$",
                    color=blue if symbol == "S" else "black",
                )
        # Stretch the parentheses to span all rows of each matrix.
        angle = np.linspace(-1.18, 1.18, 80)
        for side in (-1, 1):
            ax.plot(
                center + side * (0.17 * n - 0.06 + 0.15 * np.cos(angle)),
                y + 0.16 * n * np.sin(angle),
                color="black",
                lw=0.65,
            )
        label(center, 1.95, formula)
    fig.savefig("structure.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_signs(ref, values):
    """Select all local outputs with at least one mismatch in the eleven orders."""
    native = np.stack([ref[q] for q in QUANTITIES], axis=-1)
    mismatch = np.any(np.sign(values) != np.sign(native[:, None]), axis=1)
    if np.any(native == 0):
        raise ValueError("A signed ratio requires a nonzero local NEO value")
    if np.any(mismatch[..., 1]):
        raise ValueError("The two-panel sign comparison assumes agreement for energy flux")
    print(f"{mismatch.sum()} of {native.size} local values differ in sign at one or more orders.")
    strength = abs(native) / np.max(abs(native), axis=2, keepdims=True)
    if mismatch.any():
        print(
            f"Largest NEO fraction of peak among sign discrepancies: {strength[mismatch].max():.5%}"
        )
    for a in (4, 5):
        local = abs(values[:, ORDERS.index(a)] - native) / abs(native)
        print(f"Maximum pointwise relative error at a={a}: {local.max():.4%}")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * 0.348))
    fig.subplots_adjust(left=0.082, right=0.982, top=0.877, bottom=0.211, wspace=0.32)
    style_axes(axes)
    styles = [
        (LEVEL_BLUE, "o", "-"),
        (LEVEL_AMBER, "s", "--"),
        (ENERGY_GREEN, "^", "-."),
    ]
    x = np.array(ORDERS)
    shown = x <= 7
    panels = [
        (
            0,
            "(a)  Particle flux",
            r"$\Gamma_s^{(a)}/\Gamma_s^{\rm NEO}$",
            (-4.65, 2.55),
            [-4, -2, 0, 1, 2],
        ),
        (
            2,
            "(b)  D+T bootstrap current",
            r"$j_{\rm bs}^{(a)}/j_{\rm bs}^{\rm NEO}$",
            (-2.7, 5.0),
            [-2, 0, 1, 2, 4],
        ),
    ]
    for ax, (key, title, label, limits, ticks) in zip(axes, panels):
        ax.set_title(title, loc="left", pad=6)
        ax.set(
            xlabel="Order $a$",
            ylabel=label,
            xticks=x[shown],
            xlim=(0.72, 7.28),
            ylim=limits,
            yticks=ticks,
        )
        ax.grid(axis="y", color="#DFE5E9", lw=0.45)
        ax.axhline(0, color="#657482", lw=0.8)
        ax.axhline(1, color="#657482", lw=0.85, ls=(0, (3, 2)))
        for index, (g, p, i) in enumerate(np.argwhere(mismatch[..., key])):
            color, mark, ls = styles[index % len(styles)]
            ratio = values[g, :, p, i, key] / native[g, p, i, key]
            ion = "DCT"[g] + ", " if key == 0 else ""
            ax.plot(
                x[shown],
                ratio[shown],
                label=ion + rf"$p={p + 1}$",
                color=color,
                marker=mark,
                ls=ls,
                lw=1.15,
                ms=3.8,
                mfc="white",
                mew=0.85,
            )
        ax.legend(
            loc="lower right" if key == 0 else "upper right",
            frameon=False,
            handlelength=2.0,
            fontsize=7.5,
        )
    fig.savefig("signs.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_profiles(ref, projected):
    """Compare the first signed profile of each ensemble in NEO units."""
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 0.745 * WIDTH), sharex="col")
    fig.subplots_adjust(
        left=0.076,
        right=0.992,
        top=panel_top(fig, title_pad=15),
        bottom=0.093,
        wspace=0.33,
        hspace=0.24,
    )
    for letter, ax, label in zip("abc", axes[0], GROUPS):
        ax.set_title(f"({letter})  {label}", pad=15)
    legend_handles = {}
    insets = []
    for row, key in enumerate(QUANTITIES):
        for column, species in enumerate("DCT"):
            ax = axes[row, column]
            symbol = [
                rf"$\Gamma_{{\mathrm{{{species}}}}}$",
                rf"$Q_{{\mathrm{{{species}}}}}$",
                r"$j_{\rm bs}$",
            ][row]
            ax.set_ylabel(symbol, labelpad=2)
            base = ref[column]
            x = base["r"]
            curves = [
                ("NEO", base[key], REFERENCE_EDGE, "none"),
                (r"Moment solver ($a=5$)", projected[column, :, row], BLUE, "-"),
            ]
            if key == "current":
                curves.append(("Redl", base["redl"], ENERGY_GREEN, (0, (5, 2, 1, 2, 1, 2))))
            else:
                curves.append(("HS", base["hs_" + key], LEVEL_AMBER, "--"))
                if column == 0:
                    curves.append(("HH", base["hh_" + key], RED, "-."))
            plot_profile_curves(ax, x, curves)
            handles, labels = ax.get_legend_handles_labels()
            legend_handles.update(zip(labels, handles))
            peak = max(np.max(np.abs(values)) for _, values, _, _ in curves)
            exponent = floor(log10(peak)) if peak else 0
            profile_scale(ax, exponent)
            ax.set_xticks((0.25, 0.45, 0.65, 0.85))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if column == 1 and row < 2:
                ins = ax.inset_axes((0.14, 0.14, 0.52, 0.47))
                plot_profile_curves(ins, x, curves)
                ylim = (-0.09e-7, 0.22e-7) if row == 0 else (-0.028e-6, 0.068e-6)
                yticks = (0.0, 0.15e-7) if row == 0 else (0.0, 0.05e-6)
                ins.set_xlim(0.23, 0.70)
                ins.set_ylim(*ylim)
                ins.set_xticks((0.3, 0.5, 0.7))
                ins.set_yticks(yticks)
                scale = 10.0**exponent
                ins.yaxis.set_major_formatter(
                    FuncFormatter(
                        lambda v, _, s=scale: FuncFormatter.fix_minus(f"{round(v / s, 4) or 0:g}")
                    )
                )
                insets.append(ins)
    for ax in axes[-1]:
        ax.set_xlabel(r"$r/a_{\rm minor}$", labelpad=2)
    figure_legend(
        fig,
        legend_handles.values(),
        legend_handles.keys(),
        center=0.53,
        ncols=len(legend_handles),
        handlelength=2.4,
        columnspacing=1.6,
    )
    style_axes([*fig.axes, *insets])
    for ins in insets:
        ins.tick_params(labelsize=6.5, length=1.8, pad=1.8)
        for spine in ins.spines.values():
            spine.set_linewidth(0.5)
            spine.set_edgecolor("#7b858f")
    fig.savefig("profiles.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_convergence(worst):
    """Show the maximum error across profiles for each transport quantity."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(WIDTH, 0.366 * WIDTH))
    fig.subplots_adjust(left=0.103, right=0.986, top=panel_top(fig), bottom=0.215, wspace=0.125)
    style_axes(axes)
    for i, title in enumerate(GROUPS):
        ax = axes[i]
        ax.set_title(f"({'abc'[i]})  {title}", pad=6)
        ax.set(
            yscale="log",
            xlim=(0.1, 17.9),
            ylim=(1.9e-10, 3.2),
            xticks=[1, 3, 5, 7, 11, 13, 17],
            yticks=[1, 1e-2, 1e-4, 1e-6, 1e-8],
        )
        ax.set_xlabel("Order $a$", labelpad=3)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([2, 4, 6, 8], minor=True)
        ax.grid(axis="y", color="#DFE5E9", lw=0.45)
        ax.set_axisbelow(True)
        for channel, color, marker, ls, label in (
            (0, LEVEL_BLUE, "o", "-", r"Particle flux $\Gamma$"),
            (1, LEVEL_AMBER, "s", (0, (3, 1.6)), r"Energy flux $Q$"),
            (2, ENERGY_GREEN, "^", "-", r"Bootstrap current $j_{\rm bs}$"),
        ):
            ax.plot(
                ORDERS,
                worst[i, :, channel],
                marker=marker,
                ms=3.7,
                mew=0.88,
                color=color,
                mfc="white",
                lw=1.12,
                ls=ls,
                label=label,
            )
    figure_legend(
        fig,
        *axes[0].get_legend_handles_labels(),
        center=0.54,
        ncols=3,
    )
    axes[0].set_ylabel("Peak-normalized error")
    fig.savefig("convergence.pdf", metadata={"CreationDate": None})
    plt.close(fig)


RADII = np.arange(1, 6) / 10
ROTATING = (3, 5, 7)
ENERGY_COUNTS = ((4, 4), (7, 4), (4, 7), (7, 7))


def rotation_data():
    """Each surface has three NEO and eighteen projected solves."""
    rows = np.genfromtxt("rotation.csv", delimiter=",", names=True)
    if rows.size != 105 or not np.isfinite(rows.view(float)).all():
        raise ValueError("Expected 105 finite DIII-D results")
    tolerances = np.where(rows["order"] == 0, 1e-6, 1e-8)
    if np.any((rows["residual"] < 0) | (rows["residual"] > tolerances)):
        raise ValueError("Check the native or projected residual")

    def select(order, field=0, counts=(7, 7)):
        mask = (
            (rows["order"] == order)
            & (rows["low"] == counts[0])
            & (rows["high"] == counts[1])
            & (rows["field"] == field)
        )
        data = np.sort(rows[mask], order="r")
        np.testing.assert_allclose(data["r"], RADII, rtol=0, atol=1e-14)
        return data

    profiles = {}
    carbon = {}
    for a in (0, *ROTATING):
        zero = select(a)
        deuterium, impurity, bootstrap = zero["Pi_D"], zero["Pi_C"], zero["J"]
        plus = select(a, 1e-7)["J"]
        minus = select(a, -1e-7)["J"]
        induced = plus - bootstrap
        # The independent negative-field calculation tests linearity.
        np.testing.assert_allclose(
            induced, (plus - minus) / 2, rtol=0, atol=1e-7 * max(abs(induced))
        )
        profiles[a] = np.stack(
            [deuterium, impurity, deuterium + impurity, bootstrap, induced, plus]
        )
        if a:
            for counts in ENERGY_COUNTS:
                carbon[a, counts] = select(a, counts=counts)["Pi_C"]

    peak = np.maximum(1e-14, np.max(abs(profiles[0]), axis=1))
    with open("rotation-summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "order",
                "E_Pi_D",
                "E_Pi_C",
                "E_Pi_i",
                "E_bootstrap",
                "E_induced",
                "E_total",
                "E_Pi_C_44",
                "E_Pi_C_74",
                "E_Pi_C_47",
            ]
        )
        for a in ROTATING:
            errors = np.max(abs(profiles[a] - profiles[0]), axis=1) / peak
            controls = [
                max(abs(carbon[a, pair] - profiles[0][1])) / peak[1] for pair in ENERGY_COUNTS[:-1]
            ]
            writer.writerow([a, *errors, *controls])
    return profiles, carbon


@mpl.rc_context({"lines.dashdot_pattern": [3.3, 3.65, 0.95, 3.65]})
def rotation_lines(ax, reference, curves):
    styles = [
        (LEVEL_BLUE, "-", 1.30),
        (LEVEL_AMBER, "--", 1.26),
        (ENERGY_GREEN, "-.", 1.16),
    ]
    lines = []
    for a, (color, ls, lw) in zip(ROTATING, styles):
        (line,) = ax.plot(
            RADII,
            curves[a],
            color=color,
            ls=ls,
            lw=lw,
            label=rf"$a={a}$",
            zorder=2 + len(lines),
        )
        lines.append(line)
    points = ax.scatter(
        RADII,
        reference,
        marker="o",
        facecolors="white",
        edgecolors=REFERENCE_EDGE,
        s=14,
        linewidths=1,
        zorder=5,
        label="NEO",
    )
    return [points, *lines]


def plot_rotation(profiles):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", figsize=(WIDTH, WIDTH * 0.496))
    fig.subplots_adjust(
        left=0.092,
        right=0.988,
        bottom=0.148,
        top=panel_top(fig),
        hspace=0.43,
        wspace=0.23,
    )
    titles = (
        (
            r"Deuterium  $\Pi_{\rm D}$",
            r"Carbon  $\Pi_{\rm C}$",
            r"Net ion flux  $\Pi_i$",
        ),
        (
            r"Bootstrap  $j_{\rm bs}$",
            r"Induced  $J_{\rm ind}(+h)$",
            r"Total current  $J(+h)$",
        ),
    )
    for j, ax in enumerate(axes.flat):
        scale = 1e8 if j < 3 else 1e2
        handles = rotation_lines(
            ax, profiles[0][j] * scale, {a: profiles[a][j] * scale for a in ROTATING}
        )
    style_axes(axes.flat)
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            ax.set_title(titles[i][j], fontsize=9, pad=6)
            ax.set(xticks=RADII, xlim=(0.078, 0.522))
            ax.set_axisbelow(True)
            ax.grid(False)
            ax.grid(axis="y", lw=0.4, color="#E1E6EB")
            ax.axhline(0, ls=(0, (3, 2)), lw=0.72, color="#7D8790", zorder=2)
            ax.tick_params(labelbottom=i == 1, labelleft=j == 0)
            if i == 1:
                ax.set_xlabel(r"$r/a_{\rm minor}$", labelpad=2)
            if j < 2:
                pos = ax.get_position()
                x = (pos.x1 + row[j + 1].get_position().x0) / 2
                fig.text(
                    x,
                    (pos.y0 + pos.y1) / 2,
                    ("$+$", "$=$")[j],
                    fontsize=8.7,
                    color="#586675",
                    ha="center",
                    va="center",
                )
    axes[0, 0].set(ylim=(-5.9, 5.9), yticks=[-4, -2, 0, 2, 4], ylabel=r"Momentum flux  ($10^{-8}$)")
    axes[1, 0].set(ylim=(-5.8, 3.2), yticks=[-4, -2, 0, 2], ylabel=r"Current  ($10^{-2}$)")
    for axis in axes[:, 0]:
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    figure_legend(
        fig,
        handles=handles,
        ncols=4,
        center=0.542,
        handlelength=2.8,
        columnspacing=2.2,
        fontsize=8,
    )
    fig.savefig("rotation-response.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_resolution(profiles, carbon):
    """Refine either side of the degree-three Schur complement."""
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(WIDTH, WIDTH * 0.435),
        gridspec_kw={"height_ratios": (6, 14)},
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.984,
        bottom=0.170,
        top=panel_top(fig, title_pad=5),
        wspace=0.16,
        hspace=0.50,
    )
    color = ENERGY_GREEN
    ell = np.arange(18)
    e = np.arange(7)[:, None]
    base = np.broadcast_to(e < 4, (7, 18))
    trials = [
        ("Four functions", ell < 0),
        (r"$\ell\leq 3$", ell <= 3),
        (r"$\ell\geq 4$", ell >= 4),
        ("All degrees", ell >= 0),
    ]
    style_axes(axes[1])
    for j, (title, added) in enumerate(trials):
        grid, ax = axes[:, j]
        grid.set_title(f"({chr(97 + j)})  {title}", fontsize=8.6, pad=5)
        for mask, fill in (
            (base, LEVEL_BLUE),
            (~base & added, color),
            (~base & ~added, "#E9EDF1"),
        ):
            y, x = np.nonzero(mask)
            grid.bar(x, np.full(x.size, 0.89), width=0.89, bottom=y - 0.445, color=fill, lw=0)
        grid.set(
            xticks=[0, 3, 7, 12, 17],
            yticks=[0, 3, 6],
            xlim=(-0.5, 17.5),
            ylim=(-0.5, 6.5),
        )
        grid.tick_params(length=0, labelsize=7, pad=1.8, labelleft=j == 0)
        grid.spines[:].set_visible(False)
        grid.grid(False)
        if j == 0:
            grid.set_ylabel(r"Energy index $e$", labelpad=3)
        grid.text(
            0.5,
            -0.33,
            r"Legendre degree $\ell$",
            transform=grid.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
        )
        values = {a: carbon[a, ENERGY_COUNTS[j]] * 1e8 for a in ROTATING}
        handles = rotation_lines(ax, profiles[0][1] * 1e8, values)
        ax.set(
            xticks=RADII,
            xlim=(0.078, 0.522),
            ylim=(-1.28, 7.0),
            yticks=[-1, 0, 2, 4, 6],
        )
        ax.grid(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.4, color="#E1E6EB")
        ax.axhline(0, ls=(0, (3, 2)), lw=0.72, color="#7D8790", zorder=1.8)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.tick_params(labelleft=j == 0)
        ax.set_xlabel(r"$r/a_{\rm minor}$", labelpad=2)
        if j == 0:
            ax.set_ylabel(r"$\Pi_{\rm C}$  ($10^{-8}$)")
    figure_legend(
        fig,
        handles=handles,
        ncols=len(handles),
        center=0.53,
        handlelength=2.7,
        columnspacing=2.1,
        fontsize=8,
    )
    fig.savefig("rotation-resolution.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profiles", "rotation", "all"), default="all", nargs="?")
    mode = parser.parse_args().mode
    if mode != "rotation":
        ref, values, worst = summarize()
        draw_pitch_weights()
        draw_structure()
        plot_signs(ref, values)
        plot_profiles(ref[:, 0], values[:, ORDERS.index(5), 0])
        plot_convergence(worst)
    if mode != "profiles":
        profiles, carbon = rotation_data()
        plot_rotation(profiles)
        plot_resolution(profiles, carbon)
