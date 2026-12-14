"""Matplotlib defaults for IOP Publishing figures (Arial-metric sans, 6.5-8 pt at final size,
75/153 mm widths, the single- and full-text widths of the iopjournal layout)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 75 * MM, 110 * MM, 153 * MM          # IOP text width: 153 mm (figures placed at 100%)

INK, INK2, MUTED, GRID = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#e6e6e6"
# validated categorical order (adjacent CVD dE >= 9.1, normal-vision dE >= 19.6)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# ordinal altitude ramp (single blue hue, light -> dark; lightest step clears 2:1)
COHORT_COL = {"low": "#86b6ef", "mid": "#2a78d6", "high": "#104281"}
REGION_COL = {"slovenska_bistrica": "#eb6834", "podravje": "#a8431a"}
MODEL_COL = {
    "sVQ-GAM": "#eb6834", "VQ-GAM (λ = 0)": "#f5a77f", "P-spline GAM": "#2a78d6", "Fourier-GAM": "#1baf7a", "NB-GLM (Serfling)": "#008300",
    "LSTM": "#6250d6", "LightGBM": "#eda100", "ARIMAX-DHR": "#e87ba4", "pyGAM (Gaussian)": "#5598e7", "SVR": "#8c8c8c",
    "QNN": "#e34948", "Quantum kernel (QKRR)": "#b04a8f", "Naive VQ-GAM": "#7a5230",
    "Persistence": "#9a9a9a", "Seasonal naive": "#bdbdbd",
}
MODEL_ORDER = ["sVQ-GAM", "VQ-GAM (λ = 0)", "Fourier-GAM", "P-spline GAM", "NB-GLM (Serfling)", "pyGAM (Gaussian)", "ARIMAX-DHR",
               "LightGBM", "SVR", "LSTM", "QNN", "Quantum kernel (QKRR)", "Naive VQ-GAM", "Persistence", "Seasonal naive"]
QUANTUM_MODELS = {"sVQ-GAM", "VQ-GAM (λ = 0)", "QNN", "Quantum kernel (QKRR)", "Naive VQ-GAM"}
DS_ORDER = ["low", "mid", "high", "slovenska_bistrica", "podravje"]
DS_NAME = {"low": "Low altitude", "mid": "Mid altitude", "high": "High altitude",
           "slovenska_bistrica": "Slovenska Bistrica", "podravje": "Podravje"}
DS_SHORT = {"low": "Low", "mid": "Mid", "high": "High", "slovenska_bistrica": "Sl. Bistrica", "podravje": "Podravje"}


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "lines.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
        "axes.titleweight": "normal", "axes.titlepad": 3, "mathtext.default": "regular",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, path):
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".png", dpi=300)
    plt.close(fig)
