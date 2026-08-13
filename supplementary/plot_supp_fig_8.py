"""
plot_supp_fig_8.py
===================
Supplementary Figure 8: Extended case studies — mirror spectrum–structure
pairs across diverse compound categories, mimicking Figure GNPS-pseudo Panel e.

Layout: 3 rows × 4 columns
  Row 1 — Lipids
  Row 2 — Peptides
  Row 3 — Flavonoids

Each cell: mirror spectrum (GNPS ↑, NIST ↓) + molecular structure + annotation.

Data: GNPS vs NIST23 overlap + DeepMass results (same as Figure GNPS-pseudo).
"""

import os, sys, json, re, warnings, io
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.logger().setLevel(RDLogger.ERROR)
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# 0. Paths & configuration
# ═══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

OVERLAP_CSV  = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23",
                             "gnps_nist_overlap.csv")
OVERLAP_JSON = os.path.join(BASE_DIR, "analysis", "GNPS_vs_NIST23",
                             "gnps_nist_overlap.json")
DM_RESULTS_CSV = os.path.join(BASE_DIR, "analysis", "GNPS_deepmass",
                               "GNPS_deepmass_results.csv")

OUTPUT_PDF = os.path.join(SCRIPT_DIR, "plot_supp_fig_8.pdf")
OUTPUT_PNG = os.path.join(SCRIPT_DIR, "plot_supp_fig_8.png")

DPI = 300
FIG_WIDTH  = 22.0
FIG_HEIGHT = 24.0   # 5 rows (Lipids, Peptides, Flavonoids, Nucleosides, Carbs)

# Minimum similarity thresholds for case selection
MIN_ENTROPY = 0.3
MIN_COSINE  = 0.3

# ── Colour palette ──
C_GNPS       = "#2ca02c"   # green
C_NIST       = "#d62728"   # red
C_LIPID      = "#1f77b4"   # blue
C_PEPTIDE    = "#ff7f0e"   # orange
C_FLAVONOID  = "#9467bd"   # purple
C_NUCLEOSIDE = "#8c564b"   # brown
C_CARB       = "#17becf"   # cyan

# ── Compound category definitions (keyword patterns on NIST compound name) ──
CATEGORY_PATTERNS = {
    "Lipids": [
        r"fatty acid", r"glycerol", r"phosphatidyl", r"sphingo", r"ceramide",
        r"cholesterol", r"sterol", r"eicosanoid", r"prostaglandin", r"\bacyl\b",
        r"oleoyl", r"palmitoyl", r"stearoyl", r"linoleoyl", r"arachidon",
        r"plasmalogen", r"diacyl", r"monoacyl", r"triacyl", r"\blipid\b",
        r"ganglioside", r"cerebroside", r"cardiolipin", r"\blyso\b",
        r"phosphocholine", r"phosphoethanolamine", r"phosphoglycer",
        r"\bhydroxy.*acid$", r"\boxo.*acid$",
        r"dienoic acid", r"trienoic acid", r"tetraenoic acid",
        r"pentaenoic acid", r"hexaenoic acid",
        r"eicosatetraeno", r"docosahexaeno", r"octadeca",
        r"eicosadienoic", r"eicosatrienoic", r"eicosapentaenoic",
        r"octadecadienoic", r"octadecatrienoic",
        r"tetradecanoic", r"hexadecanoic", r"octadecanoic",
        r"linoleic", r"linolenic", r"oleic", r"stearic", r"palmitic",
        r"myristic", r"arachidic", r"behenic", r"lignoceric",
        r"decanoic acid", r"undecanoic acid", r"dodecanoic acid",
        r"tridecanoic acid", r"pentadecanoic acid", r"heptadecanoic acid",
        r"nonadecanoic acid", r"eicosanoic acid", r"docosanoic acid",
    ],
    "Peptides": [
        r"dipeptide", r"tripeptide", r"oligopeptide", r"cyclopeptide",
        r"(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)-"
        r"(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)",
        r"^[A-Z][a-z]{2}-[A-Z][a-z]{2}$",   # e.g. Phe-Phe, Leu-Trp
        r"^[A-Z][a-z]{2}-[A-Z][a-z]{2}-[A-Z][a-z]{2}$",  # tripeptide
        r"Cyclo\(", r"\bpeptide\b",
        r"cyclo-[A-Z]", r"carnosine", r"anserine", r"glutathione",
    ],
    "Flavonoids": [
        r"flavone", r"flavonol", r"flavanone", r"isoflavone",
        r"anthocyanin", r"catechin", r"epicatechin", r"quercetin",
        r"kaempferol", r"apigenin", r"luteolin", r"genistein",
        r"daidzein", r"sissotrin", r"biochanin", r"formononetin",
        r"naringenin", r"hesperetin", r"rutin", r"myricetin",
        r"chalcone", r"anthocyanidin", r"procyanidin", r"proanthocyanidin",
        r"isoflavonoid", r"prenylflavonoid", r"flavonoid",
        r"dihydrokaempferol", r"dihydromyricetin",
    ],
    "Nucleosides": [
        r"nucleoside", r"nucleotide",
        r"adenosine", r"guanosine", r"cytidine", r"thymidine",
        r"uridine", r"inosine", r"xanthosine", r"thioadenosine",
        r"\badenine\b", r"\bguanine\b", r"\bcytosine\b",
        r"\bthymine\b", r"\buracil\b",
        r"\bcAMP\b", r"\bcGMP\b",
        r"\bNAD\b", r"\bNADH\b", r"\bNADP", r"\bFAD\b",
        r"\bATP\b", r"\bGTP\b", r"\bUTP\b", r"\bCTP\b",
        r"riboside", r"deoxyribose",
        r"diphosphate", r"triphosphate", r"monophosphate",
    ],
    "Carbohydrates": [
        r"glucose", r"fructose", r"sucrose", r"maltose", r"lactose",
        r"galactose", r"mannose", r"xylose", r"ribose",
        r"glycoside", r"glucoside", r"galactoside", r"mannoside",
        r"fucoside", r"rhamnoside", r"arabinoside",
        r"glucuronide", r"galacturonide",
        r"\bsugar\b", r"disaccharide", r"trisaccharide", r"oligosaccharide",
        r"cellobiose", r"melibiose", r"raffinose", r"stachyose",
        r"trehalose", r"sorbitol", r"mannitol", r"xylitol",
        r"pentose", r"hexose", r"heptose", r"furanose", r"pyranose",
    ],
}

CATEGORY_COLORS = {
    "Lipids":        C_LIPID,
    "Peptides":      C_PEPTIDE,
    "Flavonoids":    C_FLAVONOID,
    "Nucleosides":   C_NUCLEOSIDE,
    "Carbohydrates": C_CARB,
}

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family":        "Arial",
    "font.size":          9,
    "axes.titlesize":     9,
    "axes.labelsize":     8,
    "xtick.labelsize":    7,
    "ytick.labelsize":    7,
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
    "axes.edgecolor":     "black",
    "axes.linewidth":     0.8,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "savefig.dpi":        DPI,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "legend.frameon":     False,
})


def _hide_spines(ax):
    """Hide top and right spines for clean look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Data loading & case selection
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_merge():
    """Load overlap CSV, DM results; merge on inchikey; return DataFrame."""
    print("Loading data …")

    df_overlap = pd.read_csv(OVERLAP_CSV)
    print(f"  Overlap CSV:   {len(df_overlap):,} rows")

    df_dm = pd.read_csv(DM_RESULTS_CSV)
    print(f"  DM results:    {len(df_dm):,} rows")

    df_merged = df_overlap.merge(
        df_dm[["inchikey", "deepmass_snr"]],
        left_on="gnps_inchikey",
        right_on="inchikey",
        how="left",
    )
    df_merged.drop(columns=["inchikey"], inplace=True)
    print(f"  Merged:        {len(df_merged):,} rows  "
          f"(with SNR: {df_merged['deepmass_snr'].notna().sum():,})")

    return df_merged


def classify_compound(name):
    """Return category label for a NIST compound name, or None."""
    if not isinstance(name, str):
        return None
    for cat, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, name, re.IGNORECASE):
                return cat
    return None


def select_case_studies(df, n_per_row=4):
    """
    Select case studies grouped by compound category.

    Strategy
    --------
    1. Filter for reasonable spectral matches (entropy & cosine > MIN).
    2. Classify each compound into a category (Lipids / Peptides / Flavonoids).
    3. Within each category, sort by combined similarity (entropy + cosine)
       and pick the top *n_per_row* unique compounds (by NIST InChIKey).
    4. Compounds already used in a higher-priority category are skipped.
    """
    print("\nSelecting case studies …")

    valid = df[
        (df["entropy_similarity"] > MIN_ENTROPY) &
        (df["cosine_similarity"]  > MIN_COSINE)  &
        df["deepmass_snr"].notna()
    ].copy()

    valid["combined_sim"] = valid["entropy_similarity"] + valid["cosine_similarity"]
    valid["category"] = valid["nist_compound_name"].apply(classify_compound)

    # Count per category
    for cat in CATEGORY_PATTERNS:
        n_cat = (valid["category"] == cat).sum()
        print(f"  {cat}: {n_cat:,} candidates")

    # Sort globally by combined similarity
    valid = valid.sort_values("combined_sim", ascending=False)

    # Pick top-N per category, globally unique by NIST InChIKey
    cat_order = list(CATEGORY_PATTERNS.keys())  # Lipids first, then Peptides, Flavonoids
    picks_by_cat = {cat: [] for cat in cat_order}
    seen_nist_ik = set()

    for _, row in valid.iterrows():
        cat = row["category"]
        if cat is None or cat not in picks_by_cat:
            continue
        nik = str(row.get("nist_inchikey", ""))[:14]
        if nik in seen_nist_ik:
            continue
        if len(picks_by_cat[cat]) < n_per_row:
            picks_by_cat[cat].append(row)
            seen_nist_ik.add(nik)

        # Stop when all categories are full
        if all(len(v) >= n_per_row for v in picks_by_cat.values()):
            break

    for cat in cat_order:
        print(f"  Picked — {cat}: {len(picks_by_cat[cat])}")

    return picks_by_cat


def load_spectra_lookup(compound_names):
    """Load gnps_peaks / nist_peaks / nist_smiles from the overlap JSON."""
    print("Loading spectra from JSON …")

    name_set = set(compound_names)
    lookup = {}

    with open(OVERLAP_JSON, "r") as fh:
        data = json.load(fh)

    for item in data:
        nm = item.get("compound_name", "")
        if nm in name_set:
            lookup[nm] = {
                "gnps_peaks":         item.get("gnps_peaks", []),
                "nist_peaks":         item.get("nist_peaks", []),
                "nist_smiles":        item.get("nist_smiles", ""),
                "nist_compound_name": item.get("nist_compound_name", ""),
            }

    print(f"  Loaded spectra for {len(lookup)} / {len(name_set)} compounds")
    return lookup


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Drawing helpers  (mirror spectrum + structure — matching Panel e)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_mirror(ax, gnps_peaks, nist_peaks, title=""):
    """Mirror spectrum: GNPS up (green), NIST down (red)."""
    if not gnps_peaks or not nist_peaks:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                fontsize=8, transform=ax.transAxes)
        ax.axis("off")
        return

    gmz   = np.array([p[0] for p in gnps_peaks])
    gint  = np.array([p[1] for p in gnps_peaks])
    nmz   = np.array([p[0] for p in nist_peaks])
    nint  = np.array([p[1] for p in nist_peaks])

    if gint.max() > 0:
        gint = gint / gint.max() * 100
    if nint.max() > 0:
        nint = nint / nint.max() * 100

    ax.vlines(gmz, 0, gint, colors=C_GNPS, linewidths=0.6, alpha=0.85)
    ax.vlines(nmz, 0, -nint, colors=C_NIST, linewidths=0.6, alpha=0.85)
    ax.axhline(y=0, color="black", linewidth=0.5)

    ax.set_xlabel("m/z", fontsize=7)
    ax.set_ylabel("Intensity (%)", fontsize=7)
    ax.set_title(title, fontsize=6.5, fontweight="bold")

    all_mz = np.concatenate([gmz, nmz])
    pad = max((all_mz.max() - all_mz.min()) * 0.05, 5)
    ax.set_xlim(max(0, all_mz.min() - pad), all_mz.max() + pad)
    ax.set_ylim(-105, 105)
    ax.tick_params(labelsize=6)

    ax.text(0.02, 0.94, "GNPS", transform=ax.transAxes, fontsize=5.5,
            color=C_GNPS, va="top", fontweight="bold")
    ax.text(0.02, 0.04, "NIST", transform=ax.transAxes, fontsize=5.5,
            color=C_NIST, va="bottom", fontweight="bold")
    _hide_spines(ax)


def draw_structure(ax, smiles):
    """Draw a molecule using RDKit (matching Panel e style)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                fontsize=8, transform=ax.transAxes)
        ax.axis("off")
        return

    try:
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DCairo(240, 140)
        opts = drawer.drawOptions()
        opts.bondLineWidth = 2.0
        opts.clearBackground = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        from matplotlib import image as mpimg
        ax.imshow(mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format="png"))
    except Exception:
        try:
            ax.imshow(Draw.MolToImage(mol, size=(240, 140)))
        except Exception:
            ax.text(0.5, 0.5, "Error", ha="center", va="center",
                    fontsize=8, transform=ax.transAxes)
    ax.axis("off")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Figure assembly
# ═══════════════════════════════════════════════════════════════════════════════

def build_figure(picks_by_cat, spectra_lookup):
    """Build the 3-row × 4-column figure."""
    print("\nBuilding figure …")

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")

    gs = GridSpec(5, 1, figure=fig,
                  left=0.04, right=0.99, bottom=0.02, top=0.98,
                  hspace=0.28, height_ratios=[1, 1, 1, 1, 1])

    cat_order = list(CATEGORY_PATTERNS.keys())

    for row_idx, cat in enumerate(cat_order):
        picks = picks_by_cat[cat]
        acc = CATEGORY_COLORS.get(cat, "#333333")

        gs_row = GridSpecFromSubplotSpec(
            2, 4, subplot_spec=gs[row_idx],
            height_ratios=[3.5, 0.45], hspace=0.08, wspace=0.20,
        )

        for col in range(4):
            # ── Top sub-cell: split into spectrum + structure ──
            gs_cell = GridSpecFromSubplotSpec(
                1, 2, subplot_spec=gs_row[0, col],
                width_ratios=[1.5, 1], wspace=0.06,
            )
            ax_spec   = fig.add_subplot(gs_cell[0, 0])
            ax_struct = fig.add_subplot(gs_cell[0, 1])

            if col < len(picks):
                row_data = picks[col]
                cn = row_data["compound_name"]
                sp = spectra_lookup.get(cn, {})

                name = sp.get("nist_compound_name",
                              row_data.get("nist_compound_name", cn))
                short = name[:50] + "…" if len(name) > 50 else name

                draw_mirror(
                    ax_spec,
                    sp.get("gnps_peaks", []),
                    sp.get("nist_peaks", []),
                    title=short,
                )
                draw_structure(ax_struct, sp.get("nist_smiles", ""))

                # ── Bottom sub-cell: annotation ──
                ax_ann = fig.add_subplot(gs_row[1, col])
                ax_ann.axis("off")

                ent = row_data["entropy_similarity"]
                cos = row_data["cosine_similarity"]
                snr = row_data.get("deepmass_snr", float("nan"))

                txt = f"Entropy: {ent:.3f}  |  Cosine: {cos:.3f}"
                if pd.notna(snr):
                    txt += f"  |  SNR: {snr:.1f}"

                ax_ann.text(
                    0.5, 0.55, txt, ha="center", va="center",
                    fontsize=7.0, transform=ax_ann.transAxes,
                    fontweight="bold", color="#333333",
                )
            else:
                ax_spec.axis("off")
                ax_struct.axis("off")

        # ── Row label ──
        ax_label = fig.add_subplot(gs[row_idx])
        ax_label.text(
            -0.02, 0.5, cat,
            transform=ax_label.transAxes,
            fontsize=12, fontweight="bold", va="center", ha="right",
            rotation=90, color=acc,
        )
        ax_label.axis("off")

    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 62)
    print("MassSNR — Supplementary Figure 8")
    print("Mirror Spectrum–Structure Case Studies by Compound Category")
    print("=" * 62)

    # 1. Load data
    df_merged = load_and_merge()

    # 2. Select cases per category
    picks_by_cat = select_case_studies(df_merged, n_per_row=4)

    # 3. Load spectra from JSON
    all_names = set()
    for picks in picks_by_cat.values():
        for r in picks:
            all_names.add(r["compound_name"])
    spectra_lookup = load_spectra_lookup(all_names)

    # 4. Build & save figure
    fig = build_figure(picks_by_cat, spectra_lookup)

    print(f"\nSaving → {OUTPUT_PNG}")
    fig.savefig(OUTPUT_PNG, format="png")
    print(f"Saving → {OUTPUT_PDF}")
    try:
        fig.savefig(OUTPUT_PDF, format="pdf")
    except PermissionError:
        alt_pdf = OUTPUT_PDF.replace(".pdf", "_v2.pdf")
        print(f"  (PDF locked — saving to {alt_pdf})")
        fig.savefig(alt_pdf, format="pdf")

    plt.close(fig)
    print("\nDone — plot_supp_fig_8.png + plot_supp_fig_8.pdf")
    print("=" * 62)


if __name__ == "__main__":
    main()
