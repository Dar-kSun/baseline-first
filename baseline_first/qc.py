"""Surface the QC that is already in the file, and name what is not there.

MultiQC never asked anyone to emit anything new: it parsed what tools already
wrote and became the first step everybody runs. This module does the same for
an AnnData. It looks for the per-cell QC columns that scanpy, Seurat, CellRanger
and the common Perturb-seq pipelines already leave in `.obs`, summarises
whichever are present, and lists the ones that are absent by name, because
"this file does not record mitochondrial fraction" is itself a finding about
what the data can support.

It computes nothing new and judges nothing: a field that is here is reported as
it is, and a field that is missing is reported as missing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

# Each entry: what the field means, and the column names pipelines write for it.
KNOWN_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "counts per cell",
        ("total_counts", "n_counts", "nCount_RNA", "total_umis", "umi_count", "UMI_count"),
    ),
    (
        "genes detected per cell",
        ("n_genes_by_counts", "n_genes", "nFeature_RNA", "n_genes_detected", "gene_count"),
    ),
    (
        "mitochondrial fraction",
        ("pct_counts_mt", "pct_counts_mito", "percent_mito", "percent.mt", "mt_frac"),
    ),
    ("ribosomal fraction", ("pct_counts_ribo", "percent_ribo", "ribo_frac")),
    (
        "doublet call or score",
        ("doublet_score", "scrublet_score", "predicted_doublet", "doublet_class", "is_doublet"),
    ),
    ("cell cycle phase", ("phase", "Phase", "cell_cycle_phase", "S_score", "G2M_score")),
    (
        "batch or sample of origin",
        ("batch", "sample", "sample_id", "gem_group", "donor", "donor_id", "library", "lane"),
    ),
    (
        "guide identity",
        ("guide_identity", "guide_id", "guide", "sgRNA", "gRNA", "guide_call", "ntc_id"),
    ),
    ("guides per cell (MOI)", ("num_guides", "n_guides", "guide_count", "moi")),
    ("QC pass flag", ("qc_pass", "passed_qc", "pass_filter", "is_cell", "filtered")),
)


@dataclass(frozen=True)
class QCField:
    """One QC field found in the file, summarised as it was written."""

    label: str
    column: str
    summary: str


def _summarise(values: pd.Series) -> str:
    values = values.dropna()
    if len(values) == 0:
        return "present but empty"
    if pd.api.types.is_bool_dtype(values):
        true = int(values.sum())
        return f"{true:,} of {len(values):,} cells True ({true / len(values):.1%})"
    if pd.api.types.is_numeric_dtype(values):
        q25, median, q75 = np.percentile(values.to_numpy(dtype=float), [25, 50, 75])
        return f"median {median:,.3g} [IQR {q25:,.3g} to {q75:,.3g}]"
    counts = values.value_counts()
    top = counts.index[0]
    return (
        f"{counts.size:,} distinct values; most common {str(top)[:40]!r} "
        f"({counts.iloc[0]:,} cells, {counts.iloc[0] / len(values):.1%})"
    )


def collect_qc(adata) -> tuple[list[QCField], list[str]]:
    """Return (fields found, labels of fields not in this file)."""
    found, missing = [], []
    for label, candidates in KNOWN_FIELDS:
        column = next((c for c in candidates if c in adata.obs.columns), None)
        if column is None:
            missing.append(label)
        else:
            found.append(QCField(label, column, _summarise(adata.obs[column])))
    return found, missing


def describe_matrix(adata) -> tuple[str, bool]:
    """Describe `X`'s scale, and say whether it looks like raw counts.

    The effective-n estimate wants a variance-stabilised scale, so whether this
    file holds counts or log-normalised values changes how its ICC should be
    read. Decided from a sample of the stored values, not from a flag.
    """
    X = adata.X
    data = X.data if sp.issparse(X) else np.asarray(X).ravel()
    sample = np.asarray(data[:200_000] if len(data) else [0.0], dtype=float)
    nonzero = sample[sample != 0]
    integral = bool(len(nonzero)) and bool(np.allclose(nonzero, np.rint(nonzero)))
    stored = X.nnz if sp.issparse(X) else int(np.count_nonzero(X))
    density = stored / max(1, adata.n_obs * adata.n_vars)
    kind = "integer counts" if integral else "non-integer (already normalised or log-scaled)"
    note = (
        f"X holds {kind}; maximum stored value {float(sample.max()):,.3g}, "
        f"{density:.1%} of entries non-zero"
    )
    return note, integral


def uns_provenance(adata) -> list[str]:
    """Lines describing what `.uns` records about where the data came from."""
    lines = []
    record = adata.uns.get("baseline_first")
    if isinstance(record, dict):
        lines += [f"{key}: {value}" for key, value in record.items()]
    others = sorted(k for k in adata.uns if k != "baseline_first")
    if others:
        lines.append("other .uns keys: " + ", ".join(others))
    return lines
