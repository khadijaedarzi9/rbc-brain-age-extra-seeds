"""Glasser parcel names, missingness helpers, and modeling keep-lists."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NA_VALUES = ["n/a", "N/A", "NA", "nan", "NaN"]
ALWAYS_DROP_FMRI = ("Left_H", "Right_H", "Left_PreS", "Right_PreS")
ALWAYS_DROP_SMRI = ("???",)
PERSON_DROP_FMRI = ("Left_EC", "Right_EC")


def project_root() -> Path:
    here = Path(__file__).resolve()
    return here.parents[1]


def derived_dir() -> Path:
    out = project_root() / "data" / "derived" / "glasser"
    out.mkdir(parents=True, exist_ok=True)
    return out


def smri_struct_to_fmri(name: str) -> str | None:
    """Map FreeSurfer-Post structname to XCP-D Glasser matrix label.

    ``L_V1_ROI`` → ``Left_V1``, ``R_H_ROI`` → ``Right_H``.
    Medial-wall ``???`` returns None (drop).
    """
    s = str(name).strip()
    if s in ALWAYS_DROP_SMRI or s.lower() in {"nan", "none", ""}:
        return None
    if s.endswith("_ROI"):
        s = s[:-4]
    if s.startswith("L_"):
        return "Left_" + s[2:]
    if s.startswith("R_"):
        return "Right_" + s[2:]
    return s


def read_fmri_matrix(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        na_values=NA_VALUES,
        keep_default_na=True,
        low_memory=False,
    )


def read_smri_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=NA_VALUES, keep_default_na=True)


def fmri_empty_parcels(path: Path) -> list[str]:
    """Parcels whose off-diagonal connectivity is entirely missing."""
    df = read_fmri_matrix(path)
    arr = df.to_numpy(dtype=float)
    n = arr.shape[0]
    nan_per_row = np.isnan(arr).sum(axis=1)
    labels = [str(x) for x in df.index]
    return [labels[i] for i in np.flatnonzero(nan_per_row >= (n - 1))]


def smri_missing_numeric(path: Path) -> pd.DataFrame:
    """Rows/columns in an sMRI table that are non-numeric or NA (excluding ???)."""
    df = read_smri_table(path)
    name_col = "structname" if "structname" in df.columns else None
    numeric_cols = [
        c
        for c in ("thickavg", "grayvol", "surfarea", "numvert", "mean_wgpct")
        if c in df.columns
    ]
    rows = []
    for c in numeric_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        bad = s.isna()
        if name_col:
            bad = bad & ~df[name_col].astype(str).isin(ALWAYS_DROP_SMRI)
        if bad.any():
            for idx in df.index[bad]:
                rows.append(
                    {
                        "structname": df.at[idx, name_col] if name_col else "",
                        "column": c,
                    }
                )
    return pd.DataFrame(rows)


def build_name_map(smri_path: Path, fmri_path: Path) -> pd.DataFrame:
    smri = read_smri_table(smri_path)
    fmri = read_fmri_matrix(fmri_path)
    fmri_names = [str(x) for x in fmri.index]
    recs = []
    for _, row in smri.iterrows():
        raw = str(row.get("structname", ""))
        hemi = str(row.get("hemisphere", ""))
        mapped = smri_struct_to_fmri(raw)
        recs.append(
            {
                "smri_name": raw,
                "smri_hemi": hemi,
                "fmri_name": mapped,
                "in_fmri": mapped in fmri_names if mapped else False,
                "drop": mapped is None or mapped in ALWAYS_DROP_FMRI,
                "drop_reason": (
                    "medial_wall"
                    if mapped is None
                    else (
                        "atlas_drop_no_fmri_signal"
                        if mapped in ALWAYS_DROP_FMRI
                        else ""
                    )
                ),
            }
        )
    mapped_set = {r["fmri_name"] for r in recs if r["fmri_name"]}
    for name in fmri_names:
        if name not in mapped_set:
            recs.append(
                {
                    "smri_name": "",
                    "smri_hemi": "",
                    "fmri_name": name,
                    "in_fmri": True,
                    "drop": name in ALWAYS_DROP_FMRI,
                    "drop_reason": "fmri_only" + ("_atlas_drop" if name in ALWAYS_DROP_FMRI else ""),
                }
            )
    return pd.DataFrame(recs)


def keep_parcel_table(
    name_map: pd.DataFrame,
    fmri_order: list[str],
    extra_drop: list[str] | None = None,
) -> pd.DataFrame:
    """Canonical GNN node list in XCP-D matrix order, minus dropped parcels."""
    extra = set(extra_drop or [])
    drop_names = set(ALWAYS_DROP_FMRI) | extra
    smri_rows = name_map[name_map["smri_name"].astype(str).str.len() > 0].drop_duplicates(
        "fmri_name"
    )
    smri_by_fmri = smri_rows.set_index("fmri_name")
    rows = []
    for name in fmri_order:
        if name in drop_names or name not in smri_by_fmri.index:
            continue
        rec = smri_by_fmri.loc[name]
        rows.append(
            {
                "node_index": len(rows),
                "fmri_name": name,
                "smri_name": rec["smri_name"],
                "smri_hemi": rec["smri_hemi"],
            }
        )
    return pd.DataFrame(rows)


def subset_smri(df: pd.DataFrame, keep: pd.DataFrame) -> pd.DataFrame:
    wanted = set(keep["smri_name"])
    out = df[df["structname"].astype(str).isin(wanted)].copy()
    order = {n: i for i, n in enumerate(keep["smri_name"])}
    out["_ord"] = out["structname"].map(order)
    return out.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


def subset_fmri(df: pd.DataFrame, keep: pd.DataFrame) -> pd.DataFrame:
    names = keep["fmri_name"].tolist()
    return df.loc[names, names]
