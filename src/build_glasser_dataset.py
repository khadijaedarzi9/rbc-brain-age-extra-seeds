"""Build modelling-ready Glasser files from the new RBC XCP-D / FreeSurfer-Post release.

Produces:
  outputs/new_release_glasser_manifest.csv
  outputs/new_release_glasser_matrices.npz
plus audit tables under outputs/new_release_glasser_audits/
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from glasser_parcels import (
    ALWAYS_DROP_FMRI,
    ALWAYS_DROP_SMRI,
    NA_VALUES,
    PERSON_DROP_FMRI,
    derived_dir,
    project_root,
    read_fmri_matrix,
    read_smri_table,
)

STUDIES = ("BHRC", "CCNP", "HBN", "NKI", "PNC")
ATLAS = "Glasser"
TASK = "rest"
N_GLASSER = 360
SMRI_METRICS = (
    "surfarea",
    "grayvol",
    "thickavg",
    "thickstd",
    "meancurv",
    "gauscurv",
    "foldind",
    "curvind",
)
ACQ_KEEP = {
    "BHRC": ("(none)",),
    "CCNP": ("(none)",),
    "HBN": ("(none)",),
    "NKI": ("645",),
    "PNC": ("singleband",),
}
# CCNP / HBN / PNC: one session per person.
# BHRC: keep every valid session.
# NKI: keep BAS/FLU sessions; treat TRT as test-retest.
SESSION_SELECTION = {
    "BHRC": "keep_all_valid_sessions",
    "CCNP": "one_session_per_person",
    "HBN": "one_session_per_person",
    "NKI": "keep_bas_flu_drop_trt_if_other_exists",
    "PNC": "one_session_per_person",
}
# Subject-level age fill is only safe when this study keeps one session per person.
ONE_SESSION_STUDIES = frozenset(
    s for s, rule in SESSION_SELECTION.items() if rule == "one_session_per_person"
)
SESSION_SELECTION_LABELS = {
    "BHRC": "Keep all valid sessions",
    "CCNP": "Keep one session per person",
    "HBN": "Keep one session per person",
    "NKI": "Keep all BAS/FLU sessions; drop TRT if BAS or FLU exists",
    "PNC": "Keep one session per person",
}
COUNT_STAGE_LABELS = {
    "scan_fmri": "Rest Glasser fMRI files after acquisition filter",
    "scan_smri": "Glasser sMRI surface-stat files",
    "fmri_qc_good": "fMRI kept: motion_exclude = 0 (good scan)",
    "smri_qc_good": "sMRI kept: T1 QC = Pass (good scan)",
    "one_run_per_session": "fMRI after keeping one run per person-session",
    "after_session_selection": "fMRI after session selection",
    "matched_session": "Matched fMRI + sMRI at the same session",
    "after_ec_drop": "After dropping people with empty EC",
    "after_age": "After dropping rows with no age",
    "load_rows": "Rows sent to matrix and sMRI loading",
    "loaded": "Rows that loaded successfully (final modelling N)",
}
SESSION_RULE_LABELS = {
    "longitudinal_keep_all": "Kept: all valid sessions for this person",
    "single_session_only_session": "Kept: this person had only one session",
    "single_session_best_quality": "Kept: best session (one-session study)",
    "single_session_dropped": "Dropped: extra session in a one-session study",
    "test_retest_dropped_longitudinal_exists": "Dropped TRT: this person already has BAS or FLU",
    "test_retest_best_quality": "Kept: best TRT (no BAS/FLU for this person)",
    "test_retest_dropped": "Dropped: extra TRT session",
}
DROP_REASON_LABELS = {
    "extra_run_same_session": "Extra rest run in the same session (kept the lowest-motion run)",
    "nki_trt_dropped_because_bas_or_flu_exists": "NKI TRT dropped because this person already has BAS or FLU",
    "single_session_study_extra_session": "Extra session dropped (this study keeps one session per person)",
    "nki_extra_trt": "Extra NKI TRT session",
    "no_session_matched_smri": "No matching sMRI at the same session",
    "no_session_matched_fmri": "No matching fMRI at the same session",
    "ec_na_drop_person_both_modalities": "Empty EC: dropped this person from fMRI and sMRI",
    "missing_age": "No age in the BIDS participants table",
}
FMRI_MIN_BYTES = 500_000
SMRI_MIN_BYTES = 5_000
DIAG_TOL = 1e-4
SYM_TOL = 1e-5


def data_root() -> Path:
    return (Path.home() / "rbc_project" / "rbc_new_release").expanduser()


def bids_root() -> Path:
    return (Path.home() / "rbc_project").expanduser()


def output_dir() -> Path:
    out = project_root() / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def audit_dir() -> Path:
    out = output_dir() / "new_release_glasser_audits"
    out.mkdir(parents=True, exist_ok=True)
    return out


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S") + "  " + msg, flush=True)


def parse_entities(text: str) -> dict[str, str]:
    name = Path(str(text)).name
    out = {
        "subject": "",
        "session": "",
        "task": "",
        "acquisition": "(none)",
        "run": "",
        "atlas": "",
    }
    m = re.search(r"sub-([A-Za-z0-9]+)", name)
    if m:
        out["subject"] = m.group(1)
    for key, dest in (("ses", "session"), ("task", "task"), ("acq", "acquisition"), ("run", "run")):
        m = re.search(rf"(?:^|_){key}-([A-Za-z0-9]+)", name)
        if m:
            out[dest] = m.group(1)
    if "seg-Glasser" in name or "seg-glasser" in name:
        out["atlas"] = ATLAS
    return out


def norm_sub(v) -> str:
    s = str(v).strip()
    s = re.sub(r"^sub-", "", s, flags=re.I)
    s = re.sub(r"\.0$", "", s)
    return "" if s in {"nan", "None", "<NA>", ""} else s


def norm_ses(v) -> str:
    s = str(v).strip()
    s = re.sub(r"^ses-", "", s, flags=re.I)
    s = s.replace("-", "")
    s = re.sub(r"\.0$", "", s)
    return "" if s in {"nan", "None", "<NA>", ""} else s


def norm_run(v) -> str:
    s = str(v).strip()
    s = re.sub(r"^run-", "", s, flags=re.I)
    s = re.sub(r"\.0$", "", s)
    if s in {"nan", "None", "<NA>", "(none)", ""}:
        return ""
    if s.isdigit():
        return str(int(s))
    return s


def keep_fmri_file(study: str, name: str) -> bool:
    if "task-rest" not in name:
        return False
    if "seg-Glasser_stat-pearsoncorrelation_relmat.tsv" not in name:
        return False
    allowed = ACQ_KEEP[study]
    has_acq = "_acq-" in name
    if allowed == ("(none)",):
        return not has_acq
    if not has_acq:
        return False
    acq = parse_entities(name)["acquisition"]
    return acq in allowed and "VARIANT" not in name


def find_paths(folder: Path, pattern: str) -> list[Path]:
    if not folder.is_dir():
        log(f"MISSING dataset {folder}")
        return []
    proc = subprocess.run(
        ["find", str(folder), "(", "-type", "f", "-o", "-type", "l", ")", "-name", pattern],
        capture_output=True,
        text=True,
    )
    return [Path(p) for p in proc.stdout.splitlines() if p.strip()]


def row_key(row: pd.Series | dict, cols: tuple[str, ...] = ("study", "subject", "session")) -> str:
    return "|".join(str(row[c]) for c in cols)


def subject_index_value(row: pd.Series | dict) -> str:
    return f"{row['study']}|{row['subject']}|{row['session']}"


def scan_fmri(root: Path | None = None) -> pd.DataFrame:
    root = root or data_root()
    recs = []
    for study in STUDIES:
        folder = root / f"{study}_XCP-D"
        log(f"Scan fMRI {study}: {folder}")
        paths = find_paths(folder, "*task-rest*seg-Glasser_stat-pearsoncorrelation_relmat.tsv")
        n_keep = 0
        for path in paths:
            if not keep_fmri_file(study, path.name):
                continue
            ent = parse_entities(path.name)
            recs.append(
                {
                    "study": study,
                    "subject": norm_sub(ent["subject"]),
                    "session": norm_ses(ent["session"]),
                    "run": norm_run(ent["run"]),
                    "acquisition": ent["acquisition"],
                    "task": ent["task"] or TASK,
                    "atlas": ATLAS,
                    "fmri_path": str(path),
                    "fmri_filename": path.name,
                    "dataset": folder.name,
                }
            )
            n_keep += 1
        log(f"  kept {n_keep} / {len(paths)} rest Glasser Pearson relmats")
    df = pd.DataFrame(recs)
    if df.empty:
        raise RuntimeError("No selected fMRI files found")
    return df


def scan_smri(root: Path | None = None) -> pd.DataFrame:
    root = root or data_root()
    recs = []
    for study in STUDIES:
        folder = root / f"{study}_FreeSurfer-Post"
        log(f"Scan sMRI {study}: {folder}")
        paths = find_paths(folder, "*seg-glasser_surfacestats.tsv")
        for path in paths:
            ent = parse_entities(path.name)
            recs.append(
                {
                    "study": study,
                    "subject": norm_sub(ent["subject"]),
                    "session": norm_ses(ent["session"]),
                    "atlas": ATLAS,
                    "smri_path": str(path),
                    "smri_filename": path.name,
                    "dataset": folder.name,
                }
            )
        log(f"  found {len(paths)} Glasser surface-stat files")
    df = pd.DataFrame(recs)
    if df.empty:
        raise RuntimeError("No selected sMRI files found")
    return df


def attach_fmri_qc(fmri: pd.DataFrame, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = root or data_root()
    parts = []
    dropped = []
    for study, part in fmri.groupby("study", sort=False):
        qc_path = root / f"{study}_XCP-D" / f"study-{study}_desc-func_qc.tsv"
        log(f"Attach fMRI QC {study}: {qc_path.name}")
        qc = pd.read_csv(qc_path, sep="\t")
        qent = qc["file_name"].map(parse_entities).apply(pd.Series)
        qc = qc.copy()
        qc["subject"] = qent["subject"].map(norm_sub)
        qc["session"] = qent["session"].map(norm_ses)
        qc["run"] = qent["run"].map(norm_run)
        qc["task"] = qent["task"]
        qc["acquisition"] = qent["acquisition"]
        keep_cols = [
            c
            for c in (
                "subject",
                "session",
                "run",
                "task",
                "acquisition",
                "motion_exclude",
                "mean_fd",
                "median_fd_initial",
                "num_censored_volumes",
            )
            if c in qc.columns
        ]
        merged = part.merge(
            qc[keep_cols].drop_duplicates(["subject", "session", "run", "task", "acquisition"]),
            on=["subject", "session", "run", "task", "acquisition"],
            how="left",
        )
        merged["fmri_qc_status"] = np.where(
            merged["motion_exclude"] == 0,
            "good",
            np.where(merged["motion_exclude"] == 1, "bad", "missing_qc"),
        )
        good = merged[merged["fmri_qc_status"] == "good"].copy()
        bad = merged[merged["fmri_qc_status"] != "good"].copy()
        log(
            f"  fMRI QC good={len(good)} bad={int((merged['fmri_qc_status']=='bad').sum())} "
            f"missing={int((merged['fmri_qc_status']=='missing_qc').sum())}"
        )
        parts.append(good)
        if not bad.empty:
            dropped.append(bad)
    kept = pd.concat(parts, ignore_index=True)
    drop = pd.concat(dropped, ignore_index=True) if dropped else pd.DataFrame(columns=kept.columns)
    return kept, drop


def attach_smri_qc(smri: pd.DataFrame, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = root or data_root()
    parts = []
    dropped = []
    for study, part in smri.groupby("study", sort=False):
        qc_path = root / f"{study}_XCP-D" / f"study-{study}_desc-T1_qc.tsv"
        log(f"Attach sMRI QC {study}: {qc_path.name}")
        qc = pd.read_csv(qc_path, sep="\t")
        sub_col = "participant" if "participant" in qc.columns else "participant_id"
        qc = qc.copy()
        qc["subject"] = qc[sub_col].map(norm_sub)
        qc["session"] = qc["session_id"].map(norm_ses)
        merged = part.merge(
            qc[["subject", "session", "qc_determination"]].drop_duplicates(["subject", "session"]),
            on=["subject", "session"],
            how="left",
        )
        merged["smri_qc_status"] = np.where(
            merged["qc_determination"] == "Pass",
            "good",
            np.where(merged["qc_determination"].isna(), "missing_qc", "bad"),
        )
        good = merged[merged["smri_qc_status"] == "good"].copy()
        bad = merged[merged["smri_qc_status"] != "good"].copy()
        log(
            f"  sMRI QC Pass={len(good)} Artifact/Fail="
            f"{int((merged['qc_determination'].isin(['Artifact', 'Fail'])).sum())} "
            f"missing={int(merged['qc_determination'].isna().sum())}"
        )
        parts.append(good)
        if not bad.empty:
            dropped.append(bad)
    kept = pd.concat(parts, ignore_index=True)
    drop = pd.concat(dropped, ignore_index=True) if dropped else pd.DataFrame(columns=kept.columns)
    return kept, drop


def _motion_value(row: pd.Series) -> float:
    for col in ("mean_fd", "median_fd_initial"):
        if col in row.index and pd.notna(row[col]):
            try:
                return float(row[col])
            except (TypeError, ValueError):
                pass
    return np.inf


def _run_number(run: str) -> int:
    s = str(run).strip()
    return int(s) if s.isdigit() else 0


def select_one_run(fmri: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One rest run per study + subject + session. Prefer lowest motion, then earliest run."""
    work = fmri.copy()
    work["_motion"] = work.apply(_motion_value, axis=1)
    work["_run_n"] = work["run"].map(_run_number)
    work = work.sort_values(
        ["study", "subject", "session", "_motion", "_run_n", "fmri_filename"],
        kind="mergesort",
    )
    selected = work.groupby(["study", "subject", "session"], as_index=False, sort=False).head(1)
    dropped = work.loc[~work.index.isin(selected.index)].copy()
    selected = selected.drop(columns=["_motion", "_run_n"])
    dropped = dropped.drop(columns=["_motion", "_run_n"])
    dropped["drop_reason"] = "extra_run_same_session"
    log(f"One run per session: kept {len(selected)} dropped extra runs {len(dropped)}")
    return selected.reset_index(drop=True), dropped.reset_index(drop=True)


def _best_session_rows(part: pd.DataFrame) -> pd.DataFrame:
    work = part.copy()
    work["_motion"] = work.apply(_motion_value, axis=1)
    work = work.sort_values(["_motion", "session"], kind="mergesort")
    return work.iloc[[0]].drop(columns=["_motion"])


def apply_session_selection(fmri: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    kept_parts = []
    dropped_parts = []
    for study, study_df in fmri.groupby("study", sort=False):
        selection = SESSION_SELECTION[study]
        for (_, _subject), part in study_df.groupby(["study", "subject"], sort=False):
            part = part.copy()
            if selection == "keep_all_valid_sessions":
                part["session_selection_rule"] = "longitudinal_keep_all"
                kept_parts.append(part)
                continue
            if selection == "one_session_per_person":
                if len(part) == 1:
                    part["session_selection_rule"] = "single_session_only_session"
                    kept_parts.append(part)
                    continue
                best = _best_session_rows(part)
                best["session_selection_rule"] = "single_session_best_quality"
                drop = part.loc[~part.index.isin(best.index)].copy()
                drop["session_selection_rule"] = "single_session_dropped"
                drop["drop_reason"] = "single_session_study_extra_session"
                kept_parts.append(best)
                dropped_parts.append(drop)
                continue
            # NKI: keep BAS/FLU (longitudinal); TRT is test-retest.
            non_trt = part[~part["session"].astype(str).str.upper().eq("TRT")].copy()
            trt = part[part["session"].astype(str).str.upper().eq("TRT")].copy()
            if not non_trt.empty:
                non_trt["session_selection_rule"] = "longitudinal_keep_all"
                kept_parts.append(non_trt)
                if not trt.empty:
                    trt["session_selection_rule"] = "test_retest_dropped_longitudinal_exists"
                    trt["drop_reason"] = "nki_trt_dropped_because_bas_or_flu_exists"
                    dropped_parts.append(trt)
            elif not trt.empty:
                best = _best_session_rows(trt)
                best["session_selection_rule"] = "test_retest_best_quality"
                drop = trt.loc[~trt.index.isin(best.index)].copy()
                if not drop.empty:
                    drop["session_selection_rule"] = "test_retest_dropped"
                    drop["drop_reason"] = "nki_extra_trt"
                    dropped_parts.append(drop)
                kept_parts.append(best)
    kept = pd.concat(kept_parts, ignore_index=True)
    dropped = (
        pd.concat(dropped_parts, ignore_index=True)
        if dropped_parts
        else pd.DataFrame(columns=list(kept.columns) + ["drop_reason"])
    )
    log(f"Session selection: kept {len(kept)} dropped sessions {len(dropped)}")
    return kept, dropped


def match_fmri_smri(
    fmri: pd.DataFrame, smri: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Session-level match only. No silent subject-level sMRI fallback."""
    smri_keys = smri[["study", "subject", "session", "smri_path", "smri_filename", "qc_determination"]].copy()
    smri_keys = smri_keys.rename(columns={"qc_determination": "t1_qc_determination"})
    smri_keys = smri_keys.drop_duplicates(["study", "subject", "session"], keep="first")
    matched = fmri.merge(smri_keys, on=["study", "subject", "session"], how="left", indicator="smri_join")
    unmatched_fmri = matched[matched["smri_join"] != "both"].copy()
    unmatched_fmri["drop_reason"] = "no_session_matched_smri"
    unmatched_fmri["smri_match_level"] = ""
    keep = matched[matched["smri_join"] == "both"].copy()
    keep["smri_match_level"] = "session"
    keep = keep.drop(columns=["smri_join"])
    fmri_keys = set(zip(fmri["study"], fmri["subject"], fmri["session"]))
    smri_u = smri.copy()
    smri_u["_k"] = list(zip(smri_u["study"], smri_u["subject"], smri_u["session"]))
    unmatched_smri = smri_u[~smri_u["_k"].isin(fmri_keys)].drop(columns=["_k"])
    unmatched_smri["drop_reason"] = "no_session_matched_fmri"
    log(
        f"Match session: kept {len(keep)} unmatched_fmri {len(unmatched_fmri)} "
        f"unmatched_smri {len(unmatched_smri)}"
    )
    if keep.duplicated(["study", "subject", "session"]).any():
        dups = keep[keep.duplicated(["study", "subject", "session"], keep=False)]
        raise RuntimeError(f"Duplicate study+subject+session after match: {len(dups)}")
    return keep.reset_index(drop=True), unmatched_fmri.reset_index(drop=True), unmatched_smri.reset_index(drop=True)


def _empty_parcel_set(cell) -> set[str]:
    return {p for p in str(cell).split("|") if p}


def people_with_empty_ec(empty: pd.DataFrame) -> set[tuple[str, str]]:
    """study + subject for anyone with Left_EC or Right_EC empty on any scan."""
    people: set[tuple[str, str]] = set()
    for _, row in empty.iterrows():
        names = _empty_parcel_set(row.get("empty_parcels", ""))
        if not any(p in names for p in PERSON_DROP_FMRI):
            continue
        study = str(row["study"]) if "study" in empty.columns and pd.notna(row.get("study")) else ""
        subject = norm_sub(row["subject"]) if "subject" in empty.columns else ""
        if not subject:
            subject = parse_entities(row.get("path", row.get("filename", ""))).get("subject", "")
        if study and subject:
            people.add((study, subject))
    return people


def drop_people(df: pd.DataFrame, people: set[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or not people:
        return df.copy(), df.iloc[0:0].copy()
    key = list(zip(df["study"].astype(str), df["subject"].map(norm_sub)))
    mask = np.array([k in people for k in key], dtype=bool)
    dropped = df.loc[mask].copy()
    kept = df.loc[~mask].copy()
    return kept.reset_index(drop=True), dropped.reset_index(drop=True)


def drop_ec_missing(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop every matched session of a person who has empty EC on a matched scan.

    Extra runs that were already discarded do not count. The empty-parcel inventory
    is only used for files that are still in this matched table.
    """
    empty_path = derived_dir() / "fmri_empty_parcels_by_file.csv"
    work = matched.copy()
    work["ec_missing"] = False
    if not empty_path.is_file():
        log("No empty-parcel table; EC person drop will also run while loading matrices")
        return work, pd.DataFrame(columns=list(work.columns) + ["drop_reason"])
    empty = pd.read_csv(empty_path)
    matched_files = set()
    for col in ("fmri_filename", "fmri_path"):
        if col in work.columns:
            matched_files |= set(work[col].astype(str))
    if "filename" in empty.columns or "path" in empty.columns:
        keep_row = np.zeros(len(empty), dtype=bool)
        if "filename" in empty.columns:
            keep_row |= empty["filename"].astype(str).isin(matched_files)
        if "path" in empty.columns:
            keep_row |= empty["path"].astype(str).isin(matched_files)
        empty = empty.loc[keep_row]
    people = people_with_empty_ec(empty)
    if not people:
        log("EC n/a person drop: none")
        return work.reset_index(drop=True), pd.DataFrame(columns=list(work.columns) + ["drop_reason"])
    kept, dropped = drop_people(work, people)
    dropped["ec_missing"] = True
    dropped["drop_reason"] = "ec_na_drop_person_both_modalities"
    log(f"EC n/a person drop: kept {len(kept)} dropped {len(dropped)} people={len(people)}")
    return kept, dropped


def join_age(matched: pd.DataFrame, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Age from BIDS participants tables (not CPAC derivatives)."""
    root = root or bids_root()
    parts = []
    missing = []
    for study, part in matched.groupby("study", sort=False):
        path = root / f"{study}_BIDS" / f"study-{study}_desc-participants.tsv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing participants table: {path}")
        demo = pd.read_csv(path, sep="\t")
        demo = demo.copy()
        demo["subject"] = demo["participant_id"].map(norm_sub)
        demo["session"] = demo["session_id"].map(norm_ses) if "session_id" in demo.columns else ""
        rename = {"age": "meta_age", "sex": "meta_sex"}
        demo = demo.rename(columns=rename)
        extra = [c for c in ("meta_age", "meta_sex", "study_site") if c in demo.columns]
        by_sess = demo[["subject", "session", *extra]].drop_duplicates(["subject", "session"])
        merged = part.merge(by_sess, on=["subject", "session"], how="left")
        merged["age_match_level"] = np.where(merged["meta_age"].notna(), "session", "")

        still = merged["meta_age"].isna()
        # Do not copy one age onto another visit for BHRC/NKI.
        if still.any() and study in ONE_SESSION_STUDIES:
            n_age = demo.groupby("subject")["meta_age"].nunique(dropna=True)
            unique_subjects = set(n_age[n_age == 1].index)
            by_sub = (
                demo[demo["subject"].isin(unique_subjects)][["subject", *extra]]
                .drop_duplicates("subject")
                .rename(columns={c: f"{c}_sub" for c in extra})
            )
            miss_idx = merged.index[still]
            fill = merged.loc[miss_idx, ["subject"]].merge(by_sub, on="subject", how="left")
            fill.index = miss_idx
            merged.loc[miss_idx, "meta_age"] = fill["meta_age_sub"].to_numpy()
            if "meta_sex_sub" in fill.columns:
                merged.loc[miss_idx, "meta_sex"] = fill["meta_sex_sub"].to_numpy()
            if "study_site_sub" in fill.columns:
                if "study_site" not in merged.columns:
                    merged["study_site"] = pd.NA
                merged.loc[miss_idx, "study_site"] = fill["study_site_sub"].to_numpy()
            filled = merged.loc[miss_idx, "meta_age"].notna()
            merged.loc[miss_idx[filled], "age_match_level"] = "subject_unique_age"

        no_age = merged[merged["meta_age"].isna()].copy()
        no_age["drop_reason"] = "missing_age"
        keep = merged[merged["meta_age"].notna()].copy()
        log(f"  age {study}: kept {len(keep)} missing {len(no_age)} (table {path.name})")
        parts.append(keep)
        if not no_age.empty:
            missing.append(no_age)
    kept = pd.concat(parts, ignore_index=True)
    drop = (
        pd.concat(missing, ignore_index=True)
        if missing
        else pd.DataFrame(columns=list(kept.columns) + ["drop_reason"])
    )
    log(f"Age join: kept {len(kept)} dropped missing age {len(drop)}")
    return kept, drop


def modeling_keep_table() -> pd.DataFrame:
    order_path = derived_dir() / "fmri_parcel_order.csv"
    map_path = derived_dir() / "smri_fmri_name_map.csv"
    order = pd.read_csv(order_path)["fmri_name"].astype(str).tolist()
    name_map = pd.read_csv(map_path)
    smri_rows = name_map[name_map["smri_name"].astype(str).str.len() > 0].drop_duplicates("fmri_name")
    smri_by_fmri = smri_rows.set_index("fmri_name")
    drop = set(ALWAYS_DROP_FMRI)
    rows = []
    for name in order:
        if name in drop or name not in smri_by_fmri.index:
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
    keep = pd.DataFrame(rows)
    if len(keep) != N_GLASSER - len(ALWAYS_DROP_FMRI):
        raise RuntimeError(f"Expected {N_GLASSER - len(ALWAYS_DROP_FMRI)} parcels, got {len(keep)}")
    return keep


def file_ok(path: Path, min_bytes: int) -> bool:
    try:
        return path.exists() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def datalad_get(path: Path, dataset: Path) -> None:
    rel = str(path.relative_to(dataset))
    subprocess.run(["datalad", "get", "-J", "4", "--", rel], cwd=str(dataset), check=False)


def ensure_files(df: pd.DataFrame) -> None:
    missing = []
    for _, row in df.iterrows():
        fpath = Path(row["fmri_path"])
        spath = Path(row["smri_path"])
        f_ds = data_root() / f"{row['study']}_XCP-D"
        s_ds = data_root() / f"{row['study']}_FreeSurfer-Post"
        if not file_ok(fpath, FMRI_MIN_BYTES):
            datalad_get(fpath, f_ds)
        if not file_ok(spath, SMRI_MIN_BYTES):
            datalad_get(spath, s_ds)
        if not file_ok(fpath, FMRI_MIN_BYTES) or not file_ok(spath, SMRI_MIN_BYTES):
            missing.append(row_key(row))
    if missing:
        raise RuntimeError(f"{len(missing)} files still missing after datalad get, e.g. {missing[:5]}")


def _check_matrix(df: pd.DataFrame, keep_names: list[str]) -> np.ndarray:
    labels = [str(x) for x in df.index]
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"matrix is not square: {df.shape}")
    if df.shape[0] != N_GLASSER:
        raise ValueError(f"expected {N_GLASSER} parcels, got {df.shape[0]}")
    missing = [n for n in keep_names if n not in labels]
    if missing:
        raise ValueError(f"keep parcels missing from matrix: {missing[:5]}")
    arr = df.loc[keep_names, keep_names].to_numpy(dtype=np.float64)
    if arr.shape != (len(keep_names), len(keep_names)):
        raise ValueError(arr.shape)
    diag = np.diag(arr)
    finite_diag = np.isfinite(diag)
    if finite_diag.any() and np.nanmax(np.abs(diag[finite_diag] - 1.0)) > DIAG_TOL:
        worst = float(np.nanmax(np.abs(diag[finite_diag] - 1.0)))
        raise ValueError(f"diagonal not ~1 (max |d-1|={worst})")
    finite = np.isfinite(arr) & np.isfinite(arr.T)
    if finite.any():
        asym = np.max(np.abs(arr[finite] - arr.T[finite]))
        if asym > SYM_TOL:
            raise ValueError(f"matrix not symmetric (max |A-A.T|={asym})")
    # EC (kept in atlas) must not be an empty row.
    nan_per_row = np.isnan(arr).sum(axis=1)
    empty = [keep_names[i] for i, n in enumerate(nan_per_row) if n >= (arr.shape[0] - 1)]
    if empty:
        raise ValueError(f"empty parcels remain after atlas drop: {empty}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite values in the Pearson matrix")
    return arr.astype(np.float32)


def load_aligned_features(
    manifest: pd.DataFrame, keep: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    names = keep["fmri_name"].tolist()
    names_smri = keep["smri_name"].tolist()
    feat_cols = [f"smri_{parcel}_{metric}" for parcel in names for metric in SMRI_METRICS]
    n = len(manifest)
    p = len(names)
    k = len(SMRI_METRICS)
    A = np.empty((n, p, p), dtype=np.float32)
    X = np.empty((n, p, k), dtype=np.float32)
    wide_rows = []
    keys = []
    kept_rows = []
    failed = []
    write_i = 0
    for i, (_, row) in enumerate(manifest.iterrows()):
        try:
            fdf = read_fmri_matrix(Path(row["fmri_path"]))
            arr = _check_matrix(fdf, names)
            sdf = read_smri_table(Path(row["smri_path"]))
            sdf = sdf[~sdf["structname"].astype(str).isin(ALWAYS_DROP_SMRI)].copy()
            by_name = sdf.drop_duplicates("structname").set_index("structname")
            missing = [n_ for n_ in names_smri if n_ not in by_name.index]
            if missing:
                raise ValueError(f"sMRI missing parcels {missing[:5]}")
            ordered = by_name.loc[names_smri]
            vals = []
            for metric in SMRI_METRICS:
                if metric not in ordered.columns:
                    raise ValueError(f"sMRI missing column {metric}")
                col = pd.to_numeric(ordered[metric], errors="coerce").to_numpy(dtype=np.float64)
                if np.isnan(col).any():
                    raise ValueError(f"sMRI NA in {metric}")
                vals.append(col)
            smri_mat = np.column_stack(vals).astype(np.float32)
        except Exception as exc:
            rec = row.to_dict()
            rec["drop_reason"] = f"load_fail: {exc}"
            failed.append(rec)
            continue
        A[write_i] = arr
        X[write_i] = smri_mat
        wide_rows.append(smri_mat.reshape(-1))
        keys.append(subject_index_value(row))
        kept_rows.append(row)
        write_i += 1
        if (i + 1) % 100 == 0 or i + 1 == n:
            log(f"  loaded {write_i} ok / {i + 1} tried / {n} total")
    if write_i == 0:
        raise RuntimeError("No matrices loaded")
    A = A[:write_i]
    X = X[:write_i]
    kept = pd.DataFrame(kept_rows).reset_index(drop=True)
    wide = pd.DataFrame(np.vstack(wide_rows), columns=feat_cols)
    fail_df = pd.DataFrame(failed) if failed else pd.DataFrame(columns=list(manifest.columns) + ["drop_reason"])
    log(f"Load finished: ok={write_i} failed={len(fail_df)}")
    return pd.concat([kept, wide], axis=1), A, X, np.asarray(keys, dtype=object), fail_df


def verify_alignment(
    manifest: pd.DataFrame,
    A_pearson: np.ndarray,
    keys: np.ndarray,
    X: np.ndarray,
) -> None:
    n = len(manifest)
    if A_pearson.shape[0] != n:
        raise RuntimeError(f"manifest {n} vs matrices {A_pearson.shape[0]}")
    if len(keys) != n:
        raise RuntimeError("subject_index length mismatch")
    expected = manifest.apply(subject_index_value, axis=1).to_numpy()
    if not np.array_equal(keys.astype(str), expected.astype(str)):
        raise RuntimeError("subject_index does not match manifest row order")
    dups = manifest.duplicated(["study", "subject", "session"]).sum()
    if dups:
        raise RuntimeError(f"duplicate study+subject+session: {dups}")
    if manifest["meta_age"].isna().any():
        raise RuntimeError("missing age remains")
    if manifest["fmri_path"].isna().any() or manifest["smri_path"].isna().any():
        raise RuntimeError("missing fMRI or sMRI path")
    if len({A_pearson.shape[1:]} ) != 1:
        raise RuntimeError("ragged matrix shapes")
    if X.shape[0] != n:
        raise RuntimeError("sMRI stack length mismatch")
    if len({len(X[i].reshape(-1)) for i in range(n)}) != 1:
        raise RuntimeError("ragged sMRI feature lengths")
    log(
        f"Verify OK: n={n} matrix={A_pearson.shape[1:]} "
        f"smri_vec={X[0].size} unique_keys={pd.Series(keys).nunique()}"
    )


def drop_loaded_ec_people(manifest, A, X, keys, load_fail):
    """If a load failed because EC was empty, drop that person's other sessions too."""
    empty_extra = manifest.iloc[0:0].copy()
    if load_fail is None or load_fail.empty or manifest.empty:
        return manifest, A, X, keys, empty_extra
    reasons = load_fail["drop_reason"].astype(str)
    hit = reasons.str.contains("Left_EC|Right_EC", regex=True)
    if not hit.any():
        return manifest, A, X, keys, empty_extra
    people = set(
        zip(
            load_fail.loc[hit, "study"].astype(str),
            load_fail.loc[hit, "subject"].map(norm_sub),
        )
    )
    key = list(zip(manifest["study"].astype(str), manifest["subject"].map(norm_sub)))
    mask = np.array([k in people for k in key], dtype=bool)
    if not mask.any():
        return manifest, A, X, keys, empty_extra
    extra = manifest.loc[mask].copy()
    extra["drop_reason"] = "ec_na_drop_person_both_modalities"
    extra["ec_missing"] = True
    keep_i = np.flatnonzero(~mask)
    log(f"EC n/a person drop after load: removed {int(mask.sum())} extra sessions")
    return (
        manifest.loc[~mask].reset_index(drop=True),
        A[keep_i],
        X[keep_i],
        np.asarray(keys)[keep_i],
        extra.reset_index(drop=True),
    )


def apply_person_ec_drop_to_outputs() -> tuple[Path, Path, int]:
    """Fix already-saved modelling files: drop leftover sessions of EC-empty people."""
    man_path = output_dir() / "new_release_glasser_manifest.csv"
    npz_path = output_dir() / "new_release_glasser_matrices.npz"
    audit_path = audit_dir() / "dropped_ec_na.csv"
    if not man_path.is_file() or not npz_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("need manifest, npz, and dropped_ec_na.csv")
    man = pd.read_csv(man_path, dtype={"subject": str, "session": str}, low_memory=False)
    ec = pd.read_csv(audit_path, dtype=str)
    people = set(zip(ec["study"].astype(str), ec["subject"].map(norm_sub)))
    load_fail_path = audit_dir() / "dropped_load_fail.csv"
    if load_fail_path.is_file():
        lf = pd.read_csv(load_fail_path, dtype=str)
        if "drop_reason" in lf.columns:
            hit = lf["drop_reason"].str.contains("Left_EC|Right_EC", regex=True, na=False)
            if hit.any():
                people |= set(
                    zip(
                        lf.loc[hit, "study"].astype(str),
                        lf.loc[hit, "subject"].map(norm_sub),
                    )
                )
    key = list(zip(man["study"].astype(str), man["subject"].map(norm_sub)))
    mask = np.array([k in people for k in key], dtype=bool)
    n_extra = int(mask.sum())
    if n_extra == 0:
        log("saved outputs: no leftover sessions of EC-empty people")
        return man_path, npz_path, 0
    extra = man.loc[mask].copy()
    extra["drop_reason"] = "ec_na_drop_person_both_modalities"
    extra["ec_missing"] = True
    audit_cols = list(ec.columns)
    for col in ("drop_reason", "ec_missing"):
        if col not in audit_cols:
            audit_cols.append(col)
    extra_audit = extra.reindex(columns=audit_cols)
    save_table(pd.concat([ec, extra_audit], ignore_index=True), "dropped_ec_na.csv")
    keep_i = np.flatnonzero(~mask)
    keep_man = man.loc[~mask].reset_index(drop=True)
    data = np.load(npz_path, allow_pickle=True)
    payload = {k: data[k] for k in data.files}
    for stack in ("A_pearson", "A_signed", "A_abs", "X_smri", "subject_index"):
        if stack in payload:
            payload[stack] = payload[stack][keep_i]
    np.savez(npz_path, **payload)
    keep_man.to_csv(man_path, index=False)
    log(f"saved outputs: dropped {n_extra} leftover sessions; n={len(keep_man)}")
    return man_path, npz_path, n_extra


def save_outputs(
    manifest: pd.DataFrame,
    A_pearson: np.ndarray,
    keys: np.ndarray,
    X: np.ndarray,
    keep: pd.DataFrame,
) -> tuple[Path, Path]:
    out = output_dir()
    man_path = out / "new_release_glasser_manifest.csv"
    npz_path = out / "new_release_glasser_matrices.npz"
    manifest = manifest.copy()
    for col in ("subject", "session", "run", "acquisition"):
        if col in manifest.columns:
            manifest[col] = manifest[col].astype(str)
    if "subject_index" in manifest.columns:
        manifest = manifest.drop(columns=["subject_index"])
    manifest.insert(0, "subject_index", np.asarray(keys, dtype=str))
    manifest.to_csv(man_path, index=False)
    np.savez(
        npz_path,
        A_pearson=A_pearson,
        A_signed=A_pearson,
        A_abs=np.abs(A_pearson),
        X_smri=X,
        subject_index=keys,
        atlas=np.asarray(ATLAS),
        parcel_labels=keep["fmri_name"].to_numpy(),
        smri_metrics=np.asarray(SMRI_METRICS),
    )
    log(f"Saved {man_path} ({len(manifest)} rows)")
    log(f"Saved {npz_path} A_pearson {A_pearson.shape}")
    return man_path, npz_path


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = audit_dir() / name
    df.to_csv(path, index=False)
    log(f"  audit {path.name} n={len(df)}")
    return path


def write_keep_sidecar(keep: pd.DataFrame) -> None:
    keep_path = derived_dir() / "parcels_keep.csv"
    keep.to_csv(keep_path, index=False)
    rules = {
        "always_drop_smri": list(ALWAYS_DROP_SMRI),
        "always_drop_fmri": list(ALWAYS_DROP_FMRI),
        "person_drop_fmri": list(PERSON_DROP_FMRI),
        "n_keep": int(len(keep)),
        "note": "H and PreS dropped from the atlas for everyone. EC stays in the atlas; a person with empty EC on a matched scan is dropped from both modalities, including their other sessions.",
    }
    (derived_dir() / "drop_rules.json").write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")
    keep.to_csv(audit_dir() / "parcels_keep.csv", index=False)


def run_pipeline(
    *,
    limit: int | None = None,
    skip_load: bool = False,
    skip_get: bool = False,
) -> dict:
    t0 = time.time()
    log(f"DATA_ROOT={data_root()}")
    log(f"BIDS_ROOT={bids_root()}")
    log(f"PROJECT={project_root()}")

    fmri = scan_fmri()
    smri = scan_smri()
    save_table(fmri, "selected_fmri_files_before_qc.csv")
    save_table(smri, "selected_smri_files_before_qc.csv")

    fmri_good, fmri_qc_drop = attach_fmri_qc(fmri)
    smri_good, smri_qc_drop = attach_smri_qc(smri)
    save_table(fmri_qc_drop, "qc_dropped_fmri.csv")
    save_table(smri_qc_drop, "qc_dropped_smri.csv")

    fmri_one, extra_runs = select_one_run(fmri_good)
    save_table(extra_runs, "dropped_fmri_runs.csv")

    fmri_sess, extra_sess = apply_session_selection(fmri_one)
    save_table(extra_sess, "dropped_sessions.csv")
    save_table(fmri_sess, "selected_fmri_files.csv")
    save_table(smri_good, "selected_smri_files.csv")

    matched, unmatched_fmri, unmatched_smri = match_fmri_smri(fmri_sess, smri_good)
    save_table(unmatched_fmri, "unmatched_fmri_rows.csv")
    save_table(unmatched_smri, "unmatched_smri_rows.csv")
    n_matched = len(matched)

    matched, ec_drop = drop_ec_missing(matched)
    save_table(ec_drop, "dropped_ec_na.csv")
    n_after_ec = len(matched)

    matched, age_drop = join_age(matched)
    save_table(age_drop, "dropped_missing_age.csv")
    n_after_age = len(matched)

    matched = matched.sort_values(["study", "subject", "session"]).reset_index(drop=True)
    if limit is not None:
        matched = matched.head(int(limit)).copy()
        log(f"LIMIT={limit} rows for this run")

    keep = modeling_keep_table()
    write_keep_sidecar(keep)
    log(f"Modeling parcels: {len(keep)} (dropped {list(ALWAYS_DROP_FMRI)})")

    save_table(matched, "selected_matched_rows_before_load.csv")
    save_table(
        matched[
            [
                c
                for c in (
                    "study",
                    "subject",
                    "session",
                    "run",
                    "acquisition",
                    "task",
                    "atlas",
                    "session_selection_rule",
                    "smri_match_level",
                    "age_match_level",
                    "meta_age",
                    "fmri_path",
                    "smri_path",
                )
                if c in matched.columns
            ]
        ],
        "selected_fmri_smri_pairs.csv",
    )

    counts = pd.DataFrame(
        [
            {"step": "scan_fmri", "what_this_count_is": COUNT_STAGE_LABELS["scan_fmri"], "n": len(fmri)},
            {"step": "scan_smri", "what_this_count_is": COUNT_STAGE_LABELS["scan_smri"], "n": len(smri)},
            {"step": "fmri_qc_good", "what_this_count_is": COUNT_STAGE_LABELS["fmri_qc_good"], "n": len(fmri_good)},
            {"step": "smri_qc_good", "what_this_count_is": COUNT_STAGE_LABELS["smri_qc_good"], "n": len(smri_good)},
            {"step": "one_run_per_session", "what_this_count_is": COUNT_STAGE_LABELS["one_run_per_session"], "n": len(fmri_one)},
            {"step": "after_session_selection", "what_this_count_is": COUNT_STAGE_LABELS["after_session_selection"], "n": len(fmri_sess)},
            {"step": "matched_session", "what_this_count_is": COUNT_STAGE_LABELS["matched_session"], "n": n_matched},
            {"step": "after_ec_drop", "what_this_count_is": COUNT_STAGE_LABELS["after_ec_drop"], "n": n_after_ec},
            {"step": "after_age", "what_this_count_is": COUNT_STAGE_LABELS["after_age"], "n": n_after_age},
            {"step": "load_rows", "what_this_count_is": COUNT_STAGE_LABELS["load_rows"], "n": len(matched)},
        ]
    )
    save_table(counts, "pipeline_counts.csv")

    if skip_load:
        log(f"skip_load: stopping before matrices ({time.time() - t0:.1f}s)")
        return {
            "manifest": matched,
            "keep": keep,
            "counts": counts,
            "fmri": fmri,
            "smri": smri,
        }

    if not skip_get:
        ensure_files(matched)

    log("Load fMRI matrices and sMRI features")
    manifest, A_pearson, X, keys, load_fail = load_aligned_features(matched, keep)
    manifest, A_pearson, X, keys, extra_ec = drop_loaded_ec_people(
        manifest, A_pearson, X, keys, load_fail
    )
    if extra_ec is not None and len(extra_ec):
        load_fail = pd.concat([load_fail, extra_ec], ignore_index=True)
        existing = audit_dir() / "dropped_ec_na.csv"
        if existing.is_file():
            prev = pd.read_csv(existing, dtype=str)
            extra_audit = extra_ec.reindex(columns=list(prev.columns))
            save_table(pd.concat([prev, extra_audit], ignore_index=True), "dropped_ec_na.csv")
        else:
            save_table(extra_ec, "dropped_ec_na.csv")
    save_table(load_fail, "dropped_load_fail.csv")
    counts = pd.concat(
        [
            counts,
            pd.DataFrame(
                [
                    {
                        "step": "loaded",
                        "what_this_count_is": COUNT_STAGE_LABELS["loaded"],
                        "n": len(manifest),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    save_table(counts, "pipeline_counts.csv")
    verify_alignment(manifest, A_pearson, keys, X)
    man_path, npz_path = save_outputs(manifest, A_pearson, keys, X, keep)
    log(f"Done in {time.time() - t0:.1f}s")
    return {
        "manifest": manifest,
        "keep": keep,
        "counts": counts,
        "manifest_path": man_path,
        "npz_path": npz_path,
        "A_pearson": A_pearson,
        "subject_index": keys,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None, help="Keep only the first N matched rows")
    p.add_argument("--skip-load", action="store_true", help="Stop after matching; do not load matrices")
    p.add_argument("--skip-get", action="store_true", help="Do not call datalad get")
    p.add_argument(
        "--repair-ec",
        action="store_true",
        help="Drop leftover sessions of EC-empty people from saved manifest/npz",
    )
    args = p.parse_args(argv)
    if args.repair_ec:
        apply_person_ec_drop_to_outputs()
        return 0
    run_pipeline(limit=args.limit, skip_load=args.skip_load, skip_get=args.skip_get)
    return 0


if __name__ == "__main__":
    # Allow `python src/build_glasser_dataset.py` from project root / WSL.
    src = Path(__file__).resolve().parent
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    raise SystemExit(main())
