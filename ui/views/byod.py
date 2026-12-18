"""Bring your data: upload or ingest any transaction file; it becomes a first-class dataset in the console."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from src import model, registry, schema
from src.paysim import ingest
from src.paysim import pipeline as paysim_pipeline
from src.paysim.sample import make_sample
from src.pipeline import quality_report, score_dataframe
from ui import components as C
from ui.context import Ctx, guarded

DATASET_DIR = registry.ROOT / "dataset"
NOT_PRESENT = "- not in file -"
MAP_FIELDS = [("account_id", "Account ID", True), ("timestamp", "Timestamp", True), ("amount", "Amount", True),
              ("txn_id", "Transaction ID", False), ("merchant_category", "Merchant category", False),
              ("country", "Country", False), ("channel", "Channel", False), ("is_foreign", "Is foreign (0/1)", False),
              ("ground_truth_anomaly", "Ground-truth label (0/1)", False), ("anomaly_type", "Anomaly type", False)]


def _columns_of(data: bytes, name: str) -> list[str]:
    if name.lower().endswith((".parquet", ".pq")):
        return pq.ParquetFile(io.BytesIO(data)).schema_arrow.names
    return list(pd.read_csv(io.BytesIO(data), sep=None, engine="python", nrows=5).columns)


@st.cache_data(show_spinner="Reading file...", max_entries=4)
def _read_upload(data: bytes, name: str) -> pd.DataFrame:
    return schema.read_table(data, name)


@st.cache_data(show_spinner=False)
def _paysim_sample() -> bytes:
    return make_sample(5_000, seed=11).to_csv(index=False).encode("utf-8")


def _activate(ds_id: str) -> None:
    for k in ("selected_txns", "_last_pick", "deep_entity", "deep_txn", "inv_prompt"):
        st.session_state.pop(k, None)
    st.session_state["dataset_id"] = ds_id


def _run_paysim(source: Path, ds_id: str, name: str, mode: str) -> bool:
    out = registry.UPLOADS / ds_id
    models = paysim_pipeline.DEFAULT_OUT / "models"
    with st.status(f"Running the medallion pipeline on {source.name}...", expanded=True) as box:
        try:
            paysim_pipeline.run(source, out, mode=mode, models_dir=models if mode == "score" else None, name=name,
                                force=True, log=lambda msg: box.write(msg))
        except Exception as exc:  # surface the reason, keep the console alive
            box.update(label="Pipeline failed", state="error")
            st.error(f"Could not process **{source.name}**: {exc}", icon=":material/error:")
            shutil.rmtree(out, ignore_errors=True)
            return False
        box.update(label=f"{name} is ready", state="complete")
    return True


def _paysim_flow(data: bytes, filename: str, cols: list[str]) -> None:
    has_labels = "isFraud" in cols
    models_ready = (paysim_pipeline.DEFAULT_OUT / "models" / "model_meta.json").exists()
    st.success(f"PaySim-shaped file detected ({len(cols)} columns, {'labelled' if has_labels else 'unlabelled'}). "
               "It will run through the same out-of-core pipeline as the 6.36M-row reference run.",
               icon=":material/verified:")
    c1, c2 = st.columns([2, 2])
    name = c1.text_input("Dataset name", value=Path(filename).stem[:40], key="byod_ps_name", max_chars=60)
    options = ["Score with the trained models"] * models_ready + ["Train new models on this file"] * has_labels
    if not options:
        st.error("No trained models exist yet and this file has no isFraud labels to train on. Run "
                 "`python -m src.paysim` first.", icon=":material/error:")
        return
    mode = c2.radio("Mode", options, key="byod_ps_mode", horizontal=True)
    if st.button("Process dataset", icon=":material/bolt:", type="primary"):
        ds_id = registry.new_upload_id(name or filename)
        target = registry.UPLOADS / ds_id / f"source{Path(filename).suffix.lower() or '.csv'}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if _run_paysim(target, ds_id, name or ds_id, "score" if mode.startswith("Score") else "train"):
            _activate(ds_id)
            st.rerun()


def _generic_flow(data: bytes, filename: str) -> None:
    try:
        raw = _read_upload(data, filename)
    except schema.SchemaError as exc:
        st.error(f"Could not read **{filename}**: {exc}", icon=":material/error:")
        return
    with st.container(border=True):
        st.markdown(C.panel_title("Column mapping", f"{len(raw):,} rows × {raw.shape[1]} columns · auto-mapped from "
                                  "header names; override any field"), unsafe_allow_html=True)
        st.dataframe(raw.head(6), hide_index=True)
        suggested = schema.suggest_column_mapping(list(raw.columns))
        options = [NOT_PRESENT, *map(str, raw.columns)]
        grid = st.columns(5)
        mapping: dict[str, str | None] = {}
        for i, (fld, label, required) in enumerate(MAP_FIELDS):
            default = suggested.get(fld)
            choice = grid[i % 5].selectbox(label + (" *" if required else ""), options,
                                           index=options.index(default) if default in options else 0,
                                           key=f"map_{fld}_{filename}")
            mapping[fld] = None if choice == NOT_PRESENT else choice
        missing = [label for fld, label, req in MAP_FIELDS if req and not mapping[fld]]
        chosen = [v for v in mapping.values() if v]
        dupes = sorted({v for v in chosen if chosen.count(v) > 1})
        if missing:
            st.warning(f"Map the required field(s): {', '.join(missing)}.", icon=":material/warning:")
        if dupes:
            st.warning(f"Each source column can map to one field only: {', '.join(dupes)}.", icon=":material/warning:")
        name = st.text_input("Dataset name", value=Path(filename).stem[:40], key="byod_name", max_chars=60)
        if st.button("Score dataset", icon=":material/bolt:", type="primary", disabled=bool(missing or dupes)):
            with st.spinner("Validating, running SQL controls and the Isolation Forest..."):
                try:
                    result = score_dataframe(raw, mapping=mapping, auto_map=False)
                except (schema.SchemaError, ValueError) as exc:
                    st.error(f"Could not score this file: {exc}", icon=":material/error:")
                    return
            ds_id = registry.new_upload_id(name or filename)
            root = registry.UPLOADS / ds_id
            metrics = result.metrics
            metrics["pack"] = "retail"
            metrics.setdefault("dataset", {})["name"] = (name or filename).strip()
            base_cols = [c for c in [*schema.CANONICAL_COLUMNS, *schema.LABEL_COLUMNS] if c in result.scored]
            quality_report(result.scored[base_cols], root / "quality.json")
            model.save_outputs(result.scored, metrics, root / "scored_transactions.parquet", root / "metrics.json")
            for w in result.warnings:
                st.toast(w, icon=":material/warning:")
            _activate(ds_id)
            st.rerun()


def _upload_tab() -> None:
    left, right = st.columns([3, 2], gap="medium")
    with right, st.container(border=True):
        st.markdown("**What you can upload**")
        st.markdown(
            "- **PaySim-shaped** files (`step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, "
            "oldbalanceDest, newbalanceDest`, optional `isFraud`) run through the full medallion pipeline with the "
            "trained models - or train new ones.\n"
            "- **Any other transaction table** needs an account, a timestamp and an amount column (any header names: "
            f"map them). Up to {schema.MAX_UPLOAD_ROWS:,} rows, scored in memory.\n"
            "- A 0/1 ground-truth column unlocks precision, recall and the Model Lab.\n"
            "- Files stay on this machine under `data/uploads/`.")
        st.download_button("PaySim-shaped sample (5,000 rows)", _paysim_sample(), file_name="paysim_sample.csv",
                           mime="text/csv", icon=":material/download:", width="stretch")
    with left:
        file = st.file_uploader("Transaction file (CSV, TSV or Parquet)", type=["csv", "txt", "tsv", "parquet", "pq"],
                                key="up_file")
    if file is None:
        return
    data = file.getvalue()
    try:
        cols = _columns_of(data, file.name)
    except Exception as exc:
        st.error(f"Could not read the header of **{file.name}**: {exc}", icon=":material/error:")
        return
    if ingest.is_paysim_shaped(cols):
        _paysim_flow(data, file.name, cols)
    else:
        _generic_flow(data, file.name)


def _ingest_tab() -> None:
    st.markdown(C.panel_title("Ingest a large file from disk", "For files too big to upload: streamed from the "
                              "project's dataset/ folder, never loaded into memory whole"), unsafe_allow_html=True)
    files = sorted(p for p in DATASET_DIR.glob("*") if p.suffix.lower() in (".csv", ".parquet", ".pq", ".tsv"))
    if not files:
        st.info(f"Place a PaySim-shaped CSV or Parquet file in `{DATASET_DIR.name}/` (e.g. the Kaggle PaySim file) "
                "and it will appear here.", icon=":material/folder_open:")
        return
    pick = st.selectbox("File", files, format_func=lambda p: f"{p.name} · {p.stat().st_size / 1e6:,.0f} MB")
    cols = ingest.detect_columns(pick)
    if not ingest.is_paysim_shaped(cols):
        st.error("This file is not PaySim-shaped. Upload it in the first tab to map its columns.",
                 icon=":material/error:")
        return
    c1, c2 = st.columns(2)
    name = c1.text_input("Dataset name", value=pick.stem[:40], key="ing_name", max_chars=60)
    labelled = "isFraud" in cols
    modes = ["Score with the trained models"] + (["Train new models on this file"] if labelled else [])
    mode = c2.radio("Mode", modes, horizontal=True, key="ing_mode")
    st.caption("A 6M-row file takes about 8 minutes on a laptop. The page stays responsive in other tabs.")
    if st.button("Run pipeline", icon=":material/play_arrow:", type="primary"):
        ds_id = registry.new_upload_id(name or pick.name)
        if _run_paysim(pick, ds_id, name or ds_id, "score" if mode.startswith("Score") else "train"):
            _activate(ds_id)
            st.rerun()


def _manage_tab() -> None:
    datasets = registry.discover()
    if not datasets:
        st.caption("No datasets yet.")
        return
    rows = pd.DataFrame([{**d.to_dict(), "pack": d.pack.name} for d in datasets])
    st.dataframe(rows[["id", "name", "kind", "pack", "rows", "has_labels", "large", "created_at"]], hide_index=True,
                 column_config={"rows": st.column_config.NumberColumn(format="localized"),
                                "has_labels": st.column_config.CheckboxColumn("Labelled"),
                                "large": st.column_config.CheckboxColumn("Out-of-core")})
    uploads = [d for d in datasets if d.kind == "upload"]
    if uploads:
        c1, c2, c3 = st.columns([2, 1.2, 1], vertical_alignment="bottom")
        victim = c1.selectbox("Remove an uploaded dataset", [d.id for d in uploads], key="del_pick")
        sure = c2.checkbox("I understand this deletes its files", key="del_sure")
        if c3.button("Delete", icon=":material/delete:", disabled=not sure, width="stretch"):
            registry.delete_upload(victim)
            if st.session_state.get("dataset_id") == victim:
                st.session_state.pop("dataset_id", None)
            st.toast(f"Deleted {victim}.", icon=":material/check:")
            st.rerun()


@guarded("Bring your data")
def render(ctx: Ctx | None) -> None:
    st.markdown(C.page_hero("Bring your own data",
                            "Upload a file or ingest a large one from disk. It is validated, scored and evaluated by the "
                            "same pipeline, then appears in the dataset switcher across every page.",
                            kicker="Self-service"), unsafe_allow_html=True)
    t1, t2, t3 = st.tabs([":material/upload_file: Upload a file", ":material/hard_drive: Ingest a large file",
                          ":material/folder_managed: Your datasets"])
    with t1:
        _upload_tab()
    with t2:
        _ingest_tab()
    with t3:
        _manage_tab()
