"""Your Data: upload or load any payments file; it then shows up on every page like the built-in data."""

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
MAP_FIELDS = [("account_id", "Account", True), ("timestamp", "Date and time", True), ("amount", "Amount", True),
              ("txn_id", "Payment ID", False), ("merchant_category", "Kind of shop", False),
              ("country", "Country", False), ("channel", "How paid", False), ("is_foreign", "Paid abroad (0/1)", False),
              ("ground_truth_anomaly", "Known fraud (0/1)", False), ("anomaly_type", "Kind of fraud", False)]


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
    with st.status(f"Checking and preparing {source.name}...", expanded=True) as box:
        try:
            paysim_pipeline.run(source, out, mode=mode, models_dir=models if mode == "score" else None, name=name,
                                force=True, log=lambda msg: box.write(msg))
        except Exception as exc:  # surface the reason, keep the console alive
            box.update(label="Something went wrong", state="error")
            st.error(f"Could not process **{source.name}**: {exc}", icon=":material/error:")
            shutil.rmtree(out, ignore_errors=True)
            return False
        box.update(label=f"{name} is ready", state="complete")
    return True


def _paysim_flow(data: bytes, filename: str, cols: list[str]) -> None:
    has_labels = "isFraud" in cols
    models_ready = (paysim_pipeline.DEFAULT_OUT / "models" / "model_meta.json").exists()
    st.success(f"This file has the PaySim layout ({len(cols)} columns, "
               f"{'with known fraud marked' if has_labels else 'without known fraud marked'}). "
               "It will go through exactly the same steps as the 6.36 million-payment example.",
               icon=":material/verified:")
    c1, c2 = st.columns([2, 2])
    name = c1.text_input("Name for this data", value=Path(filename).stem[:40], key="byod_ps_name", max_chars=60)
    options = ["Check it with the existing AI"] * models_ready + ["Teach a new AI from this file"] * has_labels
    if not options:
        st.error("There is no AI yet, and this file has no known fraud (isFraud) to learn from. Prepare the "
                 "PaySim example first with `python -m src.paysim`.", icon=":material/error:")
        return
    mode = c2.radio("What to do", options, key="byod_ps_mode", horizontal=True)
    if st.button("Start", icon=":material/bolt:", type="primary"):
        ds_id = registry.new_upload_id(name or filename)
        target = registry.UPLOADS / ds_id / f"source{Path(filename).suffix.lower() or '.csv'}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if _run_paysim(target, ds_id, name or ds_id, "score" if mode.startswith("Check") else "train"):
            _activate(ds_id)
            st.rerun()


def _generic_flow(data: bytes, filename: str) -> None:
    try:
        raw = _read_upload(data, filename)
    except schema.SchemaError as exc:
        st.error(f"Could not read **{filename}**: {exc}", icon=":material/error:")
        return
    with st.container(border=True):
        st.markdown(C.panel_title("Match your columns", f"{len(raw):,} rows × {raw.shape[1]} columns · we guessed "
                                  "from the column names; change any that are wrong"), unsafe_allow_html=True)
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
            st.warning(f"Please choose a column for: {', '.join(missing)}.", icon=":material/warning:")
        if dupes:
            st.warning(f"Each of your columns can be used only once: {', '.join(dupes)}.", icon=":material/warning:")
        name = st.text_input("Name for this data", value=Path(filename).stem[:40], key="byod_name", max_chars=60)
        if st.button("Check my payments", icon=":material/bolt:", type="primary", disabled=bool(missing or dupes)):
            with st.spinner("Checking the data, applying the rules and looking for unusual activity..."):
                try:
                    result = score_dataframe(raw, mapping=mapping, auto_map=False)
                except (schema.SchemaError, ValueError) as exc:
                    st.error(f"Could not check this file: {exc}", icon=":material/error:")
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
            "- **Any list of payments** works. It just needs columns for the account, the date and time, and the "
            f"amount - whatever they are called, you match them up. Up to {schema.MAX_UPLOAD_ROWS:,} rows.\n"
            "- **PaySim-style files** (the layout of the example data) go through the full process, using the AI "
            "that is already trained or teaching a new one.\n"
            "- If your file has a 0/1 column saying which payments **really were fraud**, you also get the accuracy "
            "results.\n"
            "- Your files never leave this computer (they are kept in `data/uploads/`).")
        st.download_button("Example file to try (5,000 payments)", _paysim_sample(), file_name="paysim_sample.csv",
                           mime="text/csv", icon=":material/download:", width="stretch")
    with left:
        file = st.file_uploader("Your payments file (CSV, TSV or Parquet)", type=["csv", "txt", "tsv", "parquet", "pq"],
                                key="up_file")
    if file is None:
        return
    data = file.getvalue()
    try:
        cols = _columns_of(data, file.name)
    except Exception as exc:
        st.error(f"Could not read the column names in **{file.name}**: {exc}", icon=":material/error:")
        return
    if ingest.is_paysim_shaped(cols):
        _paysim_flow(data, file.name, cols)
    else:
        _generic_flow(data, file.name)


def _ingest_tab() -> None:
    st.markdown(C.panel_title("Load a very large file", "For files too big to upload: put them in the project's "
                              "dataset/ folder and they are read bit by bit"), unsafe_allow_html=True)
    files = sorted(p for p in DATASET_DIR.glob("*") if p.suffix.lower() in (".csv", ".parquet", ".pq", ".tsv"))
    if not files:
        st.info(f"Put a PaySim-style file in the `{DATASET_DIR.name}/` folder (for example the PaySim file from "
                "Kaggle) and it will show up here.", icon=":material/folder_open:")
        return
    pick = st.selectbox("File", files, format_func=lambda p: f"{p.name} · {p.stat().st_size / 1e6:,.0f} MB")
    cols = ingest.detect_columns(pick)
    if not ingest.is_paysim_shaped(cols):
        st.error("This file doesn't have the PaySim layout. Upload it in the first tab to match its columns.",
                 icon=":material/error:")
        return
    c1, c2 = st.columns(2)
    name = c1.text_input("Name for this data", value=pick.stem[:40], key="ing_name", max_chars=60)
    labelled = "isFraud" in cols
    modes = ["Check it with the existing AI"] + (["Teach a new AI from this file"] if labelled else [])
    mode = c2.radio("What to do", modes, horizontal=True, key="ing_mode")
    st.caption("A file with 6 million payments takes a few minutes on a laptop. You can use other tabs meanwhile.")
    if st.button("Start", icon=":material/play_arrow:", type="primary"):
        ds_id = registry.new_upload_id(name or pick.name)
        if _run_paysim(pick, ds_id, name or ds_id, "score" if mode.startswith("Check") else "train"):
            _activate(ds_id)
            st.rerun()


def _manage_tab() -> None:
    datasets = registry.discover()
    if not datasets:
        st.caption("No data yet.")
        return
    rows = pd.DataFrame([{**d.to_dict(), "pack": d.pack.name} for d in datasets])
    st.dataframe(rows[["id", "name", "kind", "pack", "rows", "has_labels", "large", "created_at"]], hide_index=True,
                 column_config={"id": "ID", "name": "Name", "kind": "Where from", "pack": "Kind of data",
                                "rows": st.column_config.NumberColumn("Payments", format="localized"),
                                "has_labels": st.column_config.CheckboxColumn("Known fraud marked"),
                                "large": st.column_config.CheckboxColumn("Very large"),
                                "created_at": "Added"})
    uploads = [d for d in datasets if d.kind == "upload"]
    if uploads:
        c1, c2, c3 = st.columns([2, 1.2, 1], vertical_alignment="bottom")
        victim = c1.selectbox("Remove data you uploaded", [d.id for d in uploads], key="del_pick")
        sure = c2.checkbox("Yes, delete its files", key="del_sure")
        if c3.button("Delete", icon=":material/delete:", disabled=not sure, width="stretch"):
            registry.delete_upload(victim)
            if st.session_state.get("dataset_id") == victim:
                st.session_state.pop("dataset_id", None)
            st.toast(f"Deleted {victim}.", icon=":material/check:")
            st.rerun()


@guarded("Your Data")
def render(ctx: Ctx | None) -> None:
    st.markdown(C.page_hero("Use your own data",
                            "Upload a list of payments and it gets checked in exactly the same way as the example "
                            "data. Then pick it from \"Data to look at\" on any page.",
                            kicker="Your data"), unsafe_allow_html=True)
    t1, t2, t3 = st.tabs([":material/upload_file: Upload a file", ":material/hard_drive: Load a very large file",
                          ":material/folder_managed: Your data"])
    with t1:
        _upload_tab()
    with t2:
        _ingest_tab()
    with t3:
        _manage_tab()
