"""Custom dataset upload: parsing, column mapping, validation and in-memory scoring."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src import pipeline
from src.schema import (SchemaError, read_table, suggest_column_mapping,
                        validate_transactions)


def _csv(df: pd.DataFrame, sep: str = ",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode()


@pytest.fixture
def bank_export() -> pd.DataFrame:
    """A realistic third-party export with non-canonical headers."""
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame({
        "Transaction ID": [f"X{i}" for i in range(n)],
        "Customer_ID": rng.choice(["C1", "C2", "C3", "C4"], n),
        "Transaction Date": pd.date_range("2026-01-01", periods=n, freq="37min").astype(str),
        "Amount (USD)": rng.lognormal(4, 0.5, n).round(2),
        "Merchant Country": rng.choice(["CA", "CA", "CA", "US"], n),
        "Is_Fraud": rng.choice([0, 0, 0, 1], n),
    })


class TestReadTable:
    def test_reads_csv_tsv_and_parquet(self, bank_export):
        assert len(read_table(_csv(bank_export), "export.csv")) == 120
        assert len(read_table(_csv(bank_export, sep="\t"), "export.tsv")) == 120
        buf = io.BytesIO()
        bank_export.to_parquet(buf, index=False)
        assert len(read_table(buf.getvalue(), "export.parquet")) == 120

    def test_rejects_bad_files(self):
        with pytest.raises(SchemaError, match="empty"):
            read_table(b"", "x.csv")
        with pytest.raises(SchemaError, match="Unsupported"):
            read_table(b"a,b\n1,2", "x.xlsx")
        with pytest.raises(SchemaError, match="no rows"):
            read_table(b"account_id,timestamp,amount\n", "x.csv")


class TestColumnMapping:
    def test_synonyms_map_common_headers(self, bank_export):
        mapping = suggest_column_mapping(list(bank_export.columns))
        assert mapping["txn_id"] == "Transaction ID"
        assert mapping["account_id"] == "Customer_ID"
        assert mapping["timestamp"] == "Transaction Date"
        assert mapping["country"] == "Merchant Country"
        assert mapping["ground_truth_anomaly"] == "Is_Fraud"

    def test_explicit_mapping_overrides_auto(self, bank_export):
        result = validate_transactions(bank_export, mapping={"amount": "Amount (USD)"})
        assert result.df["amount"].tolist() == pytest.approx(
            bank_export.sort_values("Transaction Date")["Amount (USD)"].tolist())

    def test_missing_required_column_is_explained(self, bank_export):
        with pytest.raises(SchemaError, match="Missing required column"):
            validate_transactions(bank_export.drop(columns=["Customer_ID"]))

    def test_mapping_to_unknown_column_fails(self, bank_export):
        with pytest.raises(SchemaError, match="not found"):
            validate_transactions(bank_export, mapping={"amount": "nope"})


class TestValidation:
    def test_normalises_types_and_derives_fields(self, bank_export):
        result = validate_transactions(bank_export, mapping={"amount": "Amount (USD)"})
        df = result.df
        assert result.has_labels
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
        assert df["timestamp"].is_monotonic_increasing
        assert set(df["is_foreign"].unique()) <= {0, 1}
        assert (df.loc[df["country"] == "US", "is_foreign"] == 1).all()  # home country is CA
        assert df["channel"].eq("Unknown").all()
        assert any("Derived is_foreign" in w for w in result.warnings)

    def test_cleans_bad_rows_and_identifiers(self):
        raw = pd.DataFrame({
            "account_id": ["A", "A", None, "B", "B"],
            "timestamp": ["2026-01-01 10:00", "not a date", "2026-01-01 11:00",
                          "2026-01-02T09:00:00Z", "2026-01-02 09:30:00.250"],
            "amount": [10, 20, 30, "-45.5", "abc"],
            "txn_id": ["T1", "T1", "T2", "T3", "T4"],
        })
        result = validate_transactions(raw)
        assert len(result.df) == 2 and result.dropped_rows == 3
        assert (result.df["amount"] >= 0).all()          # credit scored by magnitude
        assert result.df["txn_id"].is_unique
        assert not result.has_labels
        assert any("negative" in w for w in result.warnings)

    def test_numeric_epoch_timestamps(self):
        raw = pd.DataFrame({"account_id": ["A", "A"], "amount": [1.0, 2.0],
                            "timestamp": [1_793_491_200_000, 1_793_491_260_000]})  # ms
        ts = validate_transactions(raw).df["timestamp"]
        assert ts.iloc[0] == pd.Timestamp("2026-11-01 00:00:00")

    def test_generates_txn_ids_when_absent(self):
        raw = pd.DataFrame({"account_id": ["A", "B"], "timestamp": ["2026-01-01", "2026-01-02"],
                            "amount": [1, 2]})
        result = validate_transactions(raw)
        assert result.df["txn_id"].tolist() == ["TXN0000001", "TXN0000002"]

    def test_strips_engine_output_columns(self, scored):
        result = validate_transactions(scored.head(50))
        assert "triage_score" not in result.df.columns
        assert any("engine output" in w for w in result.warnings)

    def test_rejects_non_binary_labels_and_tiny_or_empty_data(self):
        raw = pd.DataFrame({"account_id": ["A", "B"], "timestamp": ["2026-01-01", "2026-01-02"],
                            "amount": [1, 2], "is_fraud": ["maybe", "0"]})
        with pytest.raises(SchemaError, match="binary"):
            validate_transactions(raw)
        with pytest.raises(SchemaError, match="empty"):
            validate_transactions(pd.DataFrame())
        with pytest.raises(SchemaError, match="At least"):
            validate_transactions(raw.drop(columns="is_fraud").head(1))


class TestUploadScoring:
    def test_scores_mapped_upload_end_to_end(self, bank_export):
        raw = read_table(_csv(bank_export), "export.csv")
        result = pipeline.score_dataframe(raw, mapping={"amount": "Amount (USD)"})
        assert len(result.scored) == 120
        assert result.scored["triage_score"].between(0, 100).all()
        assert result.metrics["has_labels"] is True
        assert result.metrics["comparison"][0]["precision"] is not None

    def test_scores_unlabelled_upload(self, bank_export):
        raw = bank_export.drop(columns=["Is_Fraud"])
        result = pipeline.score_dataframe(raw, mapping={"amount": "Amount (USD)"})
        assert result.metrics["has_labels"] is False
        assert result.metrics["queue"]["static_rules_queue"] >= 0

    def test_rescoring_a_scored_export_round_trips(self, scored):
        sample = scored[scored["account_id"].isin(scored["account_id"].unique()[:25])]
        again = pipeline.score_dataframe(sample).scored
        assert len(again) == len(sample)
        assert set(again["risk_tier"]) <= {"Critical", "High", "Medium", "Low"}


class TestReviewedMapping:
    def test_auto_map_false_respects_unmapped_label(self, transactions):
        from src.pipeline import score_dataframe
        raw = transactions.head(3000).rename(columns={"ground_truth_anomaly": "label"})
        mapping = {"account_id": "account_id", "timestamp": "timestamp", "amount": "amount",
                   "txn_id": "txn_id", "ground_truth_anomaly": None}
        ds = score_dataframe(raw, mapping=mapping, auto_map=False)
        assert "ground_truth_anomaly" not in ds.scored.columns and ds.metrics["has_labels"] is False
        auto = score_dataframe(raw)
        assert auto.metrics["has_labels"] is True
