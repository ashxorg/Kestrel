"""Natural-language prompt parser, SQL translation, execution and edge cases."""

from __future__ import annotations

import pytest

from src.query_engine import EXAMPLE_PROMPTS, QuerySpec, describe_spec, parse_prompt, run_query, to_sql


class TestParser:
    def test_example_structuring_prompt(self):
        spec = parse_prompt("show critical structuring above $9k")
        assert spec.tiers == ["Critical"]
        assert spec.rules == ["structuring"]
        assert spec.conditions == [("amount", ">", 9_000.0)]

    def test_example_foreign_triage_prompt(self):
        spec = parse_prompt("foreign accounts with triage > 80")
        assert spec.foreign is True
        assert spec.conditions == [("triage", ">", 80.0)]
        assert spec.intent == "filter"

    def test_example_top_accounts_prompt(self):
        spec = parse_prompt("top 10 accounts by velocity spikes")
        assert spec.intent == "top_accounts"
        assert spec.top_n == 10 and spec.rank_by == "velocity"
        assert spec.rules == []  # the ranking metric is not also a filter

    def test_example_compare_prompt(self):
        assert parse_prompt("compare rules vs ML recall").intent == "compare"
        assert parse_prompt("what is the precision of the model").intent == "compare"

    @pytest.mark.parametrize("prompt, expected", [
        ("over $1.5m", [("amount", ">", 1_500_000.0)]),
        ("amount at least 250", [("amount", ">=", 250.0)]),
        ("under 20 dollars", [("amount", "<", 20.0)]),
        ("between $9,000 and $9,999", [("amount", ">=", 9_000.0), ("amount", "<=", 9_999.0)]),
        ("from 500 to 1,000", [("amount", ">=", 500.0), ("amount", "<=", 1_000.0)]),
        ("triage score >= 85", [("triage", ">=", 85.0)]),
        ("ml score below 10", [("ml", "<", 10.0)]),
        ("triage between 40 and 65", [("triage", ">=", 40.0), ("triage", "<=", 65.0)]),
    ])
    def test_numeric_conditions(self, prompt, expected):
        assert parse_prompt(prompt).conditions == expected

    def test_numbers_in_ids_dates_and_top_n_are_not_amounts(self):
        spec = parse_prompt("top 20 transactions for ACC00563 on 2026-11-13")
        assert spec.conditions == []
        assert spec.limit == 20
        assert spec.accounts == ["ACC00563"]
        assert spec.date_from == spec.date_to == "2026-11-13"

    def test_account_normalisation(self):
        assert parse_prompt("acc563").accounts == ["ACC00563"]
        assert parse_prompt("account id: CUST-42").accounts == ["CUST-42"]

    def test_everyday_wording(self):
        assert parse_prompt("AI-only alerts").rules == ["ml_only"]
        assert parse_prompt("false alarms above $500").label == "false_positive"
        assert parse_prompt("payments with AI score over 70").conditions == [("ml", ">", 70.0)]
        assert parse_prompt("which approach works best").intent == "compare"
        assert parse_prompt("top 5 accounts by most money").rank_by == "amount"

    def test_geography_channel_timing_and_labels(self):
        spec = parse_prompt("ML-only escalations in KY or PA via online at night")
        assert spec.rules == ["ml_only"]
        assert spec.countries == ["KY", "PA"]
        assert spec.channels == ["Online"]
        assert spec.off_hours is True
        assert parse_prompt("domestic wire transfers").foreign is False
        assert parse_prompt("false positives from velocity").label == "false_positive"
        assert parse_prompt("anomalies missed by triage").label == "missed"
        assert parse_prompt("high-priority queue").tiers == ["Critical", "High"]

    def test_empty_and_unrecognised_prompts_fall_back_safely(self):
        for prompt in ["", "   ", "hello there", "!!!"]:
            spec = parse_prompt(prompt)
            assert spec.exceptions_only is True
            assert spec.notes

    def test_out_of_range_thresholds_are_flagged(self):
        spec = parse_prompt("triage > 150")
        assert any("bounded 0-100" in n for n in spec.notes)

    def test_describe_spec_chips(self):
        chips = describe_spec(parse_prompt("show critical structuring above $9k"))
        assert "Risk level: Critical" in chips and "Amount > $9,000" in chips


class TestSqlTranslation:
    def test_sql_is_readable_and_parameter_free(self):
        sql = to_sql(parse_prompt("show critical structuring above $9k"))
        assert "risk_tier IN ('Critical')" in sql
        assert "rule_structuring = 1" in sql
        assert "amount > 9000" in sql
        assert sql.strip().startswith("SELECT")

    def test_injection_attempts_cannot_reach_sql(self):
        spec = parse_prompt("account ACC1'; DROP TABLE scored; --")
        sql = to_sql(spec)
        assert "DROP" not in sql
        with pytest.raises(ValueError):
            QuerySpec.from_dict({"accounts": ["x"], "intent": "delete"})
        with pytest.raises(ValueError):
            QuerySpec.from_dict({"conditions": [["amount; drop", ">", 1]]})
        bad = QuerySpec.from_dict({"accounts": ["A'); DROP TABLE scored; --"]})
        assert bad.accounts == []

    def test_from_dict_round_trip(self):
        spec = parse_prompt("top 5 accounts by structuring in CA")
        again = QuerySpec.from_dict(spec.to_dict())
        assert to_sql(again) == to_sql(spec)

    def test_compare_sql_without_labels(self):
        sql = to_sql(parse_prompt("compare rules vs ml"), has_labels=False)
        assert "ground_truth_anomaly" not in sql


class TestExecution:
    def test_results_honour_every_filter(self, scored):
        res = run_query(scored, "show critical structuring above $9k")
        f = res.frame
        assert len(f) > 0
        assert (f["risk_tier"] == "Critical").all()
        assert (f["rule_structuring"] == 1).all()
        assert (f["amount"] > 9_000).all()
        assert f["triage_score"].is_monotonic_decreasing
        assert res.matched_txn_ids == f["txn_id"].tolist()

    def test_sql_shown_is_the_sql_executed(self, scored):
        import duckdb
        res = run_query(scored, "foreign transactions in KY with ml score above 60")
        with duckdb.connect() as con:
            con.register("scored", scored)
            direct = con.execute(res.sql).df()
        assert direct["txn_id"].tolist() == res.frame["txn_id"].tolist()

    def test_top_accounts(self, scored):
        res = run_query(scored, "top 10 accounts by velocity spikes")
        assert res.kind == "top_accounts"
        assert 0 < len(res.frame) <= 10
        assert res.frame["velocity_spikes"].is_monotonic_decreasing
        assert res.frame["account_id"].iloc[0] in res.summary

    def test_compare_matches_metrics(self, scored, metrics):
        res = run_query(scored, "compare rules vs ML recall")
        got = dict(zip(res.frame["approach"], res.frame["recall"], strict=False))
        for row in metrics["comparison"]:
            assert got[row["approach"]] == pytest.approx(row["recall"], abs=0.001)

    def test_empty_result_explains_why(self, scored):
        res = run_query(scored, "foreign accounts with triage > 80")
        if res.frame.empty:
            assert "highest risk score" in res.summary
        res = run_query(scored, "account ACC99999")
        assert res.frame.empty and "ACC99999" in res.summary

    def test_threshold_extremes(self, scored):
        assert len(run_query(scored, "triage >= 0").frame) == len(scored)
        assert run_query(scored, "triage > 100").frame.empty
        assert run_query(scored, "amount under 0").frame.empty

    def test_limit_caps_rows(self, scored):
        assert len(run_query(scored, "top 7 transactions").frame) == 7

    def test_label_filters_ignored_without_labels(self, scored):
        unlabelled = scored.drop(columns=["ground_truth_anomaly", "anomaly_type"])
        res = run_query(unlabelled, "false positives above $100")
        assert "no labels" in res.summary
        assert (res.frame["amount"] > 100).all()

    @pytest.mark.parametrize("prompt", EXAMPLE_PROMPTS)
    def test_every_example_prompt_runs(self, scored, prompt):
        res = run_query(scored, prompt)
        assert res.summary and res.sql


class TestPackAwareParsing:
    def test_number_words(self):
        assert parse_prompt("transfers over two million").conditions == [("amount", ">", 2_000_000.0)]
        assert parse_prompt("payments above half a million").conditions == [("amount", ">", 500_000.0)]

    def test_mobile_vocabulary(self):
        from src.packs import MOBILE_MONEY
        spec = parse_prompt("critical cash-outs to C1234567 where the recipient was not credited", MOBILE_MONEY)
        assert spec.tiers == ["Critical"] and spec.categories == ["CASH_OUT"]
        assert spec.rules == ["ledger_break"] and spec.accounts == ["C1234567"]
        top = parse_prompt("top 5 recipients by mule fan-in", MOBILE_MONEY)
        assert top.intent == "top_accounts" and top.top_n == 5 and top.rank_by == "mule"

    def test_missing_columns_are_reported_not_fatal(self, scored):
        res = run_query(scored.drop(columns=["country"]), "transactions in KY above $5k")
        assert "no `country` column" in res.summary
