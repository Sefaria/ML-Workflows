import json
import math
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from roshei_tevot_test import tiny_encoder, tokenizer  # noqa: E402,F401  (the fixture and the tiny encoder)
from roshei_tevot.steps.data import attach_candidates  # noqa: E402
from roshei_tevot.steps.evaluation import model_scores  # noqa: E402
from roshei_tevot.steps.filtering import (choose_drops, filter_train, histogram, read_train, row_margin, siamese_scores,  # noqa: E402
                                          write_filtered)
from roshei_tevot.steps.model import SiameseExpander  # noqa: E402

NAMES = {"titles": {"Mishnah Berakhot": "משנה ברכות"}, "categories": {"Mishnah": "משנה"}}


def scored_row(key="k", unit="sense:0", units=("sense:0", "sense:1"), source="gold"):
    return {"key": key, "source": source, "candidates": [f"c{i}" for i in range(len(units))], "freqs": [10] * len(units),
            "units": list(units), "target_unit": unit, "target": "c0"}


# ---- margins ----
def test_margin_is_gold_minus_best_other_and_negative_when_wrong():
    row = scored_row(units=("sense:0", "sense:1", "sense:2"))
    assert row_margin(row, [5.0, 2.0, 3.0]) == 2.0
    assert row_margin({**row, "target_unit": "sense:2"}, [5.0, 2.0, 3.0]) == -2.0


def test_prior_weight_moves_the_margin():
    row = {**scored_row(), "freqs": [0, 100]}
    assert row_margin(row, [3.0, 1.0], prior_weight=0.0) == 2.0
    assert row_margin(row, [3.0, 1.0], prior_weight=1.0) == pytest.approx(2.0 - math.log1p(100))


def test_margin_without_units_counts_every_spelling_of_the_target_as_gold():
    row = {"candidates": ["רבי יוסי", "ורבי יוסי", "רבי יהודה"], "freqs": [1, 1, 1], "target": "רבי יוסי"}
    assert row_margin(row, [1.0, 4.0, 3.0]) == 1.0


# ---- choosing drops ----
def test_drops_only_easy_rows_and_never_protected_sources():
    rows = [scored_row(key=f"k{i}", source="scope" if i % 2 else "gold") for i in range(40)]
    margins = [10.0] * 30 + [1.0] * 10
    choice = choose_drops(rows, margins, drop_fraction=1.0, margin=3.0, min_rows_per_sense=0, keep_sources=["scope"])
    assert choice["easy"] == 30 and choice["protected_easy"] == 15 and choice["eligible_easy"] == 15
    assert len(choice["dropped"]) == 15 and all(rows[i]["source"] == "gold" and margins[i] >= 3.0 for i in choice["dropped"])


def test_drop_fraction_is_a_share_of_the_eligible_easy_rows_and_seeded():
    rows = [scored_row(key=f"k{i}") for i in range(100)]
    margins = [5.0] * 100
    a = choose_drops(rows, margins, 0.3, 3.0, 0, seed=1)
    b = choose_drops(rows, margins, 0.3, 3.0, 0, seed=1)
    c = choose_drops(rows, margins, 0.3, 3.0, 0, seed=2)
    assert len(a["dropped"]) == 30 and a["dropped"] == b["dropped"] and a["dropped"] != c["dropped"]


def test_a_sense_is_never_taken_below_the_floor_counting_unscored_rows():
    rows = [scored_row(key="big") for _ in range(50)] + [scored_row(key="small") for _ in range(5)]
    margins = [9.0] * 55
    counts = Counter({("big", "sense:0"): 50, ("small", "sense:0"): 25})      # 20 more "small" rows train unscored (one candidate)
    choice = choose_drops(rows, margins, 1.0, 3.0, 20, sense_counts=counts)
    remaining = choice["remaining_per_sense"]
    assert remaining[("big", "sense:0")] == 20 and remaining[("small", "sense:0")] == 20
    assert len(choice["dropped"]) == 35 and choice["skipped_by_sense_floor"] == 20 and choice["min_remaining_in_touched_sense"] == 20


def test_histogram_bins_cover_every_value():
    bins = histogram([-100.0, -0.5, 0.0, 2.5, 3.0, 100.0], edges=(0.0, 3.0))
    assert [b["rows"] for b in bins] == [2, 2, 2] and bins[0]["from"] is None and bins[-1]["to"] is None


# ---- scoring ----
def toy_rows():
    rows = [{"before": "א ב ג " * (i + 1), "surface": 'ר"י', "after": "ד ה", "category": "משנה", "title": "ברכות", "key": 'ר"י',
             "candidates": ["רבי יוסי", "רבי הונא", "ראש השנה"][: 2 + i % 2], "freqs": [3, 2, 1][: 2 + i % 2], "target": "רבי יוסי"} for i in range(7)]
    return rows


def test_siamese_scores_match_evaluation_scores(tokenizer):  # noqa: F811
    model = SiameseExpander(tiny_encoder(tokenizer)).eval()
    rows = toy_rows()
    ours = siamese_scores(model, tokenizer, rows, "cpu", 20.0, batch_size=3, max_length=64, context_words=10)
    reference = model_scores(model, tokenizer, rows, "cpu", 20.0, max_length=64, context_words=10)
    assert [len(s) for s in ours] == [len(r["candidates"]) for r in rows]
    for a, b in zip(ours, reference):
        assert a == pytest.approx(b, abs=1e-4)


# ---- reading and writing train.jsonl ----
def dataset_line(i, **fields):
    base = {"id": f"real:{i}", "source": "gold", "kind": "abbreviation", "surface": 'ר"י', "base_expansion": "רבי יוסי", "key": 'ר"י', "sense": 0,
            "before": "א ב ג", "after": "ד ה", "title": "Mishnah Berakhot", "category": "Mishnah",
            "candidates": ["רבי יוסי", "רבי הונא"], "candidate_train_counts": [30, 5], "candidate_senses": [0, 1]}
    return json.dumps({**base, **fields}, ensure_ascii=False)


def write_train(path: Path, lines: list[str]) -> bytes:
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(data)
    return data


def test_read_train_tags_line_numbers_and_skips_what_training_skips(tmp_path):
    write_train(tmp_path / "train.jsonl", [dataset_line(0), "", dataset_line(2, base_expansion=None), dataset_line(3)])
    rows, report = read_train(str(tmp_path / "train.jsonl"), NAMES, context_words=2)
    assert [r["_line"] for r in rows] == [0, 3] and rows[0]["title"] == "משנה ברכות" and rows[0]["before"] == "ב ג"
    assert report == {"lines": 4, "rows_read": 2, "blank": 1, "no_base_expansion": 1}
    kept, _ = attach_candidates(rows, None, training=True)
    assert all("_line" in r for r in kept)


def test_write_filtered_keeps_every_other_line_byte_for_byte(tmp_path):
    lines = [dataset_line(i) for i in range(5)]
    write_train(tmp_path / "train.jsonl", lines)
    report = write_filtered(str(tmp_path / "train.jsonl"), str(tmp_path / "out.jsonl"), {1, 3})
    assert (tmp_path / "out.jsonl").read_bytes() == ("\n".join([lines[0], lines[2], lines[4]]) + "\n").encode("utf-8")
    assert report == {"lines_written": 3, "lines_dropped": 2}


def test_filter_train_end_to_end(tmp_path, tokenizer):  # noqa: F811
    lines = [dataset_line(i) for i in range(30)]
    lines += [dataset_line(30 + i, source="scope") for i in range(10)]                                    # protected
    lines += [dataset_line(40 + i, source="swapped") for i in range(10)]                                  # synthetic
    lines += [dataset_line(50 + i, candidates=["רבי יוסי"], candidate_train_counts=[9], candidate_senses=[0]) for i in range(5)]  # one candidate
    lines += [dataset_line(55, kind="number", base_expansion="מאה", candidates=["מאה"], candidate_train_counts=[3], candidate_senses=[None], sense=None)]
    write_train(tmp_path / "train.jsonl", lines)
    model = SiameseExpander(tiny_encoder(tokenizer)).eval()
    config = {"architecture": "siamese", "logit_scale": 20.0, "max_length": 64, "context_words": 10}
    result = filter_train(model, tokenizer, config, str(tmp_path / "train.jsonl"), NAMES, "cpu", drop_fraction=0.5, margin=-1e9,
                          min_rows_per_sense=0, keep_sources=["scope"], batch_size=8)
    report = result["report"]
    assert report["rows_scored"] == 50 and report["rows_passed_through_single_candidate"] == 1    # the number row trains with one candidate
    assert report["candidates"]["dropped_below_min_candidates"] == 5
    assert report["easy"] == 50 and report["eligible_easy"] == 40 and report["dropped"] == 20 == len(result["drop_lines"])
    assert report["by_source"]["scope"]["dropped"] == 0 and set(report["synthetic_vs_real"]) == {"real", "synthetic"}
    assert not set(result["drop_lines"]) & set(range(30, 40)) and max(result["drop_lines"]) < 50
    assert len(result["records"]) == 50 and sum(r["dropped"] for r in result["records"]) == 20
    assert report["min_rows_per_sense_respected"]
    json.dumps(report, default=str)


def test_evaluation_takes_an_extra_split_whose_rows_have_no_source(tokenizer):  # noqa: F811
    from roshei_tevot_test import TOY
    from roshei_tevot.steps.evaluation import evaluate_splits

    model = SiameseExpander(tiny_encoder(tokenizer)).eval()
    extra = [{**r, "source": None} for r in TOY * 30] + TOY * 30
    report = evaluate_splits(model, tokenizer, {"val": TOY, "test_scope": extra}, "cpu", 20.0, (0.0,), max_length=64, context_words=10)
    assert set(report["splits"]["test_scope"]["by_source"]) == {"gold", "unknown"} and report["prior_selected_on"] == "val"
