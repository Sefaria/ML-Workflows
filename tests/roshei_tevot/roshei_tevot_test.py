import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from roshei_tevot.steps.data import CrossCollator, ResampledDataset, SiameseCollator, attach_candidates, sampling_weights  # noqa: E402
from roshei_tevot.steps.encoding import add_markers, encode_candidate, encode_query, marker_ids  # noqa: E402
from roshei_tevot.steps.evaluation import balanced_top1, evaluate_splits, outcomes, score_records, sense_share_band, summarise  # noqa: E402
from roshei_tevot.steps.index import ExpansionIndex, Lexicon, decide, geresh_number_reading, number_reading, sk_reading  # noqa: E402
from roshei_tevot.steps.model import CrossExpander, SiameseExpander  # noqa: E402
from roshei_tevot.steps.vendor.spelling import same_expansion, stem_key  # noqa: E402


@pytest.fixture()
def tokenizer(tmp_path):
    chars = list("אבגדהוזחטיכלמנסעפצקרשתךםןףץ") + ['"', "'", "|", ".", ":"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars] + ["a", "b", "c", "x", "y"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=False)
    add_markers(tok)
    return tok


def tiny_encoder(tokenizer):
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    return BertModel(config, add_pooling_layer=False)


def row(surface='ר"י', target="רבי יוסי", candidates=("רבי יוסי", "רבי יהודה"), key='ר"י', source="gold", before="א ב ג", after="ד ה ו"):
    return {"before": before, "surface": surface, "after": after, "base_expansion": target, "target": target, "candidates": list(candidates),
            "freqs": [10 - i for i in range(len(candidates))], "key": key, "source": source, "title": "משנה", "category": "משנה"}


# "ראש חודש" is an unattested reading that does not spell ר"י (freq below TRUSTED_FREQ), so the letter checker drops it
LEXICON = Lexicon(
    by_surface={'ור"י': {"רבי יוסי": 5, "ראש חודש": 2}, 'ר"י': {"רבי יהודה": 30}},
    by_bare={'ר"י': {"רבי יוסי": 5, "רבי יהודה": 30, "ראש חודש": 2}},
)


# ---- encoding ----
def test_marked_span_covers_the_surface(tokenizer):
    enc = encode_query(tokenizer, "א ב ג", 'ר"י', "ד ה", "תלמוד", "ברכות", max_length=64)
    open_id, close_id = marker_ids(tokenizer)
    assert enc.input_ids[enc.span_start] == open_id and enc.input_ids[enc.span_end] == close_id
    assert enc.token_type_ids[0] == 0 and enc.token_type_ids[enc.span_start] == 1


def test_truncation_keeps_the_marked_token_and_cuts_both_sides(tokenizer):
    enc = encode_query(tokenizer, " ".join(["א"] * 400), 'ר"י', " ".join(["ב"] * 400), "תלמוד", "ברכות", max_length=64, context_words=400)
    assert len(enc.input_ids) <= 64 and enc.input_ids[enc.span_start] == marker_ids(tokenizer)[0]
    assert abs(enc.span_start - (len(enc.input_ids) - enc.span_end)) < 20


def test_cross_input_puts_the_candidate_first_and_keeps_the_span(tokenizer):
    plain = encode_query(tokenizer, "א ב", 'ר"י', "ג", "תלמוד", "ברכות", max_length=64)
    cross = encode_query(tokenizer, "א ב", 'ר"י', "ג", "תלמוד", "ברכות", max_length=64, candidate="רבי יוסי")
    assert cross.input_ids[1] == tokenizer.convert_tokens_to_ids("ר")
    assert cross.input_ids[cross.span_start] == marker_ids(tokenizer)[0] and cross.span_start > plain.span_start


def test_candidate_is_wrapped_and_bounded(tokenizer):
    ids = encode_candidate(tokenizer, " ".join(["א"] * 100), max_length=8)
    assert len(ids) == 8 and ids[0] == tokenizer.cls_token_id and ids[-1] == tokenizer.sep_token_id


# ---- spelling folds ----
@pytest.mark.parametrize("a,b", [("ודרבי שמעון", "רבי שמעון"), ("מגזרה שוה", "גזירה שוה"), ("רבי יעקב", "רבי יעקב")])
def test_folds_merge_prefix_and_plene_variants(a, b):
    assert same_expansion(a, b)


@pytest.mark.parametrize("a,b", [("רבי יוסי", "רבי יהודה"), ("רבא", "רבי"), ("רבי יוסה", "רבי יוסי")])
def test_folds_keep_different_words_apart(a, b):
    assert not same_expansion(a, b)


# ---- lexicon lookup and candidate mining ----
def test_lookup_uses_prefix_readings_and_drops_letters_that_do_not_fit():
    found = LEXICON.candidates('ור"י')
    assert set(found) == {"רבי יוסי", "רבי יהודה", "מאתים ועשרה"} and found["רבי יהודה"] == 30      # ו + ר"י is also the numeral 210


def test_lookup_trusts_corpus_attested_readings_the_checker_rejects():
    # קיימ"ל spells whole words (the checker caps a word at 3 letters) but the corpus labels it 7 times; "שמש" is unattested and does not fit
    lexicon = Lexicon(by_surface={'קיימ"ל': {"קיימא לן": 7, "שמש": 1}}, by_bare={})
    assert set(lexicon.candidates('קיימ"ל')) == {"קיימא לן"}


def test_attach_candidates_matches_folded_gold_and_drops_single_candidate_rows():
    rows = [
        {**row(surface='ור"י'), "base_expansion": "ורבי יוסי"},     # gold carries the prefix; the fold maps it to the lexicon spelling
        {**row(surface='חז"ל'), "base_expansion": "חכמינו זכרונם לברכה"},  # nothing in the lexicon
    ]
    kept, report = attach_candidates(rows, LEXICON, min_candidates=2, training=False, candidate_source="lexicon")
    assert len(kept) == 1 and kept[0]["target"] == "רבי יוסי" and kept[0]["candidates"][0] == "רבי יהודה"
    assert report["dropped_below_min_candidates"] == 1


def test_training_keeps_an_unmatched_gold_as_an_extra_candidate():
    rows = [{**row(surface='ור"י'), "base_expansion": "רבי יוסה"}]
    train, _ = attach_candidates(rows, LEXICON, training=True, candidate_source="lexicon")
    evaluation, report = attach_candidates(rows, LEXICON, training=False, candidate_source="lexicon")
    assert train[0]["target"] == "רבי יוסה" and "רבי יוסה" in train[0]["candidates"]
    assert evaluation[0]["target"] is None and report["gold_not_in_lexicon_lookup"] == 1


def dataset_row(**fields):
    base = {**row(), "base_expansion": "רבי יוסי", "dataset_candidates": [], "dataset_candidate_counts": [], "dataset_independent_candidates": []}
    for name in ("target", "candidates", "freqs"):
        base.pop(name)
    return {**base, **fields}


def test_dataset_candidates_use_train_counts_and_ignore_the_lexicon():
    rows = [dataset_row(dataset_candidates=["רבי יהודה", "רבי יוסי"], dataset_candidate_counts=[3, 7])]
    kept, report = attach_candidates(rows, None, training=False)
    assert kept[0]["candidates"] == ["רבי יוסי", "רבי יהודה"] and kept[0]["freqs"] == [7, 3] and kept[0]["target"] == "רבי יוסי"
    assert report["candidate_source"] == "dataset" and "dataset_candidates" not in kept[0]


def test_a_numeral_is_always_a_lexicon_candidate_for_its_own_number():
    lexicon = Lexicon(by_surface={'י"ד': {"יורה דעה": 30}}, by_bare={})
    assert lexicon.candidates('י"ד') == {"יורה דעה": 30, "ארבעה עשר": 0}
    assert set(lexicon.candidates('תקצ"ו')) == {"חמש מאות ותשעים וששה"}       # a pure numeral (596): the number is its only reading
    assert number_reading('קט"ו') == "מאה וחמשה עשר"                           # 15 after hundreds is a numeral too
    for not_a_number in ("ג'", 'ור"י', 'רש"י', 'י"ה', "ע"):                  # one-letter numerals, letters out of order, words, the divine-name spelling
        assert number_reading(not_a_number) is None


def test_a_numeral_behind_a_prefix_is_a_candidate_for_its_number():
    lexicon = Lexicon(by_surface={}, by_bare={'י"ב': {"יש בו": 5}})
    twelve = number_reading('י"ב')
    assert twelve in lexicon.candidates('לי"ב')                                 # ל + 12: twelve is offered next to the abbreviation readings
    assert twelve in lexicon.candidates('י"ב')                                  # and still for the bare numeral
    assert twelve not in lexicon.candidates('לי"ג')                             # another numeral has another number


@pytest.mark.parametrize("a,b", [("שלשים ושש", "שלשים וששה"), ("ארבעה עשר", "ארבע עשרה"), ("חמישים ושלושה", "חמשים ושלשה")])
def test_number_words_with_the_same_value_are_the_same_expansion(a, b):
    assert same_expansion(a, b)


@pytest.mark.parametrize("a,b", [("שלשים ושש", "שלשים ושבע"), ("אחד ששמו", 'ס"א')])
def test_number_words_with_different_value_or_not_numbers_stay_apart(a, b):
    assert not same_expansion(a, b)


def test_a_number_row_matches_the_number_candidate_and_trains_with_one_candidate():
    contested = dataset_row(surface='י"ד', key='י"ד', kind="number", base_expansion="ארבע עשרה",           # gold spelling, not the canonical one
                            dataset_candidates=["יורה דעה", "ארבעה עשר"], dataset_candidate_counts=[30, 5], dataset_candidate_senses=[0, None])
    pure = dataset_row(surface='תקצ"ו', key='תקצ"ו', kind="number", base_expansion="חמש מאות ותשעים ושש",
                       dataset_candidates=["חמש מאות ותשעים וששה"], dataset_candidate_counts=[3])
    train, report = attach_candidates([contested, pure], None, training=True)
    assert [r["target"] for r in train] == ["ארבעה עשר", "חמש מאות ותשעים וששה"] and report["dropped_below_min_candidates"] == 0
    evaluation, report = attach_candidates([contested, pure], None, training=False)
    assert len(evaluation) == 1 and evaluation[0]["surface"] == 'י"ד' and report["dropped_below_min_candidates"] == 1


def test_unseen_keys_fall_back_to_independent_candidates_at_count_zero():
    rows = [dataset_row(dataset_independent_candidates=["רבי יהודה", "רבי יוסי"]), dataset_row(base_expansion="ראש חודש")]
    kept, report = attach_candidates(rows, None, training=False)
    assert len(kept) == 1 and kept[0]["freqs"] == [0, 0] and kept[0]["target"] == "רבי יוסי"
    assert report["dropped_below_min_candidates"] == 1


def test_variants_of_one_sense_are_one_candidate_and_the_label_is_its_sense():
    rows = [dataset_row(base_expansion="אית דאמרין", sense=0,
                        dataset_candidates=["איכא דאמרי", "אמר רבי", "אית דאמרין"], dataset_candidate_counts=[9, 6, 4],
                        dataset_candidate_senses=[0, 1, 0])]
    kept, report = attach_candidates(rows, None, training=False)
    row_ = kept[0]
    assert row_["candidates"] == ["איכא דאמרי", "אמר רבי"] and row_["freqs"] == [13, 6]
    assert row_["units"] == ["sense:0", "sense:1"] and row_["target_unit"] == "sense:0" and row_["target"] == "איכא דאמרי"
    assert report["target_is_sense_class"] == 1


def test_sense_scoring_counts_the_class_not_the_spelling():
    rows, _ = attach_candidates([dataset_row(base_expansion="אית דאמרין", sense=0, dataset_candidates=["אמר רבי", "איכא דאמרי", "אית דאמרין"],
                                             dataset_candidate_counts=[9, 6, 4], dataset_candidate_senses=[1, 0, 0])], None, training=False)
    assert rows[0]["candidates"] == ["איכא דאמרי", "אמר רבי"]          # sense 0 sums to 10 and leads
    assert outcomes(rows, [[0.0, 1.0]], 0.0)[0]["rank"] == 1 and outcomes(rows, [[1.0, 0.0]], 0.0)[0]["rank"] == 0


def test_a_sense_the_candidates_lack_is_unanswerable_but_trainable():
    rows = [dataset_row(base_expansion="ראש חודש", sense=2, dataset_candidates=["רבי יוסי", "רבי יהודה"], dataset_candidate_counts=[2, 1],
                        dataset_candidate_senses=[0, 1])]
    evaluation, report = attach_candidates(rows, None, training=False)
    train, _ = attach_candidates(rows, None, training=True)
    assert evaluation[0]["target"] is None and report["gold_not_in_lexicon_lookup"] == 1
    assert train[0]["target"] == "ראש חודש" and train[0]["target_unit"] == "gold:ראש חודש"


def test_an_unseen_truncation_with_a_sense_matches_its_completion_by_spelling():
    rows = [dataset_row(surface="שזכ'", key="שזכ'", kind="truncation", base_expansion="שזכר", sense=4,
                        dataset_independent_candidates=["שזכה", "שזכר", "שזכו"])]
    evaluation, report = attach_candidates(rows, None, training=False)
    assert evaluation[0]["target"] == "שזכר" and evaluation[0]["target_unit"] == "text:שזכר" and report["gold_not_in_lexicon_lookup"] == 0
    train, _ = attach_candidates(rows, None, training=True)
    assert train[0]["candidates"] == ["שזכה", "שזכר", "שזכו"]          # no appended gold duplicating a candidate that is then a negative


def test_a_missing_sense_never_matches_a_different_completion_of_the_stem():
    rows = [dataset_row(surface="שזכ'", key="שזכ'", kind="truncation", base_expansion="שזכרנו", sense=4,
                        dataset_independent_candidates=["שזכה", "שזכר", "שזכו"])]
    evaluation, report = attach_candidates(rows, None, training=False)
    assert evaluation[0]["target"] is None and report["gold_not_in_lexicon_lookup"] == 1


def test_sense_balancing_raises_rare_senses_up_to_the_cap():
    rows = [{"key": "k", "source": "gold", "target_unit": "sense:0"}] * 99 + [{"key": "k", "source": "gold", "target_unit": "sense:1"}]
    flat = sampling_weights(rows, key_alpha=0.0, synthetic_weight=1.0)
    balanced = sampling_weights(rows, key_alpha=0.0, synthetic_weight=1.0, sense_beta=0.5, sense_max_boost=10.0)
    rare_share = lambda w: w[-1] / w.sum()
    assert rare_share(flat) == pytest.approx(0.01)
    assert rare_share(balanced) == pytest.approx(10 / (99 * (0.99 ** -0.5) + 10))   # boost 100^0.5 = 10, at the cap


def test_lexicon_source_needs_a_lexicon():
    with pytest.raises(ValueError):
        attach_candidates([dataset_row()], None, candidate_source="lexicon")


# ---- collators ----
def test_siamese_pool_is_deduplicated_and_marks_each_rows_candidates(tokenizer):
    rows = [row(), row(), row(target="רבי יהודה"), row(candidates=("רבי יוסי", "רבי יעקב"))]
    batch = SiameseCollator(tokenizer, 64)(rows)
    assert batch["candidates"]["input_ids"].shape[0] == 3        # יוסי, יהודה, יעקב once each
    assert batch["targets"].tolist() == [0, 0, 1, 0]
    assert batch["own"][0].tolist() == [True, True, False] and batch["own"][3].tolist() == [True, False, True]


def test_negatives_never_include_a_spelling_of_the_target(tokenizer):
    batch = SiameseCollator(tokenizer, 64)([row(candidates=("רבי יוסי", "ורבי יוסי", "רבי יהודה"))])
    assert batch["candidates"]["input_ids"].shape[0] == 2


def test_a_truncation_keeps_other_completions_of_its_stem_as_negatives(tokenizer):
    rows = [row(surface="מתני'", target="מתניתין", candidates=("מתניתין", "מתניתן", "מתניו", "מתנים"), key="מתני'") | {"kind": "truncation"}]
    batch = SiameseCollator(tokenizer, 64)(rows)
    assert batch["candidates"]["input_ids"].shape[0] == 3        # מתניתין, מתניו, מתנים; מתניתן is a spelling of the target


def test_cross_collator_groups_target_first(tokenizer):
    batch = CrossCollator(tokenizer, 64)([row(), row(candidates=("רבי יוסי", "רבי יהודה", "רבי יעקב"))])
    assert batch["group"].tolist() == [0, 0, 1, 1, 1] and batch["rows"] == 2


def test_sampling_down_weights_frequent_keys_and_synthetic_rows():
    rows = [row(key="a")] * 100 + [row(key="b")] + [row(key="b", source="swapped")]
    w = sampling_weights(rows)
    assert w[:100].sum() < 0.95 and w[100] > w[101] and abs(w.sum() - 1) < 1e-9
    assert (ResampledDataset(rows, 50, w, seed=3).order == ResampledDataset(rows, 50, w, seed=3).order).all()


# ---- models ----
def _train(model, batch, steps=80):
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    first = None
    for _ in range(steps):
        out = model(**batch)
        first = first if first is not None else out["loss"].item()
        opt.zero_grad(); out["loss"].backward(); opt.step()
    return first, out


TOY = [row(surface='ר"י', target="רבי יוסי", candidates=("רבי יוסי", "רבי הונא")), row(surface='ר"ה', target="ראש השנה", candidates=("ראש השנה", "רבי הונא"))]


@pytest.mark.parametrize("pooling", ["span", "mean"])
def test_siamese_learns_a_toy_mapping(tokenizer, pooling):
    first, out = _train(SiameseExpander(tiny_encoder(tokenizer), pooling), SiameseCollator(tokenizer, 64)(TOY * 4))
    assert out["loss"].item() < 0.6 * first and out["accuracy"].item() == 1.0


def test_cross_encoder_learns_a_toy_mapping(tokenizer):
    first, out = _train(CrossExpander(tiny_encoder(tokenizer)), CrossCollator(tokenizer, 64)(TOY * 4))
    assert out["loss"].item() < 0.6 * first and out["accuracy"].item() == 1.0


def test_cross_loss_ignores_padding_in_uneven_groups(tokenizer):
    model = CrossExpander(tiny_encoder(tokenizer)).eval()
    batch = CrossCollator(tokenizer, 64, hard_negatives=0)([row(), row()])   # one sequence per row: loss is exactly 0
    assert model(**batch)["loss"].item() == pytest.approx(0.0, abs=1e-6)


# ---- evaluation ----
def test_prior_reorders_close_calls():
    rows = [row(target="רבי יהודה", candidates=("רבי יוסי", "רבי יהודה"))]
    rows[0]["freqs"] = [1, 1000]
    scores = [[1.0, 0.9]]
    assert outcomes(rows, scores, 0.0)[0]["rank"] == 1 and outcomes(rows, scores, 1.0)[0]["rank"] == 0


def test_balanced_top1_weights_rare_senses_like_frequent_ones():
    majority = row(target="רבי יהודה", candidates=("רבי יהודה", "רבי יוסי"))
    majority["freqs"] = [1000, 10]
    rare = row(target="רבי יוסי", candidates=("רבי יהודה", "רבי יוסי"))
    rare["freqs"] = [1000, 10]
    rows = [majority, dict(majority), dict(majority), rare]
    scores = [[0.5, 0.4]] * 3 + [[0.4, 0.5]]
    # Without the prior every row is right; a strong prior keeps the majority rows and loses the rare one.
    assert balanced_top1(outcomes(rows, scores, 0.0), rows) == 1.0
    items = outcomes(rows, scores, 1.0)
    assert summarise(items)["top1"] == 0.75 and balanced_top1(items, rows) == 0.5


def test_unanswerable_rows_count_against_end_to_end_only():
    s = summarise([{"rank": 0, "frequency_correct": True, "confidence": 1.0}, {"rank": None, "frequency_correct": False, "confidence": 0.0}])
    assert s["top1"] == 1.0 and s["end_to_end_top1"] == 0.5 and s["answerable_fraction"] == 0.5


def test_evaluate_splits_picks_lambda_on_val_and_checks_success(tokenizer):
    model = SiameseExpander(tiny_encoder(tokenizer)).eval()
    rows = {"val": TOY, "test_seen_keys": TOY}
    report = evaluate_splits(model, tokenizer, rows, "cpu", 20.0, (0.0, 1.0), max_length=64, context_words=10)
    assert report["prior_selected_on"] == "val" and report["prior_weight"] in (0.0, 1.0)
    assert set(report["success"]["checks"]) == {"val", "test_seen_keys"} and isinstance(report["success"]["passes"], bool)


def test_evaluate_splits_keeps_scores_for_offline_combination(tokenizer):
    model = SiameseExpander(tiny_encoder(tokenizer)).eval()
    rows = {"val": TOY}
    report = evaluate_splits(model, tokenizer, rows, "cpu", 20.0, (0.0,), keep_scores=True, max_length=64, context_words=10)
    records = score_records(rows, {"m": report["scores"]})
    assert len(records) == len(TOY) and all(len(r["scores"]["m"]) == len(r["candidates"]) for r in records)


def test_index_ranks_with_prior_and_round_trips(tmp_path):
    index = ExpansionIndex(LEXICON, ["רבי יוסי", "ראש חודש", "רבי יהודה"], torch.eye(3))
    assert index.rank('ור"י', torch.tensor([1.0, 0, 0]))[0][0] == "רבי יוסי"
    assert index.rank('ור"י', torch.tensor([1.0, 0, 0]), prior_weight=1.0)[0][0] == "רבי יהודה"
    index.save(str(tmp_path / "idx"))
    again = ExpansionIndex.load(str(tmp_path / "idx"))
    assert again.rank('ור"י', torch.tensor([0, 0, 1.0]))[0][0] == "רבי יהודה"


def test_decide_abstains_on_weak_or_close_scores():
    ranked = [("a", 0.9, 1), ("b", 0.89, 1)]
    assert decide(ranked, 0.5, 0.05) is None and decide(ranked, 0.5, 0.0) == "a"
    assert decide([("a", 0.3, 1)], 0.5, 0.0) is None and decide([], 0.0, 0.0) is None


def test_stem_key_is_a_dedup_key():
    assert stem_key("ורבי יוסי") == stem_key("רבי יוסי")


def test_any_spelling_of_the_target_counts_as_correct():
    rows = [row(target="רבי יוסי", candidates=("רבי יוסי", "ורבי יוסי", "רבי יהודה"))]
    assert outcomes(rows, [[0.1, 0.9, 0.2]], 0.0)[0]["rank"] == 0


@pytest.mark.parametrize("architecture", ["siamese", "cross"])
def test_trainer_checkpoint_resumes(tokenizer, tmp_path, architecture):
    """Spot evictions depend on this: a checkpoint written mid-run must load back into a fresh model and continue."""
    from transformers import TrainingArguments
    from roshei_tevot.steps.training import ExpansionTrainer

    def make():
        model = SiameseExpander(tiny_encoder(tokenizer)) if architecture == "siamese" else CrossExpander(tiny_encoder(tokenizer))
        collator = SiameseCollator(tokenizer, 64) if architecture == "siamese" else CrossCollator(tokenizer, 64)
        args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2, max_steps=4, save_strategy="steps", save_steps=2,
                                 report_to="none", remove_unused_columns=False, use_cpu=True, disable_tqdm=True, logging_steps=1)
        return ExpansionTrainer(model=model, args=args, train_dataset=ResampledDataset(TOY * 4, 8), data_collator=collator, processing_class=tokenizer)

    first = make()
    first.train()
    resumed = make()
    resumed.args.max_steps = 6
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-4"))
    assert resumed.state.global_step == 6   # loading the checkpoint raises on any missing or mismatched weight


def test_sense_share_bands():
    base = {"candidates": ["a", "b", "c"], "units": ["sense:0", "sense:1", "sense:2"], "freqs": [90, 9, 0]}
    assert sense_share_band({**base, "target": "a", "target_unit": "sense:0"}) == "majority"
    assert sense_share_band({**base, "target": "b", "target_unit": "sense:1"}) == "rare"
    assert sense_share_band({**base, "target": "c", "target_unit": "sense:2"}) == "unseen_in_train"
    assert sense_share_band({**base, "target": None, "target_unit": None}) == "unanswerable"


def test_fold_split_holds_out_the_rows_training_skips(tmp_path, monkeypatch):
    import json
    from roshei_tevot.steps import data
    rows = [{"id": f"r{i}", "source": "swapped" if i % 7 == 0 else "gold", "base_expansion": "רבי יוחנן", "key": 'ר"י', "before": "a", "after": "b",
             "title": "T", "category": "C", "vid": f"v{i % 11}", "path": [i % 3, 0]} for i in range(200)]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    monkeypatch.setattr(data, "dataset_file", lambda repo, name: str(tmp_path / name))
    names = {"titles": {}, "categories": {}}
    trained = {r["id"] for r in data.load_split("train", "x", hebrew_names=names, holdout_fold=2, n_folds=5)}
    held = {r["id"] for r in data.load_split("train_fold:2/5", "x", hebrew_names=names)}
    assert held and not held & trained
    assert all(r["source"] != "swapped" for r in data.load_split("train_fold:2/5", "x", hebrew_names=names))
    real = {r["id"] for r in rows if r["source"] != "swapped"}
    assert held | (trained & real) == real


def test_a_one_letter_numeral_with_a_geresh_has_its_number_with_or_without_a_prefix():
    assert geresh_number_reading("ג'") == "שלשה" and geresh_number_reading("מ'") == "ארבעים" and geresh_number_reading("ק'") == "מאה"
    assert geresh_number_reading('ג"ב') is None and geresh_number_reading("ג") is None
    lexicon = Lexicon(by_surface={}, by_bare={})
    assert "שלשה" in lexicon.candidates("בג'") and "שלשה" in lexicon.candidates("ג'")
    assert "ארבעה" in lexicon.candidates("מד'")


def test_a_completion_vocab_replaces_the_feature_vocab_for_completions_only():
    lexicon = Lexicon(by_surface={}, by_bare={}, vocab={"כתחילה": 50}, completion_vocab={"כתחילה": 50, "כתחלה": 40, "כתחילת": 9})
    assert list(lexicon.completions("כתחי")) == ["כתחילה", "כתחילת"] and lexicon.vocab == {"כתחילה": 50}
    assert {"כתחלה", "כתחילת"} <= set(lexicon.expansions())


def test_sk_numeral_is_a_small_paragraph_reading():
    assert sk_reading('סק"ח') == "סעיף קטן ח'" and sk_reading('סקי"ג') == 'סעיף קטן י"ג' and sk_reading("סק") is None
    assert "סעיף קטן כ\"ג" in Lexicon(by_surface={}, by_bare={}).candidates('בסקכ"ג')


def test_a_truncated_word_completes_to_the_most_frequent_words_that_start_with_it():
    lexicon = Lexicon(by_surface={}, by_bare={}, vocab={"כתחילה": 50, "כתחיל": 3, "כתיבה": 900, "כתבו": 800})
    assert list(lexicon.completions("כתחי")) == ["כתחילה", "כתחיל"]
    assert lexicon.completions("כת") == {}                     # a stem of fewer than 3 letters completes to nothing
    assert "כתחילה" in lexicon.candidates("לכתחי'") and "כתחילה" not in lexicon.candidates('לכתחי"')
