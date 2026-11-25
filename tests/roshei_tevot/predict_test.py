import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from roshei_tevot.steps.encoding import add_markers  # noqa: E402
from roshei_tevot.steps.index import ExpansionIndex, Lexicon  # noqa: E402
from roshei_tevot.steps.predict import RosheiTevot  # noqa: E402
from roshei_tevot.publish_hf import build_senses  # noqa: E402


@pytest.fixture()
def tokenizer(tmp_path):
    chars = list("אבגדהוזחטיכלמנסעפצקרשתךםןףץ") + ['"', "'", "|", ".", ":", ","]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=False)
    add_markers(tok)
    return tok


def make(tokenizer, senses=None, prior_weight=0.0):
    torch.manual_seed(0)
    model = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64), add_pooling_layer=False)
    lexicon = Lexicon(by_surface={'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 10, "רבי יהודא": 5}}, by_bare={'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 10, "רבי יהודא": 5}})
    expansions = list(lexicon.expansions())
    index = ExpansionIndex(lexicon, expansions, torch.nn.functional.normalize(torch.randn(len(expansions), 32), dim=-1))
    return RosheiTevot(model, tokenizer, {"logit_scale": 20.0, "pooling": "span"}, index, senses, prior_weight)


def test_find_detects_abbreviations_and_skips_letter_names(tokenizer):
    rt = make(tokenizer)
    _, tokens = rt.find('אמר ר"ש ומ"ם')
    surfaces = [t["surface"] for t in tokens]
    assert 'ר"ש' in surfaces
    assert 'מ"ם' not in surfaces                                  # a letter name, never an abbreviation


def test_token_offsets_point_at_the_surface(tokenizer):
    rt = make(tokenizer)
    text, tokens = rt.find('אמר ר"ש')
    for t in tokens:
        assert text[t["start"]:t["end"]] == t["surface"]


def test_scores_are_probabilities_over_the_readings_and_sorted(tokenizer):
    rt = make(tokenizer, prior_weight=0.5)
    out = rt.expand('אמר ר"ש אבגד')
    token = next(t for t in out["tokens"] if t["surface"] == 'ר"ש')
    assert token["n_readings"] == 4                        # the three lexicon readings and the citation reading `רמז ש'`
    assert sum(g["probability"] for g in token["senses"]) == pytest.approx(1.0, abs=1e-4)
    probs = [g["probability"] for g in token["senses"]]
    assert probs == sorted(probs, reverse=True)


def test_readings_of_one_sense_are_one_answer(tokenizer):
    senses = {'ר"ש': {"0": {"label": "Rabbi Yehuda", "texts": ["רבי יהודה", "רבי יהודא"], "expansions": ["רבי יהודה", "רבי יהודא"]},
                      "1": {"label": "Rabbi Yose", "texts": ["רבי יוסי"], "expansions": ["רבי יוסי"]}}}
    rt = make(tokenizer, senses)
    token = next(t for t in rt.expand('אמר ר"ש')["tokens"] if t["surface"] == 'ר"ש')
    assert len(token["senses"]) == 3                       # Rabbi Yose, Rabbi Yehuda (two spellings, one answer) and the citation reading `רמז ש'`
    yehuda = next(g for g in token["senses"] if g["sense"] == 0)
    assert yehuda["label"] == "Rabbi Yehuda" and {r["text"] for r in yehuda["readings"]} == {"רבי יהודה", "רבי יהודא"}


def test_the_frequency_prior_moves_probability_to_the_frequent_reading(tokenizer):
    flat = make(tokenizer, prior_weight=0.0).score([{"surface": 'ר"ש', "before": "א", "after": "ב"}])[0]
    prior = make(tokenizer, prior_weight=3.0).score([{"surface": 'ר"ש', "before": "א", "after": "ב"}])[0]
    share = lambda r: next(g["probability"] for g in r["senses"] if g["text"] == "רבי יוסי")       # noqa: E731  (freq 30, the most frequent)
    assert share(prior) > share(flat)


def test_a_bare_numeral_gets_no_citation_readings(tokenizer):
    rt = make(tokenizer)
    assert 'סק"ג' not in rt.candidates('קי"ב') and all(not t.startswith("קיצור") for t in rt.candidates('קי"ב'))
    assert rt.candidates("סי'") == {} or all("י'" not in t for t in rt.candidates("סי'"))      # a truncated word is not unit + numeral


def test_a_token_with_nothing_to_offer_has_no_senses(tokenizer):
    rt = make(tokenizer)
    assert rt.score([{"surface": 'בלה"בלה', "before": "א", "after": "ב"}])[0] == {"senses": [], "n_readings": 0}


def test_build_senses_collects_classes_from_train_rows():
    rows = ['{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_senses": [1, 0], "sense": 0, "sense_label": "Rabbi Yehuda", "sense_texts": ["רבי יהודה"]}',
            '{"key": "ר\\"ש", "candidates": ["רבי יוסי"], "candidate_senses": [1], "sense": null}', '{"candidates": []}']
    senses = build_senses(rows)
    assert senses['ר"ש']["0"] == {"label": "Rabbi Yehuda", "texts": ["רבי יהודה"], "expansions": ["רבי יהודה"]}
    assert senses['ר"ש']["1"]["expansions"] == ["רבי יוסי"]


def test_collect_tables_gathers_train_counts_per_key():
    from roshei_tevot.publish_hf import collect_tables
    rows = ['{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_train_counts": [30, 0]}',
            '{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_train_counts": [30, 4]}', '{"key": "א\\"ב", "candidates": ["אב"], "candidate_train_counts": [0]}']
    _, counts = collect_tables(rows)
    assert counts == {'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 4}}              # a key with no training example has no table


def test_train_count_finds_the_key_through_a_prefix_and_strips_the_prefix_from_the_reading(tokenizer):
    rt = make(tokenizer)
    rt.train_counts = {'ר"ש': {"רבי יוסי": 30}}
    assert rt.train_count('ר"ש', "רבי יוסי") == 30
    assert rt.train_count('ור"ש', "ורבי יוסי") == 30                       # the prefix ו attached to both
    assert rt.train_count('ר"ש', "רבי יהודה") == 0


def test_train_counts_switch_the_default_prior_on_and_a_reading_never_seen_in_training_loses(tokenizer):
    plain = make(tokenizer)
    assert plain.prior_weight == 0.0                                       # no counts: the model alone
    counted = make(tokenizer)
    counted.train_counts = {'ר"ש': {"רבי יוסי": 1000}}
    counted.prior_weight = 0.5
    row = [{"surface": 'ר"ש', "before": "א", "after": "ב"}]
    share = lambda r: next(g["probability"] for g in r["senses"] if g["text"] == "רבי יוסי")       # noqa: E731
    assert share(counted.score(row)[0]) > share(plain.score(row)[0])


# ---- per-book tables -------------------------------------------------------------------------------------------------------------

from roshei_tevot.steps.book_tables import BookTables, same_reading  # noqa: E402


def test_same_reading_is_strict_about_words_and_lenient_about_prefixes():
    assert same_reading('בתוס\'', "ובתוספות", "תוספות") is True           # the token's own prefix and a prefix letter are not a different reading
    assert same_reading('ב"ש', "בית שין", "בית שני") is False             # one letter apart is a different reading
    assert same_reading('ר"ש', "אמר רבי", "אמר רב") is False


def test_a_books_table_adds_its_readings_as_candidates_and_boosts_them(tokenizer):
    rt = make(tokenizer)
    tables = BookTables.single("Some Book", {'ר"ש': ["רבי שמעון"]}, boost=100.0)
    row = {"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}
    plain = rt.score([row], book_tables=tables)[0]
    booked = rt.score([{**row, "book": "Some Book"}], book_tables=tables)[0]
    other = rt.score([{**row, "book": "Other Book"}], book_tables=tables)[0]
    assert booked["n_readings"] == plain["n_readings"] + 1 == other["n_readings"] + 1      # the table's reading is offered only for its book
    assert booked["senses"][0]["text"] == "רבי שמעון"
    assert booked["senses"][0]["probability"] > 0.99


def test_expand_takes_a_book_and_nothing_changes_without_a_table(tokenizer):
    rt = make(tokenizer)
    rt.book_tables = BookTables.single("Some Book", {'ר"ש': ["רבי שמעון"]}, boost=100.0)
    with_book = next(t for t in rt.expand('אמר ר"ש אבגד', book="Some Book")["tokens"] if t["surface"] == 'ר"ש')
    without = next(t for t in rt.expand('אמר ר"ש אבגד')["tokens"] if t["surface"] == 'ר"ש')
    assert with_book["senses"][0]["text"] == "רבי שמעון"
    assert without["n_readings"] == 4


def test_a_family_table_serves_every_member_and_layers_under_a_volumes_own():
    family = {"title": "family:F", "family_members": ["F on A", "F on B"], "table": {'ר"ש': ["רבי שמעון"], 'ע"ש': ["על שם"]}, "table_boost": 4.0, "table_inject": True}
    own = {"title": "F on B", "table": {'ע"ש': ["עין שם"]}, "table_boost": 2.0, "table_inject": True}
    tables = BookTables([family, own])
    assert tables.knows("F on A") and tables.knows("F on B") and not tables.knows("G")
    assert tables.prior("F on A") is family
    layered = tables.prior("F on B")
    assert layered["table"]['ע"ש'] == ["עין שם", "על שם"] and layered["table"]['ר"ש'] == ["רבי שמעון"]      # its own reading first
    assert layered["table_boost"] == 4.0


def test_book_tables_load_from_a_file(tmp_path):
    (tmp_path / "book_tables.json").write_text('[{"title": "Some Book", "table": {"ר\\"ש": ["רבי שמעון"]}, "table_boost": 4.0, "table_inject": true}]', encoding="utf-8")
    tables = BookTables.load(tmp_path / "book_tables.json", tmp_path / "missing.json")
    assert tables.knows("Some Book")
    assert tables.extra("Some Book", 'ר"ש', ["רבי שמעון", "רבי יוסי"]) == [4.0, 0.0]


def test_sense_additions_join_existing_classes_and_make_new_ones_and_are_idempotent():
    from roshei_tevot.publish_hf import merge_sense_additions

    senses = {'ב"י': {"0": {"label": "x", "texts": ["בית יוסף"], "expansions": ["בית יוסף"]}}}
    additions = {'ב"י': {"0": {"label": "", "expansions": ["בית יוסף", "בית יוסף הקדוש"]}, "1": {"label": "", "expansions": ["בית ישראל", "בית  ישראל"]}},
                 'ד"ס': {"0": {"label": "", "expansions": ["דף ס", "דף ס'"]}}}
    once = merge_sense_additions(senses, additions)
    assert once['ב"י']["0"]["expansions"] == ["בית יוסף", "בית יוסף הקדוש"] and once['ב"י']["0"]["label"] == "x"
    assert once['ב"י']["1"]["expansions"] == ["בית  ישראל", "בית ישראל"] and once['ד"ס']["0"]["expansions"] == ["דף ס", "דף ס'"]
    import copy

    assert merge_sense_additions(copy.deepcopy(once), additions) == once


def test_merged_spelling_variants_are_one_answer(tokenizer):
    senses = {'ר"ש': {"0": {"label": "", "texts": [], "expansions": ["רבי יהודה", "רבי יהודא"]}}}
    rt = make(tokenizer, senses=senses)
    out = rt.score([{"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}])[0]
    top = out["senses"][0] if out["senses"][0]["sense"] is not None else next(g for g in out["senses"] if g["sense"] is not None)
    assert {r["text"] for r in top["readings"]} == {"רבי יהודה", "רבי יהודא"}


def test_the_tokenizer_is_read_from_tokenizer_json_so_its_pre_tokenizer_is_kept(tmp_path):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    from roshei_tevot.steps.encoding import load_tokenizer

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, 'ר"ש': 5, "אמר": 6}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[א-ת]+(?:[\"'][א-ת]+)?"), behavior="removed", invert=True)      # keeps `ר"ש` whole, like BEREL's
    tk.save(str(tmp_path / "tokenizer.json"))
    tok = load_tokenizer(str(tmp_path))
    assert tok.tokenize('אמר ר"ש') == ["אמר", 'ר"ש']                  # a generic BertTokenizer built from the vocabulary would split the abbreviation
    assert "<abbr>" in tok.get_vocab() and "</abbr>" in tok.get_vocab()


def test_a_context_scored_again_is_not_encoded_again(tokenizer):
    rt = make(tokenizer)
    calls = []
    original = rt._encode_batch
    rt._encode_batch = lambda rows: (calls.append(len(rows)), original(rows))[1]
    row = {"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}
    first = rt.score([row, {**row, "before": "אמרו"}])
    again = rt.score([row, {**row, "book": "Some Book"}])
    assert calls == [2]                                              # both contexts encoded once, the repeats came from the cache
    assert first[0]["senses"][0]["text"] == again[0]["senses"][0]["text"]
