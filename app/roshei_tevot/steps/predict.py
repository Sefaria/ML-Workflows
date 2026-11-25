"""Run a trained roshei tevot model on text: find the abbreviations, offer each one's readings, rank them in context, group them by sense.

    from roshei_tevot.steps.predict import RosheiTevot
    rt = RosheiTevot.from_pretrained("Sefaria/BeRTevot")        # or a local folder with the same layout
    for token in rt.expand(text)["tokens"]:
        print(token["surface"], token["senses"][0]["text"], token["senses"][0]["probability"])

The model only RANKS the readings it is given, so the folder holds more than weights (what `publish_hf.py` assembles):
    config.json, model.safetensors, tokenizer files, roshei_tevot_config.json    the siamese model (`logit_scale`, `pooling`)
    index/lexicon.json, index/embeddings.npy                                      the lexicon (which readings a token can have, with library frequencies) and one embedding per reading
    senses.json                                                                   key -> sense index -> {label, texts, expansions}: readings of one sense (spelling variants) are one answer
    train_counts.json                                                             key -> reading -> number of training examples it labels (the frequency prior; optional)
    book_tables.json                                                              per-book tables: the readings a book uses for its own abbreviations (optional, see book_tables.py)

What happens to a text, in order (each step is something the model does not do for itself):
  1. `find`: detect tokens that look like abbreviations (prefix letters allowed), clean quote marks, drop letter and divine names written with gershayim (nonabbrev.py).
  2. candidates: the lexicon's readings of the token (as written or behind a prefix, letters must fit), plus the number for a numeral (also behind a prefix, one-letter
     geresh numerals too), `סעיף קטן X` for `סק"X`, the library's most frequent completions of a truncated word (לכתחי'), and citation readings (`סקי"א`) except for a bare
     numeral or a token ending in a geresh (there they would win at p~1 with `קיצור` / `סימן י'`).
  3. query: the token wrapped in the `<abbr>` markers, 200 words either side (`CONTEXT_WORDS`), no title / category (empty `| `); the model pools over the marked span.
  4. score: softmax over `logit_scale * cosine + prior_weight * log(1 + count)`, `count` = how many TRAIN-set examples of the key the reading labels (`train_counts.json`), as in the
     evaluation. A reading the training set never saw has count 0 and is therefore pushed down by up to `prior_weight * log(1 + the other readings' counts)`: that is the price of the prior.
     With a `book` that has a table (book_tables.py) its readings of the token are added as candidates and boosted (`score(rows with "book")`, `expand(text, book=...)`).
  5. senses: probabilities of readings of one sense class are summed and the classes ranked.
"""
import json
from pathlib import Path
from typing import Optional

import torch

from .book_tables import FILE as BOOK_TABLES_FILE, BookTables
from .citations import expand as citation_readings
from .encoding import collate_candidates, collate_queries, encode_candidate, encode_query, load_tokenizer
from .index import ExpansionIndex, number_reading, prior
from .nonabbrev import is_non_abbreviation
from .vendor.detect import detect, parses
from .vendor.hebrew import clean, numeral_value

CONTEXT_WORDS = 200
MAX_LENGTH = 512
DEFAULT_PRIOR_WEIGHT = 0.5      # with train counts. On the evaluation (v5b) top-1 is 94.3 / 95.2 / 95.7 / 95.8 / 95.7 at weight 0 / 0.25 / 0.5 / 1 / 2 (val), but from 1.0 up the minority readings
                                # and rare keys lose: val rare-key accuracy 79 / 79 / 79 / 70 / 55, so 0.5 is the knee. The model alone (0) is the right choice with no counts.
QUERY_BATCH = 16                # contexts encoded per forward pass
QUERY_CACHE_MAX = 50000         # cached query vectors (768 floats each) before the cache is emptied
CONFIG_FILE = "roshei_tevot_config.json"
COUNTS_FILE = "train_counts.json"


class RosheiTevot:
    def __init__(self, model, tokenizer, config: dict, index: ExpansionIndex, senses: Optional[dict] = None,
                 prior_weight: Optional[float] = None, device: str = "cpu", train_counts: Optional[dict] = None, book_tables: Optional[BookTables] = None):
        self.model, self.tokenizer, self.index, self.senses = model.to(device).eval(), tokenizer, index, senses or {}
        self.pooling = config.get("pooling", "span")
        self.scale = float(config["logit_scale"])
        self.train_counts = train_counts or {}
        self.book_tables = book_tables or BookTables()           # per-book tables (book_tables.py), used for a row that names its `book`
        self.prior_weight = prior_weight if prior_weight is not None else (DEFAULT_PRIOR_WEIGHT if self.train_counts else 0.0)       # no counts: the model alone
        self.device = device
        self._embeddings: dict[str, torch.Tensor] = {}           # readings the index lacks (citation readings), embedded on demand
        self._sense_of: dict[str, dict[str, int]] = {}
        self._query_cache: dict[tuple, torch.Tensor] = {}        # (before, surface, after) -> query vector

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu", prior_weight: Optional[float] = None, threads: Optional[int] = None) -> "RosheiTevot":
        """`path`: a folder laid out as in the module docstring, or a Hugging Face repo id (downloaded with `huggingface_hub.snapshot_download`, needs a login for a private repo)."""
        from transformers import AutoModel

        if threads:
            torch.set_num_threads(threads)
        folder = Path(path)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(path))
        config = json.loads((folder / CONFIG_FILE).read_text())
        if config.get("architecture", "siamese") != "siamese":
            raise ValueError("Only a siamese model can be run from an index of expansion embeddings.")
        model = AutoModel.from_pretrained(str(folder), add_pooling_layer=False)
        tokenizer = load_tokenizer(str(folder))               # from tokenizer.json: transformers 5's AutoTokenizer would ignore its pre-tokenizer (see encoding.load_tokenizer)
        index = ExpansionIndex.load(str(folder / "index"))
        senses_file = folder / "senses.json"
        senses = json.loads(senses_file.read_text()) if senses_file.exists() else {}
        counts_file = folder / COUNTS_FILE
        counts = json.loads(counts_file.read_text()) if counts_file.exists() else {}
        return cls(model, tokenizer, config, index, senses, prior_weight, device, counts, BookTables.load(folder / BOOK_TABLES_FILE))

    def train_count(self, surface: str, reading: str) -> int:
        """How many training examples of this token's key the reading labels (the key may be the token itself or its prefix-stripped form; a prefixed reading counts as its bare one).
        Training counts a SENSE through one spelling, so a spelling variant of a counted reading takes the count of its sense class."""
        for bare in [surface] + [b for _, b in parses(surface)]:
            table = self.train_counts.get(bare)
            if table:
                forms = [reading] + [reading[len(p):] for p, b in parses(surface) if b == bare and reading.startswith(p)]
                for form in forms:
                    if form in table:
                        return table[form]
                for form in forms:
                    idx = self._expansion_to_sense(bare).get(form)
                    if idx is not None:
                        entry = self.senses.get(bare, {}).get(str(idx), {})
                        return max((table.get(t, 0) for t in entry.get("expansions", []) + entry.get("texts", [])), default=0)
        return 0

    # ---- senses -----------------------------------------------------------------------------------------------------------------

    def _expansion_to_sense(self, key: str) -> dict[str, int]:
        if key not in self._sense_of:
            table: dict[str, int] = {}
            for idx, entry in self.senses.get(key, {}).items():
                for text in entry["expansions"] + entry["texts"]:
                    table.setdefault(text, int(idx))
            self._sense_of[key] = table
        return self._sense_of[key]

    def sense_for(self, surface: str, expansion: str):
        """(key, sense index) of the first reading key of this token whose sense table lists the expansion, else (None, None)."""
        for key in [surface] + [bare for _, bare in parses(surface)]:
            idx = self._expansion_to_sense(key).get(expansion)
            if idx is not None:
                return key, idx
        return None, None

    def _describe(self, surface: str, probs: dict[str, float], freqs: dict[str, int]) -> list[dict]:
        """Group scored readings into sense classes, ranked by summed probability."""
        groups: dict[tuple, dict] = {}
        for text, p in probs.items():
            key, idx = self.sense_for(surface, text)
            gid = (key, idx) if idx is not None else ("_single", text)
            g = groups.setdefault(gid, {"key": key, "sense": idx, "label": "", "readings": [], "probability": 0.0, "freq": 0})
            g["probability"] += p
            g["freq"] += freqs[text]
            g["readings"].append({"text": text, "probability": p, "freq": freqs[text]})
        for g in groups.values():
            if g["sense"] is not None:
                g["label"] = self.senses.get(g["key"], {}).get(str(g["sense"]), {}).get("label", "")
            elif len(g["readings"]) == 1 and g["readings"][0]["text"] == number_reading(surface):
                g["label"] = f"the number {numeral_value(clean(surface))}"      # the numeral read as itself, not as an abbreviation
                g["kind"] = "number"
            g["readings"].sort(key=lambda r: -r["probability"])
            g["text"] = g["readings"][0]["text"]
        return sorted(groups.values(), key=lambda g: -g["probability"])

    # ---- encoding ---------------------------------------------------------------------------------------------------------------

    def _encode_queries(self, rows: list[dict]) -> torch.Tensor:
        """Query vectors of the rows. A row seen before (the same text scored again for another book or prior weight, as an evaluation does) is not encoded again;
        the rest are encoded QUERY_BATCH at a time."""
        keys = [(r["before"], r["surface"], r["after"]) for r in rows]
        missing = list(dict.fromkeys(i for i, k in enumerate(keys) if k not in self._query_cache))
        for start in range(0, len(missing), QUERY_BATCH):
            chunk = missing[start:start + QUERY_BATCH]
            for i, vector in zip(chunk, self._encode_batch([rows[i] for i in chunk])):
                self._query_cache[keys[i]] = vector
        out = torch.stack([self._query_cache[k] for k in keys]) if keys else torch.zeros(0, 1)
        if len(self._query_cache) > QUERY_CACHE_MAX:
            self._query_cache.clear()
        return out

    @torch.inference_mode()
    def _encode_batch(self, rows: list[dict]) -> torch.Tensor:
        encodings = [encode_query(self.tokenizer, r["before"], r["surface"], r["after"], "", "", max_length=MAX_LENGTH, context_words=CONTEXT_WORDS) for r in rows]
        batch = {k: v.to(self.device) for k, v in collate_queries(self.tokenizer, encodings).items()}
        hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], token_type_ids=batch["token_type_ids"]).last_hidden_state
        mask = (batch["span_mask"] if self.pooling == "span" else batch["attention_mask"]).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(pooled.float(), dim=-1).cpu()

    @torch.inference_mode()
    def _expansion_vectors(self, texts: list[str]) -> torch.Tensor:
        """Embeddings of the readings: from the index where it has them, else (citation readings) computed now."""
        missing = [t for t in dict.fromkeys(texts) if t not in self.index.position and t not in self._embeddings]
        for i in range(0, len(missing), 64):
            chunk = missing[i:i + 64]
            batch = {k: v.to(self.device) for k, v in collate_candidates(self.tokenizer, [encode_candidate(self.tokenizer, t) for t in chunk]).items()}
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = torch.nn.functional.normalize(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float(), dim=-1).cpu()
            for t, v in zip(chunk, pooled):
                self._embeddings[t] = v
        return torch.stack([self.index.embeddings[self.index.position[t]] if t in self.index.position else self._embeddings[t] for t in texts])

    # ---- one token / a text -----------------------------------------------------------------------------------------------------

    def candidates(self, surface: str) -> dict[str, int]:
        """{reading: frequency}: the lexicon's candidates plus citation readings (not for a bare numeral nor a token ending in a geresh)."""
        pattern = {} if (numeral_value(clean(surface)) is not None or surface.endswith("'")) else citation_readings(surface)
        return {**pattern, **self.index.lexicon.candidates(surface)}

    def score(self, rows: list[dict], prior_weight: Optional[float] = None, book_tables: Optional[BookTables] = None) -> list[dict]:
        """rows: [{surface, before, after, book?}] -> per row {senses: [sense groups, best first], n_readings} (no senses when the lexicon offers nothing for the token).
        A row with a `book` that has a table (`self.book_tables`, or `book_tables` given here) also gets the book's readings of the token as candidates and their boost."""
        w = self.prior_weight if prior_weight is None else prior_weight
        tables = self.book_tables if book_tables is None else book_tables
        results: list[dict] = [{"senses": [], "n_readings": 0} for _ in rows]
        live = []
        for i, r in enumerate(rows):
            found = self.candidates(r["surface"])
            if tables and r.get("book"):
                found = tables.inject(r["book"], r["surface"], found)
            if found:
                live.append((i, found))
        if not live:
            return results
        queries = self._encode_queries([rows[i] for i, _ in live])
        for (i, found), q in zip(live, queries):
            texts = list(found)
            counts = [self.train_count(rows[i]["surface"], t) for t in texts] if self.train_counts else [found[t] for t in texts]      # without the table: library frequencies (they do not help, see the model card)
            logits = self.scale * (self._expansion_vectors(texts) @ q) + w * torch.tensor([prior(c) for c in counts])
            if tables and rows[i].get("book"):
                logits = logits + torch.tensor(tables.extra(rows[i]["book"], rows[i]["surface"], texts))
            probs = torch.softmax(logits, dim=0).tolist()
            results[i] = {"senses": self._describe(rows[i]["surface"], dict(zip(texts, probs)), found), "n_readings": len(texts)}
        return results

    def find(self, text: str) -> tuple[str, list[dict]]:
        """Clean `text` line by line and detect abbreviation tokens. Returns (cleaned text, tokens with `start` / `end` offsets in it)."""
        lines = [clean(line) for line in text.replace("\r", "").split("\n")]
        tokens, offset = [], 0
        for line in lines:
            for d in detect(line):
                if is_non_abbreviation(d["surface"]):
                    continue                       # letter names / divine names with gershayim are never abbreviations
                d["start"] += offset
                d["end"] = d["start"] + len(d["surface"])
                tokens.append(d)
            offset += len(line) + 1
        return "\n".join(lines), tokens

    def expand(self, text: str, prior_weight: Optional[float] = None, book: Optional[str] = None) -> dict:
        """{text (cleaned), tokens: [{surface, start, end, senses, n_readings, ...}]}; `senses[0]` is the answer (`senses[0]["text"]` its most likely spelling).
        `book`: the English index title of the text's book, to use its table when it has one (see book_tables.py)."""
        cleaned, tokens = self.find(text)
        rows = [{"surface": t["surface"], "before": cleaned[:t["start"]], "after": cleaned[t["end"]:], "book": book} for t in tokens]
        for t, res in zip(tokens, self.score(rows, prior_weight)):
            t.update(res)
        return {"text": cleaned, "tokens": tokens}
