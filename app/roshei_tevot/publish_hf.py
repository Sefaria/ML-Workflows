"""Assemble a self-contained release of a roshei tevot model and (optionally) upload it to Hugging Face. Run locally: the Prefect pods have no HF token.

    cd app
    python -m roshei_tevot.publish_hf --run rt-numbers-v5b-siamese-2026-11-23 --index rt-numbers-v5b-2026-11-23 \\
        --dataset gs://sefaria-ml-models/roshei-tevot/data/berel-roshei-tevot-numbers-v5b --card /path/to/model_card.md \\
        --out /tmp/rt_release                       # build + check only
    python -m roshei_tevot.publish_hf ... --upload Sefaria/BeRTevot --message "..."     # also upload (uses your `hf auth login`)

Needs `gcloud` logged in (the model, the index and the dataset's train.jsonl are read from gs://sefaria-ml-models/roshei-tevot/) and, to upload, `huggingface_hub`.
The release holds, so that the model, its lexicon and the code that makes candidates can never be paired wrongly:
    <model files>                    config.json, model.safetensors, tokenizer, roshei_tevot_config.json   (runs/<run>/final)
    index/lexicon.json, embeddings.npy   the lexicon and one embedding per reading                          (index/<index>)
    book_tables.json                 per-book tables (--book-tables; optional)                                   (experiments/book_prior/export_book_tables.py in Sefaria/translation-engine)
    sense_additions.json (--sense-additions) is merged into senses.json: readings added after the dataset join their spelling variants' classes
    senses.json, train_counts.json   sense classes and the frequency prior's counts, from the dataset's train rows   (collect_tables)
    roshei_tevot/                    the inference code: predict.py, index.py, encoding.py, book_tables.py, nonabbrev.py, citations.py, vendor/
                                     (copied from the pinned release, steps/release.py REVISION, or from --code: the code is maintained in the Hugging Face repo, not here)
    README.md                        the model card (--card)
Use it with `sys.path.insert(0, folder)`; `from roshei_tevot.predict import RosheiTevot; RosheiTevot.from_pretrained(folder)`.
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

BUCKET = "gs://sefaria-ml-models/roshei-tevot"


def build_senses(lines) -> dict:
    return collect_tables(lines)[0]


def collect_tables(lines) -> tuple[dict, dict]:
    """Stream the training rows once and collect (a) the lexicon's sense classes: key -> sense index -> {label, texts, expansions},
    (b) the frequency prior's counts: key -> reading -> number of training examples it labels.
    A row carries `candidates` + `candidate_senses` (a sense index per candidate) + `candidate_train_counts` (built from train only, the same for every row of a key)
    and, for its label, `sense`, `sense_label` (English gloss) and `sense_texts`."""
    senses = defaultdict(lambda: defaultdict(lambda: {"label": "", "texts": set(), "expansions": set()}))
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for line in lines:
        row = json.loads(line)
        key = row.get("key")
        if not key:
            continue
        for exp, n in zip(row.get("candidates") or [], row.get("candidate_train_counts") or []):
            if n and n > counts[key].get(exp, 0):
                counts[key][exp] = n
        for exp, s in zip(row.get("candidates") or [], row.get("candidate_senses") or []):
            if s is not None:
                senses[key][s]["expansions"].add(exp)
        s = row.get("sense")
        if s is not None:
            entry = senses[key][s]
            entry["label"] = entry["label"] or row.get("sense_label") or ""
            entry["texts"].update(row.get("sense_texts") or [])
    return ({k: {str(i): {"label": e["label"], "texts": sorted(e["texts"]), "expansions": sorted(e["expansions"])} for i, e in v.items()} for k, v in senses.items()},
            {k: v for k, v in counts.items() if v})


def gcloud(*args: str) -> None:
    subprocess.run(["gcloud", "storage", *args], check=True)


def copy_code(out: Path, source: Path = None) -> None:
    """(Re)write the folder's `roshei_tevot/` package from `source` (a release folder holding `roshei_tevot/`), by default the pinned release's code
    (steps/release.py). The inference code lives in the Hugging Face repo; this repo keeps only the training code."""
    if source is None:
        from roshei_tevot.steps.release import snapshot

        source = snapshot(code_only=True)
    if (Path(source) / "roshei_tevot").resolve() == (out / "roshei_tevot").resolve():
        return
    code = out / "roshei_tevot"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(Path(source) / "roshei_tevot", code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def merge_sense_additions(senses: dict, additions: dict) -> dict:
    """Add readings to sense classes: `additions` is key -> sense index -> {"label", "expansions"}; an existing index gets the readings (set union, so a re-run changes nothing),
    a new index makes a new class. This is how readings that came after the dataset (lexicon additions, per-book table readings) join the class of their spelling variants."""
    for key, classes in additions.items():
        table = senses.setdefault(key, {})
        for idx, add in classes.items():
            entry = table.setdefault(str(idx), {"label": add.get("label", ""), "texts": [], "expansions": []})
            entry["label"] = entry.get("label") or add.get("label", "")
            entry["expansions"] = sorted(set(entry["expansions"]) | set(add["expansions"]))
    return senses


def apply_sense_additions(folder: Path, path: Path) -> None:
    senses_file = folder / "senses.json"
    senses = json.loads(senses_file.read_text(encoding="utf-8"))
    senses_file.write_text(json.dumps(merge_sense_additions(senses, json.loads(Path(path).read_text(encoding="utf-8"))), ensure_ascii=False), encoding="utf-8")


def assemble(run: str, index: str, dataset: str, card: Path, out: Path, book_tables: Path = None, sense_additions: Path = None, code: Path = None) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gcloud("cp", "-r", f"{BUCKET}/runs/{run}/final/*", str(out))
    (out / "_SUCCESS").unlink(missing_ok=True)
    (out / "index").mkdir()
    gcloud("cp", f"{BUCKET}/index/{index}/embeddings.npy", f"{BUCKET}/index/{index}/lexicon.json", str(out / "index"))
    print("collecting sense classes and train counts from the dataset's train rows ...")
    cat = subprocess.Popen(["gcloud", "storage", "cat", f"{dataset}/train.jsonl"], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    senses, counts = collect_tables(cat.stdout)
    if cat.wait():
        raise RuntimeError("could not read train.jsonl from the dataset")
    (out / "senses.json").write_text(json.dumps(senses, ensure_ascii=False), encoding="utf-8")
    (out / "train_counts.json").write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")
    if sense_additions:
        apply_sense_additions(out, sense_additions)
    copy_code(out, code)
    if book_tables:
        shutil.copyfile(book_tables, out / "book_tables.json")
    shutil.copyfile(card, out / "README.md")
    return out


def verify(folder: Path) -> None:
    """Load the release as a user would, from a clean import path, and expand a sentence."""
    script = f'''
import sys
sys.path.insert(0, {str(folder)!r})
from roshei_tevot.predict import RosheiTevot          # the copy in the release (this runs isolated, with only the folder on the path)
rt = RosheiTevot.from_pretrained({str(folder)!r})
result = rt.expand('אמר ר"ש בן לקיש בפ"ב דשבת מ"ט, ובסק"ג כתב הרמ"א וע"ל סי\\' קכ"ה.')
assert result["tokens"], "no abbreviation found in the check sentence"
for t in result["tokens"]:
    if t["senses"]:
        total = sum(g["probability"] for g in t["senses"])
        assert abs(total - 1) < 1e-3, (t["surface"], total)
    print(" ", t["surface"], "->", t["senses"][0]["text"] if t["senses"] else "(no reading offered)")
'''
    subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True)      # -B: no __pycache__ in the release


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run name under gs://sefaria-ml-models/roshei-tevot/runs/ (its final/ is the model)")
    p.add_argument("--index", help="index name under .../index/ (embeddings.npy + lexicon.json built from that model)")
    p.add_argument("--dataset", help="gs:// folder of the dataset the model was trained on (its train.jsonl gives the sense classes)")
    p.add_argument("--card", type=Path, help="the model card, copied as README.md")
    p.add_argument("--out", type=Path, help="folder to assemble the release in (replaced)")
    p.add_argument("--upload", metavar="REPO", help="after checking, upload the folder to this Hugging Face model repo")
    p.add_argument("--message", default="", help="commit message for the upload")
    p.add_argument("--book-tables", type=Path, help="book_tables.json to ship in the release (per-book tables, see steps/book_tables.py)")
    p.add_argument("--sense-additions", type=Path, help="sense_additions.json: readings to add to sense classes (merge_sense_additions), applied to senses.json")
    p.add_argument("--code", type=Path, metavar="FOLDER", help="a folder holding the roshei_tevot/ package to ship (default: the pinned release's, steps/release.py)")
    p.add_argument("--refresh", type=Path, metavar="FOLDER", help="only rewrite the code (and --book-tables) of an existing release folder; needs no gcloud, uploads nothing")
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args()
    if a.refresh:
        copy_code(a.refresh, a.code)
        if a.book_tables:
            shutil.copyfile(a.book_tables, a.refresh / "book_tables.json")
        if a.sense_additions:
            apply_sense_additions(a.refresh, a.sense_additions)
        print("refreshed", a.refresh)
        return
    if not (a.run and a.index and a.dataset and a.card and a.out):
        p.error("--run, --index, --dataset, --card and --out are required (unless --refresh)")
    out = assemble(a.run, a.index, a.dataset, a.card, a.out, a.book_tables, a.sense_additions, a.code)
    if not a.no_verify:
        verify(out)
    print("release folder:", out)
    if a.upload:
        from huggingface_hub import HfApi

        if not a.message:
            raise SystemExit("--message is required with --upload")
        info = HfApi().upload_folder(folder_path=str(out), repo_id=a.upload, repo_type="model", commit_message=a.message, ignore_patterns=["__pycache__/**", "*.pyc"])
        print("uploaded:", info)


if __name__ == "__main__":
    main()
