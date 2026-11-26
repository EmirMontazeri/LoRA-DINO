"""LoveDA test-set scores for every submitted run, read and cross-checked.

Reads the saved Codabench submission pages (runs/submissions/codabench/*.mhtml) and the
server's per-submission result files (runs/submissions/<run>/scoring_result.zip), checks
them against each other and against the runs, and writes the one file every table reads:
runs/p2_test_scores.json.  Nothing is written unless every check passes.

A saved .mhtml page is a MIME archive (the page plus its styles and images); Python's
email module unpacks it, and the submission table is read row by row from the HTML.
The column order is taken from the table's own header, not assumed: tables whose
header starts with "ID #" are submission tables and must have the expected columns;
other tables (such as the download panel of an open submission) are ignored.

Checks
  1. Pages: a submission seen on several saved pages, or twice on one page (the page
     repeats recent submissions in a side panel), must have the same file name, date,
     status and score everywhere; one page must contain every submission seen on any.
  2. Completeness: the submissions are exactly the run folders in runs/submissions/
     (one zip name per folder, each submitted once), all "Finished"; each folder holds
     the zip that was uploaded, and runs/<run>/results.json exists.
  3. Predictions: each folder's submission.json (written by predict_loveda.py) names its
     run, the run's commit and its final Val mIoU, from last.pt, with 1796 files.
  4. Server result files: each scoring_result.zip has exitCode 0, its mIoU equals the
     page score of its own submission (to the page's 6 decimals), its class IoUs average
     to its mIoU, and no two folders hold the same file.  A file that matches another
     submission's score is reported with that submission's name (a misplaced download).
  5. Provenance: every submission ID falls in exactly one batch of the LoveDA test-set
     table in PROVENANCE.md.

Scores are stored in percent, at the full precision of the server's result files.

    uv run python scripts/read_test_scores.py
"""
import argparse
import email
import hashlib
import html
import json
import re
import zipfile
from email import policy
from pathlib import Path

from lora_dino.data import CLASSES

HEADER = ["ID #", "File name", "Date", "Status", "Score"]
SUFFIX = "_Result.zip"
TEST_FILES = 1796
TOL_PAGE = 5e-7        # the page shows scores to 6 decimals
TOL_MEAN = 1e-6        # class IoUs vs mIoU inside one result file


def cells(tr):
    return [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
            for c in re.findall(r"<t[dh]\b.*?</t[dh]>", tr, flags=re.S)]


def read_page(path):
    """Submission rows of one saved page as {id: (file, date, status, score)}, plus count."""
    msg = email.message_from_binary_file(path.open("rb"), policy=policy.default)
    docs = [p.get_content() for p in msg.walk() if p.get_content_type() == "text/html"]
    rows, n_rows, layout_ok = {}, 0, False
    for doc in docs:
        for table in re.findall(r"<table\b.*?</table>", doc, flags=re.S):
            trs = re.findall(r"<tr\b.*?</tr>", table, flags=re.S)
            head = next((cells(t) for t in trs if "<th" in t), [])
            if head[:1] != HEADER[:1]:
                continue          # other tables (e.g. the open submission's 'Files' panel)
            if head[:len(HEADER)] != HEADER:
                raise SystemExit(f"{path.name}: a submission table has header {head}, "
                                 f"expected {HEADER} -- page layout changed, stop")
            layout_ok = True
            for t in trs:
                c = cells(t)
                if "<th" in t or len(c) < len(HEADER):
                    continue
                sid, name, date, status, score = c[:len(HEADER)]
                if not (sid.isdigit() and name.endswith(SUFFIX)):
                    raise SystemExit(f"{path.name}: unexpected row {c}")
                row = (name, date, status, float(score))
                if sid in rows and rows[sid] != row:
                    raise SystemExit(f"{path.name}: submission {sid} appears twice with "
                                     f"different values: {rows[sid]} vs {row}")
                rows[sid] = row
                n_rows += 1
    return rows, n_rows, layout_ok


def provenance_batches(path):
    """{commit: [(lo, hi), ...]} from the table under the 'LoveDA test set' heading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r"^#+\s*LoveDA test set", l)), None)
    if start is None:
        raise SystemExit(f"{path}: no 'LoveDA test set' section")
    batches = {}
    for l in lines[start + 1:]:
        if l.startswith("#"):
            break
        m = re.match(r"^\|\s*([0-9a-f]{7})\s*\|(.*)\|\s*$", l)
        if not m:
            continue
        text, spans = m.group(2), []
        for lo, hi in re.findall(r"\b(\d{7})\s*-\s*(\d{7})\b", text):
            spans.append((int(lo), int(hi)))
        text = re.sub(r"\b\d{7}\s*-\s*\d{7}\b", " ", text)
        spans += [(int(s), int(s)) for s in re.findall(r"\b(\d{7})\b", text)]
        batches[m.group(1)] = spans
    if not batches:
        raise SystemExit(f"{path}: the 'LoveDA test set' section has no batch table")
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", default="runs/submissions")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--provenance", default="PROVENANCE.md")
    ap.add_argument("--out", default="runs/p2_test_scores.json")
    args = ap.parse_args()
    sub_dir, runs_dir = Path(args.submissions), Path(args.runs_dir)
    fails = []

    pages, union = [], {}
    for p in sorted((sub_dir / "codabench").glob("*.mhtml")):
        rows, n_rows, layout_ok = read_page(p)
        if not layout_ok or not rows:
            print(f"  {p.name}: no submission table (skipped)")
            continue
        for sid, row in rows.items():
            if sid in union and union[sid] != row:
                fails.append(f"submission {sid}: {union[sid]} on an earlier page, {row} on {p.name}")
            union.setdefault(sid, row)
        pages.append({"page": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                      "submissions": len(rows), "rows": n_rows, "ids": set(rows)})
        print(f"  {p.name}: {len(rows)} submissions ({n_rows} rows)")
    if not pages:
        raise SystemExit("no saved submission pages found")
    complete = [pg["page"] for pg in pages if pg["ids"] == set(union)]
    if not complete:
        fails.append("no single saved page contains every submission")

    by_run = {}
    for sid, (name, date, status, score) in union.items():
        run = name[:-len(SUFFIX)]
        if run in by_run:
            fails.append(f"{run} was submitted more than once ({by_run[run]['id']}, {sid})")
        by_run[run] = {"id": sid, "date": date, "status": status, "score": score}
        if status != "Finished":
            fails.append(f"{run}: status {status!r}")
    folders = {d.name for d in sub_dir.iterdir() if d.is_dir() and d.name != "codabench"}
    for run in sorted(folders - set(by_run)):
        fails.append(f"folder {run} has no submission on the saved pages")
    for run in sorted(set(by_run) - folders):
        fails.append(f"submission {run} has no folder in {sub_dir}")
    for run in sorted(folders & set(by_run)):
        if not (sub_dir / run / f"{run}{SUFFIX}").is_file():
            fails.append(f"{run}: the uploaded zip {run}{SUFFIX} is missing")
        if not (runs_dir / run / "results.json").is_file():
            fails.append(f"{run}: no {runs_dir / run / 'results.json'}")

    out_runs, seen_hash = {}, {}
    for run in sorted(folders & set(by_run)):
        d, page = sub_dir / run, by_run[run]
        try:
            res = json.loads((runs_dir / run / "results.json").read_text())
            sj = json.loads((d / "submission.json").read_text())
        except FileNotFoundError as e:
            fails.append(f"{run}: {e}")
            continue
        if (sj.get("run") != run or sj.get("commit") != res["commit"] or sj.get("ckpt") != "last"
                or sj.get("files") != TEST_FILES
                or abs(sj.get("val_final_miou", -1) - res["final_miou"]) > 1e-9):
            fails.append(f"{run}: submission.json {sj} does not match the run "
                         f"(commit {res['commit']}, final mIoU {res['final_miou']})")
        zp = d / "scoring_result.zip"
        if not zp.is_file():
            fails.append(f"{run}: no scoring_result.zip")
            continue
        raw = zp.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        if h in seen_hash:
            fails.append(f"{seen_hash[h]} and {run} hold byte-identical scoring_result.zip files")
        seen_hash.setdefault(h, run)
        with zipfile.ZipFile(zp) as z:
            s = json.loads(z.read("scores.json"))
            meta = z.read("metadata").decode("utf-8", "replace")
        code = re.search(r"exitCode:\s*(\S+)", meta)
        if not code or code.group(1) != "0":
            fails.append(f"{run}: scoring exitCode {code.group(1) if code else 'missing'}")
        missing = [c for c in CLASSES if c not in s]
        if missing or "mIoU" not in s:
            fails.append(f"{run}: scores.json lacks {missing or ['mIoU']}")
            continue
        if abs(s["mIoU"] - page["score"]) > TOL_PAGE:
            others = [r for r, v in by_run.items() if r != run and abs(v["score"] - s["mIoU"]) <= TOL_PAGE]
            fails.append(f"{run}: scoring_result.zip mIoU {s['mIoU']:.6f} != page {page['score']:.6f}"
                         + (f" -- it matches {', '.join(others)} (misplaced download?)" if others else ""))
        mean = sum(s[c] for c in CLASSES) / len(CLASSES)
        if abs(mean - s["mIoU"]) > TOL_MEAN:
            fails.append(f"{run}: class IoUs average {mean:.6f}, file mIoU {s['mIoU']:.6f}")
        out_runs[run] = {"submission_id": int(page["id"]), "date": page["date"],
                         "test_miou": 100 * s["mIoU"], "test_miou_page": 100 * page["score"],
                         "per_class": {c: 100 * s[c] for c in CLASSES},
                         "train_commit": res["commit"], "val_final_miou": res["final_miou"]}

    batches = provenance_batches(Path(args.provenance))
    for run, rec in out_runs.items():
        hit = [c for c, spans in batches.items()
               if any(lo <= rec["submission_id"] <= hi for lo, hi in spans)]
        if len(hit) != 1:
            fails.append(f"{run}: submission {rec['submission_id']} is in "
                         f"{len(hit)} PROVENANCE batches {hit}")
        else:
            rec["batch_commit"] = hit[0]

    if fails:
        print(f"\n{len(fails)} check(s) failed -- nothing written:")
        for f in fails:
            print("  - " + f)
        raise SystemExit(1)

    doc = {"source": {"pages": [{k: v for k, v in pg.items() if k != "ids"} for pg in pages],
                      "complete_page": complete[0],
                      "provenance_batches": {c: [list(s) for s in v] for c, v in batches.items()}},
           "checks": ["pages agree on every repeated submission", "submissions = run folders, all Finished",
                      "submission.json matches each run", "scoring_result.zip matches the page, "
                      "class IoUs average to mIoU, all files distinct, exitCode 0",
                      "every ID in exactly one PROVENANCE batch"],
           "classes": list(CLASSES), "runs": out_runs}
    Path(args.out).write_text(json.dumps(doc, indent=2))
    print(f"\nall checks passed: {len(out_runs)} runs, {len(pages)} pages "
          f"(complete: {complete[0]}); wrote {args.out}")


if __name__ == "__main__":
    main()
