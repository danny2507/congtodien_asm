"""Audit matched IDs, reading counts, frozen selection and real baselines."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from meterread.datasets.local_gate import LocalGateDataset
from meterread.preprocessing.images import sha256
from meterread.evaluation.residual_prior import exclude_seen_rooms,smoke_rooms


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/residual_prior_v1"))
    args = parser.parse_args(argv)
    root = args.run
    selection = json.loads((root / "selection.json").read_text())
    for name, expected in selection["hashes"].items():
        assert sha256(root / f"{name}.pt") == expected
    seen = set()
    rooms = {}
    for split in ("train", "validation", "test", "stress"):
        source = Path("runs/local_history_gate_pilot/data") if split in ("train", "validation") else root / "data"
        dataset = LocalGateDataset(source, split)
        if split in ("test", "stress"):
            dataset,_=exclude_seen_rooms(dataset,{},smoke_rooms(split))
        group = {row["room_id"] for row in dataset.rows}
        assert not group & seen
        seen.update(group)
        rooms[split] = len(group)
        if split in ("test", "stress"):
            assert dataset.manifest["selection_sha256_before_generation"] == sha256(root / "selection.json")
    audit = {"disjoint_source_rooms": rooms, "selection_sha256": sha256(root / "selection.json"),
             "checkpoint_hashes": selection["hashes"], "cohorts": {}}
    for split in ("test", "stress", "quanhui_Joint_nonGAN", "quanhui_RealESRGAN_x2plus"):
        csv_path = root / f"{split}_checked_details.csv"
        results_path = root / f"{split}_checked_results.json"
        results = json.loads(results_path.read_text())
        methods = defaultdict(dict)
        with csv_path.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                assert row["id"] not in methods[row["method"]]
                methods[row["method"]][row["id"]] = row
        reference = methods["image_only"]
        if split in ('test','stress'):
            ds=LocalGateDataset(root/'data',split)
            ds,_=exclude_seen_rooms(ds,{},smoke_rooms(split))
            assert set(reference)=={r['id'] for r in ds.rows}
        assert len(methods) == 20
        for name, rows in methods.items():
            assert rows.keys() == reference.keys()
            correct = harmed = corrected = 0
            for key, row in rows.items():
                assert (row["truth"], row["image_prediction"]) == (reference[key]["truth"], reference[key]["prediction"])
                exact = row["prediction"] == row["truth"]
                image_exact = row["image_prediction"] == row["truth"]
                assert (row["exact"] == "True") == exact
                correct += exact
                harmed += image_exact and not exact
                corrected += not image_exact and exact
                if name == "history_verifier":
                    assert row["prediction"] == row["image_prediction"]
                if key.endswith(":none") and name != "history_only":
                    assert row["prediction"] == row["image_prediction"]
            summary = results["summary"][name]
            assert (summary["n"], summary["correct_n"], summary["harmed_n"], summary["corrected_n"]) == (len(rows), correct, harmed, corrected)
        if split.startswith("quanhui_"):
            branch = split.removeprefix("quanhui_")
            old = list(csv.DictReader(Path("runs/real_history/summary.csv").open()))
            for name, policy in (("image_only", "image_only"), ("always_history", "always_history"), ("scalar_catboost", "learned_soft")):
                previous = next(r for r in old if r["dataset"] == "quanhui" and r["branch"] == branch
                                and r["frames"] == "5" and r["scenario"] == "ALL" and r["level"] == "-1" and r["policy"] == policy)
                current = results["summary"][name]
                assert current["n"] == int(previous["n"])
                assert abs(current["exact_accuracy"] - float(previous["exact_accuracy"])) < 1e-10
                assert current["harmed_n"] == int(previous["harmed_n"])
                assert current["corrected_n"] == int(previous["corrected_n"])
        audit["cohorts"][split] = {"methods": len(methods), "pairs_per_method": len(reference),
                                   "identical_ids_truths_and_image_predictions": True,
                                   "counts_recomputed_from_csv": True, "details_sha256": sha256(csv_path),
                                   "results_sha256": sha256(results_path)}
        audit['cohorts'][split]['cohort_exclusions']=results.get('cohort_exclusions',{})
    audit["quanhui_image_always_and_catboost_match_original_counts"] = True
    audit["source_code_sha256"] = {str(p): sha256(p) for p in (
        Path("src/meterread/history/residual_prior.py"), Path("src/meterread/training/residual_prior.py"),
        Path("src/meterread/evaluation/residual_prior_real.py"), Path("src/meterread/evaluation/residual_prior.py"))}
    target = Path("artifacts/report/residual_prior/verification.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit["cohorts"], indent=2))


if __name__ == "__main__":
    main()
