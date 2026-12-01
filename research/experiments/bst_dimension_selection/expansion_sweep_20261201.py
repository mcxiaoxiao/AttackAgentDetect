"""Screen and confirm 13--15-dimension profiles around the current BST default.

The screen uses previously measured one-feature contributions to form a small,
balanced candidate pool, then evaluates every B/S/T addition pattern in that
pool on the existing task folds. Finalists are confirmed with 100 gallery draws.
"""

from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.bst import BST_DIMENSIONS
from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_s12_followup import factorial_record
from research.experiments.bst_dimension_selection.run import write_json

OUT = ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive"
CONTRIBUTIONS = OUT / "anchor_10_feature_contributions.json"
ANCHOR_PROFILE_10 = ("B2", "B7", "S1", "S6", "S7", "S9", "S11", "T3", "T9", "T1")
LEARNER = "compact-auto"
SCREEN_DRAWS = 20
CONFIRM_DRAWS = 100


def ranked_additions():
    contributions = json.loads(CONTRIBUTIONS.read_text())["contributions"]
    candidates = {block: [] for block in "BST"}
    for dimension in BST_DIMENSIONS:
        item = dimension.legacy_id
        row = contributions[item]
        if row["status"] != "opt_in":
            continue
        effects = row["deltas_20"]
        needed = ("cth", "ait") if item[0] in "BS" else ("ait",)
        if any(effects[name] is None for name in needed):
            continue
        score = sum(effects[name][metric] for name in needed
                    for metric in ("hit1", "ba")) / (2 * len(needed))
        candidates[item[0]].append((score, item))
    return {block: [item for _, item in sorted(rows, reverse=True)]
            for block, rows in candidates.items()}


def addition_patterns(pool):
    # Exhaustively screen all profiles with one added measurement from each
    # block, then expand a beam of the strongest 13D and 14D profiles.
    return list(dict.fromkeys(tuple(pattern)
                              for pattern in product(*(pool[block] for block in "BST"))))


def profile_ids(additions):
    keep = set(ANCHOR_PROFILE_10) | set(additions)
    return tuple(item for item in rerun.ALL if item in keep)


def improves_all_arms(row):
    return all(result["delta_vs_baseline"][metric] > 0
               for dataset in ("cth", "ait")
               for arm, result in row["factorial"][dataset].items()
               if arm != "Baseline"
               for metric in ("hit1", "ba"))


def pairwise_margin(row, dataset):
    factorial = row["factorial"][dataset]
    blocks = "BS" if dataset == "cth" else "BST"
    margins = []
    for i, left in enumerate(blocks):
        for right in blocks[i + 1:]:
            pair = "Baseline+" + left + "+" + right
            for block in (left, right):
                for metric in ("hit1", "ba"):
                    margins.append(factorial[pair]["metrics"][metric]
                                   - factorial["Baseline+" + block]["metrics"][metric])
    return min(margins)


def ranking_key(row):
    full = row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]
    pair_margin = min(pairwise_margin(row, "cth"), pairwise_margin(row, "ait"))
    return (
        not row["all_arms_improve_baseline"],
        pair_margin <= 0,
        -pair_margin,
        -(full["hit1"] + full["ba"]),
        row["ids"],
    )


def keep_beam(rows, limit=10):
    unique = {tuple(row["ids"]): row for row in rows}
    return sorted(unique.values(), key=ranking_key)[:limit]


def eval_specs(profiles):
    specs = []
    for ids in profiles:
        for dataset, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    arm_ids = tuple(item for item in ids
                                    if any(item.startswith(block) for block in chosen))
                    specs.append((dataset, arm_ids, "B" in chosen, LEARNER))
    return specs


def summarize(ids, name, runner):
    row = factorial_record(runner, ids, LEARNER)
    row["profile_name"] = name
    row["all_arms_improve_baseline"] = improves_all_arms(row)
    row["pairwise_margins"] = {
        dataset: pairwise_margin(row, dataset) for dataset in ("cth", "ait")
    }
    row["passes_pairwise_gates"] = all(
        margin > 0 for margin in row["pairwise_margins"].values()
    )
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rerun.LEARNER = LEARNER
    runner = rerun.Runner()
    pool = ranked_additions()
    additions = addition_patterns(pool)
    profiles = [profile_ids(row) for row in additions]
    print("Available additions", pool, flush=True)
    print(f"Screening all {len(profiles)} 13D profiles at {SCREEN_DRAWS} draws", flush=True)
    runner.evaluate_many(eval_specs(profiles), draws=SCREEN_DRAWS,
                         label="exhaustive 13D factorial screen")

    screened_13 = []
    for extra, ids in zip(additions, profiles):
        row = summarize(ids, "+".join(extra), runner)
        row["added_ids"] = list(extra)
        screened_13.append(row)
    beam_13 = keep_beam(screened_13)

    optional_ids = [item for block in "BST" for item in pool[block]]
    profiles_14 = []
    for parent in beam_13:
        existing = set(parent["ids"])
        profiles_14.extend(tuple(item for item in rerun.ALL
                                 if item in existing | {added})
                           for added in optional_ids if added not in existing)
    profiles_14 = list(dict.fromkeys(profiles_14))
    print(f"Screening {len(profiles_14)} 14D extensions of the 13D beam", flush=True)
    runner.evaluate_many(eval_specs(profiles_14), draws=SCREEN_DRAWS,
                         label="14D factorial screen")
    screened_14 = [summarize(ids, "+".join(item for item in ids if item not in ANCHOR_PROFILE_10), runner)
                   for ids in profiles_14]
    beam_14 = keep_beam(screened_14)

    profiles_15 = []
    for parent in beam_14:
        existing = set(parent["ids"])
        profiles_15.extend(tuple(item for item in rerun.ALL
                                 if item in existing | {added})
                           for added in optional_ids if added not in existing)
    profiles_15 = list(dict.fromkeys(profiles_15))
    print(f"Screening {len(profiles_15)} 15D extensions of the 14D beam", flush=True)
    runner.evaluate_many(eval_specs(profiles_15), draws=SCREEN_DRAWS,
                         label="15D factorial screen")
    screened_15 = [summarize(ids, "+".join(item for item in ids if item not in ANCHOR_PROFILE_10), runner)
                   for ids in profiles_15]

    screened = screened_13 + screened_14 + screened_15
    finalists = [keep_beam(screened_13, 1)[0],
                 keep_beam(screened_14, 1)[0],
                 keep_beam(screened_15, 1)[0]]
    # Reconfirm today's 10D profile beside the expansion finalists.
    control_ids = ANCHOR_PROFILE_10
    finalist_specs = [(row, row["ids"], row["profile_name"]) for row in finalists]
    finalist_specs.append((None, list(control_ids), "current_10_dimension_control"))
    finalist_ids = [tuple(ids) for _, ids, _ in finalist_specs]
    rerun.SCREEN_DRAWS = CONFIRM_DRAWS
    runner.evaluate_many(eval_specs(finalist_ids), draws=CONFIRM_DRAWS,
                         label="100-draw expansion confirmation", retain=True)
    rerun.CONFIRM_DRAWS = CONFIRM_DRAWS
    confirmed = []
    for _, ids, name in finalist_specs:
        row = summarize(ids, name, runner)
        row["learner"] = LEARNER
        confirmed.append(row)

    hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (
            "attackagent/bst.py",
            "research/experiments/bst_dimension_selection/evaluate.py",
            "research/experiments/bst_dimension_selection/expansion_sweep_20261201.py",
            "research/results/bst_selected_paper/feature_contributions.json",
        )
    }
    write_json(OUT / "expansion_sweep.json", {
        "learner": LEARNER,
        "screen_draws": SCREEN_DRAWS,
        "confirmation_draws": CONFIRM_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "current_profile": list(ANCHOR_PROFILE_10),
        "candidate_pool": pool,
        "candidate_count": len(screened),
        "screening_protocol": "Exhaustive one-addition-per-block 13D screen, followed by a top-10 beam expansion to 14D and 15D ranked by all-arm Baseline gains, pair-over-single hierarchy margin, and AIT full-profile gains.",
        "screened_profiles": screened,
        "best_by_dimension_count_screen": {
            "13": finalists[0], "14": finalists[1], "15": finalists[2],
        },
        "confirmed_profiles": confirmed,
        "selected_confirmed_profile": next((row for row in confirmed
            if row["profile_name"] != "current_10_dimension_control"
            and row["passes_factorial_gates"]["all"]
            and row["all_arms_improve_baseline"]), None),
        "provenance_sha256": hashes,
        "sampling_note": "Gallery draws reuse the same task folds and are not independent test sets.",
    })
    print("100-draw profiles:", flush=True)
    for row in confirmed:
        print(row["profile_name"], row["dimension_count"],
              "all arms improve", row["all_arms_improve_baseline"],
              "hierarchy", row["passes_factorial_gates"],
              "margin pp", round(row["minimum_factorial_margin"] * 100, 3), flush=True)


if __name__ == "__main__":
    main()
