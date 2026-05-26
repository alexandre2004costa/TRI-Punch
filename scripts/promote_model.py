"""Promote a trained PPO checkpoint into best_models/ and update its README index.

Usage examples:

    # Promote the final saved model under a new name with a one-line description.
    python scripts/promote_model.py models/different_targets.zip \\
        --name different_targets_5 \\
        --description "Adds torque smoothness penalty, 100k tries, all categories"

    # Promote an intermediate checkpoint and pull metadata from a different sidecar.
    python scripts/promote_model.py models/different_targets_240000_steps.zip \\
        --name early_smoothness_check \\
        --metadata models/different_targets.json \\
        --description "Mid-training sanity model for the smoothness experiment"
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BEST_DIR = ROOT / "best_models"
README = BEST_DIR / "README.md"
TABLE_START = "<!-- BEGIN MODEL TABLE -->"
TABLE_END = "<!-- END MODEL TABLE -->"
TABLE_HEADER = "| Model | Date | Steps | Mean reward | Description |"
TABLE_SEP = "|---|---|---|---|---|"


def _default_metadata_for(source_zip: Path) -> Path:
    """Where the train script would have written the sidecar."""
    # train_punch_rl.py writes <output>.json next to <output>.zip; that is the
    # checkpoint base path, not the per-step checkpoint name.
    return source_zip.with_suffix(".json")


def _format_steps(value):
    if value is None:
        return "?"
    try:
        n = int(value)
    except (TypeError, ValueError):
        return str(value)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def _format_reward(metadata):
    eval_data = (metadata or {}).get("eval") or {}
    mean = eval_data.get("mean_reward")
    std = eval_data.get("std_reward")
    if mean is None:
        return "?"
    if std is None:
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {std:.2f}"


def _format_date(metadata):
    saved = (metadata or {}).get("saved_at")
    if saved:
        try:
            return saved.split("T", 1)[0]
        except AttributeError:
            return str(saved)
    return datetime.now(timezone.utc).date().isoformat()


def _load_metadata(path: Path):
    if not path or not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: could not read metadata {path}: {exc}", file=sys.stderr)
        return None


def _ensure_readme():
    if README.exists():
        return
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    README.write_text(
        "# Best models\n\n"
        "Curated checkpoints that represent meaningful steps of the punch-RL project. "
        "Each entry has a JSON sidecar next to its `.zip` with the exact training args, "
        "git commit, and final eval metrics. Add new entries with "
        "`python scripts/promote_model.py`.\n\n"
        f"{TABLE_START}\n"
        f"{TABLE_HEADER}\n"
        f"{TABLE_SEP}\n"
        f"{TABLE_END}\n"
    )


def _read_table_rows():
    text = README.read_text()
    if TABLE_START not in text or TABLE_END not in text:
        raise SystemExit(
            f"{README} is missing the {TABLE_START}/{TABLE_END} markers. "
            "Delete it (or restore the markers) and rerun."
        )
    body = text.split(TABLE_START, 1)[1].split(TABLE_END, 1)[0]
    rows = []
    for line in body.strip().splitlines():
        line = line.strip()
        if not line or line == TABLE_HEADER or line == TABLE_SEP:
            continue
        if not line.startswith("|"):
            continue
        rows.append(line)
    return rows


def _write_table_rows(rows):
    text = README.read_text()
    head, _, rest = text.partition(TABLE_START)
    _, _, tail = rest.partition(TABLE_END)
    body_lines = [TABLE_HEADER, TABLE_SEP] + rows
    new_block = "\n".join([TABLE_START, *body_lines, TABLE_END])
    README.write_text(head + new_block + tail)


def _row_for(name, metadata, description):
    date = _format_date(metadata)
    steps = _format_steps((metadata or {}).get("total_trained_timesteps"))
    reward = _format_reward(metadata)
    link = f"[{name}]({name}.zip)"
    sidecar_note = f" · [meta]({name}.json)" if (BEST_DIR / f"{name}.json").exists() else ""
    return f"| {link}{sidecar_note} | {date} | {steps} | {reward} | {description} |"


def promote(args):
    source = Path(args.source).resolve()
    if not source.exists():
        raise SystemExit(f"Source model not found: {source}")
    if source.suffix != ".zip":
        raise SystemExit(f"Source must be a .zip checkpoint, got {source}")

    target_stem = args.name or source.stem
    dest_zip = BEST_DIR / f"{target_stem}.zip"
    dest_json = BEST_DIR / f"{target_stem}.json"

    if dest_zip.exists() and not args.force:
        raise SystemExit(
            f"{dest_zip} already exists. Pass --force to overwrite, or pick a different --name."
        )

    metadata_src = Path(args.metadata).resolve() if args.metadata else _default_metadata_for(source)
    metadata = _load_metadata(metadata_src)
    if metadata is None and not args.allow_missing_metadata:
        raise SystemExit(
            f"No metadata sidecar found at {metadata_src}. "
            "Pass --metadata to point at one, or --allow-missing-metadata to promote anyway."
        )

    BEST_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest_zip)
    if metadata is not None:
        dest_json.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    _ensure_readme()
    rows = _read_table_rows()
    # Drop any prior row for the same model name so promotion is idempotent.
    rows = [r for r in rows if f"[{target_stem}]" not in r]
    rows.append(_row_for(target_stem, metadata, args.description))
    _write_table_rows(rows)

    print(f"Promoted {source} → {dest_zip}")
    if metadata is not None:
        print(f"  Sidecar:    {dest_json}")
    print(f"  Index row:  {README}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="Path to the .zip checkpoint to promote (e.g. models/different_targets.zip)")
    parser.add_argument("--name", help="Target stem inside best_models/. Defaults to the source filename without .zip.")
    parser.add_argument(
        "--description",
        required=True,
        help="One-line human description for the index table (what this model represents in the project).",
    )
    parser.add_argument(
        "--metadata",
        help="Override the metadata sidecar path. Defaults to the .json next to the source .zip.",
    )
    parser.add_argument(
        "--allow-missing-metadata",
        action="store_true",
        help="Promote even if no JSON sidecar is found (for legacy models trained before sidecars existed).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing entry with the same name.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    promote(parse_args())
