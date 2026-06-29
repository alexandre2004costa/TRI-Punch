"""Shared helpers for reading training metadata sidecars.

`train_punch_rl.py` writes a `<output>.json` next to every saved model with the
full args used at training time. The watch/test scripts use these helpers to
let the user replay or evaluate a model under the same environment config it
was trained with, via `--from-sidecar`.
"""

import json
from pathlib import Path


# Env-shaping args that should be copied from the sidecar when the caller
# didn't explicitly override them. Replay-only knobs (seed, slowdown,
# tries_per_category, episodes_per_category, output, verbose, etc.) are
# intentionally left alone so the user can still tune them independently.
ENV_SHAPING_KEYS = (
    "episode_steps",
    "target_mode",
    "target_categories",
    "target_depths",
    "target_heights",
    "target_sides",
    "target_speed_factor",
    "shuffle_target_categories",
    "post_hit_recovery_steps",
    "target_timeout_steps",
)


def resolve_sidecar_path(path):
    """Accept either `models/foo.json` or `models/foo.zip` and return the .json path."""
    p = Path(path)
    if p.suffix == ".zip":
        p = p.with_suffix(".json")
    if not p.exists():
        raise SystemExit(
            f"Sidecar not found: {p}. The model may have been trained before "
            "sidecars were added; you'll need to set the env args manually."
        )
    return p


def load_sidecar(path):
    return json.loads(resolve_sidecar_path(path).read_text())


def apply_to_args(args, sidecar, parser):
    """Fill env-shaping args from the sidecar where the caller didn't override.

    "Didn't override" means the parsed value equals the argparse default. The
    one fuzzy case — user passing the default value explicitly — is harmless
    because sidecar and default would both win the same thing.
    """
    sidecar_args = sidecar.get("args", {})
    applied = {}
    for key in ENV_SHAPING_KEYS:
        if key not in sidecar_args:
            continue
        if getattr(args, key, None) != parser.get_default(key):
            continue
        setattr(args, key, sidecar_args[key])
        applied[key] = sidecar_args[key]
    return applied


def policy_from_sidecar(sidecar_path):
    """Best guess for the .zip that goes with this sidecar (sidecar's neighbor)."""
    return Path(sidecar_path).with_suffix(".zip")


def print_applied(sidecar_path, applied):
    if not applied:
        print(f"Loaded sidecar {sidecar_path}; nothing to apply (all keys overridden).")
        return
    print(f"Applied {len(applied)} env args from {sidecar_path}:")
    for key, value in applied.items():
        print(f"  {key} = {value}")
