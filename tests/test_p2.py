"""Unit tests for Pipeline P2 (LaSCo loader, config parity with P1, resumable LoRA checkpointing)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

from cir.data import CIRQuery, ImageCatalog, load_triplet_dataset

# Ensure scripts/ is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finetune_gme_lora import (  # noqa: E402
    DEFAULT_LORA_TARGET_MODULES,
    _CIRRMLLMDataset,
    build_epoch_indices,
    find_latest_checkpoint,
    parse_args_with_config,
    prune_old_checkpoints,
)


def _touch_img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(120, 40, 200)).save(path)


def test_lasco_and_generic_triplet_loader(tmp_path: Path) -> None:
    for i in range(4):
        _touch_img(tmp_path / f"train2014/img_{i}.jpg")

    lasco_entries = [
        {
            "qid": 100 + i,
            "query-image": [i, f"train2014/img_{i}.jpg"],
            "query-text": f"change object {i}",
            "target-image": [i + 1, f"train2014/img_{(i + 1) % 4}.jpg"],
        }
        for i in range(4)
    ]
    # Include one entry pointing to a missing file to verify check_files=True skips it
    lasco_entries.append(
        {
            "qid": 999,
            "query-image": [99, "train2014/missing.jpg"],
            "query-text": "missing",
            "target-image": [0, "train2014/img_0.jpg"],
        }
    )
    (tmp_path / "lasco_train.json").write_text(json.dumps(lasco_entries), encoding="utf-8")

    cat, qs = load_triplet_dataset(
        tmp_path, "lasco_train.json", name="lasco", limit=3, seed=42, check_files=True
    )
    assert len(qs) == 3
    for q in qs:
        assert q.reference_ids[0] in cat.id_to_path
        assert q.target_ids[0] in cat.id_to_path
        assert cat.get_path(q.reference_ids[0]).exists()

    # Also verify generic schema still works
    generic = [
        {"reference": "train2014/img_0.jpg", "caption": "make darker", "target": "train2014/img_1.jpg"}
    ]
    (tmp_path / "generic.json").write_text(json.dumps(generic), encoding="utf-8")
    g_cat, g_qs = load_triplet_dataset(tmp_path, "generic.json", name="mb", check_files=True)
    assert len(g_qs) == 1
    assert g_qs[0].modification_text == "make darker"
    assert g_qs[0].reference_ids[0] == "mb:train2014/img_0.jpg"
    assert g_qs[0].reference_ids[0] in g_cat.id_to_path


def test_p2_config_parity_with_p1() -> None:
    cfg_path = REPO_ROOT / "configs" / "p2_gme_lasco.yaml"
    args = parse_args_with_config(["--config", str(cfg_path)])
    assert args.base_model == "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
    assert args.lora_r == 16
    assert args.lora_alpha == 32
    assert args.lora_dropout == 0.05
    assert set(DEFAULT_LORA_TARGET_MODULES) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert args.max_image_tokens == 256
    assert args.batch_size == 8
    assert args.grad_accum == 8
    assert args.epochs == 1
    assert args.save_steps == 1000
    assert args.extra_triplet_limit == 50000
    assert args.check_extra_files is True

    # CLI flag overrides YAML
    args_override = parse_args_with_config(["--config", str(cfg_path), "--epochs", "2", "--save-steps", "500"])
    assert args_override.epochs == 2
    assert args_override.save_steps == 500


def test_checkpoint_discovery_pruning_and_resume_indices(tmp_path: Path) -> None:
    assert find_latest_checkpoint(tmp_path) is None
    for step in (1000, 2000, 3000, 4000):
        d = tmp_path / f"checkpoint_{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")

    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "checkpoint_4000"

    prune_old_checkpoints(tmp_path, keep_last=2)
    remaining = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert remaining == ["checkpoint_3000", "checkpoint_4000"]

    full = build_epoch_indices(100, seed=42, epoch=1, skip_samples=0)
    resumed = build_epoch_indices(100, seed=42, epoch=1, skip_samples=40)
    assert full[40:] == resumed
    assert len(set(full)) == 100


def test_combined_cirr_and_lasco_dataset(tmp_path: Path) -> None:
    imgs = [tmp_path / f"{i}.jpg" for i in range(4)]
    for p in imgs:
        _touch_img(p)

    cirr_cat = ImageCatalog({"r0": imgs[0], "t0": imgs[1], "n0": imgs[2]})
    cirr_qs = [CIRQuery(query_id="c0", reference_ids=["r0"], modification_text="cirr txt", target_ids=["t0"], group_ids=["r0", "t0", "n0"])]

    lasco_cat = ImageCatalog({"lasco:a": imgs[1], "lasco:b": imgs[3]})
    lasco_qs = [CIRQuery(query_id="l0", reference_ids=["lasco:a"], modification_text="lasco txt", target_ids=["lasco:b"])]

    ds = _CIRRMLLMDataset([(cirr_qs, cirr_cat), (lasco_qs, lasco_cat)])
    assert len(ds) == 2
    ref0, txt0, tgt0, neg0, has0 = ds[0]
    assert has0 is True and neg0 == imgs[2] and txt0 == "cirr txt"
    ref1, txt1, tgt1, neg1, has1 = ds[1]
    assert has1 is False and neg1 is None and txt1 == "lasco txt"


def test_p2_notebook_valid_json() -> None:
    nb_path = REPO_ROOT / "notebooks" / "p2" / "run_p2_gme_lasco.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
