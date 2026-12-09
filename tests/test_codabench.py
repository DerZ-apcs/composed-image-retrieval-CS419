"""Unit tests for Codabench phase loader and submission.csv + root ZIP validator."""

import zipfile

import pytest

from cir.data import load_codabench_phase
from cir.eval import export_codabench_submission, validate_codabench_zip


def test_load_codabench_phase_and_export_zip(tmp_path):
    phase = tmp_path / "phase"
    phase.mkdir()
    img_root = tmp_path / "imgs"
    (img_root / "dev").mkdir(parents=True)
    (img_root / "dev" / "a.png").write_bytes(b"x")
    (img_root / "dev" / "b.png").write_bytes(b"x")
    (img_root / "dev" / "c.png").write_bytes(b"x")

    (phase / "images.csv").write_text(
        "image_id,location\n"
        "cirr:img:a,dev/a.png\n"
        "cirr:img:b,dev/b.png\n"
        "cirr:img:c,dev/c.png\n",
        encoding="utf-8",
    )
    (phase / "queries.csv").write_text(
        "input_id,instruction,reference_image_id,reference_image_id_2\n"
        "cirr:val:q:1,make darker,cirr:img:a,\n"
        "cirr:val:q:2,\"two items, no human\",cirr:img:a,cirr:img:b\n",
        encoding="utf-8",
    )

    cat, qs = load_codabench_phase(phase, images_root=img_root)
    assert len(cat) == 3
    assert len(qs) == 2
    assert qs[0].query_id == "cirr:val:q:1"
    assert qs[0].reference_ids == ["cirr:img:a"]
    assert qs[1].reference_ids == ["cirr:img:a", "cirr:img:b"]

    preds = {
        "cirr:val:q:1": ["cirr:img:b", "cirr:img:c", "cirr:img:b", "not_in_gallery"],
        "cirr:val:q:2": [],
    }
    q_order = [q.query_id for q in qs]
    csv_out, zip_out = export_codabench_submission(
        predictions=preds,
        query_order=q_order,
        csv_path=tmp_path / "out" / "submission.csv",
        zip_path=tmp_path / "out" / "submission.zip",
        allowed_gallery_ids=cat.image_ids,
        top_k=50,
    )
    assert csv_out.exists()
    assert zip_out is not None and zip_out.exists()

    stats = validate_codabench_zip(zip_out, expected_query_ids=q_order, allowed_gallery_ids=set(cat.image_ids))
    assert stats["num_queries"] == 2
    assert stats["non_empty_queries"] == 1

    # Verify nested path inside ZIP is rejected
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.write(csv_out, arcname="sub/submission.csv")
    with pytest.raises(ValueError, match="at root"):
        validate_codabench_zip(bad_zip, expected_query_ids=q_order)
