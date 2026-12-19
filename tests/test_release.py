"""CPU checks for the packaged CLI and the published Soma4D-0 predictions."""

import base64
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from soma4d import MODEL_NAME, Soma4DModel, project_universal_camera
from soma4d.cli import export_3d_html, infer_video

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "demo" / "h2o_600.npz"


def test_sample_coordinates():
    with np.load(SAMPLE) as data:
        assert str(data["model_name"]) == MODEL_NAME == Soma4DModel.model_name == "Soma4D-0"
        poses = data["T_w_cam"]
        np.testing.assert_allclose(poses[0], np.eye(4), atol=1e-6)
        hands = data["mano_xyz_cam"]
        world = np.einsum("nij,nskj->nski", poses[:, :3, :3], hands) + poses[:, None, None, :3, 3]
        np.testing.assert_allclose(world, data["mano_xyz_world"], atol=1e-6)
        uv = project_universal_camera(torch.from_numpy(hands), torch.from_numpy(data["cam_hist"]))
        np.testing.assert_allclose(uv.numpy(), data["mano_uv"], atol=1e-5)
        assert np.linalg.norm(np.diff(world[[360, 473], 1, 8], axis=0)) * 100 == pytest.approx(16.85, abs=0.005)


def test_export_preserves_world_coordinates(tmp_path, monkeypatch):
    dest = tmp_path / "out" / "viewer.html"
    monkeypatch.setattr(sys, "argv", [
        "soma4d-export-html", "--npz", str(SAMPLE), "--out-html", str(dest),
        "--title", "Left < Right", "--stride", "3",
    ])
    export_3d_html.main()
    html = dest.read_text(encoding="utf-8")
    assert "Left &lt; Right" in html and '"n": 200' in html
    payload = re.search(r'const rawJ .*?atob\("([^"]+)"\)', html).group(1)
    actual = np.frombuffer(base64.b64decode(payload), dtype="<f4").reshape(-1, 2, 21, 3)
    with np.load(SAMPLE) as data:
        np.testing.assert_allclose(actual, data["mano_xyz_world"][::3], atol=1e-6)


def test_missing_checkpoint_fails_before_video_decode(tmp_path, monkeypatch, capsys):
    video = tmp_path / "unused.mp4"
    video.touch()
    monkeypatch.setattr(sys, "argv", [
        "soma4d-infer", "--video", str(video), "--checkpoint", str(tmp_path / "missing.pt"),
    ])
    with pytest.raises(SystemExit) as exc:
        infer_video.main()
    assert exc.value.code == 2 and "missing.pt" in capsys.readouterr().err


def test_pooled_rate():
    with (ROOT / "docs/results/soma_speed_six.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["clip"] for r in rows}) == len(rows) == 6
    assert all(r["device"] == "A100" and int(r["frames"]) == 600 for r in rows)
    rate = sum(int(r["frames"]) for r in rows) / sum(float(r["seconds"]) for r in rows)
    for name in ("README.md", "README.zh-CN.md"):
        assert f"{rate:.2f} FPS" in (ROOT / name).read_text(encoding="utf-8")


def test_readme_metrics_match_unaligned_columns():
    def table_rows(filename):
        text = (ROOT / filename).read_text(encoding="utf-8")
        return [
            [field.strip().replace("**", "") for field in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("| ")
        ]

    with (ROOT / "docs/results/world150_table.csv").open(newline="") as f:
        expected = [
            [r["Method"], r["H2O_W0_mm"], r["HOT3D_W0_mm"], r["ARCTIC_W0_mm"]]
            for r in csv.DictReader(f) if r["Panel"] == "full"
        ]
    for path in ("README.md", "README.zh-CN.md"):
        assert table_rows(path)[1:1 + len(expected)] == expected

    with (ROOT / "docs/results/long600.csv").open(newline="") as f:
        metrics = {
            (r["Method"], r["Intrinsics"]): (r["W_mm"], r["ATE_mm"])
            for r in csv.DictReader(f) if r["W_mm"]
        }
    rows = table_rows("README.md")[len(expected) + 2:]
    assert len(rows) == 6
    for method, lens, world, ate in rows:
        assert metrics[method, lens] == (world, ate)
