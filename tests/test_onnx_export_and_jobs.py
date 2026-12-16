"""Verify ONNX export with custom BevScatterPluginV3 node and Kaggle job dry-runs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import onnx

from aegis_bev.export import export_aegis_onnx
from aegis_bev.models import AegisBevNet, AegisModelConfig


def test_onnx_export_contains_custom_bev_scatter_plugin_v3(tmp_path: Path) -> None:
    model = AegisBevNet(AegisModelConfig())
    onnx_out = export_aegis_onnx(
        model,
        tmp_path / "aegis_test.onnx",
        image_hw=(256, 320),
        num_points=512,
    )
    assert onnx_out.exists()

    proto = onnx.load(str(onnx_out))
    plugin_nodes = [n for n in proto.graph.node if n.op_type == "BevScatterPluginV3"]
    assert len(plugin_nodes) == 1

    node = plugin_nodes[0]
    assert node.domain == "aegis"
    assert len(node.input) == 7
    assert len(node.output) == 5

    attr_names = {a.name for a in node.attribute}
    expected_attrs = {
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "z_min",
        "z_max",
        "resolution",
        "grid_h",
        "grid_w",
        "image_h",
        "image_w",
        "default_ground_z",
        "log_var_max",
    }
    assert expected_attrs.issubset(attr_names)


def test_all_kaggle_jobs_validate_in_dry_run() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "kaggle_jobs" / "run_kaggle_job.py"
    for job_name in ["00_container_probe", "01_subt_mrs_prep", "02_train_ddp_t4x2"]:
        proc = subprocess.run(
            [sys.executable, str(runner), job_name, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{job_name} failed: {proc.stderr}"
        assert f"Validated job '{job_name}'" in proc.stdout
