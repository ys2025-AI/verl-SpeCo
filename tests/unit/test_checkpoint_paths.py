# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import sys

import pytest

pytest.importorskip("torch")

from verl_speco.checkpoint_tensor import (  # noqa: E402
    checkpoint_fingerprint,
    resolve_checkpoint_shard_path,
)


def test_shard_path_accepts_contained_files(tmp_path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"weights")

    resolved = resolve_checkpoint_shard_path(str(root), "model.safetensors")

    assert os.path.samefile(resolved, root / "model.safetensors")


@pytest.mark.parametrize("shard", ["/tmp/model.safetensors", "../model.safetensors"])
def test_shard_path_rejects_absolute_and_parent_paths(tmp_path, shard) -> None:
    with pytest.raises(ValueError, match="Invalid checkpoint shard path"):
        resolve_checkpoint_shard_path(str(tmp_path / "model"), shard)


def test_shard_path_rejects_symlink_escape(tmp_path) -> None:
    if sys.platform == "win32":
        pytest.skip("symlink permissions differ on Windows")
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"must not load")
    (root / "escape.safetensors").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes the checkpoint directory"):
        resolve_checkpoint_shard_path(str(root), "escape.safetensors")


def test_shard_path_allows_huggingface_cache_blob_symlink(tmp_path) -> None:
    if sys.platform == "win32":
        pytest.skip("symlink permissions differ on Windows")
    cache = tmp_path / "hub" / "models--target"
    blobs = cache / "blobs"
    snapshot = cache / "snapshots" / "abc"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob = blobs / "sha256"
    blob.write_bytes(b"weights")
    (snapshot / "model.safetensors").symlink_to(blob)

    resolved = resolve_checkpoint_shard_path(str(snapshot), "model.safetensors")

    assert os.path.samefile(resolved, blob)


def test_fingerprint_rejects_escaping_weight_map(tmp_path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid checkpoint shard path"):
        checkpoint_fingerprint(root)


def test_eagle_load_checkpoint_validates_shard_path(tmp_path) -> None:
    from verl_speco.models.eagle.base import load_checkpoint

    root = tmp_path / "model"
    root.mkdir()
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid checkpoint shard path"):
        load_checkpoint(str(root), "w")
