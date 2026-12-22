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

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend


def test_eagle3_supports_ulysses_sp_is_false() -> None:
    assert Eagle3TrainerBackend.supports_ulysses_sp is False


def test_eagle3_compute_loss_rejects_forced_ulysses_sp() -> None:
    backend = object.__new__(Eagle3TrainerBackend)
    backend.use_ulysses_sp = True

    with pytest.raises(NotImplementedError, match="Ulysses sequence parallel"):
        backend.compute_loss(None, {}, 0)
