"""Tests for PP OOM cleanup, crash-time checkpoint skip, and error reporting."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from astrai.parallel.launcher.launch import _log_child_error_report
from astrai.trainer.callbacks.checkpoint import CheckpointCallback
from astrai.trainer.context.state import TrainContext
from astrai.trainer.session import TrainSession


def _make_context(**overrides):
    defaults = dict(
        model=MagicMock(),
        optimizer_steps_completed=42,
        consumed_samples=128,
        epoch=1,
        executor=SimpleNamespace(use_distributed=True),
        rollout=None,
    )
    defaults.update(overrides)
    return TrainContext(**defaults)


def test_checkpoint_callback_skips_sync_save_on_failure():
    cb = CheckpointCallback(save_dir="/tmp/unused", interval=10)
    cb._save_checkpoint = MagicMock()

    failed_ctx = _make_context(failed_exception=torch.OutOfMemoryError("oom"))
    cb.on_shutdown(failed_ctx)
    cb.on_train_end(failed_ctx)
    cb._save_checkpoint.assert_not_called()

    # Graceful shutdown (no exception) still persists checkpoint.
    graceful_ctx = _make_context(failed_exception=None)
    cb.on_shutdown(graceful_ctx)
    cb._save_checkpoint.assert_called_once_with(graceful_ctx)


def test_train_session_oom_writes_report_and_skips_barrier(tmp_path, monkeypatch):
    report_path = tmp_path / "error_report.json"
    monkeypatch.setenv("ASTRAI_ERROR_REPORT_PATH", str(report_path))

    ctx = _make_context()
    cb = CheckpointCallback(save_dir=str(tmp_path), interval=10)
    cb._save_checkpoint = MagicMock()

    def call_callbacks(name, context):
        method = getattr(cb, name, None)
        if method is not None:
            method(context)

    barrier_mock = MagicMock()
    monkeypatch.setattr("astrai.trainer.session.dist.barrier", barrier_mock)
    monkeypatch.setattr("astrai.trainer.session.dist.is_initialized", lambda: False)

    with pytest.raises(torch.OutOfMemoryError, match="step 42 oom"):
        with TrainSession(lambda: ctx, call_callbacks):
            raise torch.OutOfMemoryError("step 42 oom")

    assert ctx.is_oom_failure is True
    ctx.model.zero_grad.assert_called_once_with(set_to_none=True)
    cb._save_checkpoint.assert_not_called()
    barrier_mock.assert_not_called()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["exception_type"] == "OutOfMemoryError"
    assert payload["is_oom"] is True
    assert payload["optimizer_step"] == 42
    assert "step 42 oom" in payload["message"]


def test_log_child_error_report_emits_root_cause(tmp_path, caplog):
    report = tmp_path / "err.json"
    report.write_text(
        json.dumps(
            {
                "rank": 5,
                "optimizer_step": 1493,
                "epoch": 0,
                "exception_type": "OutOfMemoryError",
                "message": "CUDA out of memory",
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR):
        _log_child_error_report(str(report))
    assert "rank 5" in caplog.text
    assert "OutOfMemoryError" in caplog.text
    assert "CUDA out of memory" in caplog.text
