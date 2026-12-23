import asyncio
import logging
from types import SimpleNamespace

import run_agent


def _run_batch(tmp_path, monkeypatch, names):
    handlers = []

    def run_in_container(*, logger, run_dir, **kwargs):
        handler = next(h for h in logger.handlers if isinstance(h, logging.FileHandler))
        handlers.append((logger, handler))
        if run_dir.name == "error":
            raise RuntimeError("container failed")

    monkeypatch.setattr(run_agent, "args", SimpleNamespace(retain=False), raising=False)
    monkeypatch.setattr(run_agent, "run_in_container", run_in_container)

    async def run():
        outputs = {}
        queue = asyncio.Queue()
        for name in names:
            path = tmp_path / name
            path.mkdir()
            if name == "unwritable":
                (path / "run.log").mkdir()
            queue.put_nowait(
                run_agent.Task(
                    run_id=name,
                    seed=0,
                    image="test",
                    path_to_run_group=tmp_path,
                    path_to_run=path,
                    agent=SimpleNamespace(id="test", name="test"),
                    competition=SimpleNamespace(id=name),
                    container_config={},
                )
            )

        worker = asyncio.create_task(run_agent.worker(0, queue, object(), outputs))
        try:
            await asyncio.wait_for(queue.join(), timeout=5)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        return outputs

    return asyncio.run(run()), handlers


def test_worker_releases_logs_on_success_and_failure(tmp_path, monkeypatch):
    results, handlers = _run_batch(tmp_path, monkeypatch, ["ok", "error"])

    assert results == {"ok": {"success": True}, "error": {"success": False}}
    assert "container failed" in (tmp_path / "error" / "run.log").read_text()
    assert len(handlers) == 2
    for logger, handler in handlers:
        assert handler not in logger.handlers
        assert handler.stream is None


def test_log_open_failure_does_not_stall_the_queue(tmp_path, monkeypatch):
    results, _ = _run_batch(tmp_path, monkeypatch, ["unwritable", "ok"])

    assert results == {"unwritable": {"success": False}, "ok": {"success": True}}
