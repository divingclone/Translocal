"""Import the single-GPU engine alongside the API server on Windows."""
import logging
import multiprocessing as mp
import os
import pickle

_pending = None
_omp = "OMP_NUM_THREADS"
_omp_marker = "VLLM_OMP_NUM_THREADS_SET_BY_VLLM"


def _engine(pipe):
    from vllm.v1.engine.core import EngineCoreProc

    with pipe:
        try:
            changes, kwargs = pipe.recv()
        except EOFError:
            return
        # Imports can set defaults in both processes. A different effective
        # value may already have influenced a library, so use normal spawn.
        mismatch = [
            key for key, value in changes.items()
            if os.environ.get(key) != value
            and (key not in (_omp, _omp_marker) or value is None)
        ]
        if mismatch:
            pipe.send(mismatch)
            return
        if _omp in changes:
            import torch

            os.environ[_omp] = changes[_omp]
            torch.set_num_threads(int(changes[_omp]))
        if _omp_marker in changes:
            os.environ[_omp_marker] = changes[_omp_marker]
        pipe.send([])
    EngineCoreProc.run_engine_core(**kwargs)


def serve():
    global _pending
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("USE_LIBUV", "0")
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    core = context.Process(target=_engine, args=(child,), name="EngineCore")
    try:
        try:
            core.start()
        except OSError as exc:
            logging.getLogger(__name__).warning("Engine preload unavailable: %s", exc)
        else:
            _pending = (core, parent, os.environ.copy())
        child.close()
        from vllm.entrypoints.launchers.api_server.entry import main

        main()
    finally:
        child.close()
        parent.close()
        if _pending is not None:
            _pending = None
            core.terminate()
            core.join()


def start_core(proc, kwargs):
    """Give vLLM the Process handle for its normal health checks and shutdown."""
    global _pending
    if _pending is not None:
        core, pipe, before = _pending
        _pending = None
        changes = {
            k: os.environ.get(k) for k in before.keys() | os.environ.keys()
            if before.get(k) != os.environ.get(k)
        }
        try:
            if core.is_alive() and kwargs.get("tensor_queue") is None:
                pipe.send((changes, kwargs))
                if pipe.poll(60):
                    mismatch = pipe.recv()
                    if not mismatch:
                        logging.getLogger("vllm").info("Starting EngineCore with preloaded imports")
                        return core
                    logging.getLogger("vllm").info("Using regular spawn for environment changes: %s", mismatch)
        except (EOFError, OSError, RuntimeError, TypeError, ValueError, pickle.PicklingError) as exc:
            logging.getLogger("vllm").info("Using regular EngineCore spawn: %s", type(exc).__name__)
        finally:
            pipe.close()
        core.terminate()
        core.join()
    proc.start()
    return proc
