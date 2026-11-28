"""Import the single-GPU engine alongside the API server on Windows."""
import importlib
import json
import logging
import multiprocessing as mp
import os
import pickle
import sys
import threading

_pending = None
_parallel_active = False
_core_started = threading.Event()
_omp = "OMP_NUM_THREADS"
_omp_marker = "VLLM_OMP_NUM_THREADS_SET_BY_VLLM"


def notify_core_started() -> None:
    """Release API-server background work (tokenizer + routers) once EngineCore wakes."""
    _core_started.set()


def wait_core_started(timeout: float = 15.0) -> None:
    """Delay GIL-heavy frontend warmup until EngineCore handoff has been sent."""
    if _parallel_active:
        _core_started.wait(timeout)


def _detect_preload_hint() -> dict[str, object]:
    """Read lightweight model metadata from CLI args so EngineCore can preload."""
    hint: dict[str, object] = {}
    argv = sys.argv[1:]
    model_path = None
    has_spec = False
    for i, arg in enumerate(argv):
        if arg == "--model" and i + 1 < len(argv):
            model_path = argv[i + 1]
        elif arg.startswith("--model="):
            model_path = arg.split("=", 1)[1]
        elif arg == "--speculative-config" or arg.startswith("--speculative-config="):
            has_spec = True
    hint["speculative"] = has_spec
    if model_path:
        cfg_path = os.path.join(model_path, "config.json")
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            hint["architectures"] = cfg.get("architectures") or []
            hint["model_type"] = cfg.get("model_type") or ""
        except (OSError, ValueError):
            pass
    return hint


def _engine(pipe, hint):
    import torch

    # Overlap CUDA context creation (releases GIL) with Python module imports.
    cuda_thread = None
    try:
        if torch.cuda.is_available():
            cuda_thread = threading.Thread(
                target=torch.cuda.init, name="cuda-init", daemon=True
            )
            cuda_thread.start()
    except Exception:
        cuda_thread = None

    from vllm.v1.engine.core import EngineCoreProc

    preload = [
        "vllm.v1.executor.uniproc_executor",
        "vllm.v1.worker.gpu_worker",
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.attention.backends.triton_attn",
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
    ]
    archs = set(hint.get("architectures") or ()) if isinstance(hint, dict) else set()
    if "HunYuanDenseV1ForCausalLM" in archs:
        preload.extend((
            "transformers.models.hunyuan_v1_dense.configuration_hunyuan_v1_dense",
            "translocal_vllm.hunyuan",
        ))
    elif "Qwen3_5ForConditionalGeneration" in archs:
        preload.extend((
            "transformers.models.qwen3_5.configuration_qwen3_5",
            "vllm.model_executor.models.qwen3_5",
        ))
        if isinstance(hint, dict) and hint.get("speculative"):
            preload.extend((
                "vllm.model_executor.models.qwen3_5_mtp",
                "vllm.v1.worker.gpu.spec_decode.mtp.speculator",
            ))

    for mod in preload:
        try:
            importlib.import_module(mod)
        except Exception:
            pass
    try:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
    except Exception:
        pass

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
            os.environ[_omp] = changes[_omp]
            torch.set_num_threads(int(changes[_omp]))
        if _omp_marker in changes:
            os.environ[_omp_marker] = changes[_omp_marker]
        pipe.send([])
    if cuda_thread is not None:
        cuda_thread.join()
    EngineCoreProc.run_engine_core(**kwargs)


def serve():
    global _pending, _parallel_active
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("USE_LIBUV", "0")
    _core_started.clear()
    _parallel_active = False
    hint = _detect_preload_hint()
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    core = context.Process(target=_engine, args=(child, hint), name="EngineCore")
    try:
        try:
            core.start()
        except OSError as exc:
            logging.getLogger(__name__).warning("Engine preload unavailable: %s", exc)
        else:
            _pending = (core, parent, os.environ.copy())
            _parallel_active = True
        child.close()
        from vllm.entrypoints.launchers.api_server.entry import main

        main()
    finally:
        notify_core_started()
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
                # EngineCore is waking up in its own process; let the frontend
                # thread load the tokenizer & routers during the handshake wait.
                notify_core_started()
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
    notify_core_started()
    return proc
