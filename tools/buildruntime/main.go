// Command buildruntime assembles the portable Python + vLLM runtime that
// ships next to Translocal.exe. It needs uv and network access on the build
// machine; end users only need an NVIDIA driver.
//
//	go run ./tools/buildruntime -out runtime
//
// Steps: install a relocatable standalone CPython with uv, install the pinned
// vLLM Windows wheel and its dependencies into it, add the Translocal vLLM
// plugin, prune files inference never loads, write the runtime manifest and
// smoke-test the result.
package main

import (
	"bytes"
	"crypto/sha256"
	"debug/pe"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// Pinned inputs. Change them together and re-run the smoke and model tests.
const (
	pythonVersion = "3.12"
	vllmWheelURL  = "https://github.com/SystemPanic/vllm-windows/releases/download/v0.32.0/vllm-0.32.0%2Bcu132-cp312-cp312-win_amd64.whl"
	vllmWheelName = "vllm-0.32.0+cu132-cp312-cp312-win_amd64.whl"
	vllmWheelSHA  = "a5b91bcbce16ab4b0fa8c84852fc76c921d641b2e11091a8f7be269ef983cf38"
)

// indexes are the package sources per -mirror choice. Mirrors serve the
// same files; "cn" is much faster from mainland China.
var indexes = map[string][]string{
	"official": {"--index-url", "https://pypi.org/simple", "--extra-index-url", "https://download.pytorch.org/whl/cu130",
		"--index-strategy", "unsafe-best-match"},
	"cn": {"--index-url", "https://mirrors.aliyun.com/pypi/simple/", "--find-links", "https://mirrors.aliyun.com/pytorch-wheels/cu130/"},
}

// sourceFixes are small, reviewed corrections to files of the pinned wheels,
// relative to site-packages. Each must match exactly once, so a new wheel
// fails the build until its fixes are reviewed again.
var sourceFixes = []struct{ file, old, new, why string }{
	{
		file: "transformers/utils/import_utils.py",
		old:  `PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()`,
		new: `from translocal_vllm.model_index import load_packages as _load_bundled_packages
PACKAGE_DISTRIBUTION_MAPPING = _load_bundled_packages()
if PACKAGE_DISTRIBUTION_MAPPING is None:
    PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()`,
		why: "avoid 10,000+ filesystem stat calls from importlib.metadata.packages_distributions() on every process start",
	},
	{
		file: "transformers/utils/import_utils.py",
		old: `    import_structure = create_import_structure_from_path(module_path)
    spread_dict = spread_import_structure(import_structure)`,
		new: `    from translocal_vllm.model_index import load as load_bundled_model_index
    spread_dict = load_bundled_model_index(module_path)
    if spread_dict is None:
        spread_dict = spread_import_structure(create_import_structure_from_path(module_path))`,
		why: "reuse the build's Transformers model export index in the API and engine processes",
	},
	{
		file: "vllm/env_override.py",
		old: `if is_torch_equal_or_newer("2.10.0") and not is_torch_equal_or_newer("2.12.0.dev"):
    import builtins as _builtins
    import pickle

    from torch._dynamo.convert_frame import GraphCaptureOutput

    _original_get_runtime_env = GraphCaptureOutput.get_runtime_env

    def _safe_builtins_dict(builtins_dict: dict) -> dict:
        """Filter a builtins dict to only picklable entries for serialization."""
        result = {}
        for k, v in builtins_dict.items():
            try:
                pickle.dumps(v)
                result[k] = v
            except Exception:
                pass
        return result

    def _patched_get_runtime_env(self):  # type: ignore[no-untyped-def]
        runtime_env = _original_get_runtime_env(self)
        for ref in runtime_env.external_refs:
            if ref not in runtime_env.used_globals:
                if ref.startswith("__builtins_dict__") and ref in self.f_globals:
                    runtime_env.used_globals[ref] = _safe_builtins_dict(
                        self.f_globals[ref]
                    )
                elif hasattr(_builtins, ref):
                    runtime_env.used_globals[ref] = getattr(_builtins, ref)
        return runtime_env

    GraphCaptureOutput.get_runtime_env = _patched_get_runtime_env`,
		new: `if is_torch_equal_or_newer("2.10.0") and not is_torch_equal_or_newer("2.12.0.dev"):
    def _apply_dynamo_runtime_env_patch() -> None:
        import builtins as _builtins
        import pickle

        from torch._dynamo.convert_frame import GraphCaptureOutput

        if getattr(GraphCaptureOutput, "_vllm_runtime_env_patched", False):
            return
        _original_get_runtime_env = GraphCaptureOutput.get_runtime_env

        def _safe_builtins_dict(builtins_dict: dict) -> dict:
            """Filter a builtins dict to only picklable entries for serialization."""
            result = {}
            for k, v in builtins_dict.items():
                try:
                    pickle.dumps(v)
                    result[k] = v
                except Exception:
                    pass
            return result

        def _patched_get_runtime_env(self):  # type: ignore[no-untyped-def]
            runtime_env = _original_get_runtime_env(self)
            for ref in runtime_env.external_refs:
                if ref not in runtime_env.used_globals:
                    if ref.startswith("__builtins_dict__") and ref in self.f_globals:
                        runtime_env.used_globals[ref] = _safe_builtins_dict(
                            self.f_globals[ref]
                        )
                    elif hasattr(_builtins, ref):
                        runtime_env.used_globals[ref] = getattr(_builtins, ref)
            return runtime_env

        GraphCaptureOutput.get_runtime_env = _patched_get_runtime_env
        GraphCaptureOutput._vllm_runtime_env_patched = True  # type: ignore[attr-defined]

    def _patch_dynamo_runtime_env_lazy() -> None:
        import importlib.abc
        import importlib.util
        import sys

        target_name = "torch._dynamo.convert_frame"
        if target_name in sys.modules:
            _apply_dynamo_runtime_env_patch()
            return

        class _DynamoRuntimeEnvPatchFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != target_name:
                    return None
                sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is None or spec.loader is None:
                    return None
                original_exec = spec.loader.exec_module

                def _exec_then_patch(module):
                    original_exec(module)
                    _apply_dynamo_runtime_env_patch()

                spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
                return spec

        sys.meta_path.insert(0, _DynamoRuntimeEnvPatchFinder())

    _patch_dynamo_runtime_env_lazy()`,
		why: "defer importing torch._dynamo until compilation runs instead of on every `import vllm`",
	},
	{
		file: "vllm/env_override.py",
		old: `    # torch/_inductor/graph.py imports the symbol at module load time:
    #   from torch._inductor.lowering import FALLBACK_ALLOW_LIST
    # so we also need to overwrite the local binding in the graph module if
    # it has already been imported.
    try:
        from torch._inductor import graph as _graph

        if hasattr(_graph, "FALLBACK_ALLOW_LIST"):
            _graph.FALLBACK_ALLOW_LIST = _lowering.FALLBACK_ALLOW_LIST
    except ImportError:
        pass


_patch_inductor_fallback_allow_list()`,
		new: `    import sys

    _graph = sys.modules.get("torch._inductor.graph")
    if _graph is not None and hasattr(_graph, "FALLBACK_ALLOW_LIST"):
        _graph.FALLBACK_ALLOW_LIST = _lowering.FALLBACK_ALLOW_LIST


def _patch_inductor_fallback_allow_list_lazy() -> None:
    import importlib.abc
    import importlib.util
    import sys

    target_name = "torch._inductor.lowering"
    if target_name in sys.modules:
        _patch_inductor_fallback_allow_list()
        return

    class _FallbackAllowListPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            original_exec = spec.loader.exec_module

            def _exec_then_patch(module):
                original_exec(module)
                _patch_inductor_fallback_allow_list()

            spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _FallbackAllowListPatchFinder())


_patch_inductor_fallback_allow_list_lazy()`,
		why: "defer importing torch._inductor until compilation runs instead of on every `import vllm`",
	},
	{
		file: "vllm/reasoning/abs_reasoning_parsers.py",
		old: `from vllm.entrypoints.mcp.tool_server import ToolServer
from vllm.logger import init_logger`,
		new: `# Translocal: ToolServer is imported only under TYPE_CHECKING below.
from vllm.logger import init_logger`,
		why: "do not pull openai.types.responses and openai_harmony into EngineCore via a type-only ToolServer import",
	},
	{
		file: "vllm/reasoning/abs_reasoning_parsers.py",
		old: `if TYPE_CHECKING:
    from vllm.config import ModelConfig`,
		new: `if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.entrypoints.mcp.tool_server import ToolServer`,
		why: "keep ToolServer available for type checking",
	},
	{
		file: "vllm/reasoning/abs_reasoning_parsers.py",
		old: `    def prepare_structured_tag(
        self,
        original_tag: str | None,
        tool_server: ToolServer | None,
    ) -> str | None:`,
		new: `    def prepare_structured_tag(
        self,
        original_tag: str | None,
        tool_server: "ToolServer | None",
    ) -> str | None:`,
		why: "quote type-only ToolServer annotation",
	},
	{
		file: "vllm/v1/structured_output/__init__.py",
		old: `from vllm.logger import init_logger
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.reasoning import ReasoningParserManager`,
		new: `from vllm.logger import init_logger
from vllm.reasoning import ReasoningParserManager`,
		why: "defer importing vllm.parser / xgrammar / fastapi protocol models until a reasoning structured-output request runs",
	},
	{
		file: "vllm/v1/structured_output/__init__.py",
		old: `        # Engine-based parsers also report whether the end token is content.
        if (
            isinstance(reasoner, ParserEngineReasoningAdapter)
            and reasoner.reasoning_end_token_ids
        ):`,
		new: `        # Engine-based parsers also report whether the end token is content.
        from vllm.parser.engine.adapters import ParserEngineReasoningAdapter

        if (
            isinstance(reasoner, ParserEngineReasoningAdapter)
            and reasoner.reasoning_end_token_ids
        ):`,
		why: "lazily import ParserEngineReasoningAdapter when a request actually uses a reasoning parser",
	},
	{
		file: "vllm/config/model.py",
		old: `        mm_config = self.get_multimodal_config()
        try:
            info = MULTIMODAL_REGISTRY.get_processing_info(self)`,
		new: `        mm_config = self.get_multimodal_config()
        if mm_config.language_model_only and not mm_config.enable_mm_embeds:
            logger.info_once(
                "All limits of multimodal modalities supported by the model "
                "are set to 0, running in text-only mode."
            )
            return False
        try:
            info = MULTIMODAL_REGISTRY.get_processing_info(self)`,
		why: "skip importing multimodal model modules in APIServer when --language-model-only is set",
	},
	{
		file: "vllm/v1/engine/utils.py",
		old: `process_kind="EngineCore",
                    ):
                        proc.start()`,
		new: `process_kind="EngineCore",
                    ):
                        if local_engine_count == 1 and not is_dp and not vllm_config.parallel_config.numa_bind:
                            from translocal_vllm.parallel_start import start_core
                            self.processes[0] = start_core(proc, proc._kwargs)
                        else:
                            proc.start()`,
		why: "use the preloaded single-GPU engine process if the launcher started one",
	},
	{
		file: "vllm/v1/engine/async_llm.py",
		old: `        self.renderer = renderer = renderer_from_config(self.vllm_config)

        # Convert EngineInput --> EngineCoreRequest.`,
		new: `        # Start the engine core first. The renderer loads and copies the
        # tokenizer (seconds) in a thread while the engine loads the model.
        # The client only needs it to start the multimodal warmup.
        from concurrent.futures import ThreadPoolExecutor

        def build_renderer():
            renderer = renderer_from_config(self.vllm_config)
            # Also load the processor chat template (cached) that the
            # server's chat warmup looks up once the engine is ready.
            from vllm.renderers.hf import HfRenderer, resolve_chat_template

            if isinstance(renderer, HfRenderer):
                try:
                    resolve_chat_template(
                        renderer.tokenizer, None, None, model_config=self.model_config
                    )
                except Exception:
                    pass  # the warmup reports it
            return renderer

        with ThreadPoolExecutor(1, thread_name_prefix="renderer") as pool:
            pending_renderer = pool.submit(build_renderer)
            self.engine_core = EngineCoreClient.make_async_mp_client(
                vllm_config=vllm_config,
                executor_class=executor_class,
                log_stats=self.log_stats,
                client_addresses=client_addresses,
                client_count=client_count,
                client_index=client_index,
            )
            self.renderer = renderer = pending_renderer.result()
        renderer.start_mm_warmup_in_background()

        # Convert EngineInput --> EngineCoreRequest.`,
		why: "load the tokenizer while the engine process starts instead of before",
	},
	{
		file: "vllm/v1/engine/async_llm.py",
		old: `        # EngineCore (starts the engine in background process).
        # Hand the renderer to the client so it can start the frontend MM
        # warmup only after engine-core fork (the why is in
        # BaseRenderer.start_mm_warmup_in_background). The warmup is joined
        # by reset_mm_cache / warmup / shutdown.
        self.engine_core = EngineCoreClient.make_async_mp_client(
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=self.log_stats,
            client_addresses=client_addresses,
            client_count=client_count,
            client_index=client_index,
            renderer=renderer,
        )
`,
		new: `        # The engine core client is created before the renderer, above.
`,
		why: "the engine core client is now created before the renderer (above)",
	},
	{
		file: "vllm/model_executor/models/qwen3_5.py",
		old:  `from vllm.tokenizers.registry import cached_tokenizer_from_config`,
		new: `from vllm.tokenizers import registry as _tokenizer_registry


class _VideoTokenizer:
    """The tokenizer the model keeps for video inputs, loaded on first use."""

    def __init__(self, model_config):
        self._model_config, self._tokenizer = model_config, None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if self._tokenizer is None:
            self._tokenizer = _tokenizer_registry.cached_tokenizer_from_config(self._model_config)
        return getattr(self._tokenizer, name)


cached_tokenizer_from_config = _VideoTokenizer`,
		why: "do not load the tokenizer in the engine for video pruning, which text translation never uses",
	},
	{
		file: "vllm/model_executor/models/qwen3_5.py",
		old: `        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(`,
		new: `        with self._mark_tower_model(vllm_config, {"image", "video"}):
            if all(
                multimodal_config.get_limit_per_prompt(m) == 0
                for m in ("image", "video")
            ):
                self.visual = nn.Module()
            else:
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(`,
		why: "skip constructing the 27-layer vision tower (and 25 FA error logs) in --language-model-only mode",
	},
	{
		file: "vllm/model_executor/layers/fused_qk_norm_rope.py",
		old: `from vllm.triton_utils import tl, triton`,
		new: `from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op`,
		why: "register fused_qk_rmsnorm_rope_gate as a custom op so torch.compile avoids 24x Triton wrap mutation-analysis failures",
	},
	{
		file: "vllm/model_executor/layers/fused_qk_norm_rope.py",
		old: `def fused_qk_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: list[int] | tuple[int, int, int] | None = None,
    norm_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:`,
		new: `def _fused_qk_rmsnorm_rope_gate_impl(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: list[int] | None = None,
    norm_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:`,
		why: "rename kernel wrapper to serve as custom op implementation",
	},
	{
		file: "vllm/model_executor/layers/fused_qk_norm_rope.py",
		old: `        num_warps=num_warps,
        num_stages=2,
    )
    return q_out, k_out, gate_out`,
		new: `        num_warps=num_warps,
        num_stages=2,
    )
    return q_out, k_out, gate_out


def _fused_qk_rmsnorm_rope_gate_fake(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: list[int] | None = None,
    norm_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = q_gate.shape[0]
    q_out = torch.empty(
        (n_tokens, num_q_heads * head_dim), dtype=q_gate.dtype, device=q_gate.device
    )
    k_out = torch.empty(
        (n_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
    )
    gate_out = torch.empty_like(q_out)
    return q_out, k_out, gate_out


direct_register_custom_op(
    op_name="fused_qk_rmsnorm_rope_gate",
    op_func=_fused_qk_rmsnorm_rope_gate_impl,
    mutates_args=[],
    fake_impl=_fused_qk_rmsnorm_rope_gate_fake,
)


def fused_qk_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section: list[int] | tuple[int, int, int] | None = None,
    norm_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mrope_list = list(mrope_section) if mrope_section is not None else None
    return torch.ops.vllm.fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        eps,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        mrope_list,
        norm_beta,
    )`,
		why: "dispatch fused_qk_rmsnorm_rope_gate through vllm:: custom op (saves ~6s on cold compile)",
	},
	{
		file: "vllm/v1/structured_output/__init__.py",
		old: `            self.tokenizer = cached_tokenizer_from_config(
                model_config=self.vllm_config.model_config
            )`,
		new: `            self._tokenizer = None  # loaded on first use, see tokenizer`,
		why: "load the structured-output tokenizer on first use; the engine is ready 0.7 s sooner",
	},
	{
		file: "vllm/v1/structured_output/__init__.py",
		old:  `    def _get_reasoner(self, request: "Request") -> "ReasoningParser | None":`,
		new: `    @property
    def tokenizer(self):
        # Only structured-output requests use it. Loading it in a thread
        # would not help: tokenizers holds the GIL while parsing.
        if self._tokenizer is None:
            self._tokenizer = cached_tokenizer_from_config(
                model_config=self.vllm_config.model_config
            )
        return self._tokenizer

    def _get_reasoner(self, request: "Request") -> "ReasoningParser | None":`,
		why: "the structured-output tokenizer, loaded on first use",
	},
	{
		file: "vllm/model_executor/models/registry.py",
		old: `modelinfo_path = self._get_cache_dir() / self._get_cache_filename()
                with open(modelinfo_path, encoding="utf-8") as file:`,
		new: `modelinfo_path = self._get_cache_dir() / self._get_cache_filename()
                if not modelinfo_path.is_file():
                    modelinfo_path = Path(sys.prefix) / "modelinfos" / self._get_cache_filename()
                with open(modelinfo_path, encoding="utf-8") as file:`,
		why: "reuse the bundled architecture inspection on first launch; vLLM still checks its source hash",
	},
	{
		file: "vllm/compilation/decorators.py",
		old:  `factors.append(_model_hash_key(self.forward))`,
		new: `factors.extend((_model_hash_key(self.forward), torch.__version__,
                            torch.version.cuda, envs.CUDA_VISIBLE_DEVICES,
                            envs.VLLM_USE_MEGA_AOT_ARTIFACT))`,
		why: "scope saved graphs to the selected GPU UUID, bundled torch/CUDA build, and mega-AOT mode",
	},
	{
		file: "vllm/compilation/decorators.py",
		old: `                "torch_compile_cache",
                "torch_aot_compile",
                hash_key,`,
		new: `                "a",
                hash_key[:32],`,
		why: "keep the per-machine AOT cache within the Windows path limit",
	},
	{
		file: "vllm/compilation/decorators.py",
		old:  `inductor_cache = os.path.join(cache_dir, "inductor_cache")`,
		new:  `inductor_cache = os.path.join(cache_dir, "i")`,
		why:  "leave room for PyTorch's two nested 52-character AOTAutograd keys",
	},
	{
		file: "vllm/compilation/caching.py",
		old:  `        if envs.VLLM_USE_MEGA_AOT_ARTIFACT:`,
		new:  `        if envs.VLLM_USE_MEGA_AOT_ARTIFACT and standalone_compile_artifacts is not None:`,
		why:  "fall back cleanly if an older non-mega AOT cache file is loaded",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `            non_kv_cache_memory = (
                self.total_consumed
                + self.peak_activation_memory
                + cuda_graph_memory_bytes
            )`,
		new: `            # peak_activation_memory already includes cudagraph_memory_estimate_applied;
            # subtract it before adding measured cuda_graph_memory_bytes to avoid double-counting.
            peak_activation_only = max(
                0,
                self.peak_activation_memory
                - (
                    self.cudagraph_memory_estimate
                    if envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
                    else 0
                ),
            )
            non_kv_cache_memory = (
                self.total_consumed
                + peak_activation_only
                + cuda_graph_memory_bytes
            )`,
		why: "prevent startup_plan from double-counting CUDA graph memory and shrinking KV cache",
	},
	{
		file: "vllm/v1/worker/startup_plan.py",
		old: `        "vllm_config": vllm_config.compute_hash(),
        "device_name": current_platform.get_device_name(),`,
		new: `        "vllm_config": vllm_config.compute_hash(),
        "gpu_memory_utilization": vllm_config.cache_config.gpu_memory_utilization,
        "enable_prefix_caching": vllm_config.cache_config.enable_prefix_caching,
        "max_model_len": vllm_config.model_config.max_model_len,
        "max_num_seqs": vllm_config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": vllm_config.scheduler_config.max_num_batched_tokens,
        "device_name": current_platform.get_device_name(),`,
		why: "include VRAM budget and scheduler sizing knobs in startup plan fingerprint (CacheConfig.compute_hash ignores gpu_memory_utilization)",
	},
	{
		file: "vllm/v1/worker/startup_plan.py",
		old: `            "free_memory_baseline": int(worker.init_snapshot.free_memory),`,
		new: `            "free_memory_baseline": min(
                int(worker.init_snapshot.free_memory),
                int(worker.requested_memory) + 256 * (1 << 20),
            ),`,
		why: "gate startup plan reuse on required budget + margin instead of total desktop free VRAM, which fluctuates under Windows DWM",
	},
	{
		file: "vllm/v1/structured_output/backend_guidance.py",
		old: `class GuidanceGrammar(StructuredOutputGrammar):
    ll_matcher: llguidance.LLMatcher
    ll_tokenizer: llguidance.LLTokenizer`,
		new: `class GuidanceGrammar(StructuredOutputGrammar):
    ll_matcher: "llguidance.LLMatcher"
    ll_tokenizer: "llguidance.LLTokenizer"`,
		why: "keep llguidance LazyLoader lazy at import time (upstream forgot quotes on dataclass annotations)",
	},
	{
		file: "vllm/v1/structured_output/backend_guidance.py",
		old: `def validate_guidance_grammar(
    sampling_params: SamplingParams, tokenizer: llguidance.LLTokenizer | None = None
) -> None:`,
		new: `def validate_guidance_grammar(
    sampling_params: SamplingParams, tokenizer: "llguidance.LLTokenizer | None" = None
) -> None:`,
		why: "keep llguidance LazyLoader lazy at function definition time",
	},
	{
		file: "vllm/model_executor/models/qwen2_vl.py",
		old: `from transformers.models.qwen2_vl import Qwen2VLImageProcessor, Qwen2VLProcessor
from transformers.models.qwen2_vl.configuration_qwen2_vl import (
    Qwen2VLConfig,
    Qwen2VLVisionConfig,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize`,
		new: `from transformers.models.qwen2_vl import Qwen2VLProcessor
from transformers.models.qwen2_vl.configuration_qwen2_vl import (
    Qwen2VLConfig,
    Qwen2VLVisionConfig,
)
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil as Qwen2VLImageProcessor,
    smart_resize,
)`,
		why: "use Transformers' PIL Qwen2-VL image helper so qwen2_vl/qwen3_5 do not require torchvision",
	},
	{
		file: "vllm/model_executor/models/qwen3_vl.py",
		old: `from transformers.models.qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    smart_resize as image_smart_resize,
)`,
		new: `from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil as Qwen2VLImageProcessor,
    smart_resize as image_smart_resize,
)`,
		why: "use Transformers' PIL Qwen2-VL image helper so qwen3_5 does not require torchvision (saves 22 MiB raw / 9.5 MiB ZIP)",
	},
	{
		file: "vllm/model_executor/warmup/kernel_warmup.py",
		old: `def kernel_warmup(worker: "Worker", *, process_local_only: bool = False):
    from vllm.model_executor.warmup.minimax_m3_msa_warmup import (
        minimax_m3_msa_warmup,
    )`,
		new: `def kernel_warmup(worker: "Worker", *, process_local_only: bool = False):
    # Translocal: MiniMax-M3 warmup is imported lazily below only when loaded.`,
		why: "do not unconditionally import MiniMax-M3 (and torchvision) during kernel warmup for other models",
	},
	{
		file: "vllm/model_executor/warmup/kernel_warmup.py",
		old: `    minimax_m3_msa_warmup(worker)`,
		new: `    if "vllm.models.minimax_m3.nvidia.model" in sys.modules:
        from vllm.model_executor.warmup.minimax_m3_msa_warmup import (
            minimax_m3_msa_warmup,
        )

        minimax_m3_msa_warmup(worker)`,
		why: "run MiniMax-M3 MSA warmup only when a MiniMax-M3 model is actually loaded",
	},
	{
		file: "vllm/v1/attention/backends/flashinfer.py",
		old:  `if platform.system() == "Windows" && platform.machine().lower() == 'arm64':`,
		new:  `if platform.system() == "Windows" and platform.machine().lower() == 'arm64':`,
		why:  "the SystemPanic 0.32.0 wheel has C's && here, a SyntaxError whenever vLLM considers FlashInfer attention",
	},
	{
		file: "vllm/vllm_flash_attn/__init__.py",
		old: `if not (FA2_AVAILABLE or FA3_AVAILABLE):
    raise ImportError(
        "vllm.vllm_flash_attn requires the CUDA flash attention extensions "
        "(_vllm_fa2_C or _vllm_fa3_C). On ROCm, use upstream flash_attn."
    )
`,
		new: `# Translocal: the runtime ships without the FlashAttention binaries (prune.go).
# vLLM imports this package unconditionally; its backend selection already
# learns that FA is unavailable from is_fa_version_supported.
`,
		why: "vLLM imports this package for every model, and it refuses to load without the FlashAttention binaries the release leaves out",
	},
}

// applySourceFixes corrects files of a fresh install. With applied set, as
// for -update, a fix whose replacement is already present counts as done;
// the replacement may contain the original, as when a fix adds lines.
func applySourceFixes(root string, applied bool) error {
	for _, fix := range sourceFixes {
		path := filepath.Join(root, "Lib", "site-packages", filepath.FromSlash(fix.file))
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if bytes.Contains(data, []byte("\r\n")) { // some wheel files use Windows line endings
			fix.old = strings.ReplaceAll(fix.old, "\n", "\r\n")
			fix.new = strings.ReplaceAll(fix.new, "\n", "\r\n")
		}
		if applied && strings.Contains(string(data), fix.new) {
			continue
		}
		if n := strings.Count(string(data), fix.old); n != 1 {
			return fmt.Errorf("source fix for %s matches %d times; review it for this wheel (%s)", fix.file, n, fix.why)
		}
		data = []byte(strings.Replace(string(data), fix.old, fix.new, 1))
		if err := os.WriteFile(path, data, 0o644); err != nil {
			return err
		}
		log.Printf("  fixed %s: %s", fix.file, fix.why)
	}
	return nil
}

// runtimeEnv is recorded in the manifest and applied to every vLLM start.
var runtimeEnv = map[string]string{
	// cuDNN sub-libraries are pruned (prune.go); only the tiny frontend stays
	// for torch_cuda.dll's static link.
	"CUDNN_LIB_CONFIG": "GRAPH_JIT_ONLY",
	// Prebuilt FlashInfer sampling kernels are not bundled; vLLM's own
	// sampler is used instead of compiling FlashInfer on the user's machine.
	"VLLM_USE_FLASHINFER_SAMPLER": "0",
	// This runtime uses short AOT paths and mega standalone AOT artifacts for
	// sub-second warm compilation loads.
	"VLLM_USE_AOT_COMPILE":       "1",
	"VLLM_USE_MEGA_AOT_ARTIFACT": "1",
	// Reuse profiled KV-cache sizing on subsequent starts, skipping redundant
	// memory profiling and double CUDA-graph capture.
	"VLLM_ENABLE_STARTUP_PLAN": "1",
	// Production kernels do not need compiler IR or source line tables.
	"TRITON_STORE_BINARY_ONLY": "1",
	"TRITON_DISABLE_LINE_INFO": "1",
	"TRITON_CACHE_MANAGER":     "translocal_vllm.triton_cache:TranslationKernelCache",
}

func main() {
	out := flag.String("out", "runtime", "output folder; must not exist")
	cache := flag.String("cache", ".cache", "download cache folder")
	uv := flag.String("uv", "", "path to uv.exe (default: from PATH)")
	mirror := flag.String("mirror", "official", "package sources: official or cn")
	update := flag.Bool("update", false, "only re-apply source fixes and the plugin to the existing -out runtime, then smoke-test it")
	flag.Parse()
	log.SetFlags(0)
	if *update {
		if err := updateRuntime(*out); err != nil {
			log.Fatal("buildruntime: ", err)
		}
		return
	}
	if indexes[*mirror] == nil {
		log.Fatalf("buildruntime: unknown -mirror %q", *mirror)
	}
	if err := build(*out, *cache, *uv, indexes[*mirror]); err != nil {
		log.Fatal("buildruntime: ", err)
	}
}

func build(out, cache, uv string, index []string) error {
	out, _ = filepath.Abs(out)
	cache, _ = filepath.Abs(cache)
	if _, err := os.Stat(out); err == nil {
		return fmt.Errorf("%s already exists; remove it first", out)
	}
	if uv == "" {
		var err error
		if uv, err = exec.LookPath("uv"); err != nil {
			return errors.New("uv not found; install it or pass -uv")
		}
	}
	staging := out + ".staging"
	os.RemoveAll(staging)

	log.Println("installing standalone CPython", pythonVersion)
	pythons := filepath.Join(cache, "python")
	if err := run(uv, "python", "install", pythonVersion, "--install-dir", pythons, "--no-bin"); err != nil {
		return err
	}
	base, err := findPython(pythons, pythonVersion)
	if err != nil {
		return err
	}
	if err := copyTree(base, staging); err != nil {
		return err
	}
	python := filepath.Join(staging, "python.exe")

	wheel, err := fetchWheel(cache)
	if err != nil {
		return err
	}
	log.Println("installing vLLM and dependencies")
	reqs, _ := filepath.Abs(filepath.Join("tools", "buildruntime", "requirements.txt"))
	args := append([]string{"pip", "install", "--python", python, "--break-system-packages", "--link-mode", "copy"}, index...)
	if err := run(uv, append(args, wheel, "-r", reqs)...); err != nil {
		return err
	}
	if err := applySourceFixes(staging, false); err != nil {
		return err
	}
	if err := installPlugin(staging); err != nil {
		return err
	}
	log.Println("pruning")
	if err := prune(staging); err != nil {
		return err
	}
	if err := writeManifest(python, staging); err != nil {
		return err
	}
	log.Println("smoke test")
	if err := smoke(python); err != nil {
		return err
	}
	if err := precompile(python); err != nil {
		return err
	}
	if err := os.Rename(staging, out); err != nil {
		return err
	}
	size, files := treeSize(out)
	log.Printf("runtime ready: %s (%d files, %.2f GiB)", out, files, float64(size)/(1<<30))
	return nil
}

// updateRuntime refreshes a built runtime with the current fixes and plugin,
// for development.
func updateRuntime(dir string) error {
	// The code bundle holds the old sources; precompile rebuilds it.
	if err := os.Remove(filepath.Join(dir, "translocal-code.bin")); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if err := applySourceFixes(dir, true); err != nil {
		return err
	}
	if err := installPlugin(dir); err != nil {
		return err
	}
	python := filepath.Join(dir, "python.exe")
	if err := smoke(python); err != nil {
		return err
	}
	if err := precompile(python); err != nil {
		return err
	}
	return writeManifest(python, dir)
}

func run(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("%s %s: %w", filepath.Base(name), strings.Join(args[:min(2, len(args))], " "), err)
	}
	return nil
}

// findPython returns the folder of the uv-managed CPython install.
func findPython(dir, version string) (string, error) {
	matches, _ := filepath.Glob(filepath.Join(dir, "cpython-"+version+".*-windows-x86_64-none"))
	sort.Strings(matches)
	if len(matches) == 0 {
		return "", fmt.Errorf("no CPython %s found in %s", version, dir)
	}
	return matches[len(matches)-1], nil
}

// fetchWheel downloads the pinned vLLM wheel once, resuming an interrupted
// download, and verifies it.
func fetchWheel(cache string) (string, error) {
	path := filepath.Join(cache, "wheels", vllmWheelName)
	if sum, err := fileSHA256(path); err == nil && sum == vllmWheelSHA {
		return path, nil
	}
	log.Println("downloading", vllmWheelName)
	os.MkdirAll(filepath.Dir(path), 0o755)
	tmp := path + ".part"
	f, err := os.OpenFile(tmp, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return "", err
	}
	offset, _ := f.Seek(0, io.SeekEnd)
	req, _ := http.NewRequest(http.MethodGet, vllmWheelURL, nil)
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		f.Close()
		return "", err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusPartialContent:
	case resp.StatusCode == http.StatusOK:
		f.Truncate(0) // the server ignored Range; start over
		f.Seek(0, io.SeekStart)
	default:
		f.Close()
		return "", fmt.Errorf("download %s: HTTP %d", vllmWheelURL, resp.StatusCode)
	}
	_, err = io.Copy(f, resp.Body)
	f.Close()
	if err != nil {
		return "", fmt.Errorf("download interrupted (run again to resume): %w", err)
	}
	if sum, _ := fileSHA256(tmp); sum != vllmWheelSHA {
		os.Remove(tmp)
		return "", fmt.Errorf("%s: SHA-256 %s, want %s", vllmWheelName, sum, vllmWheelSHA)
	}
	return path, os.Rename(tmp, path)
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// installPlugin copies the translocal_vllm package and registers its vLLM
// entry point, without needing a build backend.
func installPlugin(root string) error {
	sp := filepath.Join(root, "Lib", "site-packages")
	if err := copyTree(filepath.Join("python", "translocal_vllm"), filepath.Join(sp, "translocal_vllm")); err != nil {
		return err
	}
	info := filepath.Join(sp, "translocal_vllm-1.0.dist-info")
	os.MkdirAll(info, 0o755)
	files := map[string]string{
		filepath.Join(info, "METADATA"):         "Metadata-Version: 2.1\nName: translocal-vllm\nVersion: 1.0\n",
		filepath.Join(info, "entry_points.txt"): "[vllm.general_plugins]\ntranslocal = translocal_vllm:register\n",
		// Every Python process of the runtime loads the code bundle, if
		// present, before anything else in site-packages (code_bundle.py).
		filepath.Join(sp, "_translocal.pth"): "import translocal_vllm.code_bundle as b; b.install()\n",
	}
	for path, text := range files {
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			return err
		}
	}
	return nil
}

func prune(root string) error {
	if err := stubLibraries(root); err != nil {
		return err
	}
	if err := pruneFatbins(root); err != nil {
		return err
	}
	removed := map[string]int64{}
	var victims []string
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		if reason, drop := exclude(filepath.ToSlash(rel)); drop {
			size, _ := treeSize(p)
			removed[reason] += size
			victims = append(victims, p)
			if d.IsDir() {
				return filepath.SkipDir
			}
		}
		return nil
	})
	if err := checkImports(root, victims); err != nil {
		return err
	}
	for _, p := range victims {
		if err := os.RemoveAll(p); err != nil {
			return err
		}
	}
	for reason, size := range removed {
		log.Printf("  pruned %-18s %8.1f MiB", reason, float64(size)/(1<<20))
	}
	return nil
}

// stubLibraries replaces each of stubbedLibraries with a stub exporting the
// functions the other binaries import from it (stubdll.go).
func stubLibraries(root string) error {
	sp := filepath.Join(root, "Lib", "site-packages")
	stubbed := map[string]string{} // lower-case file name -> path
	for _, rel := range stubbedLibraries {
		p := filepath.Join(sp, filepath.FromSlash(rel))
		stubbed[strings.ToLower(filepath.Base(p))] = p
	}
	imports := map[string]map[string]bool{}
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		ext := strings.ToLower(filepath.Ext(p))
		if err != nil || d.IsDir() || (ext != ".dll" && ext != ".pyd" && ext != ".exe") {
			return err
		}
		if _, ok := stubbed[strings.ToLower(d.Name())]; ok {
			return nil // the libraries' imports of each other go with them
		}
		f, err := pe.Open(p)
		if err != nil {
			return nil // not a PE file
		}
		defer f.Close()
		syms, _ := f.ImportedSymbols()
		for _, s := range syms {
			name, dll, _ := strings.Cut(s, ":")
			dll = strings.ToLower(dll)
			if _, ok := stubbed[dll]; ok {
				if imports[dll] == nil {
					imports[dll] = map[string]bool{}
				}
				imports[dll][name] = true
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	for dll, p := range stubbed {
		before, err := os.Stat(p)
		if err != nil {
			return fmt.Errorf("stubbed library missing: %w", err)
		}
		var names []string
		for n := range imports[dll] {
			names = append(names, n)
		}
		stub := stubDLL(filepath.Base(p), names)
		if err := os.WriteFile(p, stub, 0o644); err != nil {
			return err
		}
		log.Printf("  stubbed %-24s %8.1f MiB -> %d exports, %d KiB", filepath.Base(p),
			float64(before.Size())/(1<<20), len(names), len(stub)>>10)
	}
	return nil
}

// checkImports refuses to prune a DLL that a remaining DLL or extension
// module imports, unless a copy of it stays elsewhere in the runtime.
// Libraries loaded by name at run time are not visible here; the smoke and
// model tests cover those.
func checkImports(root string, victims []string) error {
	pruned := map[string]bool{}
	gone := map[string]bool{}
	for _, v := range victims {
		gone[v] = true
		filepath.WalkDir(v, func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.EqualFold(filepath.Ext(p), ".dll") {
				pruned[strings.ToLower(d.Name())] = true
			}
			return nil
		})
	}
	kept := map[string]bool{}
	var binaries []string
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if gone[p] {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if ext := strings.ToLower(filepath.Ext(p)); !d.IsDir() && (ext == ".dll" || ext == ".pyd") {
			kept[strings.ToLower(d.Name())] = true
			binaries = append(binaries, p)
		}
		return nil
	})
	var problems []string
	for _, b := range binaries {
		f, err := pe.Open(b)
		if err != nil {
			continue
		}
		libs, _ := f.ImportedLibraries()
		f.Close()
		for _, lib := range libs {
			lib = strings.ToLower(lib)
			if pruned[lib] && !kept[lib] {
				rel, _ := filepath.Rel(root, b)
				problems = append(problems, fmt.Sprintf("%s imports %s", rel, lib))
			}
		}
	}
	if len(problems) > 0 {
		return fmt.Errorf("pruning would break imports:\n  %s", strings.Join(problems, "\n  "))
	}
	return nil
}

func writeManifest(python, root string) error {
	cmd := exec.Command(python, "-I", "-c",
		`import json,sys,importlib.metadata as m; print(json.dumps({"python":sys.version.split()[0],"torch":m.version("torch"),"vllm":m.version("vllm")}))`)
	data, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("reading versions: %w", err)
	}
	var manifest map[string]any
	if err := json.Unmarshal(data, &manifest); err != nil {
		return err
	}
	manifest["env"] = runtimeEnv
	manifest["parallelStart"] = true
	text, _ := json.MarshalIndent(manifest, "", "  ")
	log.Printf("  %s", data)
	return os.WriteFile(filepath.Join(root, "translocal-runtime.json"), text, 0o644)
}

//go:embed precompile.py
var precompileScript string

// precompile writes bytecode for the modules the service imports, so the
// first start does not compile them (precompile.py).
func precompile(python string) error {
	log.Println("precompiling")
	return run(python, "-I", "--check-hash-based-pycs", "always", "-c", precompileScript)
}

// smoke imports the stack and checks CUDA works with the local driver.
func smoke(python string) error {
	return run(python, "-I", "--check-hash-based-pycs", "always", "-c", `
import torch, vllm, translocal_vllm
assert torch.cuda.is_available(), "CUDA unavailable"
import pathlib
bad = []
for p in pathlib.Path(vllm.__file__).parent.rglob("*.py"):
    try:
        compile(p.read_bytes(), str(p), "exec")
    except SyntaxError as e:
        bad.append(f"{p}: {e}")
assert not bad, ["vLLM sources that do not compile"] + bad
print("torch", torch.__version__, "vllm", vllm.__version__, "gpu", torch.cuda.get_device_name(0))
`)
}

func copyTree(src, dst string) error {
	return filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(src, p)
		target := filepath.Join(dst, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		in, err := os.Open(p)
		if err != nil {
			return err
		}
		defer in.Close()
		out, err := os.Create(target)
		if err != nil {
			return err
		}
		if _, err := io.Copy(out, in); err != nil {
			out.Close()
			return err
		}
		return out.Close()
	})
}

func treeSize(root string) (size int64, files int) {
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if info, err := d.Info(); err == nil {
				size += info.Size()
				files++
			}
		}
		return nil
	})
	return
}
