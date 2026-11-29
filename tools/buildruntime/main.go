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
        # Gate the thread on core handoff so it never contends for the GIL
        # before EngineCore wakes up.
        from concurrent.futures import ThreadPoolExecutor

        try:
            from translocal_vllm.parallel_start import (
                notify_core_started,
                wait_core_started,
            )
        except Exception:
            notify_core_started = lambda: None
            wait_core_started = lambda: None

        def build_renderer():
            wait_core_started()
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
            # Pre-import FastAPI routers and OpenAI serving handlers while
            # EngineCore initializes in its own process, so build_and_serve
            # is nearly instantaneous once the engine is ready.
            import importlib

            for mod in (
                "vllm.entrypoints.launchers.app",
                "vllm.entrypoints.launchers.api_server.app_state",
                "vllm.entrypoints.serve",
                "vllm.entrypoints.openai.models.api_router",
                "vllm.entrypoints.generate.structured_decisions.api_router",
                "vllm.entrypoints.generate.api_router",
                "vllm.entrypoints.openai.chat_completion.api_router",
                "vllm.entrypoints.openai.chat_completion.serving",
                "vllm.entrypoints.openai.chat_completion.batch_serving",
                "vllm.entrypoints.openai.responses.api_router",
                "vllm.entrypoints.openai.responses.serving",
                "vllm.entrypoints.openai.completion.api_router",
                "vllm.entrypoints.openai.completion.serving",
                "vllm.entrypoints.anthropic.api_router",
                "vllm.entrypoints.anthropic.serving",
                "vllm.entrypoints.cohere.api_router",
                "vllm.entrypoints.generate.generative_scoring.api_router",
                "vllm.entrypoints.generate.generative_scoring.serving",
                "vllm.entrypoints.serve.elastic_ep.api_router",
                "vllm.entrypoints.scale_out.factories",
            ):
                try:
                    importlib.import_module(mod)
                except Exception:
                    pass
            return renderer

        with ThreadPoolExecutor(1, thread_name_prefix="renderer") as pool:
            pending_renderer = pool.submit(build_renderer)
            try:
                self.engine_core = EngineCoreClient.make_async_mp_client(
                    vllm_config=vllm_config,
                    executor_class=executor_class,
                    log_stats=self.log_stats,
                    client_addresses=client_addresses,
                    client_count=client_count,
                    client_index=client_index,
                )
            finally:
                notify_core_started()
            self.renderer = renderer = pending_renderer.result()
        renderer.start_mm_warmup_in_background()

        # Convert EngineInput --> EngineCoreRequest.`,
		why: "load the tokenizer and pre-import HTTP serving routers after EngineCore wakes so the frontend never steals the GIL before handoff",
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
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # still need a profile run which compiles the model for
            # max_num_batched_tokens
            with set_current_vllm_config(self.vllm_config):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )`,
		new: `        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # still need a profile run which compiles the model for
            # max_num_batched_tokens; uncompiled non-MoE text models have
            # nothing to compile and warmup_kernels + capture_model size all
            # kernels/workspaces before lock_workspace().
            if (
                self.compilation_config.mode != CompilationMode.NONE
                or self.model_config.is_moe
                or self.model_runner.supports_mm_inputs
            ):
                with set_current_vllm_config(self.vllm_config):
                    self.model_runner.profile_run(
                        randomize_inputs=self.randomize_dummy_inputs
                    )`,
		why: "skip redundant profile_run on startup_plan warm boots when compilation mode is NONE",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            # Workspaces (e.g. the MoE workspace) grow in steps during this pass,
            # freeing each smaller buffer. Without a split limit, a later small
            # allocation can be carved out of a freed multi-GiB block and pin the
            # whole segment past the empty_cache() in memory_profiling, so it is
            # counted as consumed and taken from the KV cache. Blocks above the
            # limit are never split, so they stay releasable. Exits before
            # memory_profiling measures, restoring the original limit.
            self._scoped_allocator_max_split(max_split_size_mb=20),
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.profile_run(randomize_inputs=self.randomize_dummy_inputs)`,
		new: `        from vllm.compilation.counter import compilation_counter

        compiles_before = (
            compilation_counter.num_inductor_compiles
            + compilation_counter.num_aot_artifacts_saved
        )
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            # Workspaces (e.g. the MoE workspace) grow in steps during this pass,
            # freeing each smaller buffer. Without a split limit, a later small
            # allocation can be carved out of a freed multi-GiB block and pin the
            # whole segment past the empty_cache() in memory_profiling, so it is
            # counted as consumed and taken from the KV cache. Blocks above the
            # limit are never split, so they stay releasable. Exits before
            # memory_profiling measures, restoring the original limit.
            self._scoped_allocator_max_split(max_split_size_mb=20),
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.profile_run(randomize_inputs=self.randomize_dummy_inputs)

        if (
            compilation_counter.num_inductor_compiles
            + compilation_counter.num_aot_artifacts_saved
            > compiles_before
        ):
            # Cold torch.compile leaves a temporary ~0.9 GiB peak-memory spike
            # during tracing/compilation. Re-profile once compiled (~0.2 s) so
            # both this cold boot and the persisted startup plan get full KV capacity.
            with (
                memory_profiling(
                    self.init_snapshot,
                    weights_memory=int(self.model_runner.model_memory_usage),
                ) as profile_result,
                self._scoped_allocator_max_split(max_split_size_mb=20),
                set_current_vllm_config(self.vllm_config),
            ):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )`,
		why: "re-measure memory cleanly after a cold torch.compile so Cold #1 gets full KV cache and persists startup_plan immediately (saves ~4 s on Warm #1)",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        # Eagerly trigger inductor's once-per-process lazy inits during
        # warmup (rather than on a later compile cache-miss at runtime).
        c_config = self.compilation_config
        if c_config.mode != CompilationMode.NONE and c_config.backend == "inductor":
            from vllm.compilation.compiler_interface import (
                trigger_inductor_lazy_init,
            )

            trigger_inductor_lazy_init(self.device)`,
		new: `        # Eagerly trigger inductor's once-per-process lazy inits during
        # warmup unless everything came from standalone AOT cache.
        c_config = self.compilation_config
        if c_config.mode != CompilationMode.NONE and c_config.backend == "inductor":
            from vllm.compilation.counter import compilation_counter

            if (
                compilation_counter.num_aot_artifacts_loaded == 0
                or compilation_counter.num_inductor_compiles > 0
            ):
                from vllm.compilation.compiler_interface import (
                    trigger_inductor_lazy_init,
                )

                trigger_inductor_lazy_init(self.device)`,
		why: "skip inductor lazy-init (~115 ms) on warm starts that hit the standalone AOT cache",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        # Freeze the worker heap so the GC won't scan static objects
        # (model weights, KV caches, CUDA graphs) during inference.
        freeze_gc_heap()`,
		new: `        # Freeze the worker heap so the GC won't scan static objects
        # (model weights, KV caches, CUDA graphs) during inference.
        # capture_model() already ran a full gc.collect() in its context exit,
        # so only collect gen0 before freezing to avoid a duplicate full scan.
        if not self.model_config.enforce_eager:
            gc.collect(0)
            gc.freeze()
        else:
            freeze_gc_heap()`,
		why: "avoid duplicate full-heap gc.collect() right after capture_model() (~150 ms)",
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
	{
		file: "vllm/config/compilation.py",
		old: `import vllm.envs as envs
from vllm.compilation.passes.inductor_pass import CallableInductorPass, InductorPass
from vllm.config.utils import (`,
		new: `import vllm.envs as envs
from vllm.config.utils import (`,
		why: "defer importing vllm.compilation.passes.inductor_pass (and torch._inductor) until inductor_passes is non-empty",
	},
	{
		file: "vllm/config/compilation.py",
		old: `        for k, v in self.inductor_passes.items():
            if not isinstance(v, str):`,
		new: `        if self.inductor_passes:
            from vllm.compilation.passes.inductor_pass import (
                CallableInductorPass,
                InductorPass,
            )

        for k, v in self.inductor_passes.items():
            if not isinstance(v, str):`,
		why: "import InductorPass / CallableInductorPass lazily when custom inductor_passes are configured",
	},
	{
		file: "vllm/config/compilation.py",
		old: `            from torch._inductor import config as inductor_config

            # use horizontal fusion, which is useful for fusing qk-norm and
            # qk-rope when query and key have different shapes.
            self.inductor_compile_config["combo_kernels"] = True

            deterministic = self.inductor_compile_config.get(
                "deterministic", getattr(inductor_config, "deterministic", False)
            )
            self.inductor_compile_config["benchmark_combo_kernel"] = not deterministic`,
		new: `            import os
            import sys

            # use horizontal fusion, which is useful for fusing qk-norm and
            # qk-rope when query and key have different shapes.
            self.inductor_compile_config["combo_kernels"] = True

            inductor_config = sys.modules.get("torch._inductor.config")
            deterministic = self.inductor_compile_config.get(
                "deterministic",
                getattr(inductor_config, "deterministic", False)
                if inductor_config is not None
                else os.getenv("TORCHINDUCTOR_DETERMINISTIC") == "1",
            )
            self.inductor_compile_config["benchmark_combo_kernel"] = not deterministic`,
		why: "read TORCHINDUCTOR_DETERMINISTIC without eagerly importing torch._inductor (~0.7 s per process)",
	},
	{
		file: "vllm/v1/worker/ubatch_utils.py",
		old: `from vllm.platforms import current_platform
from vllm.utils.deep_gemm import set_num_sms as deep_gemm_set_num_sms
from vllm.utils.import_utils import has_deep_gemm`,
		new: `from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_gemm`,
		why: "defer importing vllm.utils.deep_gemm until DeepGEMM SM control is actually used",
	},
	{
		file: "vllm/v1/worker/ubatch_utils.py",
		old: `    if has_deep_gemm() and comm_sms > 0:
        set_compute_sms = lambda sms: deep_gemm_set_num_sms(sms)`,
		new: `    if has_deep_gemm() and comm_sms > 0:
        from vllm.utils.deep_gemm import set_num_sms as deep_gemm_set_num_sms

        set_compute_sms = lambda sms: deep_gemm_set_num_sms(sms)`,
		why: "lazily import deep_gemm_set_num_sms only when DeepGEMM is present",
	},
	{
		file: "vllm/utils/deep_gemm.py",
		old: `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: list[int] = DEFAULT_BLOCK_SIZE, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:`,
		new: `_per_block_cast_to_fp8_compiled = None


def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: list[int] = DEFAULT_BLOCK_SIZE, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    global _per_block_cast_to_fp8_compiled
    if _per_block_cast_to_fp8_compiled is None:
        _per_block_cast_to_fp8_compiled = torch.compile(
            _per_block_cast_to_fp8_impl,
            dynamic=True,
            backend=current_platform.simple_compile_backend,
        )
    return _per_block_cast_to_fp8_compiled(x, block_size, use_ue8m0)


def _per_block_cast_to_fp8_impl(
    x: torch.Tensor, block_size: list[int] = DEFAULT_BLOCK_SIZE, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:`,
		why: "defer @torch.compile on per_block_cast_to_fp8 until first call so importing deep_gemm does not pull torch._inductor (~1.17 s)",
	},
	{
		file: "vllm/model_executor/layers/vocab_parallel_embedding.py",
		old: `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:`,
		new: `_get_masked_input_and_mask_compiled = None


def get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _get_masked_input_and_mask_compiled
    if _get_masked_input_and_mask_compiled is None:
        _get_masked_input_and_mask_compiled = torch.compile(
            _get_masked_input_and_mask_impl,
            dynamic=True,
            backend=current_platform.simple_compile_backend,
        )
    return _get_masked_input_and_mask_compiled(
        input_,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )


def _get_masked_input_and_mask_impl(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:`,
		why: "defer @torch.compile on TP-only get_masked_input_and_mask until first call so single-GPU uncompiled models never import torch._inductor",
	},
	{
		file: "vllm/v1/sample/ops/logprobs.py",
		old: `@torch.compile(backend=current_platform.simple_compile_backend)
def batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:`,
		new: `_batched_count_greater_than_compiled = None


def batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    global _batched_count_greater_than_compiled
    if _batched_count_greater_than_compiled is None:
        _batched_count_greater_than_compiled = torch.compile(
            _batched_count_greater_than_impl,
            backend=current_platform.simple_compile_backend,
        )
    return _batched_count_greater_than_compiled(x, values)


def _batched_count_greater_than_impl(
    x: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:`,
		why: "defer @torch.compile on batched_count_greater_than until first call",
	},
	{
		file: "vllm/v1/sample/ops/topk_topp_sampler.py",
		old: `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def compiled_random_sample(logits: torch.Tensor) -> torch.Tensor:`,
		new: `_compiled_random_sample_fn = None


def compiled_random_sample(logits: torch.Tensor) -> torch.Tensor:
    global _compiled_random_sample_fn
    if _compiled_random_sample_fn is None:
        _compiled_random_sample_fn = torch.compile(
            _compiled_random_sample_impl,
            dynamic=True,
            backend=current_platform.simple_compile_backend,
        )
    return _compiled_random_sample_fn(logits)


def _compiled_random_sample_impl(logits: torch.Tensor) -> torch.Tensor:`,
		why: "defer @torch.compile on compiled_random_sample until first call",
	},
	{
		file: "vllm/v1/spec_decode/utils.py",
		old: `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def update_num_computed_tokens_for_batch_change(
    num_computed_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    valid_sampled_token_count: torch.Tensor,
    prev_num_draft_tokens: torch.Tensor,
    cpu_num_computed_tokens: torch.Tensor,
) -> None:`,
		new: `_update_num_computed_tokens_compiled = None


def update_num_computed_tokens_for_batch_change(
    num_computed_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    valid_sampled_token_count: torch.Tensor,
    prev_num_draft_tokens: torch.Tensor,
    cpu_num_computed_tokens: torch.Tensor,
) -> None:
    global _update_num_computed_tokens_compiled
    if _update_num_computed_tokens_compiled is None:
        _update_num_computed_tokens_compiled = torch.compile(
            _update_num_computed_tokens_impl,
            dynamic=True,
            backend=current_platform.simple_compile_backend,
        )
    return _update_num_computed_tokens_compiled(
        num_computed_tokens,
        num_accepted_tokens,
        prev_positions,
        valid_sampled_token_count,
        prev_num_draft_tokens,
        cpu_num_computed_tokens,
    )


def _update_num_computed_tokens_impl(
    num_computed_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    valid_sampled_token_count: torch.Tensor,
    prev_num_draft_tokens: torch.Tensor,
    cpu_num_computed_tokens: torch.Tensor,
) -> None:`,
		why: "defer @torch.compile on update_num_computed_tokens_for_batch_change until first call",
	},
	{
		file: "vllm/entrypoints/launchers/cli_args.py",
		old: `from vllm.engine.arg_utils import AsyncEngineArgs, optional_type
from vllm.entrypoints.anthropic.protocol import (
    AnthropicDisabledThinkingEffortOption,
)
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatTemplateContentFormatOption,
    validate_chat_template,
)
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.tool_strict_level import ToolStrictLevelName
from vllm.utils.argparse_utils import FlexibleArgumentParser`,
		new: `from vllm.engine.arg_utils import AsyncEngineArgs, optional_type
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatTemplateContentFormatOption,
    validate_chat_template,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

AnthropicDisabledThinkingEffortOption = Literal[
    "auto", "none", "low", "medium", "high", "xhigh", "max"
]
ToolStrictLevelName = Literal["auto", "function", "parameter"]`,
		why: "avoid importing anthropic.protocol and vllm.tool_parsers during CLI arg parsing (~0.5 s)",
	},
	{
		file: "vllm/entrypoints/launchers/cli_args.py",
		old: `        # Special case: Tool call parser shows built-in options.
        valid_tool_parsers = list(ToolParserManager.list_registered())
        parsers_str = ",".join(valid_tool_parsers)
        frontend_kwargs["tool_call_parser"]["metavar"] = (
            f"{{{parsers_str}}} or name registered in --tool-parser-plugin"
        )`,
		new: `        # Special case: Tool call parser shows built-in options for --help.
        import sys

        if any(arg == "-h" or arg.startswith("--help") for arg in sys.argv[1:]):
            from vllm.tool_parsers import ToolParserManager

            valid_tool_parsers = list(ToolParserManager.list_registered())
            parsers_str = ",".join(valid_tool_parsers)
            frontend_kwargs["tool_call_parser"]["metavar"] = (
                f"{{{parsers_str}}} or name registered in --tool-parser-plugin"
            )
        else:
            frontend_kwargs["tool_call_parser"]["metavar"] = (
                "TOOL_PARSER or name registered in --tool-parser-plugin"
            )`,
		why: "enumerate registered tool parsers only when --help is requested",
	},
	{
		file: "vllm/entrypoints/launchers/launcher.py",
		old: `from vllm.logger import init_logger
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.tracing import instrument`,
		new: `from vllm.logger import init_logger
from vllm.tracing import instrument`,
		why: "lazily import ToolParserManager and ReasoningParserManager only when tool/reasoning flags are set",
	},
	{
		file: "vllm/entrypoints/launchers/launcher.py",
		old: `def validate_api_server_args(args):
    valid_tool_parses = ToolParserManager.list_registered()
    if args.enable_auto_tool_choice and args.tool_call_parser not in valid_tool_parses:
        raise KeyError(
            f"invalid tool call parser: {args.tool_call_parser} "
            f"(chose from {{ {','.join(valid_tool_parses)} }})"
        )

    valid_reasoning_parsers = ReasoningParserManager.list_registered()
    if (
        reasoning_parser := args.structured_outputs_config.reasoning_parser
    ) and reasoning_parser not in valid_reasoning_parsers:
        raise KeyError(
            f"invalid reasoning parser: {reasoning_parser} "
            f"(chose from {{ {','.join(valid_reasoning_parsers)} }})"
        )


@instrument(span_name="API server setup")
def setup_server(args, *, reuse_port: bool):
    """Validate API server args and create the server socket."""
    log_version_and_model(logger, VLLM_VERSION, args.model)
    log_non_default_args(args)

    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        ToolParserManager.import_tool_parser(args.tool_parser_plugin)

    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)`,
		new: `def validate_api_server_args(args):
    if args.enable_auto_tool_choice:
        from vllm.tool_parsers import ToolParserManager

        valid_tool_parses = ToolParserManager.list_registered()
        if args.tool_call_parser not in valid_tool_parses:
            raise KeyError(
                f"invalid tool call parser: {args.tool_call_parser} "
                f"(chose from {{ {','.join(valid_tool_parses)} }})"
            )

    if reasoning_parser := args.structured_outputs_config.reasoning_parser:
        from vllm.reasoning import ReasoningParserManager

        valid_reasoning_parsers = ReasoningParserManager.list_registered()
        if reasoning_parser not in valid_reasoning_parsers:
            raise KeyError(
                f"invalid reasoning parser: {reasoning_parser} "
                f"(chose from {{ {','.join(valid_reasoning_parsers)} }})"
            )


@instrument(span_name="API server setup")
def setup_server(args, *, reuse_port: bool):
    """Validate API server args and create the server socket."""
    log_version_and_model(logger, VLLM_VERSION, args.model)
    log_non_default_args(args)

    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        from vllm.tool_parsers import ToolParserManager

        ToolParserManager.import_tool_parser(args.tool_parser_plugin)

    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        from vllm.reasoning import ReasoningParserManager

        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)`,
		why: "avoid importing tool_parsers and reasoning parsers on startup unless configured",
	},
	{
		file: "vllm/entrypoints/launchers/api_server/entry.py",
		old: `from vllm.logger import configure_logging_from_args, init_logger
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.usage.usage_lib import UsageContext
from vllm.utils.system_utils import decorate_logs

from ..app import build_app
from ..launcher import serve_http, setup_server
from ..utils.server_utils import get_uvicorn_log_config
from .app_state import init_app_state`,
		new: `from vllm.logger import configure_logging_from_args, init_logger
from vllm.usage.usage_lib import UsageContext
from vllm.utils.system_utils import decorate_logs

from ..launcher import setup_server`,
		why: "defer importing FastAPI app, app_state, tool_parsers, and reasoning parsers until after EngineCore wakes (overlapped in background thread)",
	},
	{
		file: "vllm/entrypoints/launchers/api_server/entry.py",
		old: `    # Get uvicorn log config (from file or with endpoint filter)
    log_config = get_uvicorn_log_config(args)`,
		new: `    from ..app import build_app
    from ..launcher import serve_http
    from ..utils.server_utils import get_uvicorn_log_config
    from .app_state import init_app_state

    # Get uvicorn log config (from file or with endpoint filter)
    log_config = get_uvicorn_log_config(args)`,
		why: "import HTTP app builders inside build_and_serve after EngineCore is ready",
	},
	{
		file: "vllm/entrypoints/launchers/api_server/entry.py",
		old: `    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        ToolParserManager.import_tool_parser(args.tool_parser_plugin)

    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)`,
		new: `    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        from vllm.tool_parsers import ToolParserManager

        ToolParserManager.import_tool_parser(args.tool_parser_plugin)

    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        from vllm.reasoning import ReasoningParserManager

        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)`,
		why: "lazily import ToolParserManager and ReasoningParserManager only when parser plugins are configured",
	},
	{
		file: "vllm/entrypoints/serve/utils/api_utils.py",
		old: `from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask, BackgroundTasks

from vllm import envs
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.generate.base.protocol import StreamOptions`,
		new: `from typing import TYPE_CHECKING, Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask, BackgroundTasks

from vllm import envs
from vllm.engine.arg_utils import EngineArgs

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import StreamOptions`,
		why: "keep type-only StreamOptions out of early APIServer imports",
	},
	{
		file: "vllm/entrypoints/serve/utils/api_utils.py",
		old: `def should_include_usage(
    stream_options: StreamOptions | None, enable_force_include_usage: bool
) -> tuple[bool, bool]:`,
		new: `def should_include_usage(
    stream_options: "StreamOptions | None", enable_force_include_usage: bool
) -> tuple[bool, bool]:`,
		why: "quote type-only StreamOptions annotation",
	},
	{
		file: "vllm/model_executor/layers/quantization/__init__.py",
		old: `def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(f"Invalid quantization method: {quantization}")`,
		new: `def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(f"Invalid quantization method: {quantization}")

    if quantization in _CUSTOMIZED_METHOD_TO_QUANT_CONFIG:
        return _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization]

    # Fast-path lazy dispatch so selecting one quantization scheme does not
    # eagerly import all ~20 quantization backends (saves ~0.35 s per process).
    if quantization == "compressed-tensors":
        from .compressed_tensors.compressed_tensors import CompressedTensorsConfig

        return CompressedTensorsConfig
    if quantization == "fp8":
        from .fp8 import Fp8Config

        return Fp8Config
    if quantization in ("awq", "awq_marlin", "auto_awq"):
        from .auto_awq import AutoAWQConfig

        return AutoAWQConfig
    if quantization in ("auto_gptq", "gptq", "gptq_marlin"):
        from .auto_gptq import AutoGPTQConfig

        return AutoGPTQConfig
    if quantization in ("modelopt", "modelopt_fp4", "modelopt_mxfp8", "modelopt_mixed", "mxfp8"):
        from .modelopt import (
            ModelOptFp8Config,
            ModelOptMixedPrecisionConfig,
            ModelOptMxFp8Config,
            ModelOptNvFp4Config,
        )

        return {
            "modelopt": ModelOptFp8Config,
            "modelopt_fp4": ModelOptNvFp4Config,
            "modelopt_mxfp8": ModelOptMxFp8Config,
            "modelopt_mixed": ModelOptMixedPrecisionConfig,
            "mxfp8": ModelOptMxFp8Config,
        }[quantization]`,
		why: "dispatch common quantization methods lazily instead of importing all ~20 backends on every startup",
	},
	{
		file: "vllm/distributed/parallel_state.py",
		old: `            for ranks in group_ranks:
                device_group = torch.distributed.new_group(
                    ranks,
                    backend=torch_distributed_backend,
                    timeout=device_timeout,
                )
                # a group with ` + "`gloo`" + ` backend, to allow direct coordination between
                # processes through the CPU.
                with suppress_stdout():
                    cpu_group = torch.distributed.new_group(
                        ranks, backend="gloo", timeout=timeout
                    )
                if self.rank in ranks:
                    self.ranks = ranks
                    self.world_size = len(ranks)
                    self.rank_in_group = ranks.index(self.rank)
                    self_device_group = device_group
                    self_cpu_group = cpu_group`,
		new: `            if (
                len(group_ranks) == 1
                and len(group_ranks[0]) == 1
                and torch.distributed.get_world_size() == 1
            ):
                ranks = group_ranks[0]
                self.ranks = ranks
                self.world_size = 1
                self.rank_in_group = 0
                self_device_group = torch.distributed.group.WORLD
                self_cpu_group = torch.distributed.group.WORLD
            else:
                for ranks in group_ranks:
                    device_group = torch.distributed.new_group(
                        ranks,
                        backend=torch_distributed_backend,
                        timeout=device_timeout,
                    )
                    # a group with ` + "`gloo`" + ` backend, to allow direct coordination between
                    # processes through the CPU.
                    with suppress_stdout():
                        cpu_group = torch.distributed.new_group(
                            ranks, backend="gloo", timeout=timeout
                        )
                    if self.rank in ranks:
                        self.ranks = ranks
                        self.world_size = len(ranks)
                        self.rank_in_group = ranks.index(self.rank)
                        self_device_group = device_group
                        self_cpu_group = cpu_group`,
		why: "reuse torch.distributed.group.WORLD on single-GPU startup instead of creating 12 redundant Gloo process groups (~200 ms)",
	},
	{
		file: "vllm/distributed/parallel_state.py",
		old: `        if hasattr(self, "device_group"):
            torch.distributed.destroy_process_group(self.device_group)
            del self.device_group
        if hasattr(self, "cpu_group"):
            torch.distributed.destroy_process_group(self.cpu_group)
            del self.cpu_group`,
		new: `        if hasattr(self, "device_group"):
            if self.device_group is not torch.distributed.group.WORLD:
                torch.distributed.destroy_process_group(self.device_group)
            del self.device_group
        if hasattr(self, "cpu_group"):
            if self.cpu_group is not torch.distributed.group.WORLD:
                torch.distributed.destroy_process_group(self.cpu_group)
            del self.cpu_group`,
		why: "do not destroy shared WORLD process group during single-GPU GroupCoordinator teardown",
	},
	{
		file: "vllm/model_executor/model_loader/default_loader.py",
		old: `                    weights_iterator = safetensors_weights_iterator(
                        hf_weights_files,
                        self.load_config.use_tqdm_on_load,
                        self.load_config.safetensors_load_strategy,
                        local_expert_ids=self.local_expert_ids,
                        safetensors_prefetch_num_threads=(
                            self.load_config.safetensors_prefetch_num_threads
                        ),
                        safetensors_prefetch_block_size=(
                            self.load_config.safetensors_prefetch_block_size
                        ),
                    )`,
		new: `                    weights_iterator = safetensors_weights_iterator(
                        hf_weights_files,
                        self.load_config.use_tqdm_on_load,
                        self.load_config.safetensors_load_strategy,
                        local_expert_ids=self.local_expert_ids,
                        safetensors_prefetch_num_threads=(
                            self.load_config.safetensors_prefetch_num_threads
                        ),
                        safetensors_prefetch_block_size=(
                            self.load_config.safetensors_prefetch_block_size
                        ),
                        is_unused_weight=source.is_unused_weight,
                    )`,
		why: "pass is_unused_weight into safetensors_weights_iterator so unused visual/MTP tensors are skipped before f.get_tensor()",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `def safetensors_weights_iterator(
    hf_weights_files: list[str],
    use_tqdm_on_load: bool,
    safetensors_load_strategy: str | None = None,
    local_expert_ids: set[int] | None = None,
    *,
    safetensors_prefetch_num_threads: int = DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
    safetensors_prefetch_block_size: int = DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
) -> Generator[tuple[str, torch.Tensor], None, None]:`,
		new: `def safetensors_weights_iterator(
    hf_weights_files: list[str],
    use_tqdm_on_load: bool,
    safetensors_load_strategy: str | None = None,
    local_expert_ids: set[int] | None = None,
    *,
    safetensors_prefetch_num_threads: int = DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
    safetensors_prefetch_block_size: int = DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
    is_unused_weight=None,
) -> Generator[tuple[str, torch.Tensor], None, None]:`,
		why: "accept is_unused_weight filter in safetensors_weights_iterator",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `            for name, param in state_dict.items():
                if not should_skip_weight(name, local_expert_ids):
                    yield name, param`,
		new: `            for name, param in state_dict.items():
                if not should_skip_weight(name, local_expert_ids) and not (
                    is_unused_weight is not None and is_unused_weight(name)
                ):
                    yield name, param`,
		why: "skip unused checkpoint weights in eager safetensors strategy",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():  # noqa: SIM118
                    if should_skip_weight(name, local_expert_ids):
                        continue
                    param = f.get_tensor(name)
                    yield name, param`,
		new: `            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():  # noqa: SIM118
                    if should_skip_weight(name, local_expert_ids) or (
                        is_unused_weight is not None and is_unused_weight(name)
                    ):
                        continue
                    param = f.get_tensor(name)
                    yield name, param`,
		why: "skip unused checkpoint tensors before faulting pages in f.get_tensor()",
	},
	{
		file: "vllm/model_executor/models/qwen3_5.py",
		old: `    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)`,
		new: `    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if name.startswith("mtp."):
            return True
        if type(self.visual) is nn.Module and name.startswith(
            ("model.visual.", "visual.")
        ):
            return True
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)`,
		why: "skip loading ~700 MB of unused vision-tower and MTP weights in --language-model-only mode",
	},
	{
		file: "vllm/model_executor/models/qwen3_5_mtp.py",
		old: `    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return not name.startswith("mtp.") and not any(
            key in name for key in ["embed_tokens", "lm_head"]
        )`,
		new: `    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if name.startswith("mtp."):
            return False
        if not getattr(self, "has_own_embed_tokens", False) and not getattr(
            self, "has_own_lm_head", False
        ):
            return True
        return not any(key in name for key in ["embed_tokens", "lm_head"])`,
		why: "skip opening the 3 GB base model shard during MTP loading since load_eagle_model replaces embed_tokens and lm_head with the target's (~0.45 s)",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py",
		old: `        # Check for mismatched weight global scales
        if torch.unique(layer.weight_global_scale).numel() != 1:`,
		new: `        # Check for mismatched weight global scales
        if (
            layer.weight_global_scale.numel() > 1
            and (
                layer.weight_global_scale.min() != layer.weight_global_scale.max()
            ).item()
        ):`,
		why: "avoid 200+ CUDA torch.unique sorts during NVFP4 weight post-processing (~160 ms)",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py",
		old: `        if not self.use_a16:
            if torch.unique(layer.input_global_scale).numel() != 1:`,
		new: `        if not self.use_a16:
            if (
                layer.input_global_scale.numel() > 1
                and (
                    layer.input_global_scale.min() != layer.input_global_scale.max()
                ).item()
            ):`,
		why: "avoid CUDA torch.unique sorts on NVFP4 input global scales",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/nvfp4_utils.py",
		old: `    padded = torch.zeros(
        (B, M_padded, K_padded), dtype=scale.dtype, device=scale.device
    )
    padded[:B, :M, :K] = scale`,
		new: `    if M == M_padded and K == K_padded:
        padded = scale
    else:
        padded = torch.zeros(
            (B, M_padded, K_padded), dtype=scale.dtype, device=scale.device
        )
        padded[:B, :M, :K] = scale`,
		why: "skip redundant zero-allocation and copy in swizzle_blockscale when scale dimensions are already aligned",
	},
	{
		file: "vllm/entrypoints/launchers/utils/server_utils.py",
		old: `        # Mark the startup heap as static so that it's ignored by GC.
        # Reduces pause times of oldest generation collections.
        freeze_gc_heap()`,
		new: `        # Mark the startup heap as static after the server starts accepting
        # requests so /health does not wait ~215 ms on a full GC traversal.
        asyncio.get_running_loop().call_later(1.0, freeze_gc_heap)`,
		why: "defer APIServer freeze_gc_heap() until after HTTP listener is ready (~215 ms)",
	},
	{
		file: "vllm/utils/gc_utils.py",
		old: `    gc.collect(0)
    gc.collect(1)
    gc.collect(2)`,
		new: `    gc.collect()`,
		why: "gc.collect() already collects generations 0, 1, and 2 in a single pass",
	},
	{
		file: "vllm/transformers_utils/config.py",
		old: `from transformers.configuration_utils import ALLOWED_LAYER_TYPES
from transformers.models.auto.image_processing_auto import get_image_processor_config
from transformers.models.auto.modeling_auto import (
    MODEL_MAPPING_NAMES,
)
from transformers.models.auto.tokenization_auto import get_tokenizer_config
from transformers.utils import CONFIG_NAME as HF_CONFIG_NAME`,
		new: `from transformers.configuration_utils import ALLOWED_LAYER_TYPES
from transformers.utils import CONFIG_NAME as HF_CONFIG_NAME`,
		why: "defer image_processing_auto, modeling_auto, and tokenization_auto imports so transformers does not eagerly pull modeling_utils, continuous_batching, torch._dynamo, and torch._inductor (~1.5 s per process)",
	},
	{
		file: "vllm/transformers_utils/config.py",
		old: `    # Architecture mapping for models without explicit architectures field
    if not config.architectures:
        if config.model_type not in MODEL_MAPPING_NAMES:`,
		new: `    # Architecture mapping for models without explicit architectures field
    if not config.architectures:
        from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

        if config.model_type not in MODEL_MAPPING_NAMES:`,
		why: "import MODEL_MAPPING_NAMES only when config.json omits architectures",
	},
	{
		file: "vllm/transformers_utils/config.py",
		old: `    if envs.VLLM_USE_MODELSCOPE:
        return dict()
    return get_image_processor_config(`,
		new: `    if envs.VLLM_USE_MODELSCOPE:
        return dict()
    from transformers.models.auto.image_processing_auto import (
        get_image_processor_config,
    )

    return get_image_processor_config(`,
		why: "import get_image_processor_config only when loading a multimodal image processor config",
	},
	{
		file: "vllm/transformers_utils/config.py",
		old: `def try_get_tokenizer_config(
    pretrained_model_name_or_path: str | os.PathLike,
    trust_remote_code: bool,
    revision: str | None = None,
) -> dict[str, Any] | None:
    try:
        return get_tokenizer_config(`,
		new: `def try_get_tokenizer_config(
    pretrained_model_name_or_path: str | os.PathLike,
    trust_remote_code: bool,
    revision: str | None = None,
) -> dict[str, Any] | None:
    try:
        from transformers.models.auto.tokenization_auto import get_tokenizer_config

        return get_tokenizer_config(`,
		why: "import get_tokenizer_config lazily inside try_get_tokenizer_config",
	},
	{
		file: "transformers/utils/auto_docstring.py",
		old: `    def auto_docstring_decorator(obj):
        if len(obj.__qualname__.split(".")) > 1:
            return auto_method_docstring(
                obj, custom_args=custom_args, custom_intro=custom_intro, checkpoint=checkpoint
            )
        else:
            return auto_class_docstring(obj, custom_args=custom_args, custom_intro=custom_intro, checkpoint=checkpoint)`,
		new: `    def auto_docstring_decorator(obj):
        # Translocal: skip runtime Sphinx docstring synthesis, which imports
        # modeling_auto -> generation -> masking_utils -> torch._dynamo/_inductor
        # (~2 s per process) just to format __doc__ strings.
        return obj`,
		why: "skip runtime auto_docstring synthesis that pulls modeling_auto and torch._inductor on AutoTokenizer / PreTrainedConfig import (~2 s per process)",
	},
	{
		file: "vllm/config/reasoning.py",
		old: `from vllm.config.utils import config
from vllm.reasoning import ReasoningParserManager
from vllm.tokenizers import cached_tokenizer_from_config`,
		new: `from vllm.config.utils import config
# Translocal: ReasoningParserManager and cached_tokenizer_from_config are imported lazily below.`,
		why: "defer vllm.reasoning and vllm.tokenizers imports until ReasoningConfig.initialize_token_ids runs",
	},
	{
		file: "vllm/config/reasoning.py",
		old: `        tokenizer = cached_tokenizer_from_config(model_config=model_config)
        reasoning_start_str = self.reasoning_start_str
        reasoning_end_str = self.reasoning_end_str
        natural_reasoning_end_str = ""
        if self.reasoning_parser:
            parser_cls = ReasoningParserManager.get_reasoning_parser(`,
		new: `        from vllm.tokenizers import cached_tokenizer_from_config

        tokenizer = cached_tokenizer_from_config(model_config=model_config)
        reasoning_start_str = self.reasoning_start_str
        reasoning_end_str = self.reasoning_end_str
        natural_reasoning_end_str = ""
        if self.reasoning_parser:
            from vllm.reasoning import ReasoningParserManager

            parser_cls = ReasoningParserManager.get_reasoning_parser(`,
		why: "import ReasoningParserManager and cached_tokenizer_from_config lazily inside initialize_token_ids",
	},
	{
		file: "transformers/models/auto/auto_factory.py",
		old: `if is_torch_available():
    from ...generation import GenerationMixin`,
		new: `# Translocal: GenerationMixin is imported lazily in add_generation_mixin_to_remote_model.`,
		why: "avoid importing transformers.generation -> masking_utils -> torch._dynamo/_inductor whenever AutoTokenizer or AutoConfig is imported",
	},
	{
		file: "transformers/models/auto/auto_factory.py",
		old: `    if has_custom_generate_in_class or has_custom_prepare_inputs:
        model_class_with_generation_mixin = type(
            model_class.__name__, (model_class, GenerationMixin), {**model_class.__dict__}
        )`,
		new: `    if has_custom_generate_in_class or has_custom_prepare_inputs:
        from ...generation import GenerationMixin

        model_class_with_generation_mixin = type(
            model_class.__name__, (model_class, GenerationMixin), {**model_class.__dict__}
        )`,
		why: "import GenerationMixin only for legacy remote-code models that need it",
	},
	{
		file: "transformers/integrations/flash_attention.py",
		old: `import torch

from ..generation.continuous_batching import PagedAttentionCache
from ..modeling_flash_attention_utils import _flash_attention_forward, flash_attn_supports_top_left_mask`,
		new: `from typing import TYPE_CHECKING

import torch

from ..modeling_flash_attention_utils import _flash_attention_forward, flash_attn_supports_top_left_mask

if TYPE_CHECKING:
    from ..generation.continuous_batching import PagedAttentionCache


def _is_paged_attention_cache(cache) -> bool:
    if cache is None:
        return False
    from ..generation.continuous_batching import PagedAttentionCache

    return isinstance(cache, PagedAttentionCache)`,
		why: "defer importing transformers.generation.continuous_batching (whose @torch.compiler.disable pulls torch._dynamo and torch._inductor, ~1.2 s per process)",
	},
	{
		file: "transformers/integrations/flash_attention.py",
		old: `    cache: PagedAttentionCache | None = None,`,
		new: `    cache: "PagedAttentionCache | None" = None,`,
		why: "quote type-only PagedAttentionCache annotation",
	},
	{
		file: "transformers/integrations/flash_attention.py",
		old: `    if isinstance(cache, PagedAttentionCache):`,
		new: `    if _is_paged_attention_cache(cache):`,
		why: "check PagedAttentionCache lazily only when a cache object is passed",
	},
	{
		file: "vllm/multimodal/processing/context.py",
		old: `from vllm.tokenizers import TokenizerLike
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.func_utils import get_allowed_kwarg_only_overrides`,
		new: `from vllm.tokenizers import TokenizerLike
from vllm.utils.func_utils import get_allowed_kwarg_only_overrides`,
		why: "defer importing vllm.transformers_utils.processor (which pulls transformers.modeling_utils -> torch._dynamo/_inductor) until a multimodal processor is actually constructed",
	},
	{
		file: "vllm/multimodal/processing/context.py",
		old: `        return cached_processor_from_config(
            self.model_config,`,
		new: `        from vllm.transformers_utils.processor import cached_processor_from_config

        return cached_processor_from_config(
            self.model_config,`,
		why: "import cached_processor_from_config lazily inside get_hf_processor",
	},
	{
		file: "vllm/utils/gpu_sync_debug.py",
		old: `@torch.compiler.allow_in_graph
def _torch_to_in_graph(self, *args, **kwargs):
    return _torch_to(self, *args, **kwargs)`,
		new: `# Translocal: allow_in_graph is applied lazily inside _install_copy_checkers()
# so disabled VLLM_GPU_SYNC_CHECK does not import torch._dynamo/_inductor (~1.2 s).
def _torch_to_in_graph(self, *args, **kwargs):
    return _torch_to(self, *args, **kwargs)`,
		why: "defer @torch.compiler.allow_in_graph in gpu_sync_debug until copy checkers are actually installed (~1.2 s per process)",
	},
	{
		file: "vllm/utils/gpu_sync_debug.py",
		old: `    global _copy_checkers_installed
    if _copy_checkers_installed:
        return
    _copy_checkers_installed = True`,
		new: `    global _copy_checkers_installed, _torch_to_in_graph
    if _copy_checkers_installed:
        return
    _copy_checkers_installed = True
    _torch_to_in_graph = torch.compiler.allow_in_graph(_torch_to_in_graph)`,
		why: "register _torch_to_in_graph with Dynamo only when VLLM_GPU_SYNC_CHECK installs copy checkers",
	},
	{
		file: "vllm/renderers/chat_utils.py",
		old: `    safe_load_prompt_embeds_async,
)
from vllm.transformers_utils.processor import get_video_processor_cls_name
from vllm.utils import random_uuid`,
		new: `    safe_load_prompt_embeds_async,
)
from vllm.utils import random_uuid`,
		why: "defer importing vllm.transformers_utils.processor until video_processor_name is accessed",
	},
	{
		file: "vllm/renderers/chat_utils.py",
		old: `    @property
    def video_processor_name(self) -> str | None:
        return get_video_processor_cls_name(self.model_config)`,
		new: `    @property
    def video_processor_name(self) -> str | None:
        from vllm.transformers_utils.processor import get_video_processor_cls_name

        return get_video_processor_cls_name(self.model_config)`,
		why: "import get_video_processor_cls_name lazily for video inputs",
	},
	{
		file: "vllm/model_executor/layers/attention/mm_encoder_attention.py",
		old: `from vllm.config import MultiModalConfig
from vllm.kernels.triton.qkv_padded_fp8_quant import (
    quantize_fp8_maybe_pad_head_dim,
)
from vllm.logger import init_logger`,
		new: `from vllm.config import MultiModalConfig
from vllm.logger import init_logger`,
		why: "defer importing vllm.kernels (whose @triton_op pulls torch._inductor and torch._dynamo, ~1.2 s) until FP8 ViT encoder attention runs",
	},
	{
		file: "vllm/model_executor/layers/attention/mm_encoder_attention.py",
		old: `        query = quantize_fp8_maybe_pad_head_dim(`,
		new: `        from vllm.kernels.triton.qkv_padded_fp8_quant import (
            quantize_fp8_maybe_pad_head_dim,
        )

        query = quantize_fp8_maybe_pad_head_dim(`,
		why: "import quantize_fp8_maybe_pad_head_dim lazily inside FP8 ViT encoder attention",
	},
	{
		file: "compressed_tensors/offload/dispatch.py",
		old: `from tqdm import tqdm
from transformers import PreTrainedModel`,
		new: `from tqdm import tqdm
# Translocal: PreTrainedModel is imported lazily inside get_device_map below.`,
		why: "avoid importing transformers.modeling_utils (~0.5 s) whenever compressed_tensors is imported",
	},
	{
		file: "compressed_tensors/offload/dispatch.py",
		old: `        # activations
        if isinstance(model, PreTrainedModel):`,
		new: `        # activations
        from transformers import PreTrainedModel

        if isinstance(model, PreTrainedModel):`,
		why: "import PreTrainedModel lazily inside get_device_map",
	},
	{
		file: "compressed_tensors/offload/load.py",
		old: `from loguru import logger
from transformers import PreTrainedModel
from transformers.models.auto.modeling_auto import _BaseAutoModelClass


__all__ = ["load_offloaded_model"]


cls_to_patch = _BaseAutoModelClass | PreTrainedModel


@contextlib.contextmanager
def load_offloaded_model(
    model_class: type[cls_to_patch] | None = None, extra_cpu_mem: int = 5e9
):`,
		new: `from typing import Any

from loguru import logger


__all__ = ["load_offloaded_model"]


cls_to_patch = Any


@contextlib.contextmanager
def load_offloaded_model(
    model_class: type[Any] | None = None, extra_cpu_mem: int = 5e9
):`,
		why: "avoid importing transformers.modeling_utils and modeling_auto (~0.5 s) whenever compressed_tensors is imported",
	},
	{
		file: "compressed_tensors/offload/load.py",
		old: `        else:
            # No class provided, use frame-based patching
            frame = _get_caller_frame()
            for obj in frame.f_globals.values():
                if isinstance(obj, type) and issubclass(obj, cls_to_patch):`,
		new: `        else:
            # No class provided, use frame-based patching
            from transformers import PreTrainedModel
            from transformers.models.auto.modeling_auto import _BaseAutoModelClass

            target_types = (_BaseAutoModelClass, PreTrainedModel)
            frame = _get_caller_frame()
            for obj in frame.f_globals.values():
                if isinstance(obj, type) and issubclass(obj, target_types):`,
		why: "import PreTrainedModel and _BaseAutoModelClass lazily inside load_offloaded_model",
	},
	{
		file: "vllm/distributed/aux_output_connector/worker.py",
		old: `from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes`,
		new: `from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes`,
		why: "defer importing fused_moe (whose @torch.compile pulls torch._inductor and torch._dynamo, ~1.2 s) until AuxOutputWorkerConnector is actually constructed",
	},
	{
		file: "vllm/distributed/aux_output_connector/worker.py",
		old: `        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        capturer = RoutedExpertsCapturer(`,
		new: `        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            RoutedExpertsCapturer,
            bind_routed_experts_capturer,
        )

        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        capturer = RoutedExpertsCapturer(`,
		why: "import RoutedExpertsCapturer lazily inside AuxOutputWorkerConnector.__init__",
	},
	{
		file: "vllm/v1/worker/gpu/model_runner.py",
		old: `from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (`,
		new: `from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (`,
		why: "defer importing fused_moe (and its @torch.compile -> torch._inductor chain) for dense single-GPU models",
	},
	{
		file: "vllm/v1/worker/gpu/model_runner.py",
		old: `        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance`,
		new: `        if self.dp_size > 1 and self.model_config.is_moe:
            from vllm.model_executor.layers.fused_moe.all2all_utils import (
                get_ep_all2all_manager,
            )

            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance`,
		why: "import get_ep_all2all_manager lazily only for multi-DP MoE models",
	},
	{
		file: "compressed_tensors/quantization/lifecycle/initialize.py",
		old: `import torch
from compressed_tensors.modeling import (
    IMPL_ATTR,
    KV_CACHE_ATTR,
    QuantizedAttentionImpl,
    QuantizedKVCache,
)
from compressed_tensors.offload import disable_onloading, unwrap_offload_forward`,
		new: `import torch
from compressed_tensors.offload import disable_onloading, unwrap_offload_forward`,
		why: "defer importing compressed_tensors.modeling (which imports transformers.modeling_utils and masking_utils -> torch._dynamo/_inductor) until initialize_attn_qparams runs",
	},
	{
		file: "compressed_tensors/quantization/lifecycle/initialize.py",
		old: `    impl: QuantizedAttentionImpl | None = getattr(module, IMPL_ATTR, None)
    kv_cache: QuantizedKVCache | None = getattr(module, KV_CACHE_ATTR, None)`,
		new: `    from compressed_tensors.modeling import (
        IMPL_ATTR,
        KV_CACHE_ATTR,
        QuantizedAttentionImpl,
        QuantizedKVCache,
    )

    impl: QuantizedAttentionImpl | None = getattr(module, IMPL_ATTR, None)
    kv_cache: QuantizedKVCache | None = getattr(module, KV_CACHE_ATTR, None)`,
		why: "import compressed_tensors.modeling lazily inside initialize_attn_qparams",
	},
	{
		file: "vllm/v1/watermarking/prfs/philox.py",
		old: `_compiled_philox_uniform = torch.compile(_philox_uniform, fullgraph=True, dynamic=True)`,
		new: `_compiled_philox_uniform = None`,
		why: "defer torch.compile on watermarking PhiloxPRF until watermarking actually runs (~1.2 s in EngineCore)",
	},
	{
		file: "vllm/v1/watermarking/prfs/philox.py",
		old: `        if contexts.device.type == "cuda":
            return _compiled_philox_uniform(*key_words, contexts, token_ids)`,
		new: `        if contexts.device.type == "cuda":
            global _compiled_philox_uniform
            if _compiled_philox_uniform is None:
                _compiled_philox_uniform = torch.compile(
                    _philox_uniform, fullgraph=True, dynamic=True
                )
            return _compiled_philox_uniform(*key_words, contexts, token_ids)`,
		why: "compile PhiloxPRF lazily on first CUDA watermarking call",
	},
	{
		file: "vllm/v1/worker/gpu/metrics/logits.py",
		old:  `from torch._inductor.runtime.triton_helpers import libdevice`,
		new:  `from triton.language.extra import libdevice`,
		why:  "import Triton's libdevice directly instead of pulling torch._inductor and torch._dynamo (~1.2 s in EngineCore)",
	},
	{
		file: "vllm/v1/worker/gpu/async_utils.py",
		old: `import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.v1.outputs import (`,
		new: `import vllm.envs as envs
from vllm.v1.outputs import (`,
		why: "defer importing fused_moe.all2all_utils in async_utils until EP fault tolerance is enabled (~1.2 s in EngineCore)",
	},
	{
		file: "vllm/v1/worker/gpu/async_utils.py",
		old: `            if check_ep_fault:
                has_fault = get_ep_all2all_manager().query_fault()`,
		new: `            if check_ep_fault:
                from vllm.model_executor.layers.fused_moe.all2all_utils import (
                    get_ep_all2all_manager,
                )

                has_fault = get_ep_all2all_manager().query_fault()`,
		why: "import get_ep_all2all_manager lazily inside EP fault check",
	},
	{
		file: "vllm/v1/worker/gpu/async_utils.py",
		old: `        if self._has_fault is not None and self._has_fault.item():
            mask = get_ep_all2all_manager().query_active_mask()`,
		new: `        if self._has_fault is not None and self._has_fault.item():
            from vllm.model_executor.layers.fused_moe.all2all_utils import (
                get_ep_all2all_manager,
            )

            mask = get_ep_all2all_manager().query_active_mask()`,
		why: "import get_ep_all2all_manager lazily on EP fault error path",
	},
	{
		file: "vllm/v1/worker/gpu/eplb_utils.py",
		old: `    get_mixture_of_experts_model,
)
from vllm.models.deepseek_v4.common.eplb_util import dspark_draft_supports_eplb

if TYPE_CHECKING:`,
		new: `    get_mixture_of_experts_model,
)

if TYPE_CHECKING:`,
		why: "defer importing deepseek_v4 (which pulls fused_moe -> torch._inductor/_dynamo, ~1.2 s) until dspark EPLB is actually used",
	},
	{
		file: "vllm/v1/worker/gpu/eplb_utils.py",
		old: `    if getattr(speculative_config, "method", None) == "dspark":
        return dspark_draft_supports_eplb(speculative_config.draft_model_config)`,
		new: `    if getattr(speculative_config, "method", None) == "dspark":
        from vllm.models.deepseek_v4.common.eplb_util import (
            dspark_draft_supports_eplb,
        )

        return dspark_draft_supports_eplb(speculative_config.draft_model_config)`,
		why: "import dspark_draft_supports_eplb lazily only for dspark speculative decoding",
	},
	{
		file: "vllm/model_executor/layers/fused_moe/utils.py",
		old: `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def _swiglu_limit_torch(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:`,
		new: `_swiglu_limit_torch_compiled = None


def _swiglu_limit_torch(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:
    global _swiglu_limit_torch_compiled
    if _swiglu_limit_torch_compiled is None:
        _swiglu_limit_torch_compiled = torch.compile(
            _swiglu_limit_torch_impl,
            dynamic=True,
            backend=current_platform.simple_compile_backend,
        )
    return _swiglu_limit_torch_compiled(output, input, swiglu_limit)


def _swiglu_limit_torch_impl(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:`,
		why: "defer @torch.compile on _swiglu_limit_torch until first call",
	},
	{
		file: "vllm/v1/worker/gpu/lora_utils.py",
		old: `from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_captured_lora_counts

if TYPE_CHECKING:`,
		new: `from vllm.lora.request import LoRARequest

if TYPE_CHECKING:`,
		why: "defer importing vllm.lora.utils (which pulls all LoRA layers, fused_moe, and torch._inductor/_dynamo, ~1.3 s) until LoRA is enabled",
	},
	{
		file: "vllm/v1/worker/gpu/lora_utils.py",
		old: `        specialize = getattr(lora_config, "specialize_active_lora", False)
        captured = get_captured_lora_counts(lora_config.max_loras, specialize)`,
		new: `        from vllm.lora.utils import get_captured_lora_counts

        specialize = getattr(lora_config, "specialize_active_lora", False)
        captured = get_captured_lora_counts(lora_config.max_loras, specialize)`,
		why: "import get_captured_lora_counts lazily only when lora_config is enabled",
	},
	{
		file: "vllm/v1/worker/gpu/mm/lora.py",
		old: `from typing import Any

import numpy as np

from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.lora.worker_manager import WorkerLoRAManager
from vllm.multimodal.inputs import MultiModalFeatureSpec`,
		new: `from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.multimodal.inputs import MultiModalFeatureSpec

if TYPE_CHECKING:
    from vllm.lora.worker_manager import WorkerLoRAManager`,
		why: "defer importing vllm.lora.layers and WorkerLoRAManager (which pull fused_moe and torch._inductor/_dynamo, ~1.3 s) until MM LoRA runs",
	},
	{
		file: "vllm/v1/worker/gpu/mm/lora.py",
		old: `    lora_manager: WorkerLoRAManager,`,
		new: `    lora_manager: "WorkerLoRAManager",`,
		why: "quote type-only WorkerLoRAManager annotation",
	},
	{
		file: "vllm/v1/worker/gpu/mm/lora.py",
		old: `    if not prompt_lora_mapping:
        return

    lora_manager.set_active_adapters(
        lora_requests,
        LoRAMapping(`,
		new: `    if not prompt_lora_mapping:
        return

    from vllm.lora.layers import LoRAMapping, LoRAMappingType

    lora_manager.set_active_adapters(
        lora_requests,
        LoRAMapping(`,
		why: "import LoRAMapping and LoRAMappingType lazily inside set_active_mm_loras",
	},
	{
		file: "vllm/lora/layers/utils.py",
		old: `from vllm import envs
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.platforms import current_platform`,
		new: `from vllm import envs
from vllm.platforms import current_platform`,
		why: "defer importing fused_moe in lora.layers.utils until MoE LoRA runs",
	},
	{
		file: "vllm/lora/layers/utils.py",
		old: `    raw_config = try_get_optimal_moe_config(w1_shape, w2_shape, top_k, dtype, M)`,
		new: `    from vllm.model_executor.layers.fused_moe.fused_moe import (
        try_get_optimal_moe_config,
    )

    raw_config = try_get_optimal_moe_config(w1_shape, w2_shape, top_k, dtype, M)`,
		why: "import try_get_optimal_moe_config lazily inside try_get_optimal_moe_lora_config",
	},
	{
		file: "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py",
		old: `_assign_draft_token_budget_compiled = torch.compile(
    _assign_draft_token_budget, dynamic=True
)`,
		new: `_assign_draft_token_budget_fn = None


def _assign_draft_token_budget_compiled(*args, **kwargs):
    global _assign_draft_token_budget_fn
    if _assign_draft_token_budget_fn is None:
        _assign_draft_token_budget_fn = torch.compile(
            _assign_draft_token_budget, dynamic=True
        )
    return _assign_draft_token_budget_fn(*args, **kwargs)`,
		why: "defer torch.compile on adaptive verification budget helper until first call (~1.2 s in EngineCore)",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger
from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.model_executor.models import supports_lora
from vllm.v1.worker.gpu_input_batch import InputBatch`,
		new: `from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.models import supports_lora
from vllm.v1.worker.gpu_input_batch import InputBatch

if TYPE_CHECKING:
    from vllm.lora.layers import LoRAMappingType`,
		why: "defer importing vllm.lora.layers and LRUCacheWorkerLoRAManager (which pull fused_moe and torch._inductor/_dynamo, ~1.3 s) until LoRA is actually enabled",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `        # Add LoRA Manager to the Model Runner
        self.lora_manager = LRUCacheWorkerLoRAManager(`,
		new: `        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

        # Add LoRA Manager to the Model Runner
        self.lora_manager = LRUCacheWorkerLoRAManager(`,
		why: "import LRUCacheWorkerLoRAManager lazily inside load_lora_model",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `        token_lora_mapping: tuple[int, ...],
        lora_requests: set[LoRARequest],
        mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
    ) -> None:
        self._ensure_lora_enabled()

        # Set is_prefill to True, so we always use the SGMV kernels on
        # non-cuda platforms.
        # On cuda platforms we use the same kernels for prefill and
        # decode and this flag is generally ignored.
        lora_mapping = LoRAMapping(`,
		new: `        token_lora_mapping: tuple[int, ...],
        lora_requests: set[LoRARequest],
        mapping_type: "LoRAMappingType | None" = None,
    ) -> None:
        self._ensure_lora_enabled()
        from vllm.lora.layers import LoRAMapping, LoRAMappingType

        if mapping_type is None:
            mapping_type = LoRAMappingType.LANGUAGE

        # Set is_prefill to True, so we always use the SGMV kernels on
        # non-cuda platforms.
        # On cuda platforms we use the same kernels for prefill and
        # decode and this flag is generally ignored.
        lora_mapping = LoRAMapping(`,
		why: "import LoRAMapping and LoRAMappingType lazily inside _set_active_loras",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `        num_sampled_tokens: np.ndarray | None = None,
        mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
    ) -> None:`,
		new: `        num_sampled_tokens: np.ndarray | None = None,
        mapping_type: "LoRAMappingType | None" = None,
    ) -> None:`,
		why: "defer LoRAMappingType default in set_active_loras",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `        num_scheduled_tokens: np.ndarray,
        mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
        num_sampled_tokens: np.ndarray | None = None,`,
		new: `        num_scheduled_tokens: np.ndarray,
        mapping_type: "LoRAMappingType | None" = None,
        num_sampled_tokens: np.ndarray | None = None,`,
		why: "defer LoRAMappingType default in maybe_select_dummy_loras",
	},
	{
		file: "vllm/v1/worker/lora_model_runner_mixin.py",
		old: `        num_active_loras: int = 0,
        mapping_type: LoRAMappingType = LoRAMappingType.LANGUAGE,
    ):`,
		new: `        num_active_loras: int = 0,
        mapping_type: "LoRAMappingType | None" = None,
    ):`,
		why: "defer LoRAMappingType default in maybe_dummy_run_with_lora",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/marlin_utils.py",
		old: `import math

import numpy
import torch

import vllm.envs as envs
from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import LinearBase`,
		new: `import math
from typing import TYPE_CHECKING

import numpy
import torch

import vllm.envs as envs
from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig`,
		why: "move type-only RoutedExperts and FusedMoEConfig imports under TYPE_CHECKING so gpu_worker does not pull fused_moe and torch._inductor/_dynamo (~1.3 s)",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/marlin_utils.py",
		old: `def check_moe_marlin_supports_config(
    config: FusedMoEConfig,`,
		new: `def check_moe_marlin_supports_config(
    config: "FusedMoEConfig",`,
		why: "quote type-only FusedMoEConfig annotation",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/marlin_utils.py",
		old: `def check_moe_marlin_supports_layer(
    layer: RoutedExperts,`,
		new: `def check_moe_marlin_supports_layer(
    layer: "RoutedExperts",`,
		why: "quote type-only RoutedExperts annotation",
	},
	{
		file: "compressed_tensors/quantization/lifecycle/apply.py",
		old: `import torch
from compressed_tensors.modeling import (
    initialize_hooked_attention,
    initialize_hooked_kv_cache,
)
from compressed_tensors.offload import update_offload_parameter`,
		new: `import torch
from compressed_tensors.offload import update_offload_parameter`,
		why: "defer importing compressed_tensors.modeling (which imports transformers.modeling_utils and masking_utils) until apply_quantization_config runs",
	},
	{
		file: "compressed_tensors/quantization/lifecycle/apply.py",
		old: `        if is_attention_module(submodule) and is_narrow_match(
            model, scheme.targets, name
        ):
            initialize_hooked_attention(model, submodule)`,
		new: `        if is_attention_module(submodule) and is_narrow_match(
            model, scheme.targets, name
        ):
            from compressed_tensors.modeling import initialize_hooked_attention

            initialize_hooked_attention(model, submodule)`,
		why: "import initialize_hooked_attention lazily inside apply_quantization_config",
	},
	{
		file: "compressed_tensors/quantization/lifecycle/apply.py",
		old: `        if is_attention_module(submodule):
            submodule.quantization_scheme = scheme
            initialize_hooked_kv_cache(model, submodule)`,
		new: `        if is_attention_module(submodule):
            from compressed_tensors.modeling import initialize_hooked_kv_cache

            submodule.quantization_scheme = scheme
            initialize_hooked_kv_cache(model, submodule)`,
		why: "import initialize_hooked_kv_cache lazily inside _apply_kv_cache_scheme",
	},
	{
		file: "vllm/model_executor/kernels/linear/mxfp4/flashinfer.py",
		old: `from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    swizzle_mxfp4_scales,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (`,
		new: `from torch.nn.parameter import Parameter

from vllm.model_executor.layers.quantization.utils.quant_utils import (`,
		why: "defer importing fused_moe.experts.cutlass_moe (which pulls fused_moe and torch._inductor/_dynamo, ~1.3 s) until FlashInferMxFp4LinearKernel processes weights",
	},
	{
		file: "vllm/model_executor/kernels/linear/mxfp4/flashinfer.py",
		old: `        # swizzle pads N to the next multiple of 128 for CUTLASS tiling
        padded_N = ((N + 127) // 128) * 128
        layer.weight_scale = Parameter(
            swizzle_mxfp4_scales(layer.weight_scale.data, N, K).reshape(padded_N, -1),`,
		new: `        from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
            swizzle_mxfp4_scales,
        )

        # swizzle pads N to the next multiple of 128 for CUTLASS tiling
        padded_N = ((N + 127) // 128) * 128
        layer.weight_scale = Parameter(
            swizzle_mxfp4_scales(layer.weight_scale.data, N, K).reshape(padded_N, -1),`,
		why: "import swizzle_mxfp4_scales lazily inside process_weights_after_loading",
	},
	{
		file: "vllm/model_executor/warmup/kernel_warmup.py",
		old: `from vllm.model_executor.warmup.cutedsl_warmup import cutedsl_warmup
from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup
from vllm.model_executor.warmup.flashinfer_autotune_cache import (`,
		new: `from vllm.model_executor.warmup.cutedsl_warmup import cutedsl_warmup
from vllm.model_executor.warmup.flashinfer_autotune_cache import (`,
		why: "defer importing deep_gemm_warmup (which pulls fused_moe and torch._inductor/_dynamo, ~1.3 s) until deep_gemm is actually supported",
	},
	{
		file: "vllm/model_executor/warmup/kernel_warmup.py",
		old: `    if do_deep_gemm_warmup:
        model = worker.get_model()
        max_tokens = worker.scheduler_config.max_num_batched_tokens
        deep_gemm_warmup(model, max_tokens)`,
		new: `    if do_deep_gemm_warmup:
        from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup

        model = worker.get_model()
        max_tokens = worker.scheduler_config.max_num_batched_tokens
        deep_gemm_warmup(model, max_tokens)`,
		why: "import deep_gemm_warmup lazily only when deep_gemm warmup runs",
	},
	{
		file: "compressed_tensors/transform/factory/base.py",
		old: `import tqdm
from compressed_tensors.modeling.attention import (
    initialize_hooked_attention,
    register_query_hook,
)
from compressed_tensors.modeling.kvcache import (
    initialize_hooked_kv_cache,
    register_key_hook,
)
from compressed_tensors.offload import OffloadCache`,
		new: `import tqdm
from compressed_tensors.offload import OffloadCache`,
		why: "defer importing compressed_tensors.modeling in transform.factory.base until Q_ATTN or K_CACHE transform hooks run",
	},
	{
		file: "compressed_tensors/transform/factory/base.py",
		old: `from torch import Tensor
from torch.nn import Module, Parameter
from transformers import PreTrainedModel`,
		new: `from torch import Tensor
from torch.nn import Module, Parameter
# Translocal: PreTrainedModel is imported lazily inside _apply_to_module below.`,
		why: "avoid importing transformers.modeling_utils whenever compressed_tensors.transform is imported",
	},
	{
		file: "compressed_tensors/transform/factory/base.py",
		old: `        # register query hook to attention
        elif args.location == TransformLocation.Q_ATTN:
            if not isinstance(model, PreTrainedModel):
                raise ValueError(f"Cannot hook attention of model: {model}")

            def query_hook(_, query_states):
                return transform(query_states)

            initialize_hooked_attention(model, module)
            register_query_hook(module, query_hook)

        # register key hook to kvcache
        elif args.location == TransformLocation.K_CACHE:
            if not isinstance(model, PreTrainedModel):
                raise ValueError(f"Cannot hook attention of model: {model}")

            def key_hook(_, key_states):
                return transform(key_states)

            initialize_hooked_kv_cache(model, module)
            register_key_hook(module, key_hook)`,
		new: `        # register query hook to attention
        elif args.location == TransformLocation.Q_ATTN:
            from compressed_tensors.modeling.attention import (
                initialize_hooked_attention,
                register_query_hook,
            )
            from transformers import PreTrainedModel

            if not isinstance(model, PreTrainedModel):
                raise ValueError(f"Cannot hook attention of model: {model}")

            def query_hook(_, query_states):
                return transform(query_states)

            initialize_hooked_attention(model, module)
            register_query_hook(module, query_hook)

        # register key hook to kvcache
        elif args.location == TransformLocation.K_CACHE:
            from compressed_tensors.modeling.kvcache import (
                initialize_hooked_kv_cache,
                register_key_hook,
            )
            from transformers import PreTrainedModel

            if not isinstance(model, PreTrainedModel):
                raise ValueError(f"Cannot hook attention of model: {model}")

            def key_hook(_, key_states):
                return transform(key_states)

            initialize_hooked_kv_cache(model, module)
            register_key_hook(module, key_hook)`,
		why: "import compressed_tensors.modeling and PreTrainedModel lazily in Q_ATTN/K_CACHE branches",
	},
	{
		file: "vllm/v1/worker/sentinel/gpu_worker_sentinel.py",
		old: `from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest`,
		new: `from vllm.logger import init_logger
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest`,
		why: "defer importing fused_moe.all2all_utils in WorkerSentinel (which pulls fused_moe and torch._inductor/_dynamo, ~1.3 s) until DP fault-tolerance retry runs",
	},
	{
		file: "vllm/v1/worker/sentinel/gpu_worker_sentinel.py",
		old: `        if self.dp_size > 1:
            get_ep_all2all_manager().clean_buffers()`,
		new: `        if self.dp_size > 1:
            from vllm.model_executor.layers.fused_moe.all2all_utils import (
                get_ep_all2all_manager,
            )

            get_ep_all2all_manager().clean_buffers()`,
		why: "import get_ep_all2all_manager lazily inside WorkerSentinel.retry",
	},
	{
		file: "compressed_tensors/quantization/quant_args.py",
		old: `    @staticmethod
    @torch.compile
    def cast_to_fp4(x):
        sign = torch.sign(x)
        x = torch.abs(x)
        x[(x >= 0.0) & (x <= 0.25)] = 0.0
        x[(x > 0.25) & (x < 0.75)] = 0.5
        x[(x >= 0.75) & (x <= 1.25)] = 1.0
        x[(x > 1.25) & (x < 1.75)] = 1.5
        x[(x >= 1.75) & (x <= 2.5)] = 2.0
        x[(x > 2.5) & (x < 3.5)] = 3.0
        x[(x >= 3.5) & (x <= 5.0)] = 4.0
        x[x > 5.0] = 6.0
        return x * sign`,
		new: `    _cast_to_fp4_compiled = None

    @staticmethod
    def _cast_to_fp4_impl(x):
        sign = torch.sign(x)
        x = torch.abs(x)
        x[(x >= 0.0) & (x <= 0.25)] = 0.0
        x[(x > 0.25) & (x < 0.75)] = 0.5
        x[(x >= 0.75) & (x <= 1.25)] = 1.0
        x[(x > 1.25) & (x < 1.75)] = 1.5
        x[(x >= 1.75) & (x <= 2.5)] = 2.0
        x[(x > 2.5) & (x < 3.5)] = 3.0
        x[(x >= 3.5) & (x <= 5.0)] = 4.0
        x[x > 5.0] = 6.0
        return x * sign

    @staticmethod
    def cast_to_fp4(x):
        if FP4_E2M1_DATA._cast_to_fp4_compiled is None:
            FP4_E2M1_DATA._cast_to_fp4_compiled = torch.compile(
                FP4_E2M1_DATA._cast_to_fp4_impl
            )
        return FP4_E2M1_DATA._cast_to_fp4_compiled(x)`,
		why: "defer @torch.compile on calibration-only FP4_E2M1_DATA.cast_to_fp4 so importing compressed_tensors does not pull torch._inductor/_dynamo (~1.2 s)",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
		old: `from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast`,
		new: `import sys
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast`,
		why: "import sys for lazy RoutedExperts lookup",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
		old: `from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (`,
		new: `from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (`,
		why: "defer importing fused_moe in compressed_tensors quantization config until a MoE model is actually loaded",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
		old: `from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
    CompressedTensorsEmbeddingWNA16Int,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (`,
		new: `from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
    CompressedTensorsEmbeddingWNA16Int,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (`,
		why: "defer importing CompressedTensorsMoEMethod (and all MoE kernels / torch._inductor) until a RoutedExperts layer is constructed",
	},
	{
		file: "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
		old: `        if isinstance(layer, RoutedExperts):
            return CompressedTensorsMoEMethod.get_moe_method(
                self, layer, layer_name=prefix
            )`,
		new: `        fused_moe_mod = sys.modules.get("vllm.model_executor.layers.fused_moe")
        if fused_moe_mod is not None and isinstance(
            layer, fused_moe_mod.RoutedExperts
        ):
            from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
                CompressedTensorsMoEMethod,
            )

            return CompressedTensorsMoEMethod.get_moe_method(
                self, layer, layer_name=prefix
            )`,
		why: "check RoutedExperts and import CompressedTensorsMoEMethod lazily only when fused_moe is loaded",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/humming/__init__.py",
		old: `from vllm.model_executor.layers.quantization.utils.humming.activation import (
    get_humming_activation,
)
from vllm.model_executor.layers.quantization.utils.humming.linear import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    prepare_humming_linear_layer_config,
)
from vllm.model_executor.layers.quantization.utils.humming.moe import (
    HummingMoEQuantConfig,
    convert_to_humming_moe_kernel_format,
    get_humming_moe_quant_config,
    make_humming_moe_kernel,
    make_humming_moe_quant_config,
    select_humming_moe_experts,
)`,
		new: `from vllm.model_executor.layers.quantization.utils.humming.linear import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    prepare_humming_linear_layer_config,
)

_LAZY_MOE_EXPORTS = {
    "get_humming_activation": "activation",
    "HummingMoEQuantConfig": "moe",
    "convert_to_humming_moe_kernel_format": "moe",
    "get_humming_moe_quant_config": "moe",
    "make_humming_moe_kernel": "moe",
    "make_humming_moe_quant_config": "moe",
    "select_humming_moe_experts": "moe",
}


def __getattr__(name: str):
    submod = _LAZY_MOE_EXPORTS.get(name)
    if submod is not None:
        import importlib

        mod = importlib.import_module(f"{__name__}.{submod}")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")`,
		why: "defer importing humming MoE/activation submodules (which pull fused_moe and torch._inductor/_dynamo, ~1.3 s) when only linear kernels are imported",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py",
		old: `import torch

import vllm._custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts`,
		new: `from typing import TYPE_CHECKING

import torch

import vllm._custom_ops as ops
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts`,
		why: "move type-only RoutedExperts import under TYPE_CHECKING in marlin_utils_fp4",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py",
		old: `    layer: RoutedExperts,`,
		new: `    layer: "RoutedExperts",`,
		why: "quote type-only RoutedExperts annotation in marlin_utils_fp4",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/flashinfer_utils.py",
		old: `from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from flashinfer.fused_moe.core import ActivationType`,
		new: `from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from flashinfer.fused_moe.core import ActivationType
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation`,
		why: "defer importing fused_moe.activation in flashinfer_utils until MoE activation conversion runs",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/flashinfer_utils.py",
		old: `def activation_to_flashinfer_int(activation: MoEActivation) -> int:`,
		new: `def activation_to_flashinfer_int(activation: "MoEActivation") -> int:`,
		why: "quote type-only MoEActivation annotation",
	},
	{
		file: "vllm/model_executor/layers/quantization/utils/flashinfer_utils.py",
		old: `def activation_to_flashinfer_type(activation: MoEActivation) -> "ActivationType":
    from flashinfer.fused_moe.core import ActivationType`,
		new: `def activation_to_flashinfer_type(activation: "MoEActivation") -> "ActivationType":
    from flashinfer.fused_moe.core import ActivationType
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation`,
		why: "import MoEActivation lazily inside activation_to_flashinfer_type",
	},
	{
		file: "torch/_library/triton.py",
		old: `        from torch._inductor.utils import IndentedBuffer

        buffer = IndentedBuffer()
        buffer.splice(source, strip=True)
        tree = ast.parse(buffer.getrawvalue())`,
		new: `        import textwrap

        tree = ast.parse(textwrap.dedent(source).strip())`,
		why: "use textwrap.dedent instead of importing torch._inductor.utils.IndentedBuffer just to dedent @triton_op source strings (~750 ms per process)",
	},
	{
		file: "vllm/compilation/decorators.py",
		old: `import torch
import torch.nn as nn
from torch._dynamo.symbolic_convert import InliningInstructionTranslator`,
		new: `import torch
import torch.nn as nn
# Translocal: InliningInstructionTranslator is imported lazily when compilation runs.`,
		why: "defer importing torch._dynamo and torch._inductor (~750 ms) until a model is actually compiled",
	},
	{
		file: "vllm/compilation/decorators.py",
		old: `    def _mark_dynamic_inputs(
        mod: type[_T], ds_type: DynamicShapesType, *args: Any, **kwargs: Any
    ) -> None:
        def mark_dynamic(`,
		new: `    def _mark_dynamic_inputs(
        mod: type[_T], ds_type: DynamicShapesType, *args: Any, **kwargs: Any
    ) -> None:
        import importlib

        importlib.import_module("torch._dynamo")

        def mark_dynamic(`,
		why: "ensure torch._dynamo is imported before marking dynamic inputs during compilation",
	},
	{
		file: "vllm/compilation/decorators.py",
		old: `        # 2. every time Dynamo sees a function call, it will inline
        # the function by calling InliningInstructionTranslator.inline_call_
        # we hijack this function to know all the functions called
        # during Dynamo tracing, and their corresponding files
        inline_call = InliningInstructionTranslator.inline_call_`,
		new: `        # 2. every time Dynamo sees a function call, it will inline
        # the function by calling InliningInstructionTranslator.inline_call_
        # we hijack this function to know all the functions called
        # during Dynamo tracing, and their corresponding files
        import importlib
        from torch._dynamo.symbolic_convert import InliningInstructionTranslator

        importlib.import_module("torch._inductor.config")

        inline_call = InliningInstructionTranslator.inline_call_`,
		why: "import InliningInstructionTranslator and torch._inductor.config lazily inside torch.compile path without shadowing module-level torch",
	},
	{
		file: "vllm/config/model.py",
		old: `            quantization_methods = [
                q for q in supported_quantization if q not in overrides
            ]
            # Any custom overrides will be in quantization_methods so we place
            # them at the start of the list so custom overrides have preference
            # over the built-in ones.
            quantization_methods = quantization_methods + overrides

            # Detect which checkpoint is it
            for name in quantization_methods:`,
		new: `            # Translocal: avoid importing all ~28 quantization backends (and
            # fused_moe / torch._inductor, ~2 s in APIServer) when no override
            # backend can match this checkpoint's quant_method.
            qm_lower = (quant_method or "").lower()
            model_type = getattr(self.hf_config, "model_type", None)
            needs_override_scan = (
                bool(me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG)
                or self.quantization in ("humming", "moe_wna16", "deepseek_v4_fp8")
                or qm_lower
                in (
                    "awq",
                    "gptq",
                    "auto-round",
                    "mxfp4",
                    "gpt_oss_mxfp4",
                    "mxfp8",
                    "deepseek_v4_fp8",
                )
                or qm_lower.startswith("modelopt")
                or (
                    qm_lower == "fp8"
                    and model_type
                    in (
                        "deepseek_v4",
                        "deepseek_v4_text",
                        "deepseek_v41",
                        "deepseek_v41_text",
                    )
                )
            )
            if needs_override_scan:
                quantization_methods = [
                    q
                    for q in me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG
                    if q not in overrides
                ] + overrides
            else:
                quantization_methods = []

            # Detect which checkpoint is it
            for name in quantization_methods:`,
		why: "skip probing all ~28 quantization backends in ModelConfig._verify_quantization when no override can match (~2.0 s saved in APIServer)",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor

        self.elastic_ep_executor = ElasticEPScalingExecutor(self)`,
		new: `        # Translocal: resolve ElasticEPScalingExecutor lazily so single-GPU
        # dense models never import fused_moe / torch._inductor (~1.2 s).
        self._elastic_ep_executor = None`,
		why: "defer importing ElasticEPScalingExecutor (which pulls fused_moe and torch._inductor/_dynamo, ~1.2 s) until elastic EP is actually used",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `    @property
    def sleep_mode_backend(self) -> "SleepModeBackend":`,
		new: `    @property
    def elastic_ep_executor(self):
        if self._elastic_ep_executor is None:
            from vllm.distributed.elastic_ep.elastic_execute import (
                ElasticEPScalingExecutor,
            )

            self._elastic_ep_executor = ElasticEPScalingExecutor(self)
        return self._elastic_ep_executor

    @property
    def sleep_mode_backend(self) -> "SleepModeBackend":`,
		why: "expose elastic_ep_executor lazily on demand",
	},
	{
		file: "vllm/v1/worker/gpu_worker.py",
		old: `        self.elastic_ep_executor.shutdown()`,
		new: `        if elastic_ep_executor := getattr(self, "_elastic_ep_executor", None):
            elastic_ep_executor.shutdown()`,
		why: "skip shutting down elastic_ep_executor if it was never constructed",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptQuantConfigBase,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )`,
		new: `    # Translocal: defer modelopt and online.base (both pull fused_moe and
    # torch._inductor/_dynamo, ~1.4 s) until actually needed.
    def _online_quant_cls():
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )

        return OnlineQuantizationConfig`,
		why: "defer importing modelopt and online.base (which pull fused_moe and torch._inductor/_dynamo, ~1.4 s) for pre-quantized checkpoints in get_quant_config",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `        checkpoint_config.online_quantization_config = OnlineQuantizationConfig(
            online_args
        )`,
		new: `        checkpoint_config.online_quantization_config = _online_quant_cls()(
            online_args
        )`,
		why: "resolve OnlineQuantizationConfig lazily in maybe_compose_online_quantization",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `    def make_checkpoint_config(config: dict[str, Any]) -> QuantizationConfig:
        if issubclass(quant_cls, ModelOptQuantConfigBase):`,
		new: `    def make_checkpoint_config(config: dict[str, Any]) -> QuantizationConfig:
        import sys

        modelopt_mod = sys.modules.get(
            "vllm.model_executor.layers.quantization.modelopt"
        )
        if modelopt_mod is not None and issubclass(
            quant_cls, modelopt_mod.ModelOptQuantConfigBase
        ):`,
		why: "check ModelOptQuantConfigBase subclass lazily only when modelopt module is already loaded",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `    if quant_cls is OnlineQuantizationConfig and online_args is not None:
        assert isinstance(online_args, QuantizationConfigArgs)
        return OnlineQuantizationConfig(args=online_args)`,
		new: `    if online_args is not None and quant_cls is _online_quant_cls():
        assert isinstance(online_args, QuantizationConfigArgs)
        return _online_quant_cls()(args=online_args)`,
		why: "check OnlineQuantizationConfig lazily only when online_args is set",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `            assert fp8_args is not None
            return OnlineQuantizationConfig(args=fp8_args)
        if model_config.quantization in _ONLINE_SHORTHANDS:
            args = online_args or _ONLINE_SHORTHANDS[model_config.quantization]
            assert isinstance(args, QuantizationConfigArgs)
            return OnlineQuantizationConfig(args=args)`,
		new: `            assert fp8_args is not None
            return _online_quant_cls()(args=fp8_args)
        if model_config.quantization in _ONLINE_SHORTHANDS:
            args = online_args or _ONLINE_SHORTHANDS[model_config.quantization]
            assert isinstance(args, QuantizationConfigArgs)
            return _online_quant_cls()(args=args)`,
		why: "resolve OnlineQuantizationConfig lazily for online FP8/shorthand paths",
	},
	{
		file: "vllm/model_executor/model_loader/weight_utils.py",
		old: `    if len(quant_config_files) == 0:
        if model_config.quantization in _ONLINE_SHORTHANDS:
            args = online_args or _ONLINE_SHORTHANDS[model_config.quantization]
            assert isinstance(args, QuantizationConfigArgs)
            return OnlineQuantizationConfig(args=args)`,
		new: `    if len(quant_config_files) == 0:
        if model_config.quantization in _ONLINE_SHORTHANDS:
            args = online_args or _ONLINE_SHORTHANDS[model_config.quantization]
            assert isinstance(args, QuantizationConfigArgs)
            return _online_quant_cls()(args=args)`,
		why: "resolve OnlineQuantizationConfig lazily on missing-config online shorthand fallback",
	},
	{
		file: "vllm/config/model.py",
		old: `        # Init multimodal config if needed
        if self._model_info.supports_multimodal:
            self.hf_image_processor_config = get_hf_image_processor_config(
                self.model, hf_token=self.hf_token, revision=self.revision
            )`,
		new: `        # Init multimodal config if needed
        if self._model_info.supports_multimodal:
            self.hf_image_processor_config = (
                {}
                if language_model_only
                else get_hf_image_processor_config(
                    self.model, hf_token=self.hf_token, revision=self.revision
                )
            )`,
		why: "skip loading HF image processor config (which pulls transformers.modeling_utils, fsdp, and torch._dynamo/_inductor, ~0.8 s) when --language-model-only is set",
	},
	{
		file: "vllm/model_executor/layers/quantization/base_config.py",
		old: `    """Return the checkpoint method with configured online quantization."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase

    base_quant_method = quant_config.get_quant_method(layer, prefix)
    if quant_config.online_quantization_config is None:
        # No online configuration: retain the checkpoint method.
        return base_quant_method`,
		new: `    """Return the checkpoint method with configured online quantization."""
    base_quant_method = quant_config.get_quant_method(layer, prefix)
    if quant_config.online_quantization_config is None:
        # No online configuration: retain the checkpoint method without
        # importing fused_moe / online.fp8 / torch._inductor (~1.0 s).
        return base_quant_method

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase`,
		why: "fast-return checkpoint quant method before importing fused_moe and online.fp8 when online quantization is disabled (~1.0 s saved in EngineCore model init)",
	},
	{
		file: "vllm/config/speculative.py",
		old: `                    hf_overrides=draft_hf_overrides,
                    config_format=self.target_model_config.config_format,
                )`,
		new: `                    hf_overrides=draft_hf_overrides,
                    config_format=self.target_model_config.config_format,
                    language_model_only=(
                        self.target_model_config.multimodal_config.language_model_only
                        if self.target_model_config.multimodal_config is not None
                        else False
                    ),
                )`,
		why: "propagate --language-model-only to draft_model_config so MTP does not load HF image processors, modeling_utils, or Qwen3_5MTP in APIServer (~1.2 s)",
	},
	{
		file: "vllm/compilation/caching.py",
		old: `        # Skip files that don't exist (e.g., <string>, <frozen modules>, etc.)
        if not os.path.isfile(filepath):
            file_contents[filepath] = ""
        else:
            with open(filepath, encoding="utf-8") as f:
                file_contents[filepath] = f.read()`,
		new: `        # Skip files that don't exist (e.g., <string>, <frozen modules>, etc.)
        if not os.path.isfile(filepath):
            from translocal_vllm.code_bundle import read_text as _read_bundled_text

            bundled = _read_bundled_text(filepath)
            file_contents[filepath] = bundled if bundled is not None else ""
        else:
            with open(filepath, encoding="utf-8") as f:
                file_contents[filepath] = f.read()`,
		why: "read archived source files from translocal-site.zip when verifying Mega AOT compilation cache checksums",
	},
	{
		file: "vllm/model_executor/models/registry.py",
		old: `        hasher = safe_hash(b"", usedforsecurity=False)
        for path in module_paths:
            hasher.update(path.relative_to(root_path).as_posix().encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
        return hasher.hexdigest()`,
		new: `        hasher = safe_hash(b"", usedforsecurity=False)
        for path in module_paths:
            hasher.update(path.relative_to(root_path).as_posix().encode("utf-8"))
            hasher.update(b"\0")
            if path.is_file():
                raw = path.read_bytes()
            else:
                from translocal_vllm.code_bundle import read_bytes as _read_bundled_bytes

                raw = _read_bundled_bytes(path)
                if raw is None:
                    raise FileNotFoundError(path)
            hasher.update(raw)
            hasher.update(b"\0")
        return hasher.hexdigest()`,
		why: "hash archived model sources from translocal-site.zip so bundled runtime/modelinfos caches stay warm",
	},
	{
		file: "transformers/utils/import_utils.py",
		old: `    if os.path.isfile(module_path):
        module_path = os.path.dirname(module_path)

    adjacent_modules = []

    with os.scandir(module_path) as entries:
        for entry in entries:
            if entry.name == "__pycache__":
                continue
            if entry.is_dir():
                import_structure[entry.name] = create_import_structure_from_path(entry.path)
            elif not entry.name.startswith(("convert_", "modular_")):
                adjacent_modules.append(entry.name)

    # We're only taking a look at files different from __init__.py
    # We could theoretically require things directly from the __init__.py
    # files, but this is not supported at this time.
    if "__init__.py" in adjacent_modules:
        adjacent_modules.remove("__init__.py")

    module_requirements = {}
    for module_name in adjacent_modules:
        # Only modules ending in ` + "`" + `.py` + "`" + ` are accepted here.
        if not module_name.endswith(".py"):
            continue

        with open(os.path.join(module_path, module_name), encoding="utf-8") as f:
            file_content = f.read()`,
		new: `    if os.path.isfile(module_path) or str(module_path).endswith(".py"):
        module_path = os.path.dirname(module_path)

    adjacent_modules = []

    from translocal_vllm.code_bundle import list_dir as _bundled_list_dir, read_text as _bundled_read_text

    for entry_name, entry_is_dir, entry_path in _bundled_list_dir(module_path):
        if entry_name == "__pycache__":
            continue
        if entry_is_dir:
            import_structure[entry_name] = create_import_structure_from_path(entry_path)
        elif not entry_name.startswith(("convert_", "modular_")):
            adjacent_modules.append(entry_name)

    # We're only taking a look at files different from __init__.py
    # We could theoretically require things directly from the __init__.py
    # files, but this is not supported at this time.
    if "__init__.py" in adjacent_modules:
        adjacent_modules.remove("__init__.py")

    module_requirements = {}
    for module_name in adjacent_modules:
        # Only modules ending in ` + "`" + `.py` + "`" + ` are accepted here.
        if not module_name.endswith(".py"):
            continue

        file_content = _bundled_read_text(os.path.join(module_path, module_name), encoding="utf-8")
        if file_content is None:
            raise FileNotFoundError(os.path.join(module_path, module_name))`,
		why: "allow Transformers create_import_structure_from_path to scan subpackages archived in translocal-site.zip",
	},
	{
		file: "vllm/model_executor/models/registry.py",
		old: `        if model_path is not None and model_path.exists():
            module_hash = self._get_modelinfo_module_hash(model_path)`,
		new: `        from translocal_vllm.code_bundle import exists as _bundled_exists

        if model_path is not None and (model_path.exists() or _bundled_exists(model_path)):
            module_hash = self._get_modelinfo_module_hash(model_path)`,
		why: "allow modelinfo lookup when the model module lives inside translocal-site.zip",
	},
	{
		file: "vllm/ir/util.py",
		old: `        elif isinstance(src, Path):
            src_str = src.read_text()`,
		new: `        elif isinstance(src, Path):
            from translocal_vllm.code_bundle import read_text as _read_bundled_text

            bundled = _read_bundled_text(src)
            src_str = bundled if bundled is not None else src.read_text()`,
		why: "read archived source files from translocal-site.zip when computing vLLM IR op UUIDs",
	},
	{
		file: "torch/_dynamo/utils.py",
		old: `def import_submodule(mod: types.ModuleType) -> None:
    """
    Ensure all the files in a given submodule are imported
    """
    for filename in sorted(os.listdir(os.path.dirname(cast(str, mod.__file__)))):
        if filename.endswith(".py") and filename[0] != "_":
            importlib.import_module(f"{mod.__name__}.{filename[:-3]}")`,
		new: `def import_submodule(mod: types.ModuleType) -> None:
    """
    Ensure all the files in a given submodule are imported
    """
    from translocal_vllm.code_bundle import list_dir as _bundled_list_dir

    for filename, _, _ in _bundled_list_dir(os.path.dirname(cast(str, mod.__file__))):
        if filename.endswith(".py") and filename[0] != "_":
            importlib.import_module(f"{mod.__name__}.{filename[:-3]}")`,
		why: "discover torch._dynamo submodules (such as backends) when archived in translocal-site.zip",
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
