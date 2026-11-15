"""vLLM plugin bundled with the Translocal runtime.

vLLM loads it in every process through the ``vllm.general_plugins`` entry
point. It holds the few adjustments the supported models need on native
Windows; everything else is configured by Translocal's command line.
"""


def register() -> None:
    """Called by vLLM at startup in the API server and engine processes."""
    from vllm import ModelRegistry

    # Hy-MT2: vLLM's Transformers backend cannot capture CUDA graphs for it;
    # see hunyuan.py. A string keeps torch out of the plugin's import.
    ModelRegistry.register_model(
        "HunYuanDenseV1ForCausalLM", "translocal_vllm.hunyuan:HunYuanDenseV1ForCausalLM"
    )
