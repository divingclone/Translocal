// Package models is the registry of supported translation models. Adding a
// model means adding one Model value to the registry below; nothing else in
// the app knows about specific models.
package models

import "strings"

// Sampling holds decoding defaults. Zero fields are left to vLLM.
type Sampling struct {
	Temperature       float64
	TopP              float64
	TopK              int
	RepetitionPenalty float64
}

// Family groups models that share prompts, languages and decoding defaults.
type Family struct {
	ID        string
	Languages []string // supported language codes, in display order
	Sampling  Sampling
	// ChatTemplateKwargs are applied to every chat request: by the built-in
	// client explicitly, and as server defaults for external API clients.
	ChatTemplateKwargs map[string]any
	prompt             func(text string, source, target Language) string
}

// Prompt builds the single user message asking the model to translate text.
// source may be Auto.
func (f *Family) Prompt(text string, source, target Language) string {
	return f.prompt(text, source, target)
}

// SupportedLanguages returns the family's languages in display order.
func (f *Family) SupportedLanguages() []Language {
	out := make([]Language, 0, len(f.Languages))
	for _, code := range f.Languages {
		if l, ok := LookupLanguage(code); ok {
			out = append(out, l)
		}
	}
	return out
}

// Supports reports whether the family can translate into or from code.
func (f *Family) Supports(code string) bool {
	for _, c := range f.Languages {
		if c == code {
			return true
		}
	}
	return false
}

// Variant is one downloadable checkpoint of a model, such as NVFP4 weights
// for RTX 50 cards.
type Variant struct {
	ID         string
	Label      string
	Repo       string  // Hugging Face repository
	Revision   string  // pinned commit, so downloads are reproducible
	DownloadGB float64 // approximate, shown before the file list is fetched
	// MinSM is the lowest supported compute capability times ten, e.g. 120
	// for RTX 50 and 80 for RTX 30.
	MinSM int
	// MinVRAMGiB is the smallest budget that starts with the default request
	// length; budgets near it run fewer requests at once (engine.compactMargin).
	// RecommendedVRAMGiB is the automatic budget. Measured on RTX 5090 with
	// tools/bench -vram: the recommendation is the smallest budget without
	// slower 256-request throughput (Hy-MT2 NVFP4 4 GiB, INT4 5 GiB,
	// Index-Translate 8 GiB with a bfloat16 state); the minimum leaves room
	// for the measuring noise of vLLM near its limit (about 0.3 GiB).
	MinVRAMGiB         float64
	RecommendedVRAMGiB float64
	SparseGraphs       bool              // use the tuned CUDA graph capture sizes in automatic mode
	AutoArgs           []string          // extra automatic-mode arguments for this graph schedule
	Args               []string          // extra `vllm serve` arguments
	Env                map[string]string // extra environment for vLLM
}

// Model is a translation model offered in the app.
type Model struct {
	ID         string
	Name       string
	Publisher  string
	Summary    string
	Homepage   string // the publisher's release page, linked from the model card
	Family     *Family
	ContextLen int      // default maximum tokens per request (prompt + output)
	Args       []string // `vllm serve` arguments shared by all variants
	Variants   []Variant
	// BatchTokens is the scheduler's token budget per step; 0 = 2048. Larger
	// steps use the GPU better but need more activation memory.
	BatchTokens int
	// PrefixCaching reuses the computed prompt template across requests.
	// Hybrid models (Index-Translate) cache whole 544-token blocks, longer
	// than the template, so it only helps attention-only models.
	PrefixCaching bool
	// MTP is the speculative decoding configuration for the model's own
	// multi-token-prediction head, used in low-latency mode; empty when the
	// model has none. It speeds up single requests but lowers throughput
	// under heavy concurrency.
	MTP string
}

// VariantFor returns the preferred variant for a GPU with compute capability
// sm (times ten). Variants are listed in order of preference.
func (m *Model) VariantFor(sm int) (*Variant, bool) {
	for i := range m.Variants {
		if sm >= m.Variants[i].MinSM {
			return &m.Variants[i], true
		}
	}
	return nil, false
}

// Variant returns the variant with the given ID.
func (m *Model) Variant(id string) (*Variant, bool) {
	for i := range m.Variants {
		if m.Variants[i].ID == id {
			return &m.Variants[i], true
		}
	}
	return nil, false
}

// DirName is the folder name of a downloaded variant inside the models folder.
func (m *Model) DirName(v *Variant) string { return m.ID + "-" + v.ID }

// All returns every registered model in display order.
func All() []*Model { return registry }

// Lookup returns the model with the given ID.
func Lookup(id string) (*Model, bool) {
	for _, m := range registry {
		if m.ID == id {
			return m, true
		}
	}
	return nil, false
}

func hyMTPrompt(text string, source, target Language) string {
	// The card gives Chinese and English prompts with matching language
	// names; use the Chinese one whenever Chinese is involved.
	name, english := target.Name, target.English
	if target.Code == "nb" {
		// Hy-MT3's card lists nb as 挪威语 / Norwegian alongside nn (新挪威语).
		name, english = "挪威语", "Norwegian"
	}
	if isChinese(target) || isChinese(source) || (source == Auto && looksChinese(text)) {
		return "将以下文本翻译为" + name + "，注意只需要输出翻译后的结果，不要额外解释：\n\n" + text
	}
	return "Translate the following text into " + english +
		". Note that you should only output the translated result without any additional explanation:\n\n" + text
}

var hyMT3 = &Family{
	ID: "hy-mt3",
	Languages: []string{
		"zh", "en", "ja", "ko", "zh-Hant", "yue", "fr", "de", "es", "pt", "it", "ru",
		"ar", "tr", "th", "vi", "ms", "id", "fil", "hi", "pl", "cs", "nl", "uk", "fa", "he",
		"km", "my", "gu", "ur", "te", "mr", "bn", "ta",
		"el", "ro", "sv", "da", "nb", "nn", "fi", "hu", "sk", "bg", "sr", "hr", "sl",
		"sq", "mk", "be", "lt", "lv", "et", "is", "ga", "gd", "cy", "ca", "gl", "eu",
		"af", "lb", "mt", "eo", "yi", "hy", "ka", "az", "uz", "ky", "tk", "tg", "tt", "ba",
		"ku", "ckb", "ps", "ne", "si", "pa", "sd", "as", "or", "kn", "ml", "sa", "lo",
		"jv", "su", "ceb", "war", "sw", "am", "so", "mg", "ht",
		"bo", "ug", "kk-Arab", "kk-Cyrl", "mn-Mong", "mn-Cyrl",
	},
	// Recommended by the Hy-MT3 model card for the 1.8B and 7B models.
	Sampling: Sampling{Temperature: 0.7, TopP: 0.6, TopK: 20, RepetitionPenalty: 1.05},
	prompt:   hyMTPrompt,
}

var hyMT2 = &Family{
	ID: "hy-mt2",
	Languages: []string{"zh", "en", "ja", "ko", "zh-Hant", "yue", "fr", "de", "es", "pt", "it", "ru",
		"ar", "tr", "th", "vi", "ms", "id", "fil", "hi", "pl", "cs", "nl", "uk", "fa", "he", "km",
		"my", "gu", "ur", "te", "mr", "bn", "ta", "bo", "kk", "mn", "ug"},
	// Recommended by the Hy-MT2 model card for the 1.8B and 7B models.
	Sampling: Sampling{Temperature: 0.7, TopP: 0.6, TopK: 20, RepetitionPenalty: 1.05},
	prompt:   hyMTPrompt,
}

var indexTranslate = &Family{
	ID: "index-translate",
	Languages: []string{"zh", "en", "ja", "ko", "zh-Hant", "yue", "fr", "de", "es", "pt", "it", "ru",
		"ar", "tr", "th", "vi", "ms", "id", "fil", "hi", "pl", "cs", "nl", "uk", "fa", "he", "km",
		"my", "gu", "ur", "te", "mr", "bn", "ta", "bo", "kk", "mn", "ug", "ro", "sv", "el", "da",
		"hu", "fi", "nb", "sk", "bg"},
	// The official client decodes greedily with thinking disabled; with
	// thinking on, reasoning text can replace the translation.
	Sampling:           Sampling{Temperature: 0},
	ChatTemplateKwargs: map[string]any{"enable_thinking": false},
	prompt: func(text string, source, target Language) string {
		// Matches build_prompt in the official inference/llm/call_api.py.
		text = strings.TrimSpace(text)
		if source != Auto {
			return "请将以下" + source.Name + "文本翻译为" + target.Name + "，直接输出翻译结果，不要进行任何解释。\n\n" + text
		}
		return "请将以下文本翻译为" + target.Name + "，直接输出翻译结果，不要进行任何解释。\n\n" + text
	},
}

// Index-Translate checkpoints are Qwen3.5 vision-language models; Translocal
// translates text only, so the vision encoder is not loaded. Their linear
// attention layers would use FlashInfer's prefill kernel on RTX 50, which is
// compiled on first use and needs a CUDA toolkit; the Triton kernels need none.
var indexTranslateArgs = []string{
	"--language-model-only",
	// The release runtime leaves out FlashAttention 2 (362 MB); Triton
	// attention measured 2% slower for this model.
	"--attention-backend", "TRITON_ATTN",
	"--additional-config", `{"gdn_prefill_backend":"triton"}`,
	// The checkpoint asks for a float32 linear-attention state: 1 MiB per layer
	// and request, the largest part of the memory a request takes. bfloat16
	// halves it; translations differed no more than between two float32 runs
	// (vLLM's results vary with how requests are batched), and the 9B model
	// ran 256 instead of 192 requests in 14 GiB, +48% throughput.
	"--mamba-ssm-cache-dtype", "bfloat16",
}

// Two draft tokens per step from the checkpoint's MTP layer measured fastest
// for 1–32 concurrent requests (+20–33% on RTX 5090 with the 2B model).
const indexTranslateMTP = `{"method":"mtp","num_speculative_tokens":2}`

var hyMTArgs = []string{
	"--kv-cache-dtype", "int8_per_token_head",
	"--attention-backend", "TRITON_ATTN",
}

var registry = []*Model{
	{
		ID:            "hy-mt3-1.8b",
		Name:          "Hy-MT3 1.8B",
		Publisher:     "腾讯混元",
		Summary:       "轻量快速，102 种语言互译",
		Homepage:      "https://github.com/Tencent-Hunyuan/Hy-MT3/blob/main/README_CN.md",
		Family:        hyMT3,
		ContextLen:    8192,
		BatchTokens:   4096,
		PrefixCaching: true,
		Args:          hyMTArgs,
		Variants: []Variant{
			{
				ID: "nvfp4", Label: "NVFP4", Repo: "divingclone/Hy-MT3-1.8B-NVFP4-vLLM",
				Revision: "ef5fef8f63b43950e071ff31da3a721ee5bae089", DownloadGB: 1.4,
				MinSM: 120, MinVRAMGiB: 2.5, RecommendedVRAMGiB: 4,
				Args: []string{"--linear-backend", "cutlass"}, SparseGraphs: true,
				AutoArgs: []string{"--compilation-config", `{"mode":0,"cudagraph_mode":"FULL"}`},
			},
			{
				ID: "int4", Label: "INT4", Repo: "divingclone/Hy-MT3-1.8B-INT4-vLLM",
				Revision: "01248c1050c2e072ea27008d84880fbcf309330e", DownloadGB: 1.3,
				MinSM: 80, MinVRAMGiB: 2.5, RecommendedVRAMGiB: 5,
				Args: []string{"--linear-backend", "marlin"}, SparseGraphs: true,
				AutoArgs: []string{"--compilation-config", `{"mode":0,"cudagraph_mode":"FULL"}`},
			},
		},
	},
	{
		ID:         "hy-mt2-1.8b",
		Name:       "Hy-MT2 1.8B",
		Publisher:  "腾讯混元",
		Summary:    "轻量快速，38 种语言互译",
		Homepage:   "https://github.com/Tencent-Hunyuan/Hy-MT2/blob/main/README_CN.md",
		Family:     hyMT2,
		ContextLen: 8192,
		// Measured on RTX 5090 with distinct requests: prefix caching +36% at
		// 256 concurrent requests; with 4096-token steps +13% at 32 and +48%
		// at 256 over neither. Index-Translate gained 1% from 4096-token steps.
		BatchTokens:   4096,
		PrefixCaching: true,
		Args:          hyMTArgs,
		Variants: []Variant{
			{
				ID: "nvfp4", Label: "NVFP4", Repo: "divingclone/Hy-MT2-1.8B-NVFP4-vLLM",
				Revision: "2fa2734cffce6dbea70e442095ba1c0f539d23e5", DownloadGB: 1.4,
				MinSM: 120, MinVRAMGiB: 2.5, RecommendedVRAMGiB: 4,
				Args: []string{"--linear-backend", "cutlass"}, SparseGraphs: true,
				AutoArgs: []string{"--compilation-config", `{"mode":0,"cudagraph_mode":"FULL"}`},
			},
			{
				ID: "int4", Label: "INT4", Repo: "divingclone/Hy-MT2-1.8B-INT4-vLLM",
				Revision: "ae89a0912cccff3f8b045c98b83682dceed3bf3d", DownloadGB: 1.3,
				MinSM: 80, MinVRAMGiB: 2.5, RecommendedVRAMGiB: 5,
				Args: []string{"--linear-backend", "marlin"}, SparseGraphs: true,
				AutoArgs: []string{"--compilation-config", `{"mode":0,"cudagraph_mode":"FULL"}`},
			},
		},
	},
	{
		ID:         "index-translate-2b",
		Name:       "Index-Translate 2B",
		Publisher:  "哔哩哔哩",
		Summary:    "支持 47 种常用语言",
		Homepage:   "https://github.com/bilibili/Index-Translate/blob/main/README_zh.md",
		Family:     indexTranslate,
		ContextLen: 8192,
		Args:       indexTranslateArgs,
		MTP:        indexTranslateMTP,
		Variants: []Variant{
			{
				ID: "fp4", Label: "FP4", Repo: "IndexTeam/Index-Translate-2B-FP4",
				Revision: "bf49b475ce2b75307f4da835a9d2e06758a6f040", DownloadGB: 3.2,
				SparseGraphs: true,
				MinSM:        120, MinVRAMGiB: 3.5, RecommendedVRAMGiB: 8,
			},
			{
				ID: "fp8", Label: "FP8", Repo: "IndexTeam/Index-Translate-2B-FP8",
				Revision: "e5f35a7f2d58ff91ef395128bebe3efcd01e4f62", DownloadGB: 3.2,
				SparseGraphs: true,
				MinSM:        80, MinVRAMGiB: 3.5, RecommendedVRAMGiB: 8,
			},
		},
	},
}
