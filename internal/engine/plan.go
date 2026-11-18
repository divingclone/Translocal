// Package engine plans, starts and supervises the vLLM server.
package engine

import (
	"fmt"
	"math"

	"translocal/internal/gpu"
	"translocal/internal/models"
)

// DefaultMaxSeqs is the default limit on concurrently processed requests.
// vLLM only uses as many slots as there are requests, and the KV cache
// limits real concurrency, so a high limit costs little.
const DefaultMaxSeqs = 256

// defaultBatchTokens is the scheduler's token budget per step for models
// that set none (models.Model.BatchTokens).
const defaultBatchTokens = 2048

// Small budgets. A budget less than compactMargin GiB above the variant's
// minimum runs at most compactMaxSeqs requests at once, in steps of at most
// compactBatchTokens tokens. The sampler's buffers (requests × vocabulary)
// and the CUDA graphs shrink with both: on RTX 5090, a budget 1 GiB below
// what 256 requests and 4096-token steps need went from no room at all for
// the KV cache to a working service, still fast at 32 concurrent requests.
const (
	compactMargin      = 1.0
	compactMaxSeqs     = 64
	compactBatchTokens = 2048
)

// Config is what the user chose, before validation.
type Config struct {
	Model       *models.Model
	Variant     *models.Variant
	ModelDir    string
	Device      gpu.Device
	VRAMGiB     float64 // budget; 0 = automatic
	ContextLen  int     // 0 = model default
	MaxSeqs     int     // 0 = DefaultMaxSeqs
	LowLatency  bool    // use the model's MTP head for speculative decoding, if any
	StartupMode int
	Host        string
	Port        int
	APIKey      string
}

// Plan is a validated launch configuration.
type Plan struct {
	Config
	BudgetBytes uint64  // VRAM vLLM may use in total: weights, activations, KV cache
	Utilization float64 // BudgetBytes as vLLM's --gpu-memory-utilization
	ContextLen  int
	MaxSeqs     int
	BatchTokens int  // tokens the scheduler processes per step, prompt and output
	GraphTokens int  // largest batch captured as a CUDA graph
	Compact     bool // small-budget limits applied, see compactMargin
}

// reserveBytes is free memory left untouched for the CUDA context vLLM
// creates before it measures free memory, and for other programs whose
// usage fluctuates. On Windows, exceeding physical VRAM does not fail but
// silently spills into much slower shared system memory.
func reserveBytes(total uint64) uint64 { return max(1<<30, total/25) }

// Fits reports whether d has enough memory in total to run v at all, with
// nothing else on it. Free memory is checked when the service starts.
func Fits(v *models.Variant, d gpu.Device) bool {
	return d.TotalBytes > reserveBytes(d.TotalBytes)+gibBytes(v.MinVRAMGiB)
}

// AutoBudget is the budget used when the user has not set one: the model's
// recommendation, reduced to what is free but never below its minimum.
func AutoBudget(v *models.Variant, d gpu.Device) uint64 {
	budget := gibBytes(v.RecommendedVRAMGiB)
	if avail := available(d); budget > avail {
		budget = avail
	}
	return budget
}

func available(d gpu.Device) uint64 {
	if r := reserveBytes(d.TotalBytes); d.FreeBytes > r {
		return d.FreeBytes - r
	}
	return 0
}

func gibBytes(g float64) uint64 { return uint64(g * (1 << 30)) }

// NewPlan validates c against the device's current free memory. Errors are
// written for the user and say what to change.
func NewPlan(c Config) (Plan, error) {
	p := Plan{Config: c, ContextLen: c.ContextLen, MaxSeqs: c.MaxSeqs, BatchTokens: c.Model.BatchTokens}
	if p.BatchTokens == 0 {
		p.BatchTokens = defaultBatchTokens
	}
	if p.ContextLen == 0 {
		p.ContextLen = c.Model.ContextLen
	}
	if p.MaxSeqs == 0 {
		p.MaxSeqs = DefaultMaxSeqs
	}
	if err := gpu.CheckDevice(c.Device); err != nil {
		return p, err
	}
	if c.Device.SM < c.Variant.MinSM {
		return p, fmt.Errorf("%s 的 %s 版本需要 RTX 50 系列显卡，请重新下载适合本机显卡的版本。", c.Model.Name, c.Variant.Label)
	}
	minBytes := gibBytes(c.Variant.MinVRAMGiB)
	avail := available(c.Device)
	others := c.Device.UsedBytes()
	if c.VRAMGiB > 0 {
		p.BudgetBytes = gibBytes(c.VRAMGiB)
		if p.BudgetBytes < minBytes {
			return p, fmt.Errorf("显存上限 %.1f GB 低于 %s 的最低需求 %.1f GB，请调高显存上限。", c.VRAMGiB, c.Model.Name, c.Variant.MinVRAMGiB)
		}
		if p.BudgetBytes > avail {
			return p, fmt.Errorf("显存不足：显存上限为 %.1f GB，但显卡当前只有 %.1f GB 可用（其他程序占用了 %.1f GB）。请关闭占用显存的程序，或调低显存上限。",
				c.VRAMGiB, gpu.GiB(avail), gpu.GiB(others))
		}
	} else {
		p.BudgetBytes = AutoBudget(c.Variant, c.Device)
		if p.BudgetBytes < minBytes {
			return p, fmt.Errorf("显存不足：%s 至少需要 %.1f GB 显存，显卡当前只有 %.1f GB 可用（其他程序占用了 %.1f GB）。请关闭占用显存的程序，或换用更小的模型。",
				c.Model.Name, c.Variant.MinVRAMGiB, gpu.GiB(avail), gpu.GiB(others))
		}
	}
	// Round down so vLLM never asks for more than we checked.
	p.Utilization = math.Floor(float64(p.BudgetBytes)/float64(c.Device.TotalBytes)*1000) / 1000
	p.GraphTokens = graphTokens(p.MaxSeqs, p.BatchTokens)
	if p.BudgetBytes < gibBytes(c.Variant.MinVRAMGiB+compactMargin) {
		p = p.Compacted()
	}
	return p, nil
}

// WithMaxSeqs returns p running at most n requests at once. The setting the
// user chose (Config.MaxSeqs) is kept, so it still compares equal to it.
func (p Plan) WithMaxSeqs(n int) Plan {
	p.MaxSeqs, p.GraphTokens = n, graphTokens(n, p.BatchTokens)
	return p
}

// Compacted returns p with the small-budget limits (see compactMargin). A
// concurrency the user chose is kept.
func (p Plan) Compacted() Plan {
	if p.Config.MaxSeqs == 0 {
		p.MaxSeqs = min(p.MaxSeqs, compactMaxSeqs)
	}
	p.BatchTokens = min(p.BatchTokens, compactBatchTokens)
	p.GraphTokens = graphTokens(p.MaxSeqs, p.BatchTokens)
	p.Compact = true
	return p
}

// WithContextLen returns p accepting requests of at most n tokens. The
// setting the user chose (Config.ContextLen) is kept.
func (p Plan) WithContextLen(n int) Plan {
	p.ContextLen = n
	return p
}

func graphTokens(maxSeqs, batchTokens int) int {
	// vLLM captures CUDA graphs for batches up to 2×max_num_seqs tokens by
	// default (64 at 32 requests). Steps mixing new prompts with ongoing
	// requests often exceed that and fall back to slow eager execution.
	// Capturing at least 256 tokens, up to 4 per request and a quarter of the
	// step budget, measured fastest: 512 for a 2048 budget (+62% at 32
	// requests in the previous project), 1024 for 4096 (Hy-MT2, see models).
	return min(batchTokens/4, max(256, 4*maxSeqs))
}
