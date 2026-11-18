package engine

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

// logBuffer keeps the most recent lines of vLLM output for the log view
// and for explaining failures.
type logBuffer struct {
	mu    sync.Mutex
	lines []string
	next  int
	full  bool
}

const logLines = 2000

func (b *logBuffer) add(line string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.lines == nil {
		b.lines = make([]string, logLines)
	}
	b.lines[b.next] = line
	b.next = (b.next + 1) % logLines
	b.full = b.full || b.next == 0
}

// snapshot returns the buffered lines, oldest first.
func (b *logBuffer) snapshot() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.full {
		return append([]string(nil), b.lines[:b.next]...)
	}
	return append(append([]string(nil), b.lines[b.next:]...), b.lines[:b.next]...)
}

func (b *logBuffer) reset() {
	b.mu.Lock()
	b.lines, b.next, b.full = nil, 0, false
	b.mu.Unlock()
}

var ansi = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]`)

// cleanLine removes terminal colour codes and progress-bar redraws.
func cleanLine(s string) string {
	s = ansi.ReplaceAllString(s, "")
	if i := strings.LastIndexByte(s, '\r'); i >= 0 {
		s = s[i+1:]
	}
	return strings.TrimRight(s, " \t")
}

// stage maps a log line to a startup step shown to the user. The patterns
// follow vLLM 0.32's messages; an unrecognised message only means the step
// shown stays unchanged, the health check still decides readiness.
func stage(line string) string {
	switch {
	case strings.Contains(line, "Loading weights took"), strings.Contains(line, "Model loading took"):
		return "测量显存与预热模型"
	case strings.Contains(line, "Using cache directory:") && strings.Contains(line, "torch.compile"):
		return "编译计算图（首次启动较慢，之后会使用缓存）"
	case strings.Contains(line, "Loading safetensors"), strings.Contains(line, "Starting to load model"):
		return "加载模型权重"
	case strings.Contains(line, "KV cache size:"):
		return "分配 KV 缓存"
	case strings.Contains(line, "Capturing CUDA graphs"):
		return "捕获 CUDA Graph"
	case strings.Contains(line, "init engine (profile, create kv cache, warmup model) took"):
		return "启动 API 服务"
	}
	return ""
}

var kvLine = regexp.MustCompile(`KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x`)

// kvCapacity parses vLLM's report of the KV cache it allocated.
func kvCapacity(line string) (tokens int, concurrency float64, ok bool) {
	m := kvLine.FindStringSubmatch(line)
	if m == nil {
		return 0, 0, false
	}
	tokens, err1 := strconv.Atoi(strings.ReplaceAll(m[1], ",", ""))
	concurrency, err2 := strconv.ParseFloat(m[3], 64)
	return tokens, concurrency, err1 == nil && err2 == nil
}

var seqLimit = regexp.MustCompile(`exceeds available Mamba cache blocks \((\d+)\)`)

// SeqLimit returns how many concurrent requests vLLM said it can hold when
// a start failed for having too little cache for max_num_seqs, or 0. This
// applies to hybrid models (linear attention), which keep a state block per
// running request.
func SeqLimit(lines []string) int { return lastNumber(seqLimit, lines) }

var maxLenLimit = regexp.MustCompile(`estimated maximum model length is (\d+)`)

// MaxLenLimit returns the longest request vLLM estimated its cache can hold
// when a start failed for having too little cache for the maximum request
// length (--max-model-len), or 0.
func MaxLenLimit(lines []string) int { return lastNumber(maxLenLimit, lines) }

// CompiledFresh reports that a start compiled the model rather than loading
// it from the compile cache. Compiling (Inductor and Triton autotuning)
// briefly takes extra memory, about 0.9 GiB for Index-Translate 2B, which
// vLLM counts against the budget, so a start can fail the first time only.
func CompiledFresh(lines []string) bool {
	for _, l := range lines {
		if strings.Contains(l, "Compiling a graph for compile range") {
			return true
		}
	}
	return false
}

// NoKVRoom reports that a start failed because the weights and working
// buffers took the whole budget, leaving nothing for the KV cache. Shorter
// requests do not help then; fewer concurrent requests do (Plan.Compacted).
func NoKVRoom(lines []string) bool {
	for _, l := range lines {
		if strings.Contains(l, "No available memory for the cache blocks") ||
			strings.Contains(l, "not enough GPU memory available to serve even a single token") {
			return true
		}
	}
	return false
}

// lastNumber returns the number re captures in the last line it matches.
func lastNumber(re *regexp.Regexp, lines []string) int {
	for i := len(lines) - 1; i >= 0; i-- {
		if m := re.FindStringSubmatch(lines[i]); m != nil {
			n, _ := strconv.Atoi(m[1])
			return n
		}
	}
	return 0
}

// explainFailure turns the last log lines of a failed start into advice.
func explainFailure(lines []string, p *Plan, exitCode int) string {
	has := func(patterns ...string) bool {
		for _, l := range lines {
			for _, pat := range patterns {
				if strings.Contains(l, pat) {
					return true
				}
			}
		}
		return false
	}
	if n := SeqLimit(lines); n > 0 {
		return fmt.Sprintf("显存上限只够同时处理 %d 个请求，少于设置的最大并发 %d。请调高显存上限，或把最大并发调到 %d 以下。", n, p.MaxSeqs, n)
	}
	switch {
	case has("less than desired GPU memory utilization"):
		return "启动时空闲显存不足：其他程序在启动过程中占用了显存。请关闭占用显存的程序（游戏、浏览器硬件加速等）后重试，或调低显存上限。"
	case NoKVRoom(lines):
		return "显存上限太小：放下模型和计算缓冲后，没有剩余显存给 KV 缓存。请关闭占用显存的程序后调高显存上限，或换用更小的模型。"
	case has("larger than the available KV cache memory"):
		return fmt.Sprintf("显存上限放不下一条完整长度（%d tokens）的请求。请提高显存上限，或调小“单次最大长度”。", p.ContextLen)
	case has("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED"):
		return "显存不足，服务已退出。请关闭占用显存的程序，或调低最大并发数、单次最大长度，或换用更小的模型。"
	case has("address already in use", "error while attempting to bind", "WinError 10048", "Errno 10048"):
		return fmt.Sprintf("端口 %d 已被其他程序占用，请在设置中更换端口。", p.Port)
	case has("CUDA driver version is insufficient", "cudaErrorInsufficientDriver", "NVIDIA driver on your system is too old"):
		return "NVIDIA 驱动过旧，请更新到最新驱动后重试。"
	case has("safetensors_rust.SafetensorError", "HeaderTooLarge", "incomplete metadata", "Error while deserializing header"):
		return "模型文件已损坏，请在“模型”页删除后重新下载。"
	}
	what := "服务意外退出"
	if exitCode >= 0 {
		what = fmt.Sprintf("服务意外退出（退出码 %d）", exitCode)
	}
	cause := rootCause(lines)
	if len([]rune(cause)) > 300 {
		cause = string([]rune(cause)[:300]) + "…"
	}
	if cause == "" {
		return what + "。请查看服务日志。"
	}
	return what + "。错误：" + cause
}

var exceptionLine = regexp.MustCompile(`^[A-Za-z_][\w.]*(Error|Exception|Interrupt): `)

// rootCause picks the first exception a traceback ends in; later ones are
// usually consequences of it. Without one, the last non-empty line.
func rootCause(lines []string) string {
	for _, l := range lines {
		if exceptionLine.MatchString(l) {
			return strings.TrimSpace(l)
		}
	}
	for i := len(lines) - 1; i >= 0; i-- {
		if l := strings.TrimSpace(lines[i]); l != "" {
			return l
		}
	}
	return ""
}
