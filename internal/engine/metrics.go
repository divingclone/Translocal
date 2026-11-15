package engine

import (
	"bufio"
	"strconv"
	"strings"
	"time"
)

// Metrics are live server statistics from vLLM's Prometheus endpoint.
type Metrics struct {
	Running   int     // requests being generated
	Waiting   int     // requests queued for KV cache or a free slot
	KVUsage   float64 // fraction of the KV cache in use, 0–1
	Generated float64 // output tokens since start
	Prompt    float64 // prompt tokens since start
	Requests  float64 // finished requests since start
	// OutputRate is output tokens per second over the last few seconds.
	OutputRate float64
}

// sample is one scrape of the counters, for rates.
type sample struct {
	at        time.Time
	generated float64
}

// parseMetrics reads the Prometheus text format, summing series over labels.
func parseMetrics(text string) Metrics {
	var m Metrics
	sc := bufio.NewScanner(strings.NewReader(text))
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || line[0] == '#' {
			continue
		}
		name, rest, ok := strings.Cut(line, " ")
		if i := strings.IndexByte(line, '{'); i >= 0 {
			j := strings.LastIndexByte(line, '}')
			if j < i {
				continue
			}
			name, rest, ok = line[:i], strings.TrimSpace(line[j+1:]), true
		}
		if !ok {
			continue
		}
		valueText, _, _ := strings.Cut(strings.TrimSpace(rest), " ") // drop optional timestamp
		v, err := strconv.ParseFloat(valueText, 64)
		if err != nil {
			continue
		}
		switch name {
		case "vllm:num_requests_running":
			m.Running += int(v)
		case "vllm:num_requests_waiting":
			m.Waiting += int(v)
		case "vllm:kv_cache_usage_perc":
			m.KVUsage = max(m.KVUsage, v)
		case "vllm:generation_tokens_total":
			m.Generated += v
		case "vllm:prompt_tokens_total":
			m.Prompt += v
		case "vllm:request_success_total":
			m.Requests += v
		}
	}
	return m
}

// rateWindow is how far back output throughput is averaged.
const rateWindow = 5 * time.Second

// tokenRate keeps recent samples and returns output tokens per second.
type tokenRate struct{ samples []sample }

func (r *tokenRate) add(at time.Time, generated float64) float64 {
	r.samples = append(r.samples, sample{at, generated})
	for len(r.samples) > 2 && at.Sub(r.samples[1].at) >= rateWindow {
		r.samples = r.samples[1:]
	}
	first := r.samples[0]
	dt := at.Sub(first.at).Seconds()
	if dt <= 0 || generated < first.generated {
		return 0
	}
	return (generated - first.generated) / dt
}
