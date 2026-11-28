// Command bench measures translation throughput through the real API, as
// clients see it: it starts the service with the given settings, warms it
// up, then sends the fixed cases at each concurrency level.
//
//	go run ./tools/bench -model hy-mt2-1.8b -c 32,256 -rounds 3
//
// Set TRANSLOCAL_HOME to the folder holding runtime/, models/ and data/.
// The cases (cases.json) are synthetic English/Chinese paragraphs for speed,
// not quality.
package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/gpu"
	"translocal/internal/models"
	"translocal/internal/translate"
)

//go:embed cases.json
var casesJSON []byte

type testCase struct {
	ID     string `json:"id"`
	Source string `json:"source_lang"`
	Target string `json:"target_lang"`
	Text   string `json:"text"`
}

func main() {
	model := flag.String("model", "hy-mt2-1.8b", "model ID")
	levels := flag.String("c", "32,256", "client concurrency levels")
	requests := flag.Int("n", 512, "requests per round")
	rounds := flag.Int("rounds", 3, "measured rounds per level, after one warm-up")
	seqs := flag.Int("seqs", 0, "server max concurrent requests (0 = default)")
	vram := flag.Float64("vram", 0, "VRAM budget in GiB (0 = automatic)")
	lowLatency := flag.Bool("lowlatency", false, "low-latency mode (MTP speculative decoding)")
	unique := flag.Bool("unique", false, "make every request of a round distinct (a number before the text), so only the prompt template is shared")
	casesFile := flag.String("cases", "", "read cases from this file instead and use each one once in the whole run, so no text repeats")
	dump := flag.String("dump", "", "write the translations of the first measured round to <dump>-c<N>.json, to compare settings")
	url := flag.String("url", "", "benchmark another OpenAI-compatible server at this base URL instead of starting the service")
	flag.Parse()
	log.SetFlags(log.Ltime)

	data := casesJSON
	if *casesFile != "" {
		var err error
		if data, err = os.ReadFile(*casesFile); err != nil {
			log.Fatal(err)
		}
	}
	var cases struct{ Cases []testCase }
	if err := json.Unmarshal(data, &cases); err != nil {
		log.Fatal(err)
	}
	// The app's client keeps at most translate.Parallel connections; give the
	// benchmark one connection per concurrent request instead.
	transport := &http.Transport{Proxy: nil, MaxIdleConnsPerHost: 1024}
	var m *models.Model
	var client *translate.Client
	var a *app.App
	if *url != "" {
		// Another OpenAI-compatible server: send the sampling settings and
		// chat template switches Translocal passes to vLLM on every request.
		var ok bool
		if m, ok = models.Lookup(*model); !ok {
			log.Fatalf("unknown model %q", *model)
		}
		extra := map[string]any{"temperature": m.Family.Sampling.Temperature}
		if s := m.Family.Sampling; s.TopP > 0 {
			extra["top_p"] = s.TopP
		}
		if s := m.Family.Sampling; s.TopK > 0 {
			extra["top_k"] = s.TopK
		}
		if s := m.Family.Sampling; s.RepetitionPenalty > 0 {
			extra["repeat_penalty"] = s.RepetitionPenalty
		}
		if len(m.Family.ChatTemplateKwargs) > 0 {
			extra["chat_template_kwargs"] = m.Family.ChatTemplateKwargs
		}
		client = translate.NewClient(strings.TrimSuffix(*url, "/"), "", "model")
		client.HTTP = &http.Client{Timeout: 5 * time.Minute, Transport: mergeBody{transport, extra}}
		log.Printf("external server %s, extra request fields %v", *url, extra)
	} else {
		a, m, client = startService(*model, *seqs, *vram, *lowLatency)
		defer a.Close()
		client.HTTP = &http.Client{Timeout: 5 * time.Minute, Transport: transport}
	}
	next := 0 // first unused case of -cases
	for _, level := range strings.Split(*levels, ",") {
		c, err := strconv.Atoi(strings.TrimSpace(level))
		if err != nil || c < 1 {
			log.Fatalf("bad concurrency %q", level)
		}
		// Low concurrency needs fewer requests for a stable figure.
		n := min(*requests, max(32, 16*c))
		base := make([]testCase, n)
		for i := range base {
			base[i] = cases.Cases[i%len(cases.Cases)]
			if *unique {
				base[i].Text = fmt.Sprintf("%d. %s", i+1, base[i].Text)
			}
		}
		var results []round
		for r := 0; r <= *rounds; r++ {
			work := base
			if *casesFile != "" {
				// Never repeat a text: engines that draft from earlier
				// answers would otherwise copy their own translation.
				if next+n > len(cases.Cases) {
					log.Fatalf("%s has %d cases; this run needs more", *casesFile, len(cases.Cases))
				}
				work, next = cases.Cases[next:next+n], next+n
			}
			res := run(client, m.Family, work, c)
			if r == 0 {
				log.Printf("c=%d warm-up: %s", c, res)
				continue
			}
			log.Printf("c=%d round %d: %s", c, r, res)
			if r == 1 && *dump != "" {
				data, _ := json.MarshalIndent(res.outputs, "", "  ")
				if err := os.WriteFile(fmt.Sprintf("%s-c%d.json", *dump, c), data, 0o644); err != nil {
					log.Fatal(err)
				}
			}
			results = append(results, res)
		}
		sort.Slice(results, func(i, j int) bool { return results[i].tps() < results[j].tps() })
		fmt.Printf("RESULT model=%s c=%d median %s\n", m.ID, c, results[len(results)/2])
	}
	if a != nil {
		if s, err := a.GPU(); err == nil {
			d, _ := s.Find("")
			log.Printf("GPU memory in use: %.2f GiB", gpu.GiB(d.UsedBytes()))
		}
	}
}

// startService starts Translocal's own service with the given settings and
// waits until it is ready.
func startService(model string, seqs int, vram float64, lowLatency bool) (*app.App, *models.Model, *translate.Client) {
	paths, err := config.Locate()
	if err != nil {
		log.Fatal(err)
	}
	changed := make(chan struct{}, 1)
	a := app.New(paths, func() {
		select {
		case changed <- struct{}{}:
		default:
		}
	})
	if err := a.TakeLoadError(); err != nil {
		log.Print(err)
	}
	err = a.UpdateSettings(func(s *config.Settings) {
		s.AutoStart, s.Model, s.MaxSeqs, s.VRAMGiB, s.LowLatency = false, model, seqs, vram, lowLatency
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := a.StartService(); err != nil {
		log.Fatal(err)
	}
	for range changed {
		st := a.Service()
		if st.State == engine.Failed {
			log.Fatal(st.Error)
		}
		if st.State == engine.Ready {
			log.Printf("ready in %s: %s %s, max %d requests, KV %d tokens, budget %.2f GiB",
				st.ReadyAt.Sub(st.StartedAt).Round(time.Second), st.Plan.Model.Name, st.Plan.Variant.Label,
				st.Plan.MaxSeqs, st.KVTokens, gpu.GiB(st.Plan.BudgetBytes))
			break
		}
	}
	st := a.Service()
	return a, st.Plan.Model, translate.NewClient(st.Plan.BaseURL(), st.Plan.APIKey, engine.ServedName)
}

// mergeBody adds fields to every JSON request body.
type mergeBody struct {
	next  http.RoundTripper
	extra map[string]any
}

func (t mergeBody) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		var body map[string]any
		data, err := io.ReadAll(req.Body)
		req.Body.Close()
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(data, &body); err == nil {
			for k, v := range t.extra {
				body[k] = v
			}
			data, _ = json.Marshal(body)
		}
		req = req.Clone(req.Context())
		req.Body, req.ContentLength = io.NopCloser(bytes.NewReader(data)), int64(len(data))
	}
	return t.next.RoundTrip(req)
}

type round struct {
	wall      time.Duration
	tokens    int
	failed    int
	latencies []time.Duration
	outputs   map[string]string // translation by case ID
}

func (r round) tps() float64 { return float64(r.tokens) / r.wall.Seconds() }

func (r round) String() string {
	sort.Slice(r.latencies, func(i, j int) bool { return r.latencies[i] < r.latencies[j] })
	pct := func(p float64) time.Duration {
		if len(r.latencies) == 0 {
			return 0
		}
		return r.latencies[int(p*float64(len(r.latencies)-1))]
	}
	return fmt.Sprintf("%.0f tokens/s, %d tokens in %.2fs, p50 %dms p95 %dms, %d failed",
		r.tps(), r.tokens, r.wall.Seconds(), pct(0.5).Milliseconds(), pct(0.95).Milliseconds(), r.failed)
}

var englishNames = map[string]string{"English": "en", "Chinese": "zh"}

func run(client *translate.Client, f *models.Family, work []testCase, concurrency int) round {
	var mu sync.Mutex
	res := round{outputs: map[string]string{}}
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	start := time.Now()
	for _, tc := range work {
		wg.Add(1)
		sem <- struct{}{}
		go func(tc testCase) {
			defer wg.Done()
			defer func() { <-sem }()
			src, _ := models.LookupLanguage(englishNames[tc.Source])
			tgt, _ := models.LookupLanguage(englishNames[tc.Target])
			t0 := time.Now()
			out, err := client.Translate(context.Background(), f, src, tgt, tc.Text, nil)
			mu.Lock()
			defer mu.Unlock()
			if err != nil || out.Text == "" || out.Truncated {
				res.failed++
				if err != nil && res.failed == 1 {
					log.Printf("first failure: %v", err)
				}
				return
			}
			res.tokens += out.OutputTokens
			res.outputs[tc.ID] = out.Text
			res.latencies = append(res.latencies, time.Since(t0))
		}(tc)
	}
	wg.Wait()
	res.wall = time.Since(start)
	return res
}

func init() {
	if os.Getenv("TRANSLOCAL_HOME") == "" {
		log.Println("note: TRANSLOCAL_HOME is not set; using the folder of the executable")
	}
}
