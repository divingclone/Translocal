// Package translate is the built-in client of the local translation API.
package translate

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"translocal/internal/models"
)

// Parallel is how many lines are translated at once. vLLM batches
// concurrent requests on the GPU, so a long text takes about as long as its
// longest line rather than the sum of all lines.
const Parallel = 256

// Client calls the OpenAI-compatible chat completions endpoint.
type Client struct {
	BaseURL string // e.g. http://127.0.0.1:18080
	APIKey  string
	Model   string // served model name
	HTTP    *http.Client
}

// NewClient returns a client with a connection pool sized for Parallel and
// no proxy: the server is local.
func NewClient(baseURL, apiKey, model string) *Client {
	return &Client{BaseURL: baseURL, APIKey: apiKey, Model: model, HTTP: &http.Client{
		Timeout:   5 * time.Minute,
		Transport: &http.Transport{Proxy: nil, MaxIdleConnsPerHost: Parallel, MaxConnsPerHost: Parallel},
	}}
}

// Result is a finished translation.
type Result struct {
	Text         string
	Segments     int           // lines sent to the model
	OutputTokens int           // tokens generated
	Elapsed      time.Duration // wall time
	Truncated    bool          // some line hit the output limit
}

// Translate translates text line by line, keeping blank lines, indentation
// and line order. progress, if set, receives finished and total lines.
func (c *Client) Translate(ctx context.Context, f *models.Family, source, target models.Language, text string, progress func(done, total int)) (Result, error) {
	start := time.Now()
	text = strings.ReplaceAll(text, "\r\n", "\n")
	lines := strings.Split(text, "\n")

	// Translate each distinct line once.
	type segment struct {
		lead, core, trail string
	}
	segs := make([]segment, len(lines))
	var unique []string
	index := map[string]int{}
	for i, l := range lines {
		core := strings.TrimFunc(l, unicode.IsSpace)
		if core == "" {
			continue
		}
		lead := l[:strings.Index(l, core)]
		segs[i] = segment{lead, core, l[len(lead)+len(core):]}
		if _, ok := index[core]; !ok {
			index[core] = len(unique)
			unique = append(unique, core)
		}
	}

	out := make([]string, len(unique))
	var mu sync.Mutex
	var res Result
	var firstErr error
	done := 0
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < min(Parallel, len(unique)); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				r, err := c.complete(ctx, f.Prompt(unique[i], source, target), maxTokens(unique[i]))
				mu.Lock()
				if err != nil && firstErr == nil {
					firstErr = err
					cancel()
				}
				out[i] = r.text
				res.OutputTokens += r.tokens
				res.Truncated = res.Truncated || r.truncated
				done++
				d := done
				mu.Unlock()
				if progress != nil && err == nil {
					progress(d, len(unique))
				}
			}
		}()
	}
feed:
	for i := range unique {
		select {
		case jobs <- i:
		case <-ctx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	if firstErr != nil {
		return Result{}, firstErr
	}
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}

	var b strings.Builder
	for i, s := range segs {
		if i > 0 {
			b.WriteByte('\n')
		}
		if s.core == "" {
			b.WriteString(lines[i])
			continue
		}
		b.WriteString(s.lead + out[index[s.core]] + s.trail)
	}
	res.Text, res.Segments, res.Elapsed = b.String(), len(unique), time.Since(start)
	return res, nil
}

// maxTokens bounds the output so a model stuck repeating itself stops: a
// translation rarely needs more than a few tokens per source character.
func maxTokens(core string) int {
	return min(max(4*utf8.RuneCountInString(core)+64, 256), 4096)
}

type completion struct {
	text      string
	tokens    int
	truncated bool
}

// ErrUnavailable means the service is not running.
var ErrUnavailable = errors.New("翻译服务未运行，请先在“服务”页启动服务。")

func (c *Client) complete(ctx context.Context, prompt string, limit int) (completion, error) {
	body := map[string]any{
		"model":    c.Model,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	}
	if limit > 0 {
		body["max_tokens"] = limit
	}
	data, _ := json.Marshal(body)
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/chat/completions", bytes.NewReader(data))
	req.Header.Set("Content-Type", "application/json")
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return completion{}, ctx.Err()
		}
		return completion{}, ErrUnavailable
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return completion{}, err
	}
	if resp.StatusCode != http.StatusOK {
		msg := apiError(payload)
		// A very long line plus the output limit can exceed the context;
		// retry without a limit so vLLM uses whatever room is left.
		if resp.StatusCode == http.StatusBadRequest && limit > 0 && strings.Contains(msg, "context length") {
			return c.complete(ctx, prompt, 0)
		}
		if resp.StatusCode == http.StatusBadRequest && strings.Contains(msg, "context length") {
			return completion{}, errors.New("有一行文本太长，超过了“单次最大长度”。请把它分成多行，或在服务设置中调大单次最大长度。")
		}
		return completion{}, fmt.Errorf("翻译失败（HTTP %d）：%s", resp.StatusCode, msg)
	}
	var r struct {
		Choices []struct {
			Message      struct{ Content string } `json:"message"`
			FinishReason string                   `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(payload, &r); err != nil || len(r.Choices) == 0 {
		return completion{}, errors.New("翻译服务返回了无法识别的结果。")
	}
	return completion{
		text:      cleanOutput(r.Choices[0].Message.Content),
		tokens:    r.Usage.CompletionTokens,
		truncated: r.Choices[0].FinishReason == "length",
	}, nil
}

func apiError(payload []byte) string {
	var e struct {
		Error   struct{ Message string } `json:"error"`
		Message string                   `json:"message"`
	}
	if json.Unmarshal(payload, &e) == nil {
		if e.Error.Message != "" {
			return e.Error.Message
		}
		if e.Message != "" {
			return e.Message
		}
	}
	s := strings.TrimSpace(string(payload))
	if len(s) > 300 {
		s = s[:300]
	}
	return s
}

// cleanOutput drops a reasoning block, which should not appear with
// thinking disabled but would otherwise end up in the translation.
func cleanOutput(s string) string {
	if _, after, ok := strings.Cut(s, "</think>"); ok {
		s = after
	}
	return strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s), "<think>"))
}
