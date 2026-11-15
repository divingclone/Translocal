package translate

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"translocal/internal/models"
)

// fakeAPI "translates" by upper-casing the source text after the prompt's
// blank line, and records what it was sent.
func fakeAPI(t *testing.T, requests *atomic.Int64) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if r.Header.Get("Authorization") != "Bearer sk-test" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		var body struct {
			Model     string `json:"model"`
			MaxTokens *int   `json:"max_tokens"`
			Messages  []struct{ Content string }
		}
		json.NewDecoder(r.Body).Decode(&body)
		_, src, _ := strings.Cut(body.Messages[0].Content, "\n\n")
		if strings.HasPrefix(src, "HUGE") && body.MaxTokens != nil {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"This model's maximum context length is 8192 tokens."}}`))
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"message": map[string]string{"content": " " + strings.ToUpper(src) + "\n"}, "finish_reason": "stop"}},
			"usage":   map[string]int{"completion_tokens": len(src)},
		})
	}))
	t.Cleanup(srv.Close)
	return srv
}

func family(t *testing.T) (*models.Family, models.Language) {
	m, _ := models.Lookup("index-translate-2b")
	en, _ := models.LookupLanguage("en")
	return m.Family, en
}

func TestTranslateKeepsLayout(t *testing.T) {
	var requests atomic.Int64
	srv := fakeAPI(t, &requests)
	f, en := family(t)
	c := NewClient(srv.URL, "sk-test", "translocal")
	in := "first line\r\n\r\n    indented\nfirst line\n  \nlast"
	var calls atomic.Int64
	res, err := c.Translate(context.Background(), f, models.Auto, en, in, func(done, total int) { calls.Add(1) })
	if err != nil {
		t.Fatal(err)
	}
	want := "FIRST LINE\n\n    INDENTED\nFIRST LINE\n  \nLAST"
	if res.Text != want {
		t.Errorf("got %q\nwant %q", res.Text, want)
	}
	if res.Segments != 3 || requests.Load() != 3 || calls.Load() != 3 {
		t.Errorf("duplicate lines must be translated once: %d segments, %d requests", res.Segments, requests.Load())
	}
	if res.OutputTokens != len("first line")+len("indented")+len("last") {
		t.Errorf("tokens = %d", res.OutputTokens)
	}
}

func TestTranslateRetriesLongLineWithoutLimit(t *testing.T) {
	var requests atomic.Int64
	srv := fakeAPI(t, &requests)
	f, en := family(t)
	res, err := NewClient(srv.URL, "sk-test", "translocal").Translate(context.Background(), f, models.Auto, en, "HUGE text", nil)
	if err != nil || res.Text != "HUGE TEXT" || requests.Load() != 2 {
		t.Errorf("got %q, %v after %d requests", res.Text, err, requests.Load())
	}
}

func TestTranslateErrors(t *testing.T) {
	var requests atomic.Int64
	srv := fakeAPI(t, &requests)
	f, en := family(t)
	_, err := NewClient(srv.URL, "wrong", "translocal").Translate(context.Background(), f, models.Auto, en, "a\nb", nil)
	if err == nil || !strings.Contains(err.Error(), "HTTP 401") {
		t.Errorf("want auth error, got %v", err)
	}
	srv.Close()
	_, err = NewClient(srv.URL, "sk-test", "translocal").Translate(context.Background(), f, models.Auto, en, "a", nil)
	if !errors.Is(err, ErrUnavailable) {
		t.Errorf("want ErrUnavailable, got %v", err)
	}
}

func TestCleanOutput(t *testing.T) {
	if got := cleanOutput("<think>\nhmm\n</think>\n\nHello"); got != "Hello" {
		t.Errorf("cleanOutput = %q", got)
	}
}
