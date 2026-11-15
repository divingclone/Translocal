// Command dev drives Translocal without its window, for development and
// benchmarks. It uses the same app layer as the GUI.
//
//	go run ./tools/dev download index-translate-2b
//	go run ./tools/dev serve index-translate-2b     # start, translate samples, keep serving
//	go run ./tools/dev serve -once hy-mt2-1.8b      # start, translate samples, stop
//
// Set TRANSLOCAL_HOME to the folder holding runtime/, models/ and data/.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"strings"
	"time"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/gpu"
)

func main() {
	log.SetFlags(log.Ltime)
	if len(os.Args) < 3 {
		log.Fatal("usage: dev download|serve [-once] MODEL")
	}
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
	defer a.Close()
	if err := a.TakeLoadError(); err != nil {
		log.Print(err)
	}
	if err := a.UpdateSettings(func(s *config.Settings) { s.AutoStart = false }); err != nil {
		log.Fatal(err)
	}
	switch os.Args[1] {
	case "download":
		download(a, os.Args[2], changed)
	case "serve":
		fs := flag.NewFlagSet("serve", flag.ExitOnError)
		once := fs.Bool("once", false, "stop after the sample translations")
		fs.Parse(os.Args[2:])
		serve(a, fs.Arg(0), *once, changed)
	default:
		log.Fatalf("unknown command %q", os.Args[1])
	}
}

func download(a *app.App, id string, changed <-chan struct{}) {
	a.StartDownload(id)
	last := time.Time{}
	for range changed {
		for _, m := range a.Models() {
			if m.Model.ID != id {
				continue
			}
			switch {
			case m.Installed:
				log.Printf("%s installed", id)
				return
			case m.DownloadError != "":
				log.Fatal(m.DownloadError)
			case m.Downloading && time.Since(last) > 2*time.Second:
				last = time.Now()
				p := m.Progress
				if p.Total > 0 {
					log.Printf("%5.1f%%  %.2f/%.2f GiB  %.1f MiB/s  (%s)", 100*float64(p.Done)/float64(p.Total),
						gpu.GiB(uint64(p.Done)), gpu.GiB(uint64(p.Total)), p.Speed/(1<<20), m.Source)
				}
			}
		}
	}
}

var samples = []struct{ from, to, text string }{
	{"", "en", "今天天气很好，我们一起去公园散步吧。"},
	{"", "zh", "The quick brown fox jumps over the lazy dog."},
	{"zh", "ja", "本地翻译服务可以保护隐私，并且不需要联网。"},
	{"", "zh", "Translocal runs translation models on your own GPU.\n\nIt keeps blank lines,\n    indentation,\nand line order."},
}

func serve(a *app.App, id string, once bool, changed <-chan struct{}) {
	if err := a.SetActiveModel(id); err != nil {
		log.Fatal(err)
	}
	if err := a.StartService(); err != nil {
		log.Fatal(err)
	}
	stage := ""
	for range changed {
		st := a.Service()
		if st.Stage != stage {
			stage = st.Stage
			log.Printf("starting: %s", stage)
		}
		if st.State == engine.Failed {
			for _, l := range tail(a.ServiceLogs(), 30) {
				fmt.Println("  |", l)
			}
			log.Fatalf("failed: %s", st.Error)
		}
		if st.State == engine.Ready {
			log.Printf("ready in %s; KV cache %d tokens, %.1f full-length requests; budget %.2f GiB (utilization %.3f)",
				st.ReadyAt.Sub(st.StartedAt).Round(time.Second), st.KVTokens, st.MaxConcurrency,
				gpu.GiB(st.Plan.BudgetBytes), st.Plan.Utilization)
			break
		}
	}
	if s, err := a.GPU(); err == nil {
		d, _ := s.Find("")
		log.Printf("GPU memory in use: %.2f GiB of %.2f GiB", gpu.GiB(d.UsedBytes()), gpu.GiB(d.TotalBytes))
	}
	for _, s := range samples {
		res, err := a.Translate(context.Background(), s.text, s.from, s.to, nil)
		if err != nil {
			log.Fatalf("translate: %v", err)
		}
		log.Printf("%s→%s (%s, %d tokens):\n%s\n=> %s", or(s.from, "auto"), s.to, res.Elapsed.Round(time.Millisecond),
			res.OutputTokens, s.text, res.Text)
	}
	if once {
		a.StopService()
		log.Printf("stopped: %s", a.Service().State)
		return
	}
	e := a.Endpoint()
	log.Printf("serving %s (model %q); Ctrl+C to stop", e.Local, e.Model)
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	<-sig
}

func tail(lines []string, n int) []string {
	if len(lines) > n {
		return lines[len(lines)-n:]
	}
	return lines
}

func or(s, alt string) string {
	if strings.TrimSpace(s) == "" {
		return alt
	}
	return s
}
