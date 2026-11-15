package gui

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/models"
)

func (g *GUI) translatePage(c *ui.Context) {
	t := c.Theme()
	st := g.app.Service()
	langs := g.app.Languages()
	g.fixLanguages(langs)

	names := make([]string, len(langs))
	for i, l := range langs {
		names[i] = l.Name
	}
	srcName, tgtName := languageName(g.source), languageName(g.target)

	ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
		if ui.Select(c, &srcName, append([]string{models.Auto.Name}, names...)).Width(150).Label("源语言").Changed() {
			g.setLanguages(languageCode(langs, srcName), g.target)
		}
		if ui.Button(c, "⇄").Tooltip("交换语言").Label("交换语言").Clicked() {
			g.swapLanguages()
		}
		if ui.Select(c, &tgtName, names).Width(150).Label("目标语言").Changed() {
			g.setLanguages(g.source, languageCode(langs, tgtName))
		}
		ui.Spacer(c)
		g.serviceBadge(c, st)
	})

	ui.Row(c).Grow(1).Basis(0).Gap(12).AlignItems(ui.Stretch).Children(func() {
		ui.TextArea(c, &g.input).Placeholder("输入要翻译的文本，按 Ctrl+Enter 翻译").Grow(1).Basis(0).
			Label("原文").OnTextKey(func(k ui.TextKey) bool {
			if k.Key == ui.KeyEnter && k.Mods == ui.Ctrl {
				g.input = k.Text()
				g.startTranslate()
				return true
			}
			return false
		})
		ui.TextArea(c, &g.output).ReadOnly(true).Placeholder("译文").Grow(1).Basis(0).Label("译文")
	})

	ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
		if g.busy {
			if ui.Button(c, "停止").Clicked() && g.cancel != nil {
				g.cancel()
			}
		} else {
			ui.PrimaryButton(c, "翻译").Disabled(strings.TrimSpace(g.input) == "" || st.State != engine.Ready).
				Tooltip("Ctrl+Enter").OnClick(g.startTranslate)
		}
		if ui.Button(c, "清空").Disabled(g.busy || (g.input == "" && g.output == "")).Clicked() {
			g.input, g.output, g.result, g.transErr = "", "", nil, ""
		}
		switch {
		case g.busy && g.total > 1:
			ui.Progress(c, float64(g.done)/float64(g.total)).Width(160).Label("翻译进度")
			ui.Text(c, fmt.Sprintf("%d / %d 行", g.done, g.total)).TextColor(t.TextMuted)
		case g.busy:
			ui.Spinner(c)
		case g.transErr != "":
			ui.Text(c, g.transErr).TextColor(t.Danger).Grow(1).Shrink(1)
		case g.result != nil:
			r := g.result
			secs := r.Elapsed.Seconds()
			msg := fmt.Sprintf("%d 行 · 用时 %.2f 秒 · 生成 %d tokens", r.Segments, secs, r.OutputTokens)
			if secs > 0 {
				msg += fmt.Sprintf(" · %.0f tokens/s", float64(r.OutputTokens)/secs)
			}
			if r.Truncated {
				msg += " · 部分行过长被截断"
			}
			ui.Text(c, msg).TextColor(t.TextMuted)
		}
		ui.Spacer(c)
		if ui.Button(c, "复制译文").Disabled(g.output == "").Clicked() {
			mygo.Clipboard.WriteText(g.output)
			c.Toast("已复制译文")
		}
	})
}

// serviceBadge says whether translation is available, with a way to start
// the service when it is not.
func (g *GUI) serviceBadge(c *ui.Context, st engine.Status) {
	t := c.Theme()
	ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
		switch st.State {
		case engine.Ready:
			ui.Box(c).Size(8, 8).Radius(4).Background(t.Success)
			ui.Text(c, st.Plan.Model.Name).TextColor(t.TextMuted)
		case engine.Starting:
			ui.Spinner(c)
			ui.Text(c, "服务启动中…").TextColor(t.TextMuted)
		case engine.Stopping:
			ui.Text(c, "服务正在停止").TextColor(t.TextMuted)
		default:
			if _, _, ok := g.app.ActiveModel(); !ok {
				ui.Text(c, "还没有模型").TextColor(t.TextMuted)
				if ui.Button(c, "下载模型").Clicked() {
					g.page = pageModels
				}
				return
			}
			ui.Text(c, "服务未启动").TextColor(t.TextMuted)
			ui.PrimaryButton(c, "启动服务").Disabled(g.working).OnClick(g.startService)
		}
	})
}

// fixLanguages keeps the chosen languages within the model's list.
func (g *GUI) fixLanguages(langs []models.Language) {
	has := func(code string) bool {
		for _, l := range langs {
			if l.Code == code {
				return true
			}
		}
		return false
	}
	src, tgt := g.source, g.target
	if src != "" && !has(src) {
		src = ""
	}
	if !has(tgt) {
		tgt = "zh"
		if src == "zh" {
			tgt = "en"
		}
	}
	if src != g.source || tgt != g.target {
		g.setLanguages(src, tgt)
	}
}

func (g *GUI) setLanguages(source, target string) {
	if source == target {
		source = "" // translating into the source language means detecting it
	}
	g.source, g.target = source, target
	g.changeSettings(func(s *config.Settings) { s.SourceLang, s.TargetLang = source, target })
}

// swapLanguages swaps source and target, and moves the translation into
// the input, as translation sites do.
func (g *GUI) swapLanguages() {
	src, tgt := g.target, g.source
	if tgt == "" { // the source was detected: guess the usual pair
		tgt = "zh"
		if src == "zh" {
			tgt = "en"
		}
	}
	if g.output != "" && !g.busy {
		g.input, g.output, g.result = g.output, "", nil
	}
	g.setLanguages(src, tgt)
}

func languageName(code string) string {
	l, _ := models.LookupLanguage(code)
	return l.Name
}

func languageCode(langs []models.Language, name string) string {
	for _, l := range langs {
		if l.Name == name {
			return l.Code
		}
	}
	return ""
}

func (g *GUI) startTranslate() {
	if g.busy || strings.TrimSpace(g.input) == "" || g.app.Service().State != engine.Ready {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	g.busy, g.cancel, g.transErr, g.result, g.done, g.total = true, cancel, "", nil, 0, 0
	text, src, tgt := g.input, g.source, g.target
	var last atomic.Int64 // when progress was last shown, in Unix milliseconds
	go func() {
		res, err := g.app.Translate(ctx, text, src, tgt, func(done, total int) {
			// Redraw at most ten times a second, however many lines finish.
			now, prev := time.Now().UnixMilli(), last.Load()
			if now-prev < 100 || !last.CompareAndSwap(prev, now) {
				return // shown recently, or another line is showing it now
			}
			g.update(func() { g.done, g.total = done, total })
		})
		g.update(func() {
			g.busy, g.cancel = false, nil
			cancel()
			switch {
			case errors.Is(err, context.Canceled):
			case err != nil:
				g.transErr = err.Error()
			default:
				g.output, g.result = res.Text, &res
			}
		})
	}()
}

// startService starts the service in the background; a refusal before vLLM
// runs, as too little free VRAM, is shown on the service page and in a toast.
func (g *GUI) startService() { g.serviceAction(g.app.StartService) }

func (g *GUI) restartService() { g.serviceAction(g.app.RestartService) }

func (g *GUI) stopService() {
	g.serviceAction(func() error { g.app.StopService(); return nil })
}

func (g *GUI) serviceAction(action func() error) {
	if g.working {
		return
	}
	g.working = true
	go func() {
		err := action()
		g.update(func() {
			g.working = false
			if err != nil {
				g.toast = "无法启动服务：" + err.Error()
			}
		})
	}()
}
