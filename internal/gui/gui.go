// Package gui draws Translocal's window with MyGo's native UI. It only
// presents internal/app: every action goes through it.
package gui

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/translate"
)

// GUI is the window's state. The view runs on the main thread; background
// work reports back through Window.Update.
type GUI struct {
	app *app.App
	win atomic.Pointer[mygo.Window]

	page string

	// Translate page.
	input, output  string
	source, target string // language codes; an empty source detects it
	busy           bool
	done, total    int
	result         *translate.Result
	transErr       string
	cancel         context.CancelFunc

	// Service page.
	working  bool // a start, stop or restart is in progress
	showLogs bool

	// Models page.
	deleteID  string
	askDelete bool

	// toast is shown on the next frame.
	toast string

	// version is the running app version (from MyGo or mygo.json).
	version string

	// login is starting at login, offered once main enables it.
	login *loginItem
}

type loginItem struct {
	on  bool
	set func(bool) error
}

// SetVersion sets the running application version shown in About and used for
// manual update checks.
func (g *GUI) SetVersion(v string) { g.version = strings.TrimSpace(v) }

func (g *GUI) currentVersion() string {
	if g.version != "" {
		return g.version
	}
	return strings.TrimSpace(mygo.App.Version())
}

// EnableOpenAtLogin offers starting Translocal at login. The system is asked
// once, here, rather than on every frame.
func (g *GUI) EnableOpenAtLogin(on bool, set func(bool) error) {
	g.login = &loginItem{on: on, set: set}
}

// Pages, by sidebar ID.
const (
	pageService   = "service"
	pageTranslate = "translate"
	pageModels    = "models"
	pageSettings  = "settings"
)

// New creates the window state for a.
func New(a *app.App) *GUI {
	s := a.Settings()
	g := &GUI{app: a, page: pageService, source: s.SourceLang, target: s.TargetLang}
	if _, _, ok := a.ActiveModel(); !ok {
		g.page = pageModels // nothing to translate with yet
	}
	return g
}

// Attach connects the GUI to its window, which it redraws on changes.
func (g *GUI) Attach(win *mygo.Window) { g.win.Store(win) }

// Changed redraws the window; the app calls it from any goroutine.
func (g *GUI) Changed() {
	if w := g.win.Load(); w != nil {
		w.Invalidate()
	}
}

// update runs fn on the main thread and redraws.
func (g *GUI) update(fn func()) {
	if w := g.win.Load(); w != nil {
		w.Update(fn)
	} else {
		fn()
	}
}

// Show brings the window to the front, opening the given page if not empty.
func (g *GUI) Show(page string) {
	w := g.win.Load()
	if w == nil {
		return
	}
	w.Update(func() {
		if page != "" {
			g.page = page
		}
	})
	w.Show()
	w.Focus()
}

// View builds the window.
func (g *GUI) View(c *ui.Context) {
	t := c.Theme()
	if g.toast != "" {
		c.Toast(g.toast)
		g.toast = ""
	}
	if err := g.app.TakeLoadError(); err != nil {
		c.AddToast(ui.Toast{Title: "设置未能读取", Description: err.Error(), Type: "error", Timeout: -1})
	}
	if u, ok := g.app.TakeUpdateNotice(); ok {
		url := u.URL
		desc := "点击前往 GitHub 下载最新版本。"
		if cur := strings.TrimPrefix(g.currentVersion(), "v"); cur != "" {
			desc = fmt.Sprintf("当前版本 v%s，点击前往 GitHub 下载最新版本。", cur)
		}
		c.AddToast(ui.Toast{
			ID:          "update",
			Title:       "发现新版本 v" + u.Version,
			Description: desc,
			Type:        "info",
			Timeout:     -1,
			Action:      "前往下载",
			OnAction:    func() { _ = mygo.Shell.OpenExternal(url) },
		})
	}
	ui.Row(c).Fill().AlignItems(ui.Stretch).Children(func() {
		g.sidebar(c)
		ui.Column(c).Grow(1).Basis(0).Padding(20, 24).Gap(16).Children(func() {
			switch g.page {
			case pageService:
				g.servicePage(c)
			case pageTranslate:
				g.translatePage(c)
			case pageModels:
				g.modelsPage(c)
			case pageSettings:
				g.settingsPage(c)
			}
		})
	}).Background(t.Background)
}

func (g *GUI) sidebar(c *ui.Context) {
	t := c.Theme()
	ui.Column(c).Width(184).Shrink(0).PaddingY(16).Gap(8).Background(t.Surface).Children(func() {
		ui.Row(c).Gap(8).Padding(4, 16, 12).AlignItems(ui.Center).Children(func() {
			ui.Text(c, "Translocal").FontSize(17).Bold()
		})
		ui.Sidebar(c, &g.page, func() {
			ui.SidebarSection(c, "", nil, func() {
				ui.SidebarItem(c, pageService, iconService, "服务")
				ui.SidebarItem(c, pageTranslate, iconTranslate, "翻译")
				ui.SidebarItem(c, pageModels, iconModels, "模型")
				ui.SidebarItem(c, pageSettings, iconSettings, "设置")
			})
		}).Grow(1).Label("页面")
		if u := g.app.UpdateStatus(); u.Available {
			ui.Row(c).Gap(8).Padding(0, 16).AlignItems(ui.Center).Children(func() {
				ui.Box(c).Size(8, 8).Radius(4).Background(t.Accent)
				ui.Link(c, "新版本 v"+u.Latest.Version, u.Latest.URL).FontSize(12)
			})
		}
		st := g.app.Service()
		ui.Row(c).Gap(8).Padding(0, 16).AlignItems(ui.Center).Children(func() {
			ui.Box(c).Size(8, 8).Radius(4).Background(stateColor(t, st.State))
			ui.Text(c, serviceSummary(st)).FontSize(12).TextColor(t.TextMuted).NoWrap()
		})
	})
}

func stateColor(t *ui.Theme, s engine.State) ui.Color {
	switch s {
	case engine.Ready:
		return t.Success
	case engine.Starting, engine.Stopping:
		return t.Warning
	case engine.Failed:
		return t.Danger
	}
	return t.TextMuted
}

func serviceSummary(st engine.Status) string {
	if st.State == engine.Ready && st.Plan != nil {
		return st.Plan.Model.Name
	}
	return "服务" + st.State.String()
}

// card is a titled panel.
func card(c *ui.Context, title string, body func()) ui.Element {
	t := c.Theme()
	return ui.Column(c).Padding(16, 18).Gap(10).Radius(10).Background(t.Background).Border(1, t.Border).Children(func() {
		if title != "" {
			ui.Text(c, title).FontSize(14).Bold()
		}
		body()
	})
}

// heading is a page's title and description.
func heading(c *ui.Context, title, desc string) {
	ui.Column(c).Gap(4).Children(func() {
		ui.Text(c, title).FontSize(22).Bold()
		if desc != "" {
			ui.Text(c, desc).TextColor(c.Theme().TextMuted)
		}
	})
}

// copyRow shows a labelled value with a copy button.
func (g *GUI) copyRow(c *ui.Context, label, value string) {
	t := c.Theme()
	ui.Row(c).Gap(12).AlignItems(ui.Center).Children(func() {
		ui.Text(c, label).TextColor(t.TextMuted).Width(72).Shrink(0)
		ui.Text(c, value).Font("Consolas").Selectable().Grow(1)
		if ui.Button(c, "复制").Clicked() {
			mygo.Clipboard.WriteText(value)
			c.Toast("已复制")
		}
	})
}

// changeSettings saves a settings change, reporting a failure.
func (g *GUI) changeSettings(fn func(*config.Settings)) {
	if err := g.app.UpdateSettings(fn); err != nil {
		g.toast = err.Error()
	}
}

func formatBytes(b int64) string {
	switch {
	case b >= 1<<30:
		return fmt.Sprintf("%.1f GB", float64(b)/(1<<30))
	case b >= 1<<20:
		return fmt.Sprintf("%.0f MB", float64(b)/(1<<20))
	}
	return fmt.Sprintf("%.0f KB", float64(b)/(1<<10))
}

func formatDuration(d time.Duration) string {
	d = d.Round(time.Second)
	if d >= time.Hour {
		return fmt.Sprintf("%d 小时 %d 分", int(d.Hours()), int(d.Minutes())%60)
	}
	if d >= time.Minute {
		return fmt.Sprintf("%d 分 %d 秒", int(d.Minutes()), int(d.Seconds())%60)
	}
	return fmt.Sprintf("%d 秒", int(d.Seconds()))
}

// formatCount writes n with thousands separators.
func formatCount(n int) string {
	s := fmt.Sprint(n)
	var b strings.Builder
	for i, r := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(r)
	}
	return b.String()
}

func icon(shapes string) *ui.SVG {
	return ui.MustParseSVG([]byte(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">` + shapes + `</svg>`))
}

var (
	// Two speech bubbles.
	iconTranslate = icon(`<path d="M4 5h10a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2H9l-4 3v-3H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z"/><path d="M18 9h2a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-1v3l-4-3h-3"/>`)
	// A server: two stacked boxes with status lights.
	iconService = icon(`<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01"/>`)
	// A box.
	iconModels = icon(`<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>`)
	// Sliders.
	iconSettings = icon(`<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>`)
)

// gb formats an amount of GiB without a needless decimal: "4", "2.5".
func gb(v float64) string { return strconv.FormatFloat(v, 'f', -1, 64) }
