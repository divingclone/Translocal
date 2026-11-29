// Translocal runs translation models locally with vLLM on native Windows,
// with a window to manage them and an OpenAI-compatible API.
package main

import (
	_ "embed"
	"encoding/json"
	"log"
	"strings"
	"sync/atomic"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/gui"
)

//go:embed mygo.json
var appManifest []byte

func appVersion() string {
	if v := strings.TrimSpace(mygo.App.Version()); v != "" {
		return v
	}
	var m struct{ Version string }
	if json.Unmarshal(appManifest, &m) == nil {
		return strings.TrimSpace(m.Version)
	}
	return ""
}

func main() {
	paths, err := config.Locate()
	if err != nil {
		log.Fatal(err)
	}
	if !mygo.App.RequestSingleInstanceLock() {
		return // the running instance shows its window
	}
	var view atomic.Pointer[gui.GUI]
	core := app.New(paths, func() {
		if g := view.Load(); g != nil {
			g.Changed()
		}
	})
	g := gui.New(core)
	view.Store(g)

	var tray *mygo.Tray
	quitting := false
	mygo.App.WhenReady(func() {
		win := mygo.NewWindow(mygo.WindowOptions{
			Title: "Translocal", Width: 1080, Height: 720, MinWidth: 820, MinHeight: 560,
			Hidden:   mygo.App.WasOpenedAtLogin(),
			StateKey: "main",
			Content:  ui.View(g.View),
		})
		win.SetIcon(gui.Icon(256))
		g.Attach(win)
		ver := appVersion()
		g.SetVersion(ver)
		core.CheckUpdate(ver, false)
		g.EnableOpenAtLogin(mygo.App.OpenAtLogin(), mygo.App.SetOpenAtLogin)
		tray = newTray(g, core)
		mygo.App.OnBeforeQuit(func(*mygo.QuitEvent) { quitting = true })
		// Closing the window keeps the service running in the tray.
		win.OnClose(func(e *mygo.CloseEvent) {
			if !quitting && tray != nil {
				e.PreventDefault()
				win.Hide()
			}
		})
		mygo.App.OnSecondInstance(func([]string, string) { g.Show("") })
	})
	mygo.App.OnWindowAllClosed(func() {
		if tray == nil {
			mygo.App.Quit()
		}
	})
	if err := mygo.App.Run(); err != nil {
		log.Fatal(err)
	}
	core.Close() // stops the service and frees its VRAM
}

// newTray adds the notification-area icon: a click opens the window, a
// right click shows the menu, built anew so it reflects the service.
func newTray(g *gui.GUI, core *app.App) *mygo.Tray {
	tray, err := mygo.NewTray(mygo.TrayOptions{ID: "translocal", Icon: gui.Icon(32), ToolTip: "Translocal"})
	if err != nil {
		log.Println("tray:", err)
		return nil
	}
	tray.OnClick(func() { g.Show("") })
	tray.OnRightClick(func() {
		st := core.Service().State
		running := st == engine.Starting || st == engine.Ready
		tray.SetMenu(mygo.NewMenu([]*mygo.MenuItem{
			{Label: "打开 Translocal", Click: func(*mygo.MenuItem, *mygo.Window) { g.Show("") }},
			mygo.Separator(),
			{Label: "启动服务", Disabled: running || st == engine.Stopping, Click: func(*mygo.MenuItem, *mygo.Window) {
				go func() {
					if err := core.StartService(); err != nil {
						g.Show("service")
					}
				}()
			}},
			{Label: "停止服务", Disabled: !running, Click: func(*mygo.MenuItem, *mygo.Window) { go core.StopService() }},
			mygo.Separator(),
			{Label: "退出", Click: func(*mygo.MenuItem, *mygo.Window) { mygo.App.Quit() }},
		}))
		tray.PopUpMenu()
		tray.SetMenu(nil)
	})
	return tray
}
