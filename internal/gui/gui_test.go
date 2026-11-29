package gui

import (
	"bytes"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/models"
)

// newTestGUI runs the window on a fresh install: no runtime, no models.
func newTestGUI(t *testing.T) (*GUI, *ui.Tester) {
	t.Setenv("TRANSLOCAL_HOME", t.TempDir())
	paths, err := config.Locate()
	if err != nil {
		t.Fatal(err)
	}
	a := app.New(paths, nil)
	t.Cleanup(a.Close)
	g := New(a)
	return g, ui.NewTester(g.View, 1080, 720)
}

// snapshot saves the last frame when TRANSLOCAL_SNAPSHOTS names a folder,
// to look at the layout.
func snapshot(t *testing.T, tt *ui.Tester, name string) {
	dir := os.Getenv("TRANSLOCAL_SNAPSHOTS")
	if dir == "" {
		return
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, tt.Image()); err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, name+".png"), buf.Bytes(), 0o644)
}

func TestFreshInstallOpensModels(t *testing.T) {
	g, tt := newTestGUI(t)
	if g.page != pageModels {
		t.Errorf("without a model the window should open on the models page, got %q", g.page)
	}
	tt.Frame()
	for _, want := range []string{"Hy-MT3 1.8B", "Hy-MT2 1.8B", "Index-Translate 2B", "发布介绍", "下载设置"} {
		if !tt.HasText(want) {
			t.Errorf("models page lacks %q; texts %q", want, tt.Texts())
		}
	}
	snapshot(t, tt, "models")
}

func TestPagesRender(t *testing.T) {
	g, tt := newTestGUI(t)
	for _, p := range []struct{ page, want string }{
		{pageTranslate, "还没有模型"},
		{pageService, "翻译服务"},
		{pageSettings, "显存上限"},
	} {
		g.page = p.page
		tt.Frame()
		if !tt.HasText(p.want) {
			t.Errorf("%s page lacks %q; texts %q", p.page, p.want, tt.Texts())
		}
		snapshot(t, tt, p.page)
	}
}

func TestSidebarNavigates(t *testing.T) {
	g, tt := newTestGUI(t)
	if err := tt.Click("设置"); err != nil {
		t.Fatal(err)
	}
	if g.page != pageSettings {
		t.Errorf("page = %q after clicking 设置", g.page)
	}
	g.page = pageTranslate
	tt.Frame()
	if err := tt.Click("下载模型"); err != nil {
		t.Fatal(err)
	}
	if g.page != pageModels {
		t.Errorf("下载模型 should open the models page, got %q", g.page)
	}
}

func TestSwapLanguages(t *testing.T) {
	g, _ := newTestGUI(t)
	g.source, g.target = "", "zh"
	g.output = "译文"
	g.swapLanguages()
	if g.source != "zh" || g.target != "en" || g.input != "译文" || g.output != "" {
		t.Errorf("after swap: %q→%q, input %q output %q", g.source, g.target, g.input, g.output)
	}
	g.swapLanguages()
	if g.source != "en" || g.target != "zh" {
		t.Errorf("second swap: %q→%q", g.source, g.target)
	}
	saved := g.app.Settings()
	if saved.SourceLang != "en" || saved.TargetLang != "zh" {
		t.Errorf("languages not saved: %+v", saved)
	}
}

func TestVRAMBarDrawsSegments(t *testing.T) {
	// Verify the VRAM usage bar stretches its colored segments to the full
	// 12 px height instead of collapsing to 0 px in a vertically centered Row.
	var barAccent, barMuted ui.Color
	rendered := ui.NewTester(func(c *ui.Context) {
		th := c.Theme()
		barMuted, barAccent = th.TextMuted, th.Accent
		ui.Column(c).Fill().Padding(20).Background(th.Background).Children(func() {
			vramBar(c, 2, 3, 5, 10)
		})
	}, 400, 80)
	rendered.Frame()
	img := rendered.Image()
	var mutedPx, accentPx int
	near := func(a uint32, b uint8) bool {
		d := int(a>>8) - int(b)
		return d >= -4 && d <= 4
	}
	for y := 20; y < 32; y++ {
		for x := 20; x < 380; x++ {
			r, g, b, _ := img.At(x, y).RGBA()
			if near(r, barMuted.R) && near(g, barMuted.G) && near(b, barMuted.B) {
				mutedPx++
			}
			if near(r, barAccent.R) && near(g, barAccent.G) && near(b, barAccent.B) {
				accentPx++
			}
		}
	}
	if mutedPx < 500 || accentPx < 800 {
		t.Errorf("VRAM bar segments missing: mutedPx=%d accentPx=%d", mutedPx, accentPx)
	}
}

func TestVRAMHint(t *testing.T) {
	v := &models.Variant{MinVRAMGiB: 3.5, RecommendedVRAMGiB: 8}
	for budget, want := range map[float64]string{
		0:  "推荐 8 GB，最低 3.5 GB。",
		5:  "低于推荐值",
		8:  "速度最快",
		14: "高于推荐值通常不会更快",
	} {
		if got := vramHint("Index-Translate 2B", v, budget); !strings.Contains(got, want) {
			t.Errorf("budget %v: %q lacks %q", budget, got, want)
		}
	}
}

func TestSettingsAboutLinksAndUpdateButton(t *testing.T) {
	g, tt := newTestGUI(t)
	g.SetVersion("0.1.0")
	g.page = pageSettings
	tt.Frame()
	// Scroll isn't needed for HasText checks on rendered children; verify About card elements.
	for _, want := range []string{"Translocal v0.1.0", "检查更新", "GitHub 仓库", "发布版本", "问题反馈"} {
		if !tt.HasText(want) {
			t.Errorf("settings page lacks %q; texts %q", want, tt.Texts())
		}
	}
}
