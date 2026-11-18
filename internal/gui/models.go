package gui

import (
	"fmt"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/models"
)

func (g *GUI) modelsPage(c *ui.Context) {
	desc := "按本机显卡自动选择合适的量化版本。"
	if sys, err := g.app.GPU(); err == nil {
		d, _ := sys.Find(g.app.Settings().GPU)
		desc = fmt.Sprintf("按本机显卡（%s）自动选择合适的量化版本。", d.Name)
	}
	heading(c, "模型", desc)
	ui.Scroll(c).Grow(1).Basis(0).Gap(12).Children(func() {
		if _, err := g.app.GPU(); err != nil {
			problem(c, err.Error())
		}
		for _, m := range g.app.Models() {
			g.modelCard(c, m)
		}
		g.downloadSettings(c)
	})
	if ui.AlertDialog(c, &g.askDelete, "删除"+modelName(g.deleteID)+"？", "将删除已下载的模型文件，之后可以重新下载。", "取消", "删除") == 1 {
		id := g.deleteID
		go func() {
			err := g.app.DeleteModel(id)
			g.update(func() {
				if err != nil {
					g.toast = err.Error()
				}
			})
		}()
	}
}

func modelName(id string) string {
	if m, ok := models.Lookup(id); ok {
		return m.Name
	}
	return id
}

func (g *GUI) modelCard(c *ui.Context, m app.ModelState) {
	t := c.Theme()
	card(c, "", func() {
		ui.Row(c).Gap(16).AlignItems(ui.Center).Children(func() {
			ui.Column(c).Grow(1).Gap(4).Children(func() {
				ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
					ui.Text(c, m.Model.Name).FontSize(15).Bold()
					if m.Variant != nil {
						ui.Badge(c, m.Variant.Label)
					}
					if m.Active {
						ui.Badge(c, "当前使用").Background(t.Accent).TextColor(t.AccentText)
					}
				})
				ui.Row(c).Gap(12).AlignItems(ui.Center).Children(func() {
					ui.Text(c, m.Model.Publisher+" · "+m.Model.Summary).TextColor(t.TextMuted)
					ui.Link(c, "发布介绍", m.Model.Homepage)
				})
				if v := m.Variant; v != nil {
					ui.Text(c, fmt.Sprintf("下载约 %.1f GB · 至少需要 %s GB 显存 · 支持 %d 种语言",
						v.DownloadGB, gb(v.MinVRAMGiB), len(m.Model.Family.Languages))).FontSize(12).TextColor(t.TextMuted)
				}
			})
			g.modelActions(c, m)
		})
		if m.Downloading {
			p := m.Progress
			frac := 0.0
			if p.Total > 0 {
				frac = float64(p.Done) / float64(p.Total)
			}
			ui.Progress(c, frac).Label("下载进度")
			msg := fmt.Sprintf("%.0f%% · %s / %s", frac*100, formatBytes(p.Done), formatBytes(p.Total))
			if p.Speed > 0 {
				msg += fmt.Sprintf(" · %s/s · 剩余约 %s", formatBytes(int64(p.Speed)),
					formatDuration(time.Duration(float64(p.Total-p.Done)/p.Speed)*time.Second))
			}
			if m.Source != "" {
				msg += " · 来源 " + m.Source
			}
			ui.Text(c, msg).FontSize(12).TextColor(t.TextMuted)
		}
		if m.DownloadError != "" {
			problem(c, m.DownloadError)
		}
	})
}

func (g *GUI) modelActions(c *ui.Context, m app.ModelState) {
	t := c.Theme()
	id := m.Model.ID
	ui.Row(c).Gap(8).Shrink(0).Children(func() {
		switch {
		case m.Variant == nil:
			ui.Text(c, "本机显卡不支持").TextColor(t.TextMuted)
		case !m.Fits && !m.Installed:
			ui.Text(c, fmt.Sprintf("显存不足，至少需要 %s GB", gb(m.Variant.MinVRAMGiB))).TextColor(t.TextMuted)
		case m.Downloading:
			if ui.Button(c, "暂停").Clicked() {
				g.app.CancelDownload(id)
			}
		case m.Installed:
			if !m.Active && ui.Button(c, "使用").Clicked() {
				g.useModel(c, id)
			}
			if ui.Button(c, "删除").Clicked() {
				g.deleteID, g.askDelete = id, true
			}
		default:
			label := "下载"
			if m.DownloadError != "" {
				label = "重试"
			}
			if ui.PrimaryButton(c, label).Clicked() {
				g.app.StartDownload(id)
			}
		}
	})
}

func (g *GUI) useModel(c *ui.Context, id string) {
	if err := g.app.SetActiveModel(id); err != nil {
		g.toast = err.Error()
		return
	}
	if st := g.app.Service().State; st == engine.Ready || st == engine.Starting {
		c.ToastAction("已切换模型，重启服务后生效", "立即重启", g.restartService)
	}
}

var mirrors = []struct{ id, name string }{
	{"auto", "自动选择"},
	{"huggingface", "Hugging Face"},
	{"hf-mirror", "HF-Mirror 国内镜像"},
}

func (g *GUI) downloadSettings(c *ui.Context) {
	s := g.app.Settings()
	card(c, "下载设置", func() {
		ui.Form(c, func() {
			names := make([]string, len(mirrors))
			current := mirrors[0].name
			for i, m := range mirrors {
				names[i] = m.name
				if m.id == s.Mirror {
					current = m.name
				}
			}
			ui.Field(c, "下载源", func() {
				if ui.Select(c, &current, names).Width(220).Changed() {
					for _, m := range mirrors {
						if m.name == current {
							g.changeSettings(func(s *config.Settings) { s.Mirror = m.id })
						}
					}
				}
			}).Description("自动：能连上 Hugging Face 时直接下载，否则使用国内镜像。下载会自动断点续传，并逐个文件校验。")
			folder := s.ModelsFolder(g.app.Paths)
			ui.Field(c, "模型文件夹", func() {
				ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
					ui.Text(c, folder).Selectable().Grow(1).Shrink(1)
					if ui.Button(c, "更改…").Clicked() {
						g.chooseModelsFolder(folder)
					}
					if ui.Button(c, "打开").Clicked() {
						mygo.Shell.OpenPath(folder)
					}
				})
			}).Description("更改后，已下载的模型不会自动移动，需要手动移动到新文件夹或重新下载。")
		})
	})
}

func (g *GUI) chooseModelsFolder(current string) {
	win := g.win.Load()
	go func() {
		paths, err := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: win, Title: "选择模型文件夹",
			DefaultPath: current, Directory: true, CreateDirectories: true})
		if err != nil || len(paths) == 0 {
			return
		}
		g.update(func() { g.changeSettings(func(s *config.Settings) { s.ModelsDir = paths[0] }) })
	}()
}
