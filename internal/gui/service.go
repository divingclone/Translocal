package gui

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/engine"
	"translocal/internal/gpu"
)

func (g *GUI) servicePage(c *ui.Context) {
	heading(c, "翻译服务", "在本机运行翻译模型，并提供 OpenAI 兼容的 API。")
	st := g.app.Service()
	ui.Scroll(c).Grow(1).Basis(0).Gap(16).Children(func() {
		g.statusCard(c, st)
		g.apiCard(c)
		if st.State == engine.Ready {
			g.statsCard(c, st)
		}
		g.memoryCard(c, st)
		g.logsCard(c)
	})
}

func (g *GUI) statusCard(c *ui.Context, st engine.Status) {
	t := c.Theme()
	// Why a start would be refused now, as too little free VRAM.
	var preflight error
	if st.State == engine.Stopped || st.State == engine.Failed {
		_, preflight = g.app.Preflight()
	}
	card(c, "", func() {
		ui.Row(c).Gap(12).AlignItems(ui.Center).Children(func() {
			ui.Box(c).Size(10, 10).Radius(5).Background(stateColor(t, st.State)).Shrink(0)
			ui.Column(c).Grow(1).Gap(2).Children(func() {
				ui.Text(c, st.State.String()).FontSize(16).Bold()
				switch st.State {
				case engine.Starting:
					ui.Text(c, fmt.Sprintf("%s · 已用时 %s", st.Stage, formatDuration(time.Since(st.StartedAt)))).TextColor(t.TextMuted)
					c.After(time.Second) // keep the elapsed time ticking
				case engine.Ready:
					mode := ""
					if st.Plan.LowLatency && st.Plan.Model.MTP != "" {
						mode = " · 低延迟模式"
					}
					ui.Text(c, fmt.Sprintf("%s（%s）%s · 已运行 %s", st.Plan.Model.Name, st.Plan.Variant.Label, mode,
						formatDuration(time.Since(st.ReadyAt)))).TextColor(t.TextMuted)
					c.After(time.Second)
				}
			})
			switch st.State {
			case engine.Stopped, engine.Failed:
				ui.PrimaryButton(c, "启动").Disabled(g.working || preflight != nil).OnClick(g.startService)
			case engine.Starting, engine.Ready:
				ui.Button(c, "重启").Disabled(g.working).OnClick(g.restartService)
				ui.Button(c, "停止").Disabled(g.working).OnClick(g.stopService)
			case engine.Stopping:
				ui.Spinner(c)
			}
		})
		if st.State == engine.Starting {
			ui.Progress(c, -1).Label("启动中")
			ui.Text(c, "首次启动需要编译计算图，可能要几分钟；之后会使用缓存，启动快很多。").FontSize(12).TextColor(t.TextMuted)
		}
		if st.State == engine.Failed {
			problem(c, st.Error)
		}
		if err := g.app.StartError(); err != nil && (st.State == engine.Stopped || st.State == engine.Failed) {
			problem(c, err.Error())
		} else if preflight != nil && !g.working {
			problem(c, preflight.Error())
		}
		if note := adjustedNote(st); note != "" {
			ui.Text(c, note).FontSize(12).TextColor(t.TextMuted)
		}
		if g.app.NeedsRestart() {
			ui.Row(c).Gap(10).AlignItems(ui.Center).Padding(8, 12).Radius(8).Background(t.Warning.Alpha(0.15)).Children(func() {
				ui.Text(c, "设置已更改，重启服务后生效。").Grow(1)
				ui.Button(c, "立即重启").Disabled(g.working).OnClick(g.restartService)
			})
		}
		g.modelChooser(c)
	})
}

// problem shows an error in a tinted box.
func problem(c *ui.Context, msg string) {
	t := c.Theme()
	ui.Text(c, msg).Selectable().TextColor(t.Danger).Padding(8, 12).Radius(8).Background(t.Danger.Alpha(0.1))
}

// modelChooser picks among downloaded models.
func (g *GUI) modelChooser(c *ui.Context) {
	t := c.Theme()
	var names []string
	ids := map[string]string{}
	active := ""
	for _, m := range g.app.Models() {
		if m.Installed {
			names = append(names, m.Model.Name)
			ids[m.Model.Name] = m.Model.ID
			if m.Active {
				active = m.Model.Name
			}
		}
	}
	ui.Row(c).Gap(12).AlignItems(ui.Center).Children(func() {
		ui.Text(c, "模型").TextColor(t.TextMuted).Width(72).Shrink(0)
		if len(names) == 0 {
			ui.Text(c, "还没有下载模型").Grow(1)
			if ui.Button(c, "去下载").Clicked() {
				g.page = pageModels
			}
			return
		}
		if ui.Select(c, &active, names).Width(220).Label("模型").Changed() {
			if err := g.app.SetActiveModel(ids[active]); err != nil {
				g.toast = err.Error()
			}
		}
	})
}

func (g *GUI) apiCard(c *ui.Context) {
	t := c.Theme()
	e := g.app.Endpoint()
	card(c, "API", func() {
		g.copyRow(c, "地址", e.Local)
		if e.LAN != "" {
			g.copyRow(c, "局域网", e.LAN)
		}
		g.copyRow(c, "模型名", e.Model)
		if e.APIKey != "" {
			g.copyRow(c, "API Key", e.APIKey)
		} else {
			ui.Row(c).Gap(12).Children(func() {
				ui.Text(c, "API Key").TextColor(t.TextMuted).Width(72).Shrink(0)
				ui.Text(c, "未启用（仅本机可访问）").TextColor(t.TextMuted)
			})
		}
		ui.Text(c, "兼容 OpenAI 的 /v1/chat/completions 接口。在沉浸式翻译等工具中选择“OpenAI 兼容”服务，填入地址和模型名即可。").
			FontSize(12).TextColor(t.TextMuted)
	})
}

func (g *GUI) statsCard(c *ui.Context, st engine.Status) {
	t := c.Theme()
	m := st.Metrics
	card(c, "运行状态", func() {
		ui.Row(c).Gap(32).Children(func() {
			stat(c, "输出速度", fmt.Sprintf("%.0f tokens/s", m.OutputRate))
			stat(c, "处理中", fmt.Sprint(m.Running))
			stat(c, "排队", fmt.Sprint(m.Waiting))
			stat(c, "KV 缓存占用", fmt.Sprintf("%.0f%%", m.KVUsage*100))
		})
		ui.Text(c, fmt.Sprintf("已完成 %s 个请求，共生成 %s tokens。", formatCount(int(m.Requests)), formatCount(int(m.Generated)))).
			TextColor(t.TextMuted)
		if st.KVTokens > 0 {
			ui.Text(c, fmt.Sprintf("KV 缓存可容纳 %s tokens，约可同时处理 %.0f 条满长度（%s tokens）的请求；请求越短，能同时处理的越多。",
				formatCount(st.KVTokens), st.MaxConcurrency, formatCount(st.Plan.ContextLen))).TextColor(t.TextMuted)
		}
	})
}

func stat(c *ui.Context, label, value string) {
	ui.Column(c).Gap(2).Children(func() {
		ui.Text(c, label).FontSize(12).TextColor(c.Theme().TextMuted)
		ui.Text(c, value).FontSize(18).Bold()
	})
}

func (g *GUI) memoryCard(c *ui.Context, st engine.Status) {
	t := c.Theme()
	card(c, "显存", func() {
		sys, err := g.app.GPU()
		if err != nil {
			problem(c, err.Error())
			return
		}
		d, _ := sys.Find(g.app.Settings().GPU)
		total := d.TotalBytes
		var ours uint64
		if st.Plan != nil && (st.State == engine.Ready || st.State == engine.Starting) {
			ours = min(st.Plan.BudgetBytes, d.UsedBytes())
		}
		others := d.UsedBytes() - ours
		ui.Text(c, fmt.Sprintf("%s · 共 %.1f GB · 驱动 %s", d.Name, gpu.GiB(total), sys.Driver))
		// One bar: other programs, Translocal, free.
		vramBar(c, others, ours, d.FreeBytes, total)
		ui.Row(c).Gap(16).Children(func() {
			legend(c, t.TextMuted, fmt.Sprintf("其他程序 %.1f GB", gpu.GiB(others)))
			legend(c, t.Accent, fmt.Sprintf("Translocal %.1f GB", gpu.GiB(ours)))
			legend(c, t.Border, fmt.Sprintf("空闲 %.1f GB", gpu.GiB(d.FreeBytes)))
		})
		budget := "自动"
		if v := g.app.Settings().VRAMGiB; v > 0 {
			budget = fmt.Sprintf("%.1f GB", v)
		}
		if p, err := g.app.Preflight(); err == nil && st.Plan == nil {
			budget += fmt.Sprintf("，启动时将使用 %.1f GB", gpu.GiB(p.BudgetBytes))
		}
		ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
			ui.Text(c, "显存上限："+budget+"。剩余部分全部用作 KV 缓存，越大可同时处理的请求越多。").FontSize(12).TextColor(t.TextMuted).Grow(1)
			if ui.Button(c, "调整").Clicked() {
				g.page = pageSettings
			}
		})
	})
}

func vramBar(c *ui.Context, others, ours, free, total uint64) {
	t := c.Theme()
	ui.Row(c).Height(12).Radius(6).Clip().AlignItems(ui.Stretch).Background(t.Border).Children(func() {
		if total == 0 {
			return
		}
		if others > 0 {
			ui.Box(c).Grow(100 * float32(others) / float32(total)).Basis(0).Height(12).Background(t.TextMuted)
		}
		if ours > 0 {
			ui.Box(c).Grow(100 * float32(ours) / float32(total)).Basis(0).Height(12).Background(t.Accent)
		}
		if free > 0 {
			ui.Box(c).Grow(100 * float32(free) / float32(total)).Basis(0).Height(12)
		}
	})
}

func legend(c *ui.Context, color ui.Color, label string) {
	ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
		ui.Box(c).Size(10, 10).Radius(3).Background(color)
		ui.Text(c, label).FontSize(12)
	})
}

func (g *GUI) logsCard(c *ui.Context) {
	t := c.Theme()
	card(c, "", func() {
		ui.Collapsible(c, "服务日志", &g.showLogs, func() {
			logs := strings.Join(g.app.ServiceLogs(), "\n")
			if logs == "" {
				ui.Text(c, "服务还没有输出。").TextColor(t.TextMuted)
				return
			}
			ui.TextArea(c, &logs).ReadOnly(true).Font("Consolas").FontSize(12).Height(300).Label("服务日志")
			ui.Row(c).Gap(8).Children(func() {
				if ui.Button(c, "复制日志").Clicked() {
					mygo.Clipboard.WriteText(logs)
					c.Toast("已复制日志")
				}
				if g.app.Settings().SaveLogs && ui.Button(c, "打开日志文件夹").Clicked() {
					mygo.Shell.OpenPath(filepath.Dir(g.app.ServiceLogFile()))
				}
			})
		})
	})
}

// adjustedNote says which default settings the service lowered to fit the
// VRAM budget, if any.
func adjustedNote(st engine.Status) string {
	p := st.Plan
	if p == nil || (st.State != engine.Ready && st.State != engine.Starting) {
		return ""
	}
	var parts []string
	if p.Config.ContextLen == 0 && p.ContextLen < p.Model.ContextLen {
		parts = append(parts, fmt.Sprintf("单次最大长度调整为 %s tokens", formatCount(p.ContextLen)))
	}
	if p.Config.MaxSeqs == 0 && p.MaxSeqs < engine.DefaultMaxSeqs {
		parts = append(parts, fmt.Sprintf("最大并发调整为 %d", p.MaxSeqs))
	}
	if len(parts) == 0 {
		return ""
	}
	return "显存上限较小，已自动把" + strings.Join(parts, "、") + "。调高显存上限可恢复默认值。"
}
