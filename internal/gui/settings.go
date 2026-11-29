package gui

import (
	"fmt"
	"math"
	"strings"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"

	"translocal/internal/app"
	"translocal/internal/config"
	"translocal/internal/engine"
	"translocal/internal/gpu"
	"translocal/internal/models"
)

// choice is an option of a select standing for a number; 0 is the default.
type choice struct {
	value int
	name  string
}

var (
	startupChoices = []choice{{config.StartupAuto, "自动"}, {config.StartupThroughput, "优先吞吐"}}
	contextChoices = []choice{{0, "默认（8K）"}, {4096, "4K"}, {8192, "8K"}, {16384, "16K"}, {32768, "32K"}}
	seqChoices     = []choice{{0, fmt.Sprintf("默认（%d）", engine.DefaultMaxSeqs)}, {32, "32"}, {64, "64"}, {128, "128"}, {256, "256"}, {512, "512"}}
)

func (g *GUI) settingsPage(c *ui.Context) {
	heading(c, "设置", "服务相关的设置在重启服务后生效。")
	s := g.app.Settings()
	ui.Scroll(c).Grow(1).Basis(0).Gap(16).Children(func() {
		card(c, "服务", func() { g.serviceSettings(c, s) })
		card(c, "性能", func() { g.performanceSettings(c, s) })
		card(c, "关于", func() { g.about(c) })
	})
}

func (g *GUI) serviceSettings(c *ui.Context, s config.Settings) {
	ui.Form(c, func() {
		port := float64(s.Port)
		ui.Field(c, "端口", func() {
			if ui.NumberInput(c, &port, 1024, 65535, 1).Width(140).Changed() {
				g.changeSettings(func(s *config.Settings) { s.Port = int(port) })
			}
		}).Description("API 监听的端口，默认 18080。")
		lan := s.LAN
		ui.Field(c, "局域网访问", func() {
			if ui.Switch(c, &lan).Changed() {
				g.changeSettings(func(s *config.Settings) { s.LAN = lan })
			}
		}).Description("允许同一网络中的其他设备调用 API。开启后会自动启用 API Key。")
		ui.Field(c, "API Key", func() {
			ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
				if s.APIKey == "" {
					ui.Text(c, "未启用").TextColor(c.Theme().TextMuted)
				} else {
					ui.Text(c, s.APIKey).Font("Consolas").Selectable()
				}
				label := "启用"
				if s.APIKey != "" {
					label = "重新生成"
				}
				if ui.Button(c, label).Clicked() {
					g.changeSettings(func(s *config.Settings) { s.APIKey = config.NewAPIKey() })
				}
				if s.APIKey != "" && ui.Button(c, "关闭").Disabled(s.LAN).Tooltip("局域网访问需要 API Key").Clicked() {
					g.changeSettings(func(s *config.Settings) { s.APIKey = "" })
				}
			})
		}).Description("启用后，调用 API 需要在请求头中携带 Authorization: Bearer <API Key>。")
		auto := s.AutoStart
		ui.Field(c, "自动启动服务", func() {
			if ui.Switch(c, &auto).Changed() {
				g.changeSettings(func(s *config.Settings) { s.AutoStart = auto })
			}
		}).Description("打开 Translocal 时自动启动翻译服务。")
		save := s.SaveLogs
		ui.Field(c, "保存服务日志", func() {
			if ui.Switch(c, &save).Changed() {
				g.changeSettings(func(s *config.Settings) { s.SaveLogs = save })
			}
		}).Description(`把服务输出写入数据文件夹的 logs\vllm.log，排查问题时使用。关闭时不写入日志文件，最近的输出只能在“翻译服务”页查看。下次启动服务时生效。`)
		if g.login != nil {
			on := g.login.on
			ui.Field(c, "开机启动", func() {
				if ui.Switch(c, &on).Changed() {
					if err := g.login.set(on); err != nil {
						g.toast = "无法设置开机启动：" + err.Error()
					} else {
						g.login.on = on
					}
				}
			}).Description("登录 Windows 后在托盘中运行。关闭窗口时 Translocal 也会留在托盘，可从托盘菜单退出。")
		}
	})
}

func (g *GUI) performanceSettings(c *ui.Context, s config.Settings) {
	t := c.Theme()
	sys, gpuErr := g.app.GPU()
	ui.Form(c, func() {
		ui.Field(c, "显存上限", func() {
			if gpuErr != nil {
				ui.Text(c, gpuErr.Error()).TextColor(t.Danger)
				return
			}
			d, _ := sys.Find(s.GPU)
			auto := s.VRAMGiB == 0
			ui.Row(c).Gap(12).AlignItems(ui.Center).Children(func() {
				if ui.Switch(c, &auto).Label("自动").Changed() {
					value := 0.0
					if !auto { // start the slider at what automatic would use
						value = 8
						if p, err := g.app.Preflight(); err == nil {
							value = math.Round(gpu.GiB(p.BudgetBytes)*2) / 2
						}
					}
					g.changeSettings(func(s *config.Settings) { s.VRAMGiB = value })
				}
				ui.Text(c, "自动")
				if !auto {
					lo, hi := 2.0, math.Floor(gpu.GiB(d.TotalBytes))
					if _, v, ok := g.app.ActiveModel(); ok {
						lo = v.MinVRAMGiB
					}
					value := math.Min(math.Max(s.VRAMGiB, lo), hi)
					if ui.StepSlider(c, &value, lo, hi, 0.5).Width(240).Label("显存上限").Changed() {
						g.changeSettings(func(s *config.Settings) { s.VRAMGiB = value })
					}
					ui.Text(c, fmt.Sprintf("%.1f GB", value)).Width(64)
				}
			})
			if m, v, ok := g.app.ActiveModel(); ok {
				ui.Text(c, vramHint(m.Name, v, s.VRAMGiB)).FontSize(12).TextColor(t.TextMuted)
			}
		}).Description("Translocal 最多使用的显存，包括模型、计算缓冲和 KV 缓存。自动：使用模型的推荐值，空闲显存不足时自动降低。")

		ctx := choiceName(contextChoices, s.ContextLen)
		ui.Field(c, "单次最大长度", func() {
			if ui.Select(c, &ctx, choiceNames(contextChoices)).Width(160).Changed() {
				v := choiceValue(contextChoices, ctx)
				g.changeSettings(func(s *config.Settings) { s.ContextLen = v })
			}
		}).Description("每个请求的原文加译文最多多少 token。调大可以一次翻译更长的段落，但需要更多显存。")

		seqs := choiceName(seqChoices, s.MaxSeqs)
		ui.Field(c, "最大并发", func() {
			if ui.Select(c, &seqs, choiceNames(seqChoices)).Width(160).Changed() {
				v := choiceValue(seqChoices, seqs)
				g.changeSettings(func(s *config.Settings) { s.MaxSeqs = v })
			}
		}).Description("同时处理的请求数上限。实际能同时处理多少还取决于 KV 缓存的大小。")

		if _, v, ok := g.app.ActiveModel(); ok && v.SparseGraphs {
			mode := choiceName(startupChoices, s.StartupMode)
			ui.Field(c, "启动策略", func() {
				if ui.Select(c, &mode, choiceNames(startupChoices)).Width(160).Changed() {
					g.changeSettings(func(s *config.Settings) { s.StartupMode = choiceValue(startupChoices, mode) })
				}
			}).Description("自动按模型选择配置。优先吞吐会编译模型并捕获更多 CUDA Graph，适合长时间连续翻译。")
		}
		low := s.LowLatency
		desc := "用模型自带的 MTP 层做投机解码：翻译单句或少量并发时快 15–30%，但大量并发（长文、批量调用 API）时总吞吐下降约 30%，显存小时更明显。仅 Index-Translate 支持。"
		if m, _, ok := g.app.ActiveModel(); ok && m.MTP == "" {
			desc += "当前模型 " + m.Name + " 不支持，开启后不生效。"
		}
		ui.Field(c, "低延迟模式", func() {
			if ui.Switch(c, &low).Changed() {
				g.changeSettings(func(s *config.Settings) { s.LowLatency = low })
			}
		}).Description(desc)

		if gpuErr == nil && len(sys.Devices) > 1 {
			names := []string{"自动（空闲显存最多的显卡）"}
			current := names[0]
			for _, d := range sys.Devices {
				name := fmt.Sprintf("%d: %s", d.Index, d.Name)
				names = append(names, name)
				if d.UUID == s.GPU {
					current = name
				}
			}
			ui.Field(c, "显卡", func() {
				if ui.Select(c, &current, names).Width(260).Changed() {
					uuid := ""
					for _, d := range sys.Devices {
						if fmt.Sprintf("%d: %s", d.Index, d.Name) == current {
							uuid = d.UUID
						}
					}
					g.changeSettings(func(s *config.Settings) { s.GPU = uuid })
				}
			})
		}
	})
}

func (g *GUI) about(c *ui.Context) {
	t := c.Theme()
	ver := strings.TrimPrefix(g.currentVersion(), "v")
	verLabel := "Translocal"
	if ver != "" {
		verLabel += " v" + ver
	}
	u := g.app.UpdateStatus()
	ui.Form(c, func() {
		ui.Field(c, "版本", func() {
			ui.Row(c).Gap(10).AlignItems(ui.Center).Children(func() {
				ui.Text(c, verLabel)
				btnLabel := "检查更新"
				if u.Checking {
					btnLabel = "检查中…"
				}
				if ui.Button(c, btnLabel).Disabled(u.Checking).Clicked() {
					g.app.CheckUpdate(g.currentVersion(), true)
				}
				switch {
				case u.Available:
					ui.Link(c, "发现新版本 v"+u.Latest.Version+"（前往下载）", u.Latest.URL)
				case u.Error != "":
					ui.Text(c, u.Error).FontSize(12).TextColor(t.Danger)
				case u.Checked && !u.Checking:
					ui.Text(c, "已是最新版本").FontSize(12).TextColor(t.TextMuted)
				}
			})
		})
		ui.Field(c, "运行环境", func() {
			if rt, err := g.app.Runtime(); err != nil {
				ui.Text(c, err.Error()).TextColor(t.Danger)
			} else {
				ui.Text(c, fmt.Sprintf("vLLM %s · PyTorch %s · Python %s", rt.VLLM, rt.Torch, rt.Python))
			}
		})
		ui.Field(c, "项目主页", func() {
			ui.Row(c).Gap(16).AlignItems(ui.Center).Children(func() {
				ui.Link(c, "GitHub 仓库", app.RepoURL)
				ui.Link(c, "发布版本", app.ReleasesURL)
				ui.Link(c, "问题反馈", app.IssuesURL)
			})
		})
		ui.Field(c, "数据文件夹", func() {
			ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
				ui.Text(c, g.app.Paths.Data).Selectable().Grow(1).Shrink(1)
				if ui.Button(c, "打开").Clicked() {
					mygo.Shell.OpenPath(g.app.Paths.Data)
				}
			})
		}).Description("设置、日志和编译缓存。删除编译缓存后，下次启动服务需要重新编译。")
	})
}

func choiceNames(choices []choice) []string {
	out := make([]string, len(choices))
	for i, c := range choices {
		out[i] = c.name
	}
	return out
}

func choiceName(choices []choice, v int) string {
	for _, c := range choices {
		if c.value == v {
			return c.name
		}
	}
	return choices[0].name
}

func choiceValue(choices []choice, name string) int {
	for _, c := range choices {
		if c.name == name {
			return c.value
		}
	}
	return 0
}

// vramHint says what a VRAM budget means for the active model: the
// recommendation is the smallest budget at full speed (see models.Variant).
func vramHint(model string, v *models.Variant, budget float64) string {
	hint := fmt.Sprintf("%s 推荐 %s GB，最低 %s GB。", model, gb(v.RecommendedVRAMGiB), gb(v.MinVRAMGiB))
	switch {
	case budget == 0:
		return hint
	case budget < v.RecommendedVRAMGiB:
		return hint + "低于推荐值：能给其他程序留出显存，但同时处理大量请求（长文、批量调用 API）时会变慢，空间不够时自动减少并发。"
	case budget > v.RecommendedVRAMGiB+1:
		return hint + "高于推荐值通常不会更快，多出的显存用来放下更多长请求；配合调大“单次最大长度”翻译长文档时有用。"
	}
	return hint + "在推荐值附近，速度最快。"
}
