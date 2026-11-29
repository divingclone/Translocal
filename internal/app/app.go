// Package app is everything the window shows, independent of how it is
// drawn: settings, models and their downloads, the translation service and
// translation itself. All methods are safe to call from any goroutine.
package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"translocal/internal/config"
	"translocal/internal/download"
	"translocal/internal/engine"
	"translocal/internal/gpu"
	"translocal/internal/models"
	"translocal/internal/translate"
)

// App holds the state of the running application.
type App struct {
	Paths    config.Paths
	onChange func()

	engine   *engine.Supervisor
	download *http.Client

	mu         sync.Mutex
	settings   config.Settings
	loadErr    error // problem reading settings, shown once
	gpus       gpu.System
	gpuErr     error
	runtime    engine.Runtime
	runtimeErr error
	downloads         map[string]*downloadJob // by model ID
	startErr          error                   // why the last start was refused, until the next start
	limits            map[string]limit        // what fits the VRAM budget, by configuration (see retryWithinBudget)
	update            UpdateStatus
	updateNotice      bool   // show the update toast once
	updateNotified    bool   // whether a notice was already queued
	updateNotifiedTag string // last tag queued for notification
	updateAPIURL      string // override for tests; empty uses latestReleaseAPI
	quit              chan struct{}
}

type downloadJob struct {
	cancel   context.CancelFunc
	progress download.Progress
	err      error
	running  bool
	source   string
}

// New loads settings, probes the GPU and the runtime, and starts the
// service if the user wants it started automatically. onChange is called
// from background goroutines whenever anything shown may have changed.
func New(paths config.Paths, onChange func()) *App {
	if onChange == nil {
		onChange = func() {}
	}
	a := &App{Paths: paths, onChange: onChange, download: download.NewClient(),
		downloads: map[string]*downloadJob{}, limits: map[string]limit{}, quit: make(chan struct{})}
	a.engine = engine.NewSupervisor(paths.Logs, onChange)
	a.engine.SetRetry(a.retryWithinBudget)
	a.settings, a.loadErr = config.Load(paths.SettingsFile())
	a.runtime, a.runtimeErr = engine.OpenRuntime(paths.Runtime)
	a.gpus, a.gpuErr = gpu.Query()
	if a.gpuErr == nil {
		a.gpuErr = a.gpus.CheckDriver()
	}
	go a.watchGPU()
	if a.settings.AutoStart && a.runtimeErr == nil && a.gpuErr == nil {
		if _, _, ok := a.activeModel(); ok {
			go a.StartService()
		}
	}
	return a
}

// Close stops the service and background work; call it before exiting.
func (a *App) Close() {
	close(a.quit)
	a.mu.Lock()
	for _, d := range a.downloads {
		if d.cancel != nil {
			d.cancel()
		}
	}
	a.mu.Unlock()
	a.engine.Stop()
}

// watchGPU refreshes memory figures for the VRAM display.
func (a *App) watchGPU() {
	tick := time.NewTicker(2 * time.Second)
	defer tick.Stop()
	for {
		select {
		case <-a.quit:
			return
		case <-tick.C:
		}
		s, err := gpu.Query()
		if err == nil {
			err = s.CheckDriver()
		}
		a.mu.Lock()
		changed := (err == nil) != (a.gpuErr == nil) || memoryMoved(a.gpus, s)
		a.gpus, a.gpuErr = s, err
		a.mu.Unlock()
		if changed {
			a.onChange()
		}
	}
}

func memoryMoved(old, cur gpu.System) bool {
	if len(old.Devices) != len(cur.Devices) {
		return true
	}
	for i := range cur.Devices {
		d := int64(old.Devices[i].FreeBytes) - int64(cur.Devices[i].FreeBytes)
		if d > 64<<20 || d < -64<<20 {
			return true
		}
	}
	return false
}

// TakeLoadError returns a problem met while loading settings, once.
func (a *App) TakeLoadError() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	err := a.loadErr
	a.loadErr = nil
	return err
}

// Settings returns the current settings.
func (a *App) Settings() config.Settings {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.settings
}

// UpdateSettings changes and saves settings. Service settings take effect
// on the next start; NeedsRestart reports when that is pending.
func (a *App) UpdateSettings(change func(*config.Settings)) error {
	a.mu.Lock()
	s := a.settings
	change(&s)
	s.Normalize()
	a.settings = s
	a.mu.Unlock()
	a.onChange()
	if err := config.Save(a.Paths.SettingsFile(), s); err != nil {
		return fmt.Errorf("无法保存设置：%w", err)
	}
	return nil
}

// GPU returns the latest GPU snapshot, or why there is none.
func (a *App) GPU() (gpu.System, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.gpus, a.gpuErr
}

// device is the GPU chosen in settings, or the one with most free memory.
func (a *App) device() (gpu.Device, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.gpuErr != nil {
		return gpu.Device{}, a.gpuErr
	}
	d, ok := a.gpus.Find(a.settings.GPU)
	if !ok {
		return d, gpu.ErrNoDriver
	}
	return d, gpu.CheckDevice(d)
}

// RuntimeError reports a missing or broken runtime folder.
func (a *App) RuntimeError() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.runtimeErr
}

// ModelState is a model as listed on the models page.
type ModelState struct {
	Model     *models.Model
	Variant   *models.Variant // the variant for this GPU; nil if it cannot run here
	Installed bool
	// Fits is whether the GPU has enough memory in total for the variant.
	Fits   bool
	Active bool // the model the service uses
	// Downloading is true while a download runs; Progress and Source
	// describe it. DownloadError is the last failure, if any.
	Downloading   bool
	Progress      download.Progress
	Source        string
	DownloadError string
}

func (a *App) modelsDir() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.settings.ModelsFolder(a.Paths)
}

func (a *App) variant(m *models.Model) (*models.Variant, bool) {
	d, err := a.device()
	if err != nil {
		return nil, false
	}
	// For testing only: run the variant for older GPUs, as INT4 or FP8, on a
	// newer one.
	if v, ok := m.Variant(os.Getenv("TRANSLOCAL_VARIANT")); ok && d.SM >= v.MinSM {
		return v, true
	}
	return m.VariantFor(d.SM)
}

func (a *App) installed(m *models.Model, v *models.Variant) bool {
	return download.Check(filepath.Join(a.modelsDir(), m.DirName(v)), v.Repo, v.Revision) == nil
}

// Models lists every registered model with its state on this machine.
func (a *App) Models() []ModelState {
	active, _, _ := a.activeModel()
	var out []ModelState
	for _, m := range models.All() {
		st := ModelState{Model: m}
		if v, ok := a.variant(m); ok {
			st.Variant = v
			st.Installed = a.installed(m, v)
			if d, err := a.device(); err == nil {
				st.Fits = engine.Fits(v, d)
			}
		}
		st.Active = active == m && st.Installed
		a.mu.Lock()
		if d := a.downloads[m.ID]; d != nil {
			st.Downloading, st.Progress, st.Source = d.running, d.progress, d.source
			if d.err != nil {
				st.DownloadError = d.err.Error()
			}
		}
		a.mu.Unlock()
		out = append(out, st)
	}
	return out
}

// ActiveModel is the model the service runs or would run: the chosen one
// if it is installed, otherwise the first installed model.
func (a *App) ActiveModel() (*models.Model, *models.Variant, bool) { return a.activeModel() }

func (a *App) activeModel() (*models.Model, *models.Variant, bool) {
	chosen := a.Settings().Model
	var first *models.Model
	var firstV *models.Variant
	for _, m := range models.All() {
		v, ok := a.variant(m)
		if !ok || !a.installed(m, v) {
			continue
		}
		if m.ID == chosen {
			return m, v, true
		}
		if first == nil {
			first, firstV = m, v
		}
	}
	return first, firstV, first != nil
}

// SetActiveModel chooses the model the service runs.
func (a *App) SetActiveModel(id string) error {
	return a.UpdateSettings(func(s *config.Settings) { s.Model = id })
}

// StartDownload downloads a model in the background.
func (a *App) StartDownload(id string) {
	m, ok := models.Lookup(id)
	if !ok {
		return
	}
	v, ok := a.variant(m)
	if !ok {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	a.mu.Lock()
	if d := a.downloads[id]; d != nil && d.running {
		a.mu.Unlock()
		cancel()
		return
	}
	job := &downloadJob{cancel: cancel, running: true}
	a.downloads[id] = job
	mirror := a.settings.Mirror
	a.mu.Unlock()
	a.onChange()

	go func() {
		err := a.fetch(ctx, job, m, v, mirror)
		a.mu.Lock()
		job.running, job.cancel = false, nil
		if errors.Is(err, context.Canceled) {
			delete(a.downloads, id)
		} else if err != nil {
			job.err = err
		} else {
			delete(a.downloads, id)
		}
		first := err == nil && a.settings.Model == ""
		autoStart := a.settings.AutoStart
		a.mu.Unlock()
		if first {
			a.SetActiveModel(id)
			// The first model: start translating without another click.
			if st := a.engine.Status().State; autoStart && (st == engine.Stopped || st == engine.Failed) {
				go a.StartService()
			}
		}
		a.onChange()
	}()
}

func (a *App) fetch(ctx context.Context, job *downloadJob, m *models.Model, v *models.Variant, mirror string) error {
	src := download.Pick(ctx, a.download, mirror)
	a.mu.Lock()
	job.source = src.Name
	a.mu.Unlock()
	files, err := download.ListFiles(ctx, a.download, src, v.Repo, v.Revision)
	if err != nil {
		return err
	}
	dest := filepath.Join(a.modelsDir(), m.DirName(v))
	var last time.Time
	return download.Fetch(ctx, a.download, src, v.Repo, v.Revision, files, dest, func(p download.Progress) {
		a.mu.Lock()
		job.progress = p
		a.mu.Unlock()
		if time.Since(last) > 500*time.Millisecond || p.Done == p.Total {
			last = time.Now()
			a.onChange()
		}
	})
}

// CancelDownload stops a running download; the next start resumes it.
func (a *App) CancelDownload(id string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if d := a.downloads[id]; d != nil && d.cancel != nil {
		d.cancel()
	}
}

// DeleteModel removes a model's files, including an unfinished download.
// The service is stopped first if it uses the model.
func (a *App) DeleteModel(id string) error {
	m, ok := models.Lookup(id)
	if !ok {
		return nil
	}
	a.CancelDownload(id)
	if st := a.engine.Status(); st.Plan != nil && st.Plan.Model == m {
		a.engine.Stop()
	}
	dir := a.modelsDir()
	for _, v := range m.Variants {
		base := filepath.Join(dir, m.DirName(&v))
		for _, p := range []string{base, base + ".partial"} {
			if err := os.RemoveAll(p); err != nil {
				return fmt.Errorf("无法删除 %s：%w（文件可能正被使用）", p, err)
			}
		}
	}
	a.mu.Lock()
	delete(a.downloads, id)
	a.mu.Unlock()
	a.onChange()
	return nil
}

// Service returns the service status.
func (a *App) Service() engine.Status { return a.engine.Status() }

// ServiceLogs returns recent service output.
func (a *App) ServiceLogs() []string { return a.engine.Logs() }

// ServiceLogFile is the full log of the current or last service run.
func (a *App) ServiceLogFile() string { return a.engine.LogFile() }

// Preflight returns the launch plan the current settings call for, or why
// the service cannot start now, so the window can say so before a start.
func (a *App) Preflight() (engine.Plan, error) { return a.plan() }

// Runtime describes the bundled runtime.
func (a *App) Runtime() (engine.RuntimeManifest, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.runtime.Manifest, a.runtimeErr
}

// maxCachePath is the longest compile cache folder that leaves room for the
// files compilers write inside it (up to about 130 characters measured)
// within Windows' 260-character path limit.
const maxCachePath = 100

func (a *App) plan() (engine.Plan, error) {
	if err := a.RuntimeError(); err != nil {
		return engine.Plan{}, err
	}
	if len(a.Paths.Cache) > maxCachePath {
		return engine.Plan{}, fmt.Errorf("Translocal 所在文件夹的路径太长（%d 个字符），Windows 的路径长度限制会让首次启动时的编译失败。请把整个 Translocal 文件夹移到路径较短的位置，例如 D:\\Translocal。", len(a.Paths.Root))
	}
	d, err := a.device()
	if err != nil {
		return engine.Plan{}, err
	}
	m, v, ok := a.activeModel()
	if !ok {
		return engine.Plan{}, errors.New("还没有可用的模型，请先在“模型”页下载一个模型。")
	}
	s := a.Settings()
	host := "127.0.0.1"
	if s.LAN {
		host = "0.0.0.0"
	}
	return engine.NewPlan(engine.Config{
		Model: m, Variant: v, ModelDir: filepath.Join(s.ModelsFolder(a.Paths), m.DirName(v)), Device: d,
		VRAMGiB: s.VRAMGiB, ContextLen: s.ContextLen, MaxSeqs: s.MaxSeqs, LowLatency: s.LowLatency,
		StartupMode: s.StartupMode,
		Host:        host, Port: s.Port, APIKey: s.APIKey,
	})
}

// StartService starts the translation service with the current settings.
// A refusal is also kept for StartError, so a start the user did not click,
// as at launch, is explained too.
func (a *App) StartService() error {
	p, err := a.plan()
	if err == nil {
		err = a.start(p)
	}
	a.mu.Lock()
	a.startErr = err
	a.mu.Unlock()
	a.onChange()
	return err
}

// start launches p, within the limits learned for its configuration: see
// retryWithinBudget.
func (a *App) start(p engine.Plan) error {
	a.mu.Lock()
	l := a.limits[limitKey(p)]
	a.mu.Unlock()
	p = l.apply(p)
	a.engine.SaveLogs(a.Settings().SaveLogs)
	return a.engine.Start(p, p.Launch(a.runtime, a.Paths.Cache))
}

// minContextLen is the shortest automatic request length; translations are
// sent line by line, so even small GPUs rarely need more.
const minContextLen = 2048

// limit is what fits the VRAM budget of a configuration, where it is less
// than the defaults; zero fields are not limited.
type limit struct {
	compact             bool // the small-budget limits, see engine.Plan.Compacted
	rerun               bool // started again once after compiling, see retryWithinBudget
	maxSeqs, contextLen int
}

func (l limit) apply(p engine.Plan) engine.Plan {
	if l.compact && !p.Compact {
		p = p.Compacted()
	}
	if l.contextLen > 0 {
		p = p.WithContextLen(l.contextLen)
	}
	if l.maxSeqs > 0 {
		p = p.WithMaxSeqs(l.maxSeqs)
	}
	return p
}

// limitKey identifies a configuration by what the user chose.
func limitKey(p engine.Plan) string {
	c := p.Config
	return fmt.Sprintf("%s/%s/%d/%d/%d/%t/%d", c.Model.ID, c.Variant.ID, p.BudgetBytes>>26, c.ContextLen, c.MaxSeqs, c.LowLatency, c.StartupMode)
}

// retryWithinBudget is the supervisor's retry hook. When a small VRAM budget
// cannot hold a setting left at its default, vLLM refuses to start and says
// what fits: the longest request, or for hybrid models (Index-Translate),
// which keep a state block per running request, the number of concurrent
// requests. The service restarts within that limit, and later starts of
// the same configuration go straight to it.
func (a *App) retryWithinBudget(p engine.Plan, logs []string) (engine.Plan, engine.Launch, string, bool) {
	key := limitKey(p)
	a.mu.Lock()
	l := a.limits[key]
	a.mu.Unlock()
	var stage string
	if !p.Compact && engine.NoKVRoom(logs) {
		// Measured near the limit, vLLM's accounting moves with what other
		// programs allocate meanwhile, so a budget just above the
		// small-budget threshold can still leave no room.
		l.compact = true
		stage = "显存上限较小，已减少同时处理的请求数，正在重新启动"
	} else if engine.NoKVRoom(logs) && engine.CompiledFresh(logs) && !l.rerun {
		// The failed start left its compiled model in the cache; loading it
		// takes less memory than compiling did.
		l.rerun = true
		stage = "首次编译临时占用了较多显存，正在使用编译缓存重新启动"
	} else if n := engine.SeqLimit(logs) / 8 * 8; p.Config.MaxSeqs == 0 && n >= 8 && n < p.MaxSeqs {
		l.maxSeqs = n
		stage = fmt.Sprintf("显存只够同时处理 %d 个请求，已自动调整并发，正在重新启动", n)
	} else if n := engine.MaxLenLimit(logs) / 1024 * 1024; p.Config.ContextLen == 0 && n >= minContextLen && n < p.ContextLen {
		l.contextLen = n
		stage = fmt.Sprintf("显存放不下 %d tokens 的请求，已把单次最大长度调整为 %d，正在重新启动", p.ContextLen, n)
	} else {
		return p, engine.Launch{}, "", false
	}
	a.mu.Lock()
	a.limits[key] = l
	a.mu.Unlock()
	q := l.apply(p)
	return q, q.Launch(a.runtime, a.Paths.Cache), stage, true
}

// StartError is why the last start was refused before the service ran, or
// nil. Failures of a running service are in Service().Error.
func (a *App) StartError() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.startErr
}

// StopService stops the translation service.
func (a *App) StopService() { a.engine.Stop() }

// RestartService applies changed settings.
func (a *App) RestartService() error {
	a.engine.Stop()
	return a.StartService()
}

// NeedsRestart reports whether the running service uses settings that have
// since changed.
func (a *App) NeedsRestart() bool {
	st := a.engine.Status()
	if st.Plan == nil || (st.State != engine.Starting && st.State != engine.Ready) {
		return false
	}
	m, v, ok := a.activeModel()
	if !ok {
		return false
	}
	s := a.Settings()
	r := st.Plan
	host := "127.0.0.1"
	if s.LAN {
		host = "0.0.0.0"
	}
	return r.Model != m || r.Variant != v || r.Config.VRAMGiB != s.VRAMGiB || r.Config.ContextLen != s.ContextLen ||
		(v.SparseGraphs && r.StartupMode != s.StartupMode) ||
		r.Config.MaxSeqs != s.MaxSeqs || (r.LowLatency != s.LowLatency && m.MTP != "") || r.Port != s.Port || r.Host != host || r.APIKey != s.APIKey ||
		(s.GPU != "" && r.Device.UUID != s.GPU)
}

// Endpoint describes how API clients reach the running service.
type Endpoint struct {
	Local  string // base URL on this machine
	LAN    string // base URL from other machines; empty unless LAN access is on
	Model  string
	APIKey string
}

// Endpoint returns the API address for the current settings.
func (a *App) Endpoint() Endpoint {
	s := a.Settings()
	e := Endpoint{Local: "http://127.0.0.1:" + strconv.Itoa(s.Port) + "/v1", Model: engine.ServedName, APIKey: s.APIKey}
	if s.LAN {
		if ip := lanAddress(); ip != "" {
			e.LAN = "http://" + ip + ":" + strconv.Itoa(s.Port) + "/v1"
		}
	}
	return e
}

func lanAddress() string {
	conn, err := net.Dial("udp", "192.0.2.1:9") // no packet is sent; this only picks the outgoing interface
	if err != nil {
		return ""
	}
	defer conn.Close()
	return conn.LocalAddr().(*net.UDPAddr).IP.String()
}

// Languages returns the languages of the model the service runs, or would
// run.
func (a *App) Languages() []models.Language {
	if st := a.engine.Status(); st.Plan != nil {
		return st.Plan.Model.Family.SupportedLanguages()
	}
	if m, _, ok := a.activeModel(); ok {
		return m.Family.SupportedLanguages()
	}
	return models.All()[0].Family.SupportedLanguages()
}

// Translate translates text with the running service.
func (a *App) Translate(ctx context.Context, text, source, target string, progress func(done, total int)) (translate.Result, error) {
	st := a.engine.Status()
	if st.State != engine.Ready || st.Plan == nil {
		return translate.Result{}, translate.ErrUnavailable
	}
	src, ok := models.LookupLanguage(source)
	tgt, ok2 := models.LookupLanguage(target)
	if !ok || !ok2 || tgt == models.Auto {
		return translate.Result{}, errors.New("请选择目标语言。")
	}
	f := st.Plan.Model.Family
	if (src != models.Auto && !f.Supports(src.Code)) || !f.Supports(tgt.Code) {
		return translate.Result{}, fmt.Errorf("%s 不支持所选语言。", st.Plan.Model.Name)
	}
	c := translate.NewClient(st.Plan.BaseURL(), st.Plan.APIKey, engine.ServedName)
	return c.Translate(ctx, f, src, tgt, text, progress)
}
