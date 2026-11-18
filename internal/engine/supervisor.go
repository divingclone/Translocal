package engine

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// State is the lifecycle of the vLLM server.
type State int

const (
	Stopped State = iota
	Starting
	Ready
	Stopping
	Failed
)

func (s State) String() string {
	return [...]string{"已停止", "启动中", "运行中", "正在停止", "启动失败"}[s]
}

// Status is a snapshot for the UI.
type Status struct {
	State     State
	Stage     string // current startup step while Starting
	Error     string // user-facing explanation when Failed
	Plan      *Plan  // the running configuration; nil when Stopped/Failed
	StartedAt time.Time
	ReadyAt   time.Time
	// KV cache vLLM actually allocated, as reported at startup.
	KVTokens       int
	MaxConcurrency float64 // full-length requests the KV cache holds at once
	Metrics        Metrics
}

// startupTimeout bounds the first start, which compiles kernels and can
// take several minutes; later starts reuse the compile cache.
const startupTimeout = 20 * time.Minute

// Supervisor runs at most one vLLM server and keeps its status current.
type Supervisor struct {
	logDir   string
	onChange func()

	mu     sync.Mutex
	status Status
	job    *job
	done   chan struct{} // closed once the server has exited and been cleaned up
	logs   logBuffer
	retry  RetryFunc
	save   bool // also write output to LogFile
}

// RetryFunc decides whether a failed start is retried with another plan,
// given the failed plan and its last log lines. stage tells the user why.
type RetryFunc func(p Plan, logs []string) (next Plan, l Launch, stage string, ok bool)

// SetRetry installs f, consulted before a failed start is reported.
func (s *Supervisor) SetRetry(f RetryFunc) {
	s.mu.Lock()
	s.retry = f
	s.mu.Unlock()
}

// NewSupervisor creates a stopped supervisor. onChange is called from
// background goroutines whenever Status changes.
func NewSupervisor(logDir string, onChange func()) *Supervisor {
	if onChange == nil {
		onChange = func() {}
	}
	return &Supervisor{logDir: logDir, onChange: onChange}
}

// Status returns the current status.
func (s *Supervisor) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.status
}

// Logs returns recent server output, oldest first.
func (s *Supervisor) Logs() []string { return s.logs.snapshot() }

// LogFile is where a server's full output is written when logs are saved.
func (s *Supervisor) LogFile() string { return filepath.Join(s.logDir, "vllm.log") }

// SaveLogs sets whether later starts also write their output to LogFile.
// Either way the recent lines are kept in memory (Logs).
func (s *Supervisor) SaveLogs(on bool) {
	s.mu.Lock()
	s.save = on
	s.mu.Unlock()
}

// Start launches the server described by p and l and returns once the
// process runs; readiness is reported through Status.
func (s *Supervisor) Start(p Plan, l Launch) error {
	s.mu.Lock()
	busy := s.status.State == Starting || s.status.State == Ready || s.status.State == Stopping
	s.mu.Unlock()
	if busy {
		return errors.New("服务已在运行。")
	}
	return s.launch(p, l, "启动 Python 运行环境")
}

func (s *Supervisor) launch(p Plan, l Launch, stage string) error {
	if ln, err := net.Listen("tcp", net.JoinHostPort(p.Host, strconv.Itoa(p.Port))); err != nil {
		return fmt.Errorf("端口 %d 已被其他程序占用，请在设置中更换端口。", p.Port)
	} else {
		ln.Close()
	}
	logFile, err := s.openLog()
	if err != nil {
		return fmt.Errorf("无法写入日志：%w", err)
	}
	j, err := newJob()
	if err != nil {
		logFile.Close()
		return err
	}
	r, w, err := os.Pipe()
	if err != nil {
		logFile.Close()
		j.close()
		return err
	}
	cmd := exec.Command(l.Exe, l.Args...)
	cmd.Env, cmd.Dir, cmd.Stdout, cmd.Stderr = l.Env, l.Dir, w, w
	cmd.SysProcAttr = hiddenProcess()
	err = cmd.Start()
	w.Close() // only the server holds the write end now, so EOF means it exited
	if err == nil {
		if err = j.assign(cmd.Process.Pid); err != nil {
			cmd.Process.Kill()
			cmd.Wait()
		}
	}
	if err != nil {
		r.Close()
		logFile.Close()
		j.close()
		return fmt.Errorf("无法启动运行环境：%w", err)
	}

	s.logs.reset()
	done := make(chan struct{})
	ctx, cancel := context.WithCancel(context.Background())
	s.mu.Lock()
	s.status = Status{State: Starting, Stage: stage, Plan: &p, StartedAt: time.Now()}
	s.job, s.done = j, done
	s.mu.Unlock()
	s.onChange()

	drained := make(chan struct{})
	go s.readLogs(r, logFile, p.APIKey, drained)
	go s.poll(ctx, p)
	go s.wait(cmd, j, &p, cancel, drained, done)
	return nil
}

// Stop kills the server and waits until its memory is released.
func (s *Supervisor) Stop() {
	s.mu.Lock()
	if s.status.State != Starting && s.status.State != Ready {
		s.mu.Unlock()
		return
	}
	s.status.State, s.status.Stage = Stopping, ""
	j, done := s.job, s.done
	s.mu.Unlock()
	s.onChange()
	j.terminate()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
	}
}

// openLog returns the file for a new server's output, or nil when logs are
// not saved; closing a nil *os.File is a harmless no-op.
func (s *Supervisor) openLog() (*os.File, error) {
	s.mu.Lock()
	save := s.save
	s.mu.Unlock()
	if !save {
		return nil, nil
	}
	if err := os.MkdirAll(s.logDir, 0o755); err != nil {
		return nil, err
	}
	path := s.LogFile()
	os.Rename(path, filepath.Join(s.logDir, "vllm.previous.log"))
	return os.Create(path)
}

func (s *Supervisor) readLogs(r io.ReadCloser, f *os.File, secret string, drained chan<- struct{}) {
	defer close(drained)
	defer r.Close()
	defer f.Close()
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := cleanLine(sc.Text())
		if secret != "" {
			line = strings.ReplaceAll(line, secret, "***")
		}
		if f != nil {
			f.WriteString(line + "\n")
		}
		s.logs.add(line)
		if engineDied.MatchString(line) {
			s.engineDied()
		}
		step := stage(line)
		tokens, concurrency, isKV := kvCapacity(line)
		if step == "" && !isKV {
			continue
		}
		s.mu.Lock()
		if step != "" && s.status.State == Starting {
			s.status.Stage = step
		}
		if isKV {
			s.status.KVTokens, s.status.MaxConcurrency = tokens, concurrency
		}
		s.mu.Unlock()
		s.onChange()
	}
}

// engineDied matches vLLM reporting that its engine core process failed.
// On Windows the API server then often waits for the dead engine forever
// instead of exiting, so the supervisor ends it.
var engineDied = regexp.MustCompile(`^Process EngineCore|^\(EngineCore[^)]*\) ERROR .*\[core\.py`)

func (s *Supervisor) engineDied() {
	s.mu.Lock()
	j, p := s.job, s.status.Plan
	active := s.status.State == Starting || s.status.State == Ready
	s.mu.Unlock()
	if !active {
		return
	}
	// Let the traceback finish, so the explanation can quote it.
	time.AfterFunc(3*time.Second, func() {
		lines := s.logs.snapshot()
		s.mu.Lock()
		if s.job == j && (s.status.State == Starting || s.status.State == Ready) && s.status.Error == "" {
			s.status.Error = explainFailure(lastLines(lines, 300), p, -1)
		}
		s.mu.Unlock()
		j.terminate()
	})
}

func lastLines(lines []string, n int) []string {
	if len(lines) > n {
		return lines[len(lines)-n:]
	}
	return lines
}

// wait reaps the server and reports how it ended.
func (s *Supervisor) wait(cmd *exec.Cmd, j *job, p *Plan, cancel context.CancelFunc, drained <-chan struct{}, done chan<- struct{}) {
	cmd.Wait()
	cancel()
	j.terminate() // the engine core and workers may outlive the API process
	j.close()
	<-drained
	lines := lastLines(s.logs.snapshot(), 300)
	s.mu.Lock()
	retry, starting := s.retry, s.status.State == Starting
	s.mu.Unlock()
	if starting && retry != nil {
		if q, l, stage, ok := retry(*p, lines); ok {
			s.mu.Lock()
			stillStarting := s.status.State == Starting // not stopped meanwhile
			s.mu.Unlock()
			if stillStarting {
				close(done)
				if err := s.launch(q, l, stage); err == nil {
					return
				}
				done = make(chan struct{}) // report the original failure below
			}
		}
	}
	s.mu.Lock()
	switch {
	case s.status.State == Stopping:
		s.status = Status{State: Stopped}
	case s.status.Error != "": // already explained, e.g. a startup timeout
		s.status = Status{State: Failed, Error: s.status.Error}
	default:
		s.status = Status{State: Failed, Error: explainFailure(lines, p, cmd.ProcessState.ExitCode())}
	}
	s.mu.Unlock()
	close(done)
	s.onChange()
}

// localClient talks to the server directly, never through a proxy.
var localClient = &http.Client{Timeout: 3 * time.Second, Transport: &http.Transport{Proxy: nil}}

// BaseURL is the address local clients use for p, also when it listens on
// all interfaces.
func (p Plan) BaseURL() string { return "http://127.0.0.1:" + strconv.Itoa(p.Port) }

func (s *Supervisor) poll(ctx context.Context, p Plan) {
	base := p.BaseURL()
	deadline := time.Now().Add(startupTimeout)
	tick := time.NewTicker(100 * time.Millisecond) // readiness shows without a visible delay
	defer tick.Stop()
	for !s.healthy(ctx, base) {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		if time.Now().After(deadline) {
			s.mu.Lock()
			s.status.Error = "启动超时：服务在 20 分钟内没有就绪。请查看日志了解原因。"
			j := s.job
			s.mu.Unlock()
			j.terminate()
			return
		}
	}
	s.mu.Lock()
	if s.status.State == Starting {
		s.status.State, s.status.Stage, s.status.ReadyAt = Ready, "", time.Now()
	}
	s.mu.Unlock()
	s.onChange()

	var rate tokenRate
	tick.Reset(time.Second)
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		text, err := get(ctx, base+"/metrics")
		if err != nil {
			continue
		}
		m := parseMetrics(text)
		m.OutputRate = rate.add(time.Now(), m.Generated)
		s.mu.Lock()
		changed := s.status.Metrics != m
		if s.status.State == Ready {
			s.status.Metrics = m
		}
		s.mu.Unlock()
		if changed {
			s.onChange()
		}
	}
}

func (s *Supervisor) healthy(ctx context.Context, base string) bool {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, base+"/health", nil)
	resp, err := localClient.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

func get(ctx context.Context, url string) (string, error) {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	resp, err := localClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	return string(b), err
}
