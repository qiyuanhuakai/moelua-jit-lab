// Command moelua-batch executes trusted Lua 5.5.1 files or framed JSONL pipe
// requests reusing one immutable *moelua.Template while spawning and closing a
// fresh isolated *moelua.State per task (never sharing mutable Lua state).
//
// Security note: Lua State isolation does NOT provide a process-level security
// boundary; external files, environment, and host callbacks remain shared.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"github.com/yuchanns/moelua"
)

type pipeRequest struct {
	ID   string   `json:"id"`
	File string   `json:"file,omitempty"`
	Code string   `json:"code,omitempty"`
	Args []string `json:"args,omitempty"`
}

type pipeResponse struct {
	ID        string `json:"id"`
	OK        bool   `json:"ok"`
	Stdout    string `json:"stdout,omitempty"`
	Stderr    string `json:"stderr,omitempty"`
	Error     string `json:"error,omitempty"`
	ElapsedUS int64  `json:"elapsed_us"`
}

type runConfig struct {
	tmpl     *moelua.Template
	jit      bool
	noEnv    bool
	failFast bool
}

func parseLibsFlag(name string) (moelua.LibMask, error) {
	switch name {
	case "all":
		return moelua.LibAll, nil
	case "safe":
		return moelua.LibSafe, nil
	case "base":
		return moelua.LibBase, nil
	default:
		return 0, fmt.Errorf("unknown -libs value %q (want all, safe, or base)", name)
	}
}

func runOneTask(cfg runConfig, file, code string, args []string, outW, errW io.Writer) error {
	opts := make([]moelua.Option, 0, 4)
	if outW != nil {
		opts = append(opts, moelua.WithOutput(outW))
	}
	if errW != nil {
		opts = append(opts, moelua.WithErrorOutput(errW))
	}
	if cfg.noEnv {
		opts = append(opts, moelua.WithNoEnv())
	}
	if cfg.jit {
		opts = append(opts, moelua.WithJIT())
	}
	s, err := cfg.tmpl.NewState(opts...)
	if err != nil {
		return err
	}
	defer s.Close()

	if file != "" || len(args) > 0 {
		argTbl, err := s.NewTable(len(args), 1)
		if err != nil {
			return err
		}
		if file != "" {
			fv, err := s.NewString(file)
			if err != nil {
				return err
			}
			if err := argTbl.SetInt(0, fv); err != nil {
				return err
			}
		}
		for i, a := range args {
			av, err := s.NewString(a)
			if err != nil {
				return err
			}
			if err := argTbl.SetInt(int64(i+1), av); err != nil {
				return err
			}
		}
		if err := s.SetGlobal("arg", argTbl.Value()); err != nil {
			return err
		}
	}

	if file != "" {
		_, err = s.DoFile(file)
		return err
	}
	_, err = s.DoStringNamed("=(pipe)", code)
	return err
}

func runFileList(cfg runConfig, files []string, workers int, outW, errW io.Writer) int {
	if workers <= 1 || len(files) <= 1 {
		exitCode := 0
		for _, f := range files {
			if err := runOneTask(cfg, f, "", nil, outW, errW); err != nil {
				fmt.Fprintf(errW, "moelua-batch: %s: %v\n", f, err)
				exitCode = 1
				if cfg.failFast {
					return exitCode
				}
			}
		}
		return exitCode
	}

	type result struct {
		file string
		err  error
		out  []byte
		er   []byte
	}
	jobs := make(chan string, len(files))
	for _, f := range files {
		jobs <- f
	}
	close(jobs)

	results := make(chan result, len(files))
	var wg sync.WaitGroup
	var stopOnce sync.Once
	stop := make(chan struct{})
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range jobs {
				select {
				case <-stop:
					return
				default:
				}
				var ob, eb bytes.Buffer
				err := runOneTask(cfg, f, "", nil, &ob, &eb)
				results <- result{file: f, err: err, out: ob.Bytes(), er: eb.Bytes()}
				if err != nil && cfg.failFast {
					stopOnce.Do(func() { close(stop) })
					return
				}
			}
		}()
	}
	go func() {
		wg.Wait()
		close(results)
	}()

	exitCode := 0
	for res := range results {
		if len(res.out) > 0 {
			_, _ = outW.Write(res.out)
		}
		if len(res.er) > 0 {
			_, _ = errW.Write(res.er)
		}
		if res.err != nil {
			fmt.Fprintf(errW, "moelua-batch: %s: %v\n", res.file, res.err)
			exitCode = 1
		}
	}
	return exitCode
}

func runPipe(cfg runConfig, inR io.Reader, outW io.Writer) error {
	enc := json.NewEncoder(outW)
	sc := bufio.NewScanner(inR)
	sc.Buffer(make([]byte, 64*1024), 8*1024*1024)
	// Emit explicit framed ready marker.
	if err := enc.Encode(map[string]any{"event": "ready"}); err != nil {
		return err
	}
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var req pipeRequest
		if err := json.Unmarshal(line, &req); err != nil {
			_ = enc.Encode(pipeResponse{OK: false, Error: fmt.Sprintf("invalid request json: %v", err)})
			continue
		}
		var outBuf, errBuf bytes.Buffer
		t0 := time.Now()
		err := runOneTask(cfg, req.File, req.Code, req.Args, &outBuf, &errBuf)
		resp := pipeResponse{
			ID:        req.ID,
			OK:        err == nil,
			Stdout:    outBuf.String(),
			Stderr:    errBuf.String(),
			ElapsedUS: time.Since(t0).Microseconds(),
		}
		if err != nil {
			resp.Error = err.Error()
		}
		if eerr := enc.Encode(resp); eerr != nil {
			return eerr
		}
	}
	return sc.Err()
}

func main() {
	jit := flag.Bool("jit", false, "enable native JIT backend")
	libs := flag.String("libs", "all", "standard library subset: all, safe, or base")
	failFast := flag.Bool("fail-fast", false, "stop file batch on first error")
	pipeMode := flag.Bool("pipe", false, "run framed JSONL request/response server on stdin/stdout")
	noEnv := flag.Bool("noenv", false, "ignore LUA_PATH/LUA_CPATH environment variables")
	workers := flag.Int("workers", 1, "concurrent worker count for file batch mode")
	flag.Parse()

	mask, err := parseLibsFlag(*libs)
	if err != nil {
		fmt.Fprintf(os.Stderr, "moelua-batch: %v\n", err)
		os.Exit(1)
	}
	tmpl, err := moelua.NewTemplate(nil, moelua.WithLibs(mask))
	if err != nil {
		fmt.Fprintf(os.Stderr, "moelua-batch: template init failed: %v\n", err)
		os.Exit(1)
	}
	cfg := runConfig{
		tmpl:     tmpl,
		jit:      *jit,
		noEnv:    *noEnv,
		failFast: *failFast,
	}
	if *pipeMode {
		if err := runPipe(cfg, os.Stdin, os.Stdout); err != nil {
			fmt.Fprintf(os.Stderr, "moelua-batch: pipe error: %v\n", err)
			os.Exit(1)
		}
		return
	}
	files := flag.Args()
	if len(files) == 0 {
		fmt.Fprintln(os.Stderr, "usage: moelua-batch [flags] file1.lua [file2.lua ...] | -pipe")
		os.Exit(1)
	}
	os.Exit(runFileList(cfg, files, *workers, os.Stdout, os.Stderr))
}
