package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/yuchanns/moelua"
)

func TestBatchIsolationAndFailFast(t *testing.T) {
	dir := t.TempDir()
	f1 := filepath.Join(dir, "mut.lua")
	f2 := filepath.Join(dir, "check.lua")
	fErr := filepath.Join(dir, "err.lua")

	// Task 1 mutates globals, stdlib table, string metatable, package.loaded, and RNG.
	if err := os.WriteFile(f1, []byte(`
_G.LEAK = 999
math.sin = function() return -123 end
getmetatable("").__index.custom = "DIRTY"
package.loaded["fake_mod"] = {dirty = true}
math.randomseed(12345)
_ = math.random()
print("T1_DONE")
`), 0o600); err != nil {
		t.Fatal(err)
	}
	// Task 2 must observe a completely clean Template state.
	if err := os.WriteFile(f2, []byte(`
assert(_G.LEAK == nil, "global leaked")
assert(math.sin(0) == 0, "math.sin leaked")
assert(("abc").custom == nil, "string metatable leaked")
assert(package.loaded["fake_mod"] == nil, "package.loaded leaked")
print("T2_CLEAN")
`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fErr, []byte(`error("boom")`), 0o600); err != nil {
		t.Fatal(err)
	}

	tmpl, err := moelua.NewTemplate(nil, moelua.WithLibs(moelua.LibAll))
	if err != nil {
		t.Fatal(err)
	}

	var out, errB bytes.Buffer
	cfg := runConfig{tmpl: tmpl, noEnv: true}
	if rc := runFileList(cfg, []string{f1, f2}, 1, &out, &errB); rc != 0 {
		t.Fatalf("expected rc=0, got %d stderr=%q", rc, errB.String())
	}
	if !strings.Contains(out.String(), "T1_DONE") || !strings.Contains(out.String(), "T2_CLEAN") {
		t.Fatalf("unexpected stdout: %q", out.String())
	}

	// Parallel 4-worker batch isolation check.
	out.Reset()
	errB.Reset()
	many := []string{f1, f2, f1, f2, f1, f2, f1, f2}
	if rc := runFileList(cfg, many, 4, &out, &errB); rc != 0 {
		t.Fatalf("parallel batch rc=%d stderr=%q", rc, errB.String())
	}

	// Fail-fast stops at fErr and skips f2.
	out.Reset()
	errB.Reset()
	cfg.failFast = true
	if rc := runFileList(cfg, []string{f1, fErr, f2}, 1, &out, &errB); rc != 1 {
		t.Fatalf("fail-fast expected rc=1, got %d", rc)
	}
	if strings.Contains(out.String(), "T2_CLEAN") {
		t.Fatalf("fail-fast should have skipped f2, out=%q", out.String())
	}
}

func TestFramedPipeMode(t *testing.T) {
	tmpl, err := moelua.NewTemplate(nil, moelua.WithLibs(moelua.LibAll))
	if err != nil {
		t.Fatal(err)
	}
	in := strings.Join([]string{
		`{"id":"1","code":"warn('w1'); print('hello', arg[1])","args":["world"]}`,
		`{"id":"2","code":"error('oops')"}`,
		`{"id":"3","code":"print(2+2)"}`,
	}, "\n") + "\n"
	var out bytes.Buffer
	if err := runPipe(runConfig{tmpl: tmpl, noEnv: true}, strings.NewReader(in), &out); err != nil {
		t.Fatalf("runPipe: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 framed lines (ready + 3 responses), got %d: %s", len(lines), out.String())
	}
	var ready map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &ready); err != nil || ready["event"] != "ready" {
		t.Fatalf("bad ready frame: %s", lines[0])
	}
	var r1, r2, r3 pipeResponse
	if err := json.Unmarshal([]byte(lines[1]), &r1); err != nil || !r1.OK || !strings.Contains(r1.Stdout, "hello\tworld") {
		t.Fatalf("bad r1: %+v (%s)", r1, lines[1])
	}
	if err := json.Unmarshal([]byte(lines[2]), &r2); err != nil || r2.OK || !strings.Contains(r2.Error, "oops") {
		t.Fatalf("bad r2: %+v (%s)", r2, lines[2])
	}
	if err := json.Unmarshal([]byte(lines[3]), &r3); err != nil || !r3.OK || strings.TrimSpace(r3.Stdout) != "4" {
		t.Fatalf("bad r3: %+v (%s)", r3, lines[3])
	}
}

func TestBatchNoGoroutineLeak(t *testing.T) {
	tmpl, err := moelua.NewTemplate(nil, moelua.WithLibs(moelua.LibAll))
	if err != nil {
		t.Fatal(err)
	}
	before := runtime.NumGoroutine()
	cfg := runConfig{tmpl: tmpl, noEnv: true}
	var ob, eb bytes.Buffer
	for i := 0; i < 200; i++ {
		ob.Reset()
		eb.Reset()
		if err := runOneTask(cfg, "", "return 1+1", nil, &ob, &eb); err != nil {
			t.Fatal(err)
		}
	}
	after := runtime.NumGoroutine()
	if after > before+1 {
		t.Fatalf("goroutine leak: before=%d after=%d", before, after)
	}
}
