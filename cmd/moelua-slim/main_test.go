package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/vm"
)

func buildSlim(t *testing.T, tags string) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "moelua-slim")
	if os.PathSeparator == '\\' {
		bin += ".exe"
	}
	args := []string{"build"}
	if tags != "" {
		args = append(args, "-tags", tags)
	}
	args = append(args, "-o", bin, ".")
	cmd := exec.Command("go", args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go %v failed: %v\n%s", args, err, out)
	}
	return bin
}

func runSlim(bin string, stdin string, env []string, args ...string) (stdout, stderr string, rc int) {
	cmd := exec.Command(bin, args...)
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var outB, errB bytes.Buffer
	cmd.Stdout = &outB
	cmd.Stderr = &errB
	if env != nil {
		cmd.Env = env
	}
	err := cmd.Run()
	rc = 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			rc = -1
		}
	}
	return outB.String(), errB.String(), rc
}

func TestSlimCLIContract(t *testing.T) {
	tags := ""
	if slimLibMask == vm.LibBase {
		tags = "moelualibbase"
	}
	bin := buildSlim(t, tags)

	// -i must be explicitly rejected.
	if _, errStr, rc := runSlim(bin, "", nil, "-i"); rc != 1 || !strings.Contains(errStr, "not supported") {
		t.Fatalf("-i expected rc=1 + rejection message, got rc=%d stderr=%q", rc, errStr)
	}

	// -e execution.
	if out, errStr, rc := runSlim(bin, "", nil, "-e", "print(6*7)"); rc != 0 || strings.TrimSpace(out) != "42" {
		t.Fatalf("-e got rc=%d out=%q err=%q", rc, out, errStr)
	}

	// -v banner.
	if out, _, rc := runSlim(bin, "", nil, "-v"); rc != 0 || !strings.Contains(out, slimLibName) {
		t.Fatalf("-v got rc=%d out=%q", rc, out)
	}

	// Piped stdin.
	if out, errStr, rc := runSlim(bin, "print('piped', 1+2)", nil); rc != 0 || strings.TrimSpace(out) != "piped\t3" {
		t.Fatalf("stdin got rc=%d out=%q err=%q", rc, out, errStr)
	}

	// Script + arg table + --.
	script := filepath.Join(t.TempDir(), "s.lua")
	if err := os.WriteFile(script, []byte("local a,b = ...; print(a,b,arg[1],arg[2])"), 0o600); err != nil {
		t.Fatal(err)
	}
	if out, errStr, rc := runSlim(bin, "", nil, "--", script, "foo", "bar"); rc != 0 || strings.TrimSpace(out) != "foo\tbar\tfoo\tbar" {
		t.Fatalf("script+arg got rc=%d out=%q err=%q", rc, out, errStr)
	}

	// LUA_INIT honored normally and ignored with -E.
	env := append(os.Environ(), "LUA_INIT=print('INIT_RAN')")
	if out, _, rc := runSlim(bin, "", env, "-e", "print('MAIN')"); rc != 0 || !strings.Contains(out, "INIT_RAN") {
		t.Fatalf("LUA_INIT got rc=%d out=%q", rc, out)
	}
	if out, _, rc := runSlim(bin, "", env, "-E", "-e", "print('MAIN')"); rc != 0 || strings.Contains(out, "INIT_RAN") {
		t.Fatalf("-E should ignore LUA_INIT, got rc=%d out=%q", rc, out)
	}

	// -W enables warnings.
	if _, errStr, rc := runSlim(bin, "", nil, "-W", "-e", "warn('hello_warn')"); rc != 0 || !strings.Contains(errStr, "hello_warn") {
		t.Fatalf("-W got rc=%d err=%q", rc, errStr)
	}

	// Syntax and runtime errors exit 1.
	if _, errStr, rc := runSlim(bin, "", nil, "-e", "local ="); rc != 1 || errStr == "" {
		t.Fatalf("syntax error got rc=%d err=%q", rc, errStr)
	}
	if _, errStr, rc := runSlim(bin, "", nil, "-e", "error('boom')"); rc != 1 || !strings.Contains(errStr, "boom") {
		t.Fatalf("runtime error got rc=%d err=%q", rc, errStr)
	}

	// LibMask check.
	if slimLibMask == vm.LibAll {
		if out, errStr, rc := runSlim(bin, "", nil, "-e", "print(math.floor(3.9))"); rc != 0 || strings.TrimSpace(out) != "3" {
			t.Fatalf("LibAll math check got rc=%d out=%q err=%q", rc, out, errStr)
		}
	} else {
		if out, errStr, rc := runSlim(bin, "", nil, "-e", "print(type(math))"); rc != 0 || strings.TrimSpace(out) != "nil" {
			t.Fatalf("LibBase math check got rc=%d out=%q err=%q", rc, out, errStr)
		}
	}
}
