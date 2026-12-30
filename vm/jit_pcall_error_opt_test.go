//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITPCallErrorTier2PUCParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"discarded_local_and_types", `
			local pcall, error = pcall, error
			for _ = 1, 2000 do pcall(error, "x") end
			for _ = 1, 2000 do pcall(error) end
			for _ = 1, 2000 do pcall(error, nil) end
			for _ = 1, 2000 do pcall(error, 42) end
			for _ = 1, 2000 do pcall(error, {}) end
			return "ok"
		`},
		{"ok_only_c2", `
			local pcall, error = pcall, error
			local trues, falses = 0, 0
			for _ = 1, 2000 do
				local ok = pcall(error, "x")
				if ok then trues = trues + 1 else falses = falses + 1 end
			end
			for _ = 1, 2000 do
				local ok = pcall(error)
				if ok then trues = trues + 1 else falses = falses + 1 end
			end
			return trues .. "|" .. falses
		`},
		{"ok_and_err_c3_exact", `
			local pcall, error = pcall, error
			local function inner()
				local s1, e1, s2, e2, s3, e3, s4, e4, s5, e5, s6, e6
				local long = string.rep("a", 303)
				for _ = 1, 3000 do
					s1, e1 = pcall(error, "boom")
					s2, e2 = pcall(error)
					s3, e3 = pcall(error, nil)
					s4, e4 = pcall(error, 42)
					s5, e5 = pcall(error, "")
					s6, e6 = pcall(error, long)
				end
				return string.format("%s:%s|%s:%s|%s:%s|%s:%s|%s:%s|%s:%s",
					tostring(s1), tostring(e1),
					tostring(s2), tostring(e2),
					tostring(s3), tostring(e3),
					tostring(s4), tostring(e4),
					tostring(s5), tostring(e5),
					tostring(s6), tostring(e6 == long))
			end
			return inner()
		`},
		{"upvalue_and_global_pcall", `
			local p, e = pcall, error
			local function f()
				local n = 0
				for _ = 1, 2000 do
					local ok = p(e, "msg")
					if not ok then n = n + 1 end
				end
				for _ = 1, 2000 do pcall(e, "msg") end
				return n
			end
			return tostring(f())
		`},
		{"runtime_replaced_pcall_and_error", `
			local function run(p, e)
				local n = 0
				for _ = 1, 2000 do
					local ok = p(e, "msg")
					if not ok then n = n + 1 end
				end
				return n
			end
			local a = run(pcall, error)
			local b = run(pcall, function() return 1 end)
			local c = run(function() return true end, error)
			return a .. "|" .. b .. "|" .. c
		`},
		{"sethook_safe", `
			local pcall, error = pcall, error
			local hooks = 0
			debug.sethook(function() hooks = hooks + 1 end, "", 100)
			local n = 0
			for _ = 1, 200 do
				local ok = pcall(error, "x")
				if not ok then n = n + 1 end
			end
			debug.sethook()
			return n .. "|" .. (hooks > 0 and "1" or "0")
		`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, err := runLuaProgram(t, tc.src, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, tc.src, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
			}
			if off != on {
				t.Fatalf("JIT mismatch on %s:\n  off=%q\n  on =%q", tc.name, off, on)
			}
			if hasPUC {
				puc := runPUCLua(t, tc.src)
				if on != puc {
					t.Fatalf("PUC Lua 5.5.1 mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
				}
			}
		})
	}
}
