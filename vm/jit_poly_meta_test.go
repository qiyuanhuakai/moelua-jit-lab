//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITPolyShapeAndNumFloatPUCParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"shape_drift_and_int_widen", `
			local function f(o)
				local s = 0.0
				for i = 1, 20000 do s = s + o.x end
				return s
			end
			local o = {x = 1.5}
			local s = f(o) + f(o) + f(o)
			o.y = 0
			s = s + f(o)
			o.x = 3
			s = s + f(o)
			o.a = 1; o.b = 2; o.c = 3; o.d = 4
			s = s + f(o)
			return string.format("%.17g", s)
		`},
		{"many_distinct_shapes", `
			local function f(o)
				local s = 0.0
				for i = 1, 5000 do s = s + o.x end
				return s
			end
			local objs = {
				{x = 1.5},
				{a = 0, x = 2.5},
				{a = 0, b = 0, x = 3},
				{a = 0, b = 0, c = 0, x = 4.5},
				{a = 0, b = 0, c = 0, d = 0, x = 5},
				{a = 0, b = 0, c = 0, d = 0, e = 0, x = 6.5},
			}
			local tot = 0.0
			for r = 1, 3 do
				for i = 1, #objs do tot = tot + f(objs[i]) end
			end
			return string.format("%.17g", tot)
		`},
		{"raw_copy_preserves_int_type", `
			local function copy(o)
				local v = nil
				for i = 1, 100 do v = o.x end
				return math.type(v) .. ":" .. tostring(v)
			end
			local o = {x = 1.5}
			local a = copy(o)
			o.x = 3
			local b = copy(o)
			return a .. "|" .. b
		`},
		{"wrong_tag_and_meta_fallback", `
			local function f(o)
				local s = 0.0
				for i = 1, 5000 do s = s + o.x end
				return s
			end
			local o = {x = 1.5}
			local s = f(o) + f(o) + f(o)
			o.x = nil
			setmetatable(o, {__index = function() return 4.5 end})
			s = s + f(o)
			local ok = pcall(f, false)
			return string.format("%.17g|%s", s, tostring(ok))
		`},
		{"meta_index_direct_and_invalidations", `
			local function f(o, n)
				local s = 0.0
				for i = 1, n do s = s + o.x end
				return s
			end
			local o = setmetatable({}, {__index = function() return 4.5 end})
			local r1 = f(o, 20000)
			-- Replace __index closure
			setmetatable(o, {__index = function() return 2.25 end})
			local r2 = f(o, 1000)
			-- Now assign own non-nil field (must shadow __index!)
			o.x = 7.0
			local r3 = f(o, 1000)
			-- Return to absent with integer-returning __index
			o.x = nil
			setmetatable(o, {__index = function() return 3 end})
			local r4 = f(o, 1000)
			return string.format("%.17g|%.17g|%.17g|%.17g", r1, r2, r3, r4)
		`},
		{"meta_index_sethook_safe", `
			local o = setmetatable({}, {__index = function() return 1.5 end})
			local hooks = 0
			debug.sethook(function() hooks = hooks + 1 end, "", 100)
			local s = 0.0
			for i = 1, 200 do s = s + o.x end
			debug.sethook()
			return string.format("%.17g|%d", s, hooks > 0 and 1 or 0)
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
