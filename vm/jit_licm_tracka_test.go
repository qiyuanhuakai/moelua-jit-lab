//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITTrackALICMAndAlgPUCParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"two_fields", `
			local o = {x = 1.5, y = 2.5}
			local s = 0.0
			for i = 1, 20000 do s = s + o.x * o.y end
			return string.format("%.17g", s)
		`},
		{"two_fields_arith_edges", `
			local o = {x = 0.1, y = 0.3, z = -2.0}
			local s = -0.0
			for i = 1, 5000 do s = s + ((o.x + o.y) / o.z) * o.x end
			local t = 0.0
			local u = {a = 1.0/0.0, b = 0.0}
			for i = 1, 100 do t = t + u.a * u.b end
			return string.format("%.17g|%s", s, (t ~= t) and "NaN" or tostring(t))
		`},
		{"methodB_and_override", `
			local o = {x = 1.5}
			function o:get() return self.x end
			local function run(n)
				local s = 0.0
				for i = 1, n do s = s + o:get() end
				return s
			end
			local a = run(10000)
			o.x = 2.5
			local b = run(10000)
			function o:get() return self.x * 2.0 end
			local c = run(100)
			return string.format("%.17g|%.17g|%.17g", a, b, c)
		`},
		{"sum_branch_float_even_odd_masks", `
			local o = {x = 1.5}
			local function f(lo, hi, st, c)
				local s = 0.0
				for i = lo, hi, st do
					if i % 2 == c then s = s + o.x end
				end
				return s
			end
			local s4 = 0.0
			for i = 1, 1003 do if (i + 1) % 4 == 2 then s4 = s4 + o.x end end
			local s8 = 0.0
			for i = 500, 1, -1 do if i % 8 == 3 then s8 = s8 + o.x end end
			local sne = 0.0
			for i = 1, 1001 do if i % 2 ~= 0 then sne = sne + o.x end end
			local sneg0 = -0.0
			for i = 1, 100 do if i % 2 == 0 then sneg0 = sneg0 + 0.0 end end
			local snondyad = 0.0
			for i = 1, 500 do if i % 2 == 0 then snondyad = snondyad + 0.1 end end
			return string.format("%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g",
				f(1, 1000, 1, 0), f(1, 1001, 1, 0), f(1, 1001, 1, 1),
				f(1001, 1, -1, 0), f(1, 1, 1, 0), s4, s8, sne, sneg0 + snondyad)
		`},
		{"sum_branch_int_wrap_and_masks", `
			local s1, s2, s3, s4 = 0, 0, 0, 0
			for i = 1, 10003 do if i % 2 == 0 then s1 = s1 + 7 end end
			for i = 1, 10005 do if i % 4 == 3 then s2 = s2 - 5 end end
			for i = 1000, -500, -1 do if i % 8 == 5 then s3 = s3 + 13 end end
			local k = (1 << 50) + 3
			for i = 1, 10000 do if (i & 3) == 1 then s4 = s4 + k end end
			return string.format("%d|%d|%d|%d", s1, s2, s3, s4)
		`},
		{"changing_receiver_even_odd_and_edges", `
			local function run(a, b, n, init)
				local s = init
				for i = 1, n do s = s + a.x; a, b = b, a end
				return s, a.x, b.x
			end
			local s1, a1, b1 = run({x=1.5}, {x=2.5}, 10000, 0.0)
			local s2, a2, b2 = run({x=1.5}, {x=2.5}, 10001, 0.0)
			local s3, a3, b3 = run({x=1.5}, {x=-1.5}, 10001, 0.0)
			local s4, a4, b4 = run({x=0.1}, {x=0.2}, 1001, 0.0)
			local s5, a5, b5 = run({x=1.5}, {x=2.5}, 100, -0.0)
			local s6, a6, b6 = run({x=1.5}, {y=0, x=2.5}, 1001, 0.0)
			local s7, a7, b7 = run({x=1.5}, {x=2.5}, 1, 0.0)
			local s8, a8, b8 = run({x=1.5}, {x=2.5}, 0, 0.0)
			local s9, a9, b9 = run({x=1.5}, {x="bad"}, 1, 0.0)
			return string.format("%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%s,%s",
				s1,a1,b1, s2,a2,b2, s3,a3,b3, s4,a4,b4, s5,a5,b5, s6,a6,b6, s7,a7,b7, s8,a8,b8, s9,tostring(a9),tostring(b9))
		`},
		{"newindex_idemp_and_deopt", `
			local function f(o, v, n)
				for i = 1, n do o.x = v end
			end
			local t = {x = 0.5}
			f(t, 1.5, 10000); f(t, 2.5, 10000); f(t, 3.5, 10000)
			local v1 = t.x
			f(t, 4.5, 0)
			local v2 = t.x
			f(t, 6.5, 1)
			local v3 = t.x
			local hits = 0
			t.x = nil
			setmetatable(t, {__newindex = function(o, k, v) hits = hits + 1 end})
			f(t, 5.5, 1234)
			local ok_nil = (t.x == nil)
			return string.format("%.17g|%.17g|%.17g|%d|%s", v1, v2, v3, hits, tostring(ok_nil))
		`},
		{"newindex_int_slot", `
			local function f(o, v, n)
				for i = 1, n do o.x = v end
			end
			local t = {x = 1}
			f(t, 7, 10000); f(t, 9, 10000)
			local v1 = t.x
			local hits = 0
			t.x = nil
			setmetatable(t, {__newindex = function(o, k, v) hits = hits + 1 end})
			f(t, 42, 777)
			return string.format("%d|%d|%s", v1, hits, tostring(t.x == nil))
		`},
		{"newindex_sethook_safe", `
			local t = {x = 0.5}
			local cnt = 0
			debug.sethook(function() cnt = cnt + 1 end, "", 100)
			for i = 1, 500 do t.x = 2.5 end
			debug.sethook()
			return string.format("%.17g|%d", t.x, cnt > 0 and 1 or 0)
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
