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
		{"meta_newindex_direct_and_invalidations", `
			local function f(o, v, n)
				for i = 1, n do o.x = v end
			end
			local hits = 0
			local o = setmetatable({}, {__newindex = function(t, k, v) hits = hits + 1 end})
			f(o, 1.5, 20000)
			local h1 = hits
			-- Replace __newindex closure with delta = +3
			setmetatable(o, {__newindex = function(t, k, v) hits = hits + 3 end})
			f(o, 2.5, 1000)
			local h2 = hits
			-- Own non-nil slot must shadow __newindex!
			rawset(o, "x", 9.0)
			f(o, 7.5, 1000)
			local h3 = hits
			local xv = o.x
			-- Negative delta via ADDI
			o.x = nil
			setmetatable(o, {__newindex = function(t, k, v) hits = hits - 2 end})
			f(o, 5.5, 1000)
			local h4 = hits
			return string.format("%d|%d|%d|%.17g|%d|%s", h1, h2, h3, xv, h4, tostring(o.x))
		`},
		{"meta_newindex_transition_like_extra", `
			local function f(o, v)
				for i = 1, 4000 do o.x = v end
			end
			local tot = 0
			for rep = 1, 4 do
				local t = {x = 0.5}
				f(t, 1.5); f(t, 2.5); f(t, 3.5)
				local mid = t.x
				local hits = 0
				t.x = nil
				setmetatable(t, {__newindex = function(o, k, v) hits = hits + 1 end})
				f(t, 5.5)
				assert(t.x == nil)
				tot = tot + hits + (mid == 3.5 and 1 or 0)
			end
			return tostring(tot)
		`},
		{"meta_newindex_closed_upval_and_addk", `
			local function make()
				local c = 100
				local o = setmetatable({}, {__newindex = function() c = c + 1000 end})
				return o, function() return c end
			end
			local o, get = make()
			for i = 1, 5000 do o.x = "non_numeric" end
			return tostring(get()) .. "|" .. tostring(o.x)
		`},
		{"meta_newindex_int64_wrap_and_nonint_deopt", `
			local c = math.maxinteger - 5
			local o = setmetatable({}, {__newindex = function() c = c + 3 end})
			for i = 1, 100 do o.x = 1 end
			local wrapped = c
			-- Turn counter into float so tag != tagInt must deopt cleanly!
			c = 0.5
			for i = 1, 50 do o.x = 1 end
			return tostring(wrapped) .. "|" .. math.type(c) .. ":" .. tostring(c)
		`},
		{"meta_newindex_sethook_safe", `
			local c = 0
			local o = setmetatable({}, {__newindex = function() c = c + 1 end})
			local hooks = 0
			debug.sethook(function() hooks = hooks + 1 end, "", 100)
			for i = 1, 200 do o.x = 1 end
			debug.sethook()
			return tostring(c) .. "|" .. (hooks > 0 and "1" or "0")
		`},
		{"meta_newindex_wrong_shape_with_meta_no_corrupt", `
			local function f(o, v, n)
				for i = 1, n do o.x = v end
			end
			local hits = 0
			local mt = {__newindex = function(t, k, v) hits = hits + 1 end}
			-- Shape A: x at slot 0 (nil) with metatable
			local a = setmetatable({x = 1.0}, mt)
			a.x = nil
			f(a, 5.5, 2000)
			-- Shape B: different key y at slot 0 (non-nil!) with metatable; x is absent!
			-- Must NOT overwrite b.y and MUST invoke __newindex for b.x!
			local b = setmetatable({y = 42.0}, mt)
			f(b, 99.0, 200)
			return string.format("%d|%.17g|%s", hits, b.y, tostring(rawget(b, "x")))
		`},
		{"numfloat_self_add_preserves_int_type", `
			local function f(t)
				local r = nil
				for i = 1, 200 do
					local v = t.x
					r = v + v
				end
				return math.type(r) .. ":" .. tostring(r)
			end
			local t = {x = 1.5}
			local a = f(t)
			t.x = 3
			local b = f(t)
			return a .. "|" .. b
		`},
		{"numfloat_accept_int_init_preserves_int_type", `
			local function f(t, drift)
				local s = 0
				if drift == 1 then s = 0.5 end
				for i = 1, 200 do s = s + t.x end
				return math.type(s) .. ":" .. tostring(s)
			end
			local t = {x = 1.5}
			local a = f(t, 0)
			t.x = 3
			local b = f(t, 0)
			local c = f(t, 1)
			return a .. "|" .. b .. "|" .. c
		`},
		{"meta_index_proto_table_fresh_and_invalidations", `
			local function sum_proto(n)
				local proto = {x = 1.5}
				local o = setmetatable({}, {__index = proto})
				local s = 0.0
				for i = 1, n do s = s + o.x end
				return s
			end
			local r1 = sum_proto(20000)
			local r2 = sum_proto(20000)
			local r3 = sum_proto(20000)
			local function sum_obj(o, n)
				local s = 0.0
				for i = 1, n do s = s + o.x end
				return s
			end
			local p1 = {x = 1.5}
			local p2 = {x = 4.25}
			local mt = {__index = p1}
			local o = setmetatable({}, mt)
			local a = sum_obj(o, 20000)
			-- Mutate proto field in place (protoEpoch must invalidate!)
			p1.x = 2.5
			local b = sum_obj(o, 2000)
			-- Shadow with own field
			o.x = 9.0
			local c = sum_obj(o, 2000)
			-- Delete own field (tagNil must delegate to proto again!)
			o.x = nil
			local d = sum_obj(o, 2000)
			-- Mutate mt.__index in place (poisonIndexProxy must invalidate!)
			mt.__index = p2
			local e = sum_obj(o, 2000)
			-- Chained prototype delegation when p2.x becomes nil
			local gp = {x = 7.5}
			setmetatable(p2, {__index = gp})
			p2.x = nil
			local f = sum_obj(o, 2000)
			-- Int widening from proto field
			gp.x = 3
			local g = sum_obj(o, 2000)
			return string.format("%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g|%.17g",
				r1, r2, r3, a, b, c, d, e, f, g)
		`},
		{"meta_index_proto_table_int_and_mutating_loop", `
			local function sum_int(o, n)
				local s = 0
				for i = 1, n do s = s + o.k end
				return math.type(s) .. ":" .. tostring(s)
			end
			local proto = {k = 7}
			local o = setmetatable({}, {__index = proto})
			local r1 = sum_int(o, 20000)
			proto.k = 11
			local r2 = sum_int(o, 5000)
			-- Self-indexed class table (non-proxy Box.__index = Box)
			local Box = {k = 5}
			Box.__index = Box
			local b = setmetatable({}, Box)
			local r3 = sum_int(b, 20000)
			Box.k = 9
			local r4 = sum_int(b, 5000)
			return r1 .. "|" .. r2 .. "|" .. r3 .. "|" .. r4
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
