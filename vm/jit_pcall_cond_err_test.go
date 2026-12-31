//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITPCallCondErrLeafPUCParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"mod_cond_and_elseif_str", `
			local function parse(i)
				if i % 23 == 0 then error("bad", 0) end
				return i % 113
			end
			local s = 0
			for i = 1, 20000 do
				local ok, v = pcall(parse, i)
				if ok then
					s = s + v
				elseif v == "bad" then
					s = s - 1
				else
					s = s - 100
				end
			end
			return tostring(s)
		`},
		{"array_skip_negative", `
			local function parse(v)
				if v < 0 then error("skip", 0) end
				return v * 13 + 1
			end
			local a = {}
			for i = 1, 257 do a[i] = (i * 23) % 301 - 12 end
			local s = 0
			for j = 1, 20000 do
				local ok, r = pcall(parse, a[j % 257 + 1])
				if ok then s = s + r end
			end
			return tostring(s)
		`},
		{"error_nil_and_noarg_normalized", `
			local function f1(i)
				if i % 7 == 0 then error(nil, 0) end
				return i + 1
			end
			local function f2(i)
				if i % 5 == 0 then error() end
				return i * 2
			end
			local s, n1, n2 = 0, 0, 0
			for i = 1, 12000 do
				local ok, v = pcall(f1, i)
				if ok then s = s + v elseif v == "<no error object>" then n1 = n1 + 1 end
			end
			for i = 1, 12000 do
				local ok, v = pcall(f2, i)
				if ok then s = s + v elseif v == "<no error object>" then n2 = n2 + 1 end
			end
			return s .. "|" .. n1 .. "|" .. n2
		`},
		{"level_nonzero_and_omitted_preserve_prefix", `
			local function f1(i)
				if i % 11 == 0 then error("boom", 1) end
				return i + 3
			end
			local function f2(i)
				if i % 13 == 0 then error("kapow") end
				return i + 5
			end
			local s, p1, p2 = 0, 0, 0
			for i = 1, 10000 do
				local ok, v = pcall(f1, i)
				if ok then
					s = s + v
				elseif type(v) == "string" and v:find(": boom", 1, true) ~= nil then
					p1 = p1 + 1
				end
			end
			for i = 1, 10000 do
				local ok, v = pcall(f2, i)
				if ok then
					s = s + v
				elseif type(v) == "string" and v:find(": kapow", 1, true) ~= nil then
					p2 = p2 + 1
				end
			end
			return s .. "|" .. p1 .. "|" .. p2
		`},
		{"int_float_bool_error_objects_and_liveout", `
			local function fint(i)
				if i % 10 == 0 then error(42, 0) end
				return i * 3
			end
			local function fflt(x)
				if x < 0.0 then error(-1.5, 0) end
				return x * 0.5
			end
			local function fbool(i)
				if i % 4 == 0 then error(false, 0) end
				return i + 1
			end
			local s, lastV = 0, 0
			for i = 1, 12000 do
				local ok, v = pcall(fint, i)
				if ok then s = s + v elseif v == 42 then s = s - 7 end
				lastV = v
			end
			local sf = 0.0
			for i = 1, 12000 do
				local x = (i % 5 == 0) and -2.0 or 4.0
				local ok, v = pcall(fflt, x)
				if ok then sf = sf + v elseif v == -1.5 then sf = sf + 0.25 end
			end
			local sb, nf = 0, 0
			for i = 1, 12000 do
				local ok, v = pcall(fbool, i)
				if ok then sb = sb + v elseif v == false then nf = nf + 1 end
			end
			return s .. "|" .. lastV .. "|" .. sf .. "|" .. sb .. "|" .. nf
		`},
		{"result_counts_0_1_2_3", `
			local function f(i)
				if i % 9 == 0 then error("e", 0) end
				return i + 2
			end
			local c1, c2, c3, nilExtra = 0, 0, 0, 0
			for i = 1, 10000 do pcall(f, i) end
			for i = 1, 10000 do
				local ok = pcall(f, i)
				if ok then c1 = c1 + 1 end
			end
			for i = 1, 10000 do
				local ok, v = pcall(f, i)
				if not ok then
					if v == "e" then c2 = c2 + 1 end
				else
					c2 = c2 + v
				end
			end
			for i = 1, 10000 do
				local ok, v, extra = pcall(f, i)
				if ok then c3 = c3 + v end
				if extra == nil then nilExtra = nilExtra + 1 end
			end
			return c1 .. "|" .. c2 .. "|" .. c3 .. "|" .. nilExtra
		`},
		{"upvalue_error_open_and_closed_and_mutated", `
			local errOuter = error
			local function makeClosed()
				local e = errOuter
				return function(i)
					if i % 7 == 0 then e("closed", 0) end
					return i + 1
				end
			end
			local fClosed = makeClosed()
			local function runOpen()
				local e = error
				local function fOpen(i)
					if i % 7 == 0 then e("open", 0) end
					return i + 2
				end
				local s = 0
				for i = 1, 12000 do
					local ok, v = pcall(fOpen, i)
					if ok then s = s + v elseif v == "open" then s = s - 1 end
				end
				return s
			end
			local function runMutated()
				local e = error
				local function fMut(i)
					if i % 7 == 0 then e("mut", 0) end
					return i + 3
				end
				local s = 0
				for i = 1, 12000 do
					if i == 5000 then e = function() end end
					local ok, v = pcall(fMut, i)
					if ok then s = s + v else s = s - 1 end
				end
				return s
			end
			local sc = 0
			for i = 1, 12000 do
				local ok, v = pcall(fClosed, i)
				if ok then sc = sc + v elseif v == "closed" then sc = sc - 1 end
			end
			return sc .. "|" .. runOpen() .. "|" .. runMutated()
		`},
		{"runtime_replaced_global_error_and_pcall", `
			local function parse(i)
				if i % 10 == 0 then error("bad", 0) end
				return i + 1
			end
			local function run()
				local s = 0
				for i = 1, 12000 do
					local ok, v = pcall(parse, i)
					if ok then s = s + v elseif v == "bad" then s = s - 1 else s = s + 100 end
				end
				return s
			end
			local a = run()
			local origErr = _G.error
			_G.error = function(msg, lvl) origErr("custom", 0) end
			local b = run()
			_G.error = origErr
			local c = run()
			return a .. "|" .. b .. "|" .. c
		`},
		{"else_branch_and_nan_float_cond", `
			local function fElse(i)
				if i % 6 == 0 then error("e", 0) else return i * 2 end
			end
			local function fNaN1(x)
				if x < 0.0 then error("neg", 0) end
				return 1.0
			end
			local function fNaN2(x)
				if not (x < 0.0) then error("nonneg", 0) end
				return 2.0
			end
			local s = 0
			for i = 1, 10000 do
				local ok, v = pcall(fElse, i)
				if ok then s = s + v elseif v == "e" then s = s - 3 end
			end
			local nan = 0.0 / 0.0
			local n1, n2 = 0, 0
			for i = 1, 10000 do
				local x = (i % 4 == 0) and nan or ((i % 2 == 0) and -1.0 or 1.0)
				local ok1, v1 = pcall(fNaN1, x)
				if ok1 then n1 = n1 + v1 elseif v1 == "neg" then n1 = n1 - 1 end
				local ok2, v2 = pcall(fNaN2, x)
				if ok2 then n2 = n2 + v2 elseif v2 == "nonneg" then n2 = n2 - 1 end
			end
			return s .. "|" .. n1 .. "|" .. n2
		`},
		{"non_numeric_arg_deopts_and_catches", `
			local function parse(v)
				if v < 0 then error("neg", 0) end
				return v + 1
			end
			local s, errs = 0, 0
			for i = 1, 10000 do
				local arg = (i == 9500) and "oops" or (i - 5000)
				local ok, v = pcall(parse, arg)
				if ok then s = s + v elseif v == "neg" then s = s - 1 else errs = errs + 1 end
			end
			return s .. "|" .. errs
		`},
		{"debug_hook_preserved", `
			local function parse(i)
				if i % 17 == 0 then error("bad", 0) end
				return i + 1
			end
			local hooks = 0
			debug.sethook(function() hooks = hooks + 1 end, "", 200)
			local s = 0
			for i = 1, 2000 do
				local ok, v = pcall(parse, i)
				if ok then s = s + v elseif v == "bad" then s = s - 1 end
			end
			debug.sethook()
			return s .. "|" .. (hooks > 0 and "1" or "0")
		`},
		{"mixed_liveout_and_post_merge_read_safe", `
			local function parse(i)
				if i % 5 == 0 then error("bad", 0) end
				return i + 1
			end
			local lastOk, lastV
			local s = 0
			for i = 1, 10000 do
				lastOk, lastV = pcall(parse, i)
				if lastOk then s = s + lastV end
			end
			return s .. "|" .. tostring(lastOk) .. "|" .. tostring(lastV)
		`},
		{"audit_c1_table_lt_metamethod_and_c2_float_band_throw", `
			local ltHits = 0
			local mt = { __lt = function(a, b) ltHits = ltHits + 1; return a.v < b end }
			local obj = setmetatable({ v = 1 }, mt)
			local function fTable(x)
				if x < 5 then error("lt", 0) end
				return 1
			end
			for i = 1, 2000 do
				pcall(fTable, obj)
			end
			local function fBitFloat(x)
				if x < 0.0 then error("neg", 0) end
				return x & 1
			end
			local okTrue, okFalse = 0, 0
			for i = 1, 2000 do
				local ok = pcall(fBitFloat, 1.5)
				if ok then okTrue = okTrue + 1 else okFalse = okFalse + 1 end
			end
			return ltHits .. "|" .. okTrue .. "|" .. okFalse
		`},
		{"audit_loop_carried_v_dead_liveout", `
			local function parse(i)
				if i == 9500 then error("bad", 0) end
				return i + 1
			end
			local function run()
				local v = 0
				local s = 0
				for i = 1, 10000 do
					s = s + v
					local ok
					ok, v = pcall(parse, i)
					if ok then s = s + v end
				end
				return s
			end
			local ok, err = pcall(run)
			return tostring(ok) .. "|" .. tostring(type(err))
		`},
		{"audit_non_pcall_predecessor_merge_no_false_fold", `
			local function parse(i)
				if i % 3 == 0 then error("bad", 0) end
				return i + 1
			end
			local s, badHits = 0, 0
			for i = 1, 10000 do
				local ok, v
				if i % 2 == 0 then
					ok = false
					v = 0
				else
					ok, v = pcall(parse, i)
				end
				if ok then
					s = s + v
				elseif v == "bad" then
					badHits = badHits + 1
				end
			end
			return s .. "|" .. badHits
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
