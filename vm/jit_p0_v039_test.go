package vm_test

import "testing"

func checkP0Parity(t *testing.T, name, body string) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		off, err := runLuaProgram(t, body, false)
		if err != nil {
			t.Fatalf("off failed: %v", err)
		}
		on, err := runLuaProgram(t, body, true)
		if err != nil {
			t.Fatalf("on failed: %v", err)
		}
		if off != on {
			t.Fatalf("%s mismatch: off=%q on=%q", name, off, on)
		}
	})
}

func TestJITP0PCallErrorNormalization(t *testing.T) {
	cases := []struct{ name, body, want string }{
		{
			"no_arg_two_ret",
			`local a, b
for i = 1, 5000 do a, b = pcall(error) end
return tostring(a).."/"..type(b).."/"..tostring(b)`,
			"false/string/<no error object>",
		},
		{
			"explicit_nil_two_ret",
			`local a, b
for i = 1, 5000 do a, b = pcall(error, nil) end
return tostring(a).."/"..type(b).."/"..tostring(b)`,
			"false/string/<no error object>",
		},
		{
			"string_msg",
			`local a, b
for i = 1, 5000 do a, b = pcall(error, "boom") end
return tostring(a).."/"..type(b).."/"..tostring(string.sub(b, -4))`,
			"false/string/boom",
		},
		{
			"int_msg",
			`local a, b
for i = 1, 5000 do a, b = pcall(error, 42) end
return tostring(a).."/"..type(b).."/"..tostring(b)`,
			"false/number/42",
		},
		{
			"false_msg",
			`local a, b
for i = 1, 5000 do a, b = pcall(error, false) end
return tostring(a).."/"..type(b).."/"..tostring(b)`,
			"false/boolean/false",
		},
		{
			"table_msg",
			`local tbl = {k = 7}
local a, b
for i = 1, 5000 do a, b = pcall(error, tbl) end
return tostring(a).."/"..type(b).."/"..tostring(b == tbl)`,
			"false/table/true",
		},
		{
			"discard_and_one_ret",
			`local cnt = 0
for i = 1, 5000 do
	pcall(error)
	pcall(error, nil)
	local ok = pcall(error)
	if not ok then cnt = cnt + 1 end
end
return tostring(cnt)`,
			"5000",
		},
		{
			"three_ret",
			`local ok_all = true
for i = 1, 5000 do
	local a, b, c = pcall(error)
	local d, e, f = pcall(error, nil)
	if a ~= false or b ~= "<no error object>" or c ~= nil then ok_all = false end
	if d ~= false or e ~= "<no error object>" or f ~= nil then ok_all = false end
end
return tostring(ok_all)`,
			"true",
		},
		{
			"open_multi_ret",
			`local ok_all = true
for i = 1, 5000 do
	local t1 = {pcall(error)}
	local t2 = {pcall(error, nil)}
	if #t1 ~= 2 or t1[1] ~= false or t1[2] ~= "<no error object>" then ok_all = false end
	if #t2 ~= 2 or t2[1] ~= false or t2[2] ~= "<no error object>" then ok_all = false end
end
return tostring(ok_all)`,
			"true",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, err := runLuaProgram(t, tc.body, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, tc.body, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
			}
			if off != on {
				t.Fatalf("%s mismatch: off=%q on=%q", tc.name, off, on)
			}
			if tc.want != "" && on != tc.want {
				t.Fatalf("%s wrong value: got=%q want=%q", tc.name, on, tc.want)
			}
		})
	}
}

func TestJITP0ResolvedNativeHints(t *testing.T) {
	cases := []struct{ name, body string }{
		{
			"alias_mid",
			`local mid = math.floor; local s = 0.0; for i = 1, 20003 do s = s + mid(i / 3.0) end; return string.format("%.1f", s)`,
		},
		{
			"alias_floor",
			`local floor = math.floor; local s = 0.0; for i = 1, 20003 do s = s + floor(i / 3.0) end; return string.format("%.1f", s)`,
		},
		{
			"alias_roundDown",
			`local roundDown = math.floor; local s = 0.0; for i = 1, 20003 do s = s + roundDown(i / 3.0) end; return string.format("%.1f", s)`,
		},
		{
			"stripped_debug_roundDown",
			`local function mk()
	local roundDown = math.floor
	local s = 0.0
	for i = 1, 20003 do s = s + roundDown(i / 3.0) end
	return string.format("%.1f", s)
end
local f = assert(load(string.dump(mk, true)))
return f()`,
		},
		{
			"same_name_non_builtin",
			`local floor = function(x) return x + 1.5 end
local s = 0.0
for i = 1, 5000 do s = s + floor(i * 0.5) end
return string.format("%.1f", s)`,
		},
		{
			"runtime_replace_after_warmup",
			`local f = math.floor
local s = 0.0
for i = 1, 2000 do
	s = s + f(i / 3.0)
	if i == 1000 then f = function(x) return -x end end
end
return string.format("%.6f", s)`,
		},
	}
	for _, tc := range cases {
		checkP0Parity(t, tc.name, tc.body)
	}
}

func TestJITP0MixedLoopsTier2Upgrade(t *testing.T) {
	checkP0Parity(t, "newtable_then_getfield_loop", `
local function work(n)
	local s = 0.0
	for i = 1, n // 16 do
		local t = {x = 1.5}
		s = s + t.x
	end
	local o = {x = 2.5}
	for i = 1, n do
		s = s + o.x
	end
	return s
end
return string.format("%.1f", work(262144))
`)
}
