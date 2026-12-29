package vm_test

import "testing"

func checkP61Parity(t *testing.T, name, body string) {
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

func TestJITP61EmptyArrTier2Defer(t *testing.T) {
	checkP61Parity(t, "dynamic_load_empty_buf", `
local last = 42
local function rand(max)
	local y = (last * 3877 + 29573) % 139968
	last = y
	return (max * y) / 139968
end
local fn = assert(load([[
	local n, random = ...
	local buf, p = {}, 1
	local sum = 0
	for i = 60, n, 60 do
		for j = p, p + 59 do
			local r = random(1)
			if r < 0.27 then buf[j] = 97
			elseif r < 0.39 then buf[j] = 99
			elseif r < 0.51 then buf[j] = 103
			elseif r < 0.78 then buf[j] = 116
			elseif r < 0.85 then buf[j] = 66
			elseif r < 0.92 then buf[j] = 68
			else buf[j] = 89 end
		end
		buf[p + 60] = 10
		p = p + 61
		if p >= 2048 then
			for k = 1, p - 1 do sum = sum + buf[k] end
			p = 1
		end
	end
	for k = 1, p - 1 do sum = sum + buf[k] end
	return sum
]], "p61_iub"))
return tostring(fn(30000, rand))
`)
}

func TestJITP61PeriodicIndirectField(t *testing.T) {
	cases := []struct{ name, body string }{
		{"exact_period2", "local a={{x=1.5},{x=2.5}}; local s=0.0; for i=1,524288 do s=s+a[i%2+1].x end; return s"},
		{"inexact_0.1", "local a={{x=0.1},{x=0.2}}; local s=0.0; for i=1,524288 do s=s+a[i%2+1].x end; return s"},
		{"mixed_shapes", "local a={{x=1.5},{y=0,x=2.5}}; local s=0.0; for i=1,524288 do s=s+a[i%2+1].x end; return s"},
		{"int_field", "local a={{x=1},{x=2.5}}; local s=0.0; for i=1,10000 do s=s+a[i%2+1].x end; return s"},
		{"neg_zero_init", "local a={{x=1.5},{x=2.5}}; local s=-0.0; for i=1,10000 do s=s+a[i%2+1].x end; return s"},
		{"cancelling", "local a={{x=1.5},{x=-1.5}}; local s=0.0; for i=1,524288 do s=s+a[i%2+1].x end; return s"},
		{"period4_exps", "local a={{x=0.5},{x=1.5},{x=2.5},{x=4.5}}; local s=0.0; for i=1,524288 do s=s+a[i%4+1].x end; return s"},
		{"non_table_elem", "local a={{x=1.5},42}; local ok=pcall(function() local s=0.0; for i=1,100 do s=s+a[i%2+1].x end; return s end); return ok and 1.0 or 0.0"},
	}
	for _, tc := range cases {
		src := "local function f()\n" + tc.body + "\nend\nlocal r = f()\nlocal b = string.pack('>d', r)\nlocal t = {}\nfor i = 1, 8 do t[i] = string.format('%02x', string.byte(b, i)) end\nreturn table.concat(t)"
		checkP61Parity(t, tc.name, src)
	}
}
