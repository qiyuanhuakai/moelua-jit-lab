package vm_test

import "testing"

func checkP60Parity(t *testing.T, name, body string) {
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

func TestJITP60PureAddFIdx(t *testing.T) {
	cases := []struct{ name, body string }{
		{"pos_524288", "local s=0.0; for i=1,524288 do s=s+(i+2) end; return s"},
		{"neg_step", "local s=0.0; for i=524288,1,-1 do s=s+(i+2) end; return s"},
		{"neg_zero", "local s=-0.0; for i=1,100 do s=s+(i+2) end; return s"},
		{"non_int_s", "local s=0.5; for i=1,1000 do s=s+(i+2) end; return s"},
		{"large_s", "local s=2.0^51; for i=1,1000 do s=s+(i+2) end; return s"},
		{"large_idx", "local s=0.0; for i=33554430,33554530 do s=s+i end; return s"},
		{"zero_c", "local s=0.0; for i=1,524288 do s=s+i end; return s"},
		{"neg_c", "local s=0.0; for i=1,524288 do s=s+(i-3) end; return s"},
	}
	for _, tc := range cases {
		src := "local function f()\n" + tc.body + "\nend\nlocal r = f()\nlocal b = string.pack('>d', r)\nlocal t = {}\nfor i = 1, 8 do t[i] = string.format('%02x', string.byte(b, i)) end\nreturn table.concat(t)"
		checkP60Parity(t, tc.name, src)
	}
}

func TestJITP60SlotAddFInv(t *testing.T) {
	cases := []struct{ name, body string }{
		{"update", "local o={x=1.5}; for i=1,524288 do o.x=o.x+0.5 end; return o.x"},
		{"alias_same", "local o={x=1.5}; local p=o; for i=1,524288 do p.x=o.x+0.5 end; return o.x"},
		{"alias_diff", "local o={x=1.5}; local p={x=2.5}; for i=1,1000 do p.x=o.x+0.5 end; return p.x"},
		{"inexact_0.1", "local o={x=0.0}; for i=1,524288 do o.x=o.x+0.1 end; return o.x"},
		{"int_slot", "local o={x=1}; for i=1,1000 do o.x=o.x+0.5 end; return o.x"},
		{"cancel_zero", "local o={x=1.5}; for i=1,3 do o.x=o.x+(-0.5) end; return o.x"},
		{"neg_zero", "local o={x=-0.0}; for i=1,100 do o.x=o.x+1.5 end; return o.x"},
		{"neg_step", "local o={x=1.5}; for i=524288,1,-1 do o.x=o.x+0.5 end; return o.x"},
	}
	for _, tc := range cases {
		src := "local function f()\n" + tc.body + "\nend\nlocal r = f()\nlocal b = string.pack('>d', r)\nlocal t = {}\nfor i = 1, 8 do t[i] = string.format('%02x', string.byte(b, i)) end\nreturn table.concat(t)"
		checkP60Parity(t, tc.name, src)
	}
}

func TestJITP60NestedSORAndDeopt(t *testing.T) {
	checkP60Parity(t, "sor_sizes_alias_short", `
local function sor_run(mat, m, n, cycles, omega)
	local om4, om1 = omega*0.25, 1.0-omega
	m = m - 1
	n = n - 1
	for i=1,cycles do
		for y=2,m do
			local v, vp, vn = mat[y], mat[y-1], mat[y+1]
			for x=2,n do
				v[x] = om4*((vp[x]+vn[x])+(v[x-1]+v[x+1])) + om1*v[x]
			end
		end
	end
end

local function make_mat(n)
	local mat = {}
	for y=1,n do
		local r = {}
		for x=1,n do r[x] = (y*0.25 + x*0.125) end
		mat[y] = r
	end
	return mat
end

local parts = {}
for _, n in ipairs({3, 4, 5, 6, 7, 15, 20, 40}) do
	local mat = make_mat(n)
	sor_run(mat, n, n, 20, 1.25)
	local b = string.pack(">d", mat[n-1][n-1])
	local hex = {}
	for i=1,8 do hex[i] = string.format("%02x", string.byte(b, i)) end
	parts[#parts+1] = table.concat(hex)
end

-- Aliased rows must deopt cleanly and match exact sequential scalar semantics.
local m2 = make_mat(8)
m2[4] = m2[3]
sor_run(m2, 8, 8, 25, 1.25)
do
	local b = string.pack(">d", m2[4][6])
	local hex = {}
	for i=1,8 do hex[i] = string.format("%02x", string.byte(b, i)) end
	parts[#parts+1] = table.concat(hex)
end

-- Short row must deopt cleanly without silently corrupting memory.
local m3 = make_mat(8)
m3[5] = { 1.0, 2.0, 3.0 }
local ok = pcall(sor_run, m3, 8, 8, 2, 1.25)
assert(not ok)
return table.concat(parts, ",")
`)
}

func TestJITP60FannkuchLiveOut(t *testing.T) {
	checkP60Parity(t, "while_liveout_safety", `
local function outer_loop(n)
	local acc = 0
	local last = 0
	for o = 1, n do
		local i = 0
		local tmp = 0
		while i < 5 do
			i = i + 1
			tmp = i * o
			if tmp > 100 then
				acc = acc + tmp
				break
			end
		end
		last = tmp
		acc = acc + last
	end
	return acc * 31 + last
end
return tostring(outer_loop(60))
`)
}

func TestJITP60BounceMultiBlockSelfInline(t *testing.T) {
	checkP60Parity(t, "bounce_multiblock_self_inline", `
local abs = math.abs
local Ball = {}
local mt = { __index = Ball }

function Ball.new(seed)
	local x = (seed * 73) % 500
	local y = (seed * 137) % 500
	local xv = ((seed * 31) % 300) - 150
	local yv = ((seed * 59) % 300) - 150
	return setmetatable({ x = x, y = y, x_vel = xv, y_vel = yv }, mt)
end

function Ball:bounce()
	local x_limit, y_limit = 500, 500
	local bounced = false
	self.x = self.x + self.x_vel
	self.y = self.y + self.y_vel
	if self.x > x_limit then
		self.x = x_limit
		self.x_vel = 0 - abs(self.x_vel)
		bounced = true
	end
	if self.x < 0 then
		self.x = 0
		self.x_vel = abs(self.x_vel)
		bounced = true
	end
	if self.y > y_limit then
		self.y = y_limit
		self.y_vel = 0 - abs(self.y_vel)
		bounced = true
	end
	if self.y < 0 then
		self.y = 0
		self.y_vel = abs(self.y_vel)
		bounced = true
	end
	return bounced
end

local balls = {}
for i = 1, 100 do
	balls[i] = Ball.new(i)
end
local bounces = 0
for _ = 1, 60 do
	for i = 1, #balls do
		local ball = balls[i]
		if ball:bounce() then
			bounces = bounces + 1
		end
	end
end
local acc = bounces
for i = 1, #balls do
	local b = balls[i]
	acc = acc * 31 + b.x * 7 + b.y * 13 + b.x_vel * 3 + b.y_vel
end
return tostring(acc)
`)
}
