//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func runLeafInlineLua(t *testing.T, jitOn bool, src string) string {
	t.Helper()
	s := NewTestState()
	defer s.Close()
	s.SetJITEnabled(jitOn)
	p, err := compiler.Compile("=leaf_inline", src)
	if err != nil {
		t.Fatalf("compile error: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("load error: %v", err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil {
		t.Fatalf("runtime error (jit=%v): %v", jitOn, err)
	}
	if len(res) == 0 {
		return ""
	}
	return s.FormatValue(res[0])
}

func TestLeafInlineSelfFieldBoolCmpSetParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "bool_dag_and_truthiness",
			src: `
local T = {}
T.__index = T
function T:hold_or_wait()
	return self.h or (not self.p and self.w)
end
function T:wait_pkt()
	return self.p and self.w and not self.h
end
function T:inv()
	return not self.h
end
local o = setmetatable({ h = false, w = false, p = false }, T)
local out = {}
local vals = { false, true, nil, 0, "" }
for i = 1, 4000 do
	o.h = vals[(i % 5) + 1]
	o.w = vals[((i * 2) % 5) + 1]
	o.p = vals[((i * 3) % 5) + 1]
	local a = o:hold_or_wait()
	local b = o:wait_pkt()
	local c = o:inv()
	if i > 3800 then
		out[#out + 1] = tostring(a) .. ":" .. tostring(b) .. ":" .. tostring(c)
	end
end
-- Shape drift fallback
local o2 = setmetatable({ p = true, z = 1, h = false, w = true }, T)
out[#out + 1] = tostring(o2:hold_or_wait()) .. ":" .. tostring(o2:wait_pkt())
return table.concat(out, ",")
`,
		},
		{
			name: "bool_dag_metatable_index_on_nil",
			src: `
local hits = 0
local Proto = {}
function Proto:check()
	return self.a or self.b
end
local MT = {
	__index = function(t, k)
		if Proto[k] ~= nil then return Proto[k] end
		hits = hits + 1
		return k == "b"
	end
}
local o = setmetatable({ a = false, b = false }, MT)
local out = {}
for i = 1, 4000 do
	if i == 3900 then o.a = nil end
	local r = o:check()
	if i > 3800 then out[#out + 1] = tostring(r) end
end
return hits .. ":" .. table.concat(out, ",")
`,
		},
		{
			name: "self_field_cmp",
			src: `
local V = {}
V.__index = V
function V:is_empty() return self.last == self.first end
function V:lt() return self.first < self.last end
function V:le() return self.first <= self.last end
local v = setmetatable({ first = 1, last = 1 }, V)
local n = 0
for i = 1, 4000 do
	v.first = i % 5
	v.last = (i * 2) % 5
	if v:is_empty() then n = n + 1 end
	if v:lt() then n = n + 2 end
	if v:le() then n = n + 4 end
end
-- Non-int fallback
v.first = 1.5
v.last = 2.0
return n .. ":" .. tostring(v:is_empty()) .. ":" .. tostring(v:lt()) .. ":" .. tostring(v:le())
`,
		},
		{
			name: "self_field_set_const_and_return_self",
			src: `
local S = {}
S.__index = S
function S:pending()
	self.p = true
	self.w = false
	self.h = false
	return self
end
function S:waiting()
	self.p = false
	self.w = true
	self.h = false
	return self
end
function S:set_pair(x, y)
	self.x = x
	self.y = y
end
local o = setmetatable({ p = false, w = false, h = false, x = 0, y = 0 }, S)
local sum = 0
for i = 1, 4000 do
	if i % 4 == 0 then
		o:pending()
	else
		local r = (i % 2 == 0) and o:pending() or o:waiting()
		if r ~= o then error("return self mismatch") end
	end
	if i % 5 == 0 then
		local v = o:set_pair(i, i + 1)
		if v ~= nil then error("void setter mismatch") end
	else
		o:set_pair(i, (i % 3 == 0) and { v = i } or i * 2)
	end
	if o.p then sum = sum + 1 end
	if o.w then sum = sum + 2 end
	if type(o.y) == "table" then sum = sum + o.y.v else sum = sum + o.y end
	if i % 200 == 0 then collectgarbage("step", 5) end
end
return sum
`,
		},
		{
			name: "self_field_set_same_slot_after_nil",
			src: `
local T = {}
local hits = 0
T.__index = T
T.__newindex = function(t, k, v)
    hits = hits + 1
    rawset(t, k, v + 1)
end
function T:set(x, y)
    self.a = x
    self.a = y
end
local t = setmetatable({ a = 1 }, T)
for i = 1, 80000 do
    local x = i
    if i > 70000 then x = nil end
    t:set(x, i)
end
return hits .. ":" .. t.a
`,
		},
		{
			name: "self_field_set_newindex_on_nil_and_isproto",
			src: `
local ni = 0
local Proto = {}
function Proto:assign(v)
	self.a = v
end
local MT = {
	__index = Proto,
	__newindex = function(t, k, v)
		ni = ni + 1
		rawset(t, k, v)
	end
}
local o = setmetatable({ a = 1 }, MT)
for i = 1, 4000 do
	if i == 3900 then rawset(o, "a", nil) end
	o:assign(i)
end
-- Mutating a prototype table via self:assign must still bump protoEpoch
local child = setmetatable({}, { __index = Proto })
Proto.a = 10
local before = child.a
Proto:assign(99)
local after = child.a
return ni .. ":" .. tostring(o.a) .. ":" .. tostring(before) .. ":" .. tostring(after)
`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			interp := runLeafInlineLua(t, false, tc.src)
			jit := runLeafInlineLua(t, true, tc.src)
			if interp != jit {
				t.Fatalf("JIT mismatch:\ninterp=%s\njit   =%s", interp, jit)
			}
		})
	}
}

func TestLeafSetterMixedArgumentBarrier(t *testing.T) {
	for _, jit := range []bool{false, true} {
		s := NewTestState()
		s.SetJITEnabled(jit)
		p, err := compiler.Compile("=setter", `
local T = {}
T.__index = T
function T:set(x, y)
    self.a = x
    self.b = y
end
local t = setmetatable({ a = 1, b = 1 }, T)
collectgarbage("generational")
collectgarbage("collect")
collectgarbage("stop")
for i = 1, 80000 do
    local y = i
    if i == 80000 then y = { v = i } end
    t:set(i, y)
end
return t, t.b
`)
		if err != nil {
			t.Fatal(err)
		}
		cl, err := s.Load(p)
		if err != nil {
			t.Fatal(err)
		}
		r, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatal(err)
		}
		a, b := s.asTable(r[0]), s.asTable(r[1])
		if !a.hdr.IsOld() || !b.hdr.IsWhite() {
			t.Fatal("expected old receiver and new white child")
		}
		if a.hdr.IsBlack() {
			t.Errorf("missed write barrier with jit=%v", jit)
		}
		s.Close()
	}
}
