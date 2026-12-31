//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestJITDynamicAndPolySelfParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "moving_box_repeated_fresh_classes",
			src: `
local function run()
  local Box = {}
  Box.__index = Box
  function Box:step(v)
    self.x = (self.x + v) % 1031
    return self.x
  end
  local a = {}
  for k = 1, 64 do
    a[k] = setmetatable({x = k}, Box)
  end
  local s = 0
  for i = 1, 4000 do
    s = s + a[(i % 64) + 1]:step(i % 7)
  end
  return s
end
local out = {}
for r = 1, 6 do
  out[r] = tostring(run())
  if r % 2 == 0 then collectgarbage("collect") end
end
return table.concat(out, ",")
`,
		},
		{
			name: "poly_self_2way_repeated_fresh_classes",
			src: `
local function run()
  local m1, m2 = {}, {}
  function m1:apply(v) return (v + self.a) % 7919 end
  function m2:apply(v) return (v * self.b + 1) % 7919 end
  local entries = {}
  for k = 1, 64 do
    local m = (k % 3 == 1) and m1 or m2
    entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
  end
  local v = 0
  for i = 1, 4000 do
    v = entries[(i % 64) + 1]:apply(v)
  end
  return v
end
local out = {}
for r = 1, 6 do
  out[r] = tostring(run())
  if r % 2 == 0 then collectgarbage("collect") end
end
return table.concat(out, ",")
`,
		},
		{
			name: "poly_self_method_replacement_invalidates",
			src: `
local m1, m2 = {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
local entries = {}
for k = 1, 32 do
  local m = (k % 2 == 1) and m1 or m2
  entries[k] = setmetatable({a = k, b = k + 2}, {__index = m})
end
local function work(n)
  local v = 0
  for i = 1, n do
    v = entries[(i % 32) + 1]:apply(v)
  end
  return v
end
local r1 = work(2000)
function m1:apply(v) return (v + self.a * 3 + 5) % 7919 end
local r2 = work(2000)
return tostring(r1) .. ":" .. tostring(r2)
`,
		},
		{
			name: "poly_self_field_layout_reorder",
			src: `
local function run(flip)
  local m1, m2 = {}, {}
  function m1:apply(v) return (v + self.a) % 7919 end
  function m2:apply(v) return (v * self.b + 1) % 7919 end
  local entries = {}
  for k = 1, 32 do
    local m = (k % 2 == 1) and m1 or m2
    local o = flip and {b = k + 1, a = k} or {a = k, b = k + 1}
    entries[k] = setmetatable(o, {__index = m})
  end
  local v = 0
  for i = 1, 2000 do
    v = entries[(i % 32) + 1]:apply(v)
  end
  return v
end
return tostring(run(false)) .. ":" .. tostring(run(true)) .. ":" .. tostring(run(false))
`,
		},
		{
			name: "poly_self_3way_megamorphic_fallback",
			src: `
local m1, m2, m3 = {}, {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
function m3:apply(v) return (v + self.a * 2 + self.b) % 7919 end
local entries = {}
for k = 1, 30 do
  local m = (k % 3 == 1) and m1 or ((k % 3 == 2) and m2 or m3)
  entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
end
local function work(n, third)
  local v = 0
  for i = 1, n do
    local idx = third and ((i % 30) + 1) or (((i % 20) * 3) % 30 + 1)
    if not third and idx % 3 == 0 then idx = idx - 1 end
    v = entries[idx]:apply(v)
  end
  return v
end
local r1 = work(2000, false)
local r2 = work(2000, true)
return tostring(r1) .. ":" .. tostring(r2)
`,
		},
		{
			name: "mutating_self_nil_newindex_deopt",
			src: `
local niHits = 0
local Box = {}
Box.__index = Box
Box.__newindex = function(t, k, v)
  niHits = niHits + 1
  rawset(t, k, v)
end
function Box:step(v)
  self.x = (self.x + v) % 1031
  return self.x
end
local a = {}
for k = 1, 16 do
  a[k] = setmetatable({x = k}, Box)
end
local function work(n)
  local s = 0
  for i = 1, n do
    s = s + a[(i % 16) + 1]:step(3)
  end
  return s
end
local r1 = work(2000)
a[5].x = nil
a[5].x = 50
local r2 = work(2000)
return tostring(r1) .. ":" .. tostring(r2) .. ":" .. tostring(niHits)
`,
		},
	}

	luaBin := `D:\moeluajitlab\work35\lua55.exe`
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVM := func(jit bool) string {
				s := NewTestState()
				s.SetJITEnabled(jit)
				defer s.Close()
				p, err := compiler.Compile("@"+tc.name, tc.src)
				if err != nil {
					t.Fatalf("Compile: %v", err)
				}
				cl, err := s.Load(p)
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v): %v", jit, err)
				}
				if len(res) != 1 {
					t.Fatalf("expected 1 result, got %d", len(res))
				}
				return s.FormatValue(res[0])
			}
			gotOff := runVM(false)
			gotJIT := runVM(true)
			if gotJIT != gotOff {
				t.Fatalf("JIT mismatch: jit=%q interp=%q", gotJIT, gotOff)
			}
			if out, err := exec.Command(luaBin, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput(); err == nil {
				want := strings.TrimSpace(string(out))
				if gotJIT != want {
					t.Fatalf("PUC Lua mismatch: jit=%q puc=%q", gotJIT, want)
				}
			}
		})
	}
}
