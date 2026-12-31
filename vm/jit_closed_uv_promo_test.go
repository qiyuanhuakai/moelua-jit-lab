//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITTrack3ClosedUpvalPromoParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "counter_across_poll_and_visibility",
			src: `
local c = 0
local function bump(d)
  c = c + d
  return c
end
local function run(n)
  local s = 0
  for i = 1, n do
    s = s + bump(1)
  end
  return s
end
local a = run(20000)
local b = c
local d = run(500)
return string.format("%d,%d,%d,%d", a, b, d, c)`,
		},
		{
			name: "conditional_update_closed_upval",
			src: `
local c = 7
local function step(x)
  c = c + x
  return c
end
local function run(n)
  local s = 0
  for i = 1, n do
    if i % 3 == 0 then
      s = s + step(2)
    else
      s = s + i
    end
  end
  return s
end
return run(15000) .. "," .. c`,
		},
		{
			name: "cyclic_prng_mc_pattern",
			src: `
local Rm, Rj = {}, 1
for i = 1, 17 do Rm[i] = (i * 1309 + 13849) % 2147483647 end
local function rand()
  local j, m = Rj, Rm
  local h = j - 5
  if h < 1 then h = h + 17 end
  local k = m[h] - m[j]
  if k < 0 then k = k + 2147483647 end
  m[j] = k
  if j < 17 then Rj = j + 1 else Rj = 1 end
  return k * (1.0 / 2147483647.0)
end
local function mc(n)
  local under = 0
  local r = rand
  for _ = 1, n do
    local x = r()
    local y = r()
    if x * x + y * y <= 1.0 then under = under + 1 end
  end
  return under
end
return mc(20000) .. "," .. Rj`,
		},
		{
			name: "shared_upval_two_closures_no_alias_bug",
			src: `
local c = 10
local function inc()
  c = c + 1
  return c
end
local function dec()
  c = c - 3
  return c
end
local function run(n)
  local s = 0
  for _ = 1, n do
    s = s + inc() + dec()
  end
  return s
end
return run(12000) .. "," .. c`,
		},
		{
			name: "int64_wraparound_closed_upval",
			src: `
local c = 0x7ffffffffffffff0
local function bump()
  c = c + 7
  return c
end
local function run(n)
  local last = 0
  for _ = 1, n do
    last = bump()
  end
  return last
end
return run(12000) .. "," .. c`,
		},
		{
			name: "same_frame_open_upval_unaliased",
			src: `
local function run(n)
  local u = 0
  local function step()
    u = u + 1
    return 1.5
  end
  local s = 0.0
  for i = 1, n do
    s = s + step()
  end
  return string.format("%.17g,%d", s, u)
end
local r
for rep = 1, 5 do r = run(20000) end
return r`,
		},
		{
			name: "same_frame_open_upval_aliased_with_loop_local",
			src: `
local function run(n)
  local u = 1
  local function step()
    u = u + 2
    return 1
  end
  local s = 0
  for i = 1, n do
    s = s + step() + u
    u = u + 1
  end
  return s .. "," .. u
end
local r
for rep = 1, 5 do r = run(20000) end
return r`,
		},
		{
			name: "same_frame_open_upval_deopt_nonint",
			src: `
local function run(n, init)
  local u = init
  local function step()
    u = u + 1
    return 1.5
  end
  local s = 0.0
  for i = 1, n do
    s = s + step()
  end
  return string.format("%.17g,%s", s, tostring(u))
end
local a = run(10000, 0)
local b = run(10000, 0.5)
local c = run(10000, 10)
return a .. "|" .. b .. "|" .. c`,
		},
		{
			name: "monomorphic_proto_closure_array_dispatch_and_deopts",
			src: `
local function run(handlers, n)
  local x = 37
  local total = 0
  for i = 1, n do
    x = handlers[(x + i) % #handlers + 1](x)
    total = total + x
  end
  return total .. ":" .. x
end
local h1 = {}
for t = 1, 6 do
  local k = t
  h1[t] = function(x) return (x * k + t) % 131071 end
end
local r1 = run(h1, 20000)
local r2 = run(h1, 20000)
-- Mixed-proto closure in array must deopt cleanly!
local h2 = { h1[1], h1[2], function(x) return x + 99 end }
local r3 = run(h2, 1000)
-- Mutating closed upvalue inside closure-array dispatch (non-uniform path)
local h3 = {}
for t = 1, 4 do
  local acc = t * 10
  h3[t] = function(x) acc = acc + 1; return (x + acc) % 65535 end
end
local r4 = run(h3, 20000)
-- Mersenne mod edge cases: negative, boundary 2^(2s)-1, large > 2^(2s)
local function mod_edges()
  local s = 0
  local vals = { -100, -1, 0, 1, 14, 15, 16, 131070, 131071, 131072, (1<<34)-2, (1<<34)-1, (1<<34), 1<<50 }
  for rep = 1, 5000 do
    for j = 1, #vals do
      local v = vals[j]
      s = s + (v % 3) + (v % 7) + (v % 131071)
    end
  end
  return s
end
return r1 .. "|" .. r2 .. "|" .. r3 .. "|" .. r4 .. "|" .. mod_edges()`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runLua3Way(t, tc.name, tc.src)
			if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
				wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput()
				if err != nil {
					t.Fatalf("lua55 failed: %v\n%s", err, string(wantOut))
				}
				got, err := runLuaProgram(t, tc.src, true)
				if err != nil {
					t.Fatalf("jit failed: %v", err)
				}
				if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
					t.Fatalf("PUC mismatch:\ngot:  %q\nwant: %q", strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
				}
			}
		})
	}
}

func TestJITTrack3ClosedUpvalPromoIR(t *testing.T) {
	src := `
local c = 0
local function bump()
  c = c + 1
  return c
end
return function(n)
  local s = 0
  for i = 1, n do
    local x = bump()
    s = s + x * x
  end
  return s
end`
	p, err := compiler.Compile("=uvpromo", src)
	if err != nil {
		t.Fatal(err)
	}
	callee := p.Protos[0]
	caller := p.Protos[1]
	cands := ir.DiscoverLoops(caller)
	if len(cands) == 0 {
		t.Fatalf("expected loop")
	}
	fb := &ir.Feedback{
		EnableSIMD: true,
		InlineCalls: map[int]*ir.InlineTarget{
			// Find OP_CALL in caller dynamically below
		},
	}
	for pc, w := range caller.Code {
		if w.Op() == bytecode.OP_CALL {
			fb.InlineCalls[pc] = &ir.InlineTarget{
				ProtoIdx:   1,
				Proto:      callee,
				NumParams:  0,
				FromLocal:  false,
				UpvalKinds: []ir.CalleeUpvalKind{ir.CalleeUpvalClosedInt},
			}
		}
	}
	regs := ir.OptimizeProto(caller, fb, 6, 12, 32)
	if len(regs) == 0 {
		t.Fatalf("expected caller loop to compile with promoted closed upvalue")
	}
	for _, r := range regs {
		found := false
		for _, lv := range r.Vars {
			if lv.IsClosedUV && lv.Written {
				found = true
			}
		}
		if !found {
			t.Fatalf("expected promoted IsClosedUV LoopVar in %s", r.String())
		}
	}
}
