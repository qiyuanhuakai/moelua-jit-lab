//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func checkSeqAppendPUC(t *testing.T, name, src string) {
	t.Helper()
	runLua3Way(t, name, src)
	if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
		wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+src+"\nend)())").CombinedOutput()
		if err != nil {
			t.Fatalf("%s lua55 failed: %v\n%s", name, err, string(wantOut))
		}
		got, err := runLuaProgram(t, src, true)
		if err != nil {
			t.Fatalf("%s jit failed: %v", name, err)
		}
		if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
			t.Fatalf("%s PUC mismatch:\ngot:  %q\nwant: %q", name, strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
		}
	}
}

func TestJITSeqAppendParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "empty_fill_int_float_bool_multi_sizes",
			src: `
local function fill_all(n)
  local ai, af, ab = {}, {}, {}
  for i = 1, n do ai[i] = (i * 3) % 97 end
  for i = 1, n do af[i] = i * 0.25 - 1.5 end
  for i = 1, n do ab[i] = (i & 1) == 0 end
  local si, sf, sb = 0, 0.0, 0
  for i = 1, n do
    si = si + ai[i]
    sf = sf + af[i]
    if ab[i] then sb = sb + 1 end
  end
  return #ai .. "," .. #af .. "," .. #ab .. "," .. si .. "," .. string.format("%.17g", sf) .. "," .. sb
end
local out = {}
for _, n in ipairs({0, 1, 2, 3, 4, 5, 16, 257, 2048, 100000}) do
  out[#out + 1] = fill_all(n)
end
return table.concat(out, "|")`,
		},
		{
			name: "partial_append_and_delta",
			src: `
local a = {}
for i = 1, 50 do a[i] = i * 2 end
for i = 51, 5000 do a[i] = i * 3 + 1 end
local b = {}
for i = 0, 4999 do b[i + 1] = (i * 5) % 101 end
local s = 0
for i = 1, #a do s = s + a[i] + b[i] end
return #a .. "," .. #b .. "," .. s`,
		},
		{
			name: "metatable_newindex_must_fire",
			src: `
local hits = 0
local mt = {
  __newindex = function(t, k, v)
    hits = hits + 1
    rawset(t, k, v)
  end
}
local a = setmetatable({}, mt)
for i = 1, 1000 do a[i] = i + 1 end
return #a .. "," .. hits .. "," .. a[1] .. "," .. a[1000]`,
		},
		{
			name: "existing_hash_keys_preserved",
			src: `
local a = { foo = 99 }
for i = 1, 500 do a[i] = i * 1.5 end
local s = 0.0
for i = 1, 500 do s = s + a[i] end
return #a .. "," .. a.foo .. "," .. string.format("%.17g", s)`,
		},
		{
			name: "nil_store_fallback",
			src: `
local a = {}
for i = 1, 100 do
  if i == 50 then a[i] = nil else a[i] = i end
end
return tostring(a[49]) .. "," .. tostring(a[50]) .. "," .. tostring(a[51])`,
		},
		{
			name: "sparse_start_hole_fallback",
			src: `
local a = { 10, 20 }
for i = 100, 1100 do a[i] = i end
return tostring(a[1]) .. "," .. tostring(a[50]) .. "," .. tostring(a[100]) .. "," .. tostring(a[1100])`,
		},
		{
			name: "poll_preemption_across_chunks",
			src: `
local a = {}
local n = 150000
for i = 1, n do a[i] = (i * 1103515245 + 12345) & 0x7fffffff end
local s = 0
for i = 1, n do s = s + (a[i] & 255) end
return #a .. "," .. a[1] .. "," .. a[65536] .. "," .. a[65537] .. "," .. a[n] .. "," .. s`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			checkSeqAppendPUC(t, tc.name, tc.src)
		})
	}
}

func TestJITSeqAppendIRMatches(t *testing.T) {
	src := `
return function(n)
  local a = {}
  for i = 1, n do a[i] = i * 1.5 end
  return a
end`
	p, err := compiler.Compile("=seq_append_ir", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := p.Protos[0]
	cands := ir.DiscoverLoops(fn)
	if len(cands) == 0 {
		t.Fatalf("expected loop candidate")
	}
	fb := &ir.Feedback{ArrKinds: map[uint8]uint8{1: ir.ArrKindFloat}}
	reg := ir.BuildLoopRegion(fn, cands[0], fb)
	if reg == nil || !ir.OptimizeRegion(reg) {
		t.Fatalf("expected region to build and optimize")
	}
	if reg.SeqAppend == nil {
		t.Fatalf("expected SeqAppend plan on simple sequential fill loop; kind=%d blocks=%d hasInner=%v/%v step=%v/%d alg=%v vec=%v pre=%+v body=%+v affine=%+v",
			reg.Kind, len(reg.Blocks), reg.HasInnerFor, reg.HasInnerWhile, reg.HasConstStep, reg.ConstStep,
			reg.Alg != nil, reg.Vec != nil, reg.Preheader, reg.Blocks[0].Insts, reg.Affine)
	}
}
