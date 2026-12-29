//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITDeadBranchFloatWideningParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}

	cases := []struct {
		name string
		src  string
	}{
		{"exact_repro_dead_branch_int", `
local function f(n,a,drift)
  local s=0
  if drift==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return math.type(s)..":"..tostring(s)
end
return f(100,1,0)`},
		{"exact_repro_hot_and_mixed_calls", `
local function f(n,a,drift)
  local s=0
  if drift==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,50 do out[#out+1] = f(100,1,0) end
out[#out+1] = f(100,1,1)
out[#out+1] = f(100,1.0,0)
out[#out+1] = f(100,1.5,0)
out[#out+1] = f(100,1.5,1)
out[#out+1] = f(0,1,0)
out[#out+1] = f(0,1,1)
out[#out+1] = f(0,1.5,0)
out[#out+1] = f(1,1,0)
out[#out+1] = f(10000,1,0)
return table.concat(out, ",")`},
		{"warmup_float_branch_then_int", `
local function f(n,a,drift)
  local s=0
  if drift==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return math.type(s)..":"..tostring(s)
end
local r = {}
for k=1,40 do r[1] = f(100,1,1) end
r[2] = f(100,1,0)
r[3] = f(100,1.5,0)
r[4] = f(100,2,0)
return table.concat(r, ",")`},
		{"warmup_float_arg_then_int_arg", `
local function f(n,a,drift)
  local s=0
  if drift==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return math.type(s)..":"..tostring(s)
end
local r = {}
for k=1,40 do r[1] = f(100,1.5,0) end
r[2] = f(100,1,0)
r[3] = f(100,1,1)
r[4] = f(100,1.0,0)
return table.concat(r, ",")`},
		{"commuted_and_sub_mul_div", `
local function fadd(n,a,d) local s=0; if d==1 then s=0.5 end; for i=1,n do s=a*i+s end; return math.type(s)..":"..tostring(s) end
local function fsub(n,a,d) local s=0; if d==1 then s=0.5 end; for i=1,n do s=s-a*i end; return math.type(s)..":"..tostring(s) end
local function fmul(n,a,d) local s=1; if d==1 then s=0.5 end; for i=1,n do s=s*a end; return math.type(s)..":"..tostring(s) end
local function fdiv(n,a,d) local s=0; if d==1 then s=0.5 end; for i=1,n do s=s/a end; return math.type(s)..":"..tostring(s) end
local out = {}
for k=1,30 do
  out[1] = fadd(50,2,0)
  out[2] = fsub(50,2,0)
  out[3] = fmul(10,2,0)
  out[4] = fdiv(5,2,0)
end
out[5] = fadd(50,2,1)
out[6] = fsub(50,2,1)
out[7] = fmul(10,2,1)
out[8] = fdiv(0,2,0)
out[9] = fadd(50,2.5,0)
out[10] = fsub(50,2.5,0)
out[11] = fmul(4,2.5,0)
return table.concat(out, ",")`},
		{"int64_overflow_wrap_and_precision", `
local function f(n,a,d)
  local s=9223372036854775807
  if d==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return math.type(s)..":"..tostring(s)
end
local function fp(n,a,d)
  local s=9007199254740993
  if d==1 then s=0.5 end
  for i=1,n do s=s+a end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,30 do
  out[1] = f(100,1,0)
  out[2] = fp(1,0,0)
end
out[3] = f(100,1,1)
out[4] = fp(1,0.0,0)
out[5] = fp(1,0.5,0)
out[6] = f(100,1.0,0)
return table.concat(out, ",")`},
		{"special_floats_negzero_nan_inf", `
local function fmt(x)
  if x ~= x then return math.type(x)..":NaN" end
  local b = string.pack('>d', x)
  return math.type(x)..":"..string.format("%02x%02x%02x%02x%02x%02x%02x%02x", string.byte(b,1,8))
end
local function f(n,s0,a,d)
  local s=s0
  if d==1 then s=0.5 end
  for i=1,n do s=s+a*i end
  return fmt(s)
end
local function fm(n,s0,a,d)
  local s=s0
  if d==1 then s=0.5 end
  for i=1,n do s=s*a end
  return fmt(s)
end
local function fadd(n,s0,a,d)
  local s=s0
  if d==1 then s=0.5 end
  for i=1,n do s=s+a end
  return fmt(s)
end
local out = {}
for k=1,30 do
  out[1] = f(100,0,1,0)
  out[2] = f(100,-0.0,1,0)
  out[3] = f(100,0/0,1,0)
  out[4] = f(100,math.huge,1,0)
  out[5] = f(100,-math.huge,1,0)
  out[6] = fm(1,0,-0.0,0)
  out[7] = fadd(1,-0.0,-0.0,0)
  out[8] = fadd(1,0,-0.0,0)
  out[9] = fadd(1,0,0/0,0)
  out[10] = fadd(1,0,math.huge,0)
  out[11] = fadd(1,0,-math.huge,0)
  out[12] = fadd(1,0.0,-0.0,0)
end
return table.concat(out, ",")`},
		{"transitive_numfloat_vars", `
local function f(n)
  local s=0
  local t=0
  for i=1,n do
    s=s+t
    t=t+0.5
  end
  return math.type(s)..":"..tostring(s)..":"..math.type(t)..":"..tostring(t)
end
local out = {}
for k=1,30 do out[1] = f(10) end
out[2] = f(0)
out[3] = f(1)
out[4] = f(2)
return table.concat(out, ",")`},
		{"dead_branch_invar_and_float_const", `
local function finv(n,a,d)
  local x=0
  if d==1 then x=0.5 end
  local s=0
  for i=1,n do s=s+x+a*i end
  return math.type(s)..":"..tostring(s)
end
local function flit(n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=s+1.0 end
  return math.type(s)..":"..tostring(s)
end
local function fbig(n,a,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do
    local k = a * i
    s = s + (k - 10000000000)
  end
  return math.type(s)..":"..tostring(s)
end
local function fself(n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=s+s end
  return math.type(s)..":"..tostring(s)
end
local function fself_div(n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=s/s end
  if s ~= s then return math.type(s)..":NaN" end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,30 do
  out[1] = finv(50,1,0)
  out[2] = flit(50,0)
  out[3] = fbig(10,2,0)
  out[4] = fself(10,0)
  out[5] = fself_div(1,0)
end
out[6] = finv(50,1,1)
out[7] = flit(0,0)
out[8] = flit(1,0)
out[9] = fbig(10,2,1)
out[10] = fself(10,1)
return table.concat(out, ",")`},
		{"dead_branch_arrays_and_mixed", `
local ai, af, am1, am2 = {}, {}, {}, {}
for i=1,100 do
  ai[i] = i
  af[i] = i + 0.5
  am1[i] = (i % 2 == 1) and (i + 0.5) or i
  am2[i] = (i % 2 == 1) and i or (i + 0.5)
end
local function f(t,n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=s+t[i] end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,30 do
  out[1] = f(ai,100,0)
  out[2] = f(af,100,0)
  out[3] = f(am1,100,0)
  out[4] = f(am2,100,0)
end
out[5] = f(ai,100,1)
out[6] = f(af,0,0)
out[7] = f(af,1,0)
return table.concat(out, ",")`},
		{"guarded_float_loopvar_and_nested", `
local function fg(n,d)
  local s=0
  if d==1 then s=0.5 end
  local x=0.5
  for i=1,n do
    x=x*0.99
    s=s+x
  end
  return math.type(s)..":"..string.format("%.12g", s)
end
local function fnest(m,n,a,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,m do
    s=0
    for j=1,n do
      s=s+a*j
    end
  end
  return math.type(s)..":"..tostring(s)
end
local function fnest_flt(m,n,d)
  local s=0
  if d==1 then s=0.5 end
  local arr = {}
  for j=1,n do arr[j] = j * 0.5 end
  for i=1,m do
    s=0
    for j=1,n do
      s=s+arr[j]
    end
  end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,30 do
  out[1] = fg(100,0)
  out[2] = fnest(10,50,1,0)
  out[3] = fnest_flt(10,50,0)
end
out[4] = fg(0,0)
out[5] = fnest(10,50,1.5,0)
out[6] = fnest(10,0,1,0)
return table.concat(out, ",")`},
		{"abs_param_int_vs_float", `
local function f(n,a,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=s+math.abs(a) end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,30 do
  out[1] = f(50,-3,0)
  out[2] = f(50,-3.5,0)
end
out[3] = f(50,-3,1)
return table.concat(out, ",")`},
		{"inline_leaf_addi_int_vs_float", `
local function inc(x) return x + 1 end
local function f(n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=inc(s) end
  return math.type(s)..":"..tostring(s)
end
local obj = {}
function obj:inc(x) return x + 1 end
local function fm(n,d)
  local s=0
  if d==1 then s=0.5 end
  for i=1,n do s=obj:inc(s) end
  return math.type(s)..":"..tostring(s)
end
local out = {}
for k=1,40 do
  out[1] = f(100,0)
  out[2] = fm(100,0)
end
out[3] = f(100,1)
out[4] = fm(100,1)
out[5] = f(0,0)
out[6] = fm(0,0)
return table.concat(out, ",")`},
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

func TestJITFloatWideningIRValidation(t *testing.T) {
	// 1. Dead-branch float + int*int body MUST downgrade OpUnboxNumFloat -> OpUnboxFloat.
	reproSrc := `local function f(n,a,drift) local s=0; if drift==1 then s=0.5 end; for i=1,n do s=s+a*i end; return s end`
	p, err := compiler.Compile("repro", reproSrc)
	if err != nil {
		t.Fatal(err)
	}
	fp := p.Protos[0]
	cands := ir.DiscoverLoops(fp)
	if len(cands) == 0 {
		t.Fatal("expected loop candidate for repro")
	}
	reg := ir.BuildLoopRegion(fp, cands[0], nil)
	if reg == nil {
		t.Fatal("expected non-nil LoopRegion for repro")
	}
	if reg.HasNumFloatInit {
		t.Fatalf("expected HasNumFloatInit=false on dead-branch int*int repro, got true")
	}
	for _, in := range reg.Preheader {
		if in.Op == ir.OpUnboxNumFloat {
			t.Fatalf("expected no OpUnboxNumFloat on dead-branch int*int repro, got %+v", in)
		}
	}
	for _, v := range reg.Vars {
		if v.AcceptIntInit {
			t.Fatalf("expected AcceptIntInit=false on dead-branch int*int repro, got %+v", v)
		}
	}

	// 2. Legitimate float-literal widening loop MUST keep OpUnboxNumFloat / HasNumFloatInit.
	fltSrc := `local function f(n) local s=0; for i=1,n do s=s+1.0 end; return s end`
	p2, err := compiler.Compile("flt", fltSrc)
	if err != nil {
		t.Fatal(err)
	}
	cands2 := ir.DiscoverLoops(p2.Protos[0])
	if len(cands2) == 0 {
		t.Fatal("expected loop candidate for flt")
	}
	reg2 := ir.BuildLoopRegion(p2.Protos[0], cands2[0], nil)
	if reg2 == nil || !reg2.HasNumFloatInit {
		t.Fatalf("expected legitimate float-literal widening loop to keep HasNumFloatInit=true, got reg=%v", reg2)
	}

	// 3. Legitimate arrFloat accumulation MUST keep OpUnboxNumFloat / HasNumFloatInit.
	arrSrc := `local function f(n,a) local s=0; for i=1,n do s=s+a[i] end; return s end`
	p3, err := compiler.Compile("arr", arrSrc)
	if err != nil {
		t.Fatal(err)
	}
	cands3 := ir.DiscoverLoops(p3.Protos[0])
	if len(cands3) == 0 {
		t.Fatal("expected loop candidate for arr")
	}
	fb := &ir.Feedback{ArrKinds: map[uint8]uint8{1: ir.ArrKindFloat}}
	reg3 := ir.BuildLoopRegion(p3.Protos[0], cands3[0], fb)
	if reg3 == nil || !reg3.HasNumFloatInit {
		t.Fatalf("expected legitimate arrFloat accumulation loop to keep HasNumFloatInit=true, got reg=%v", reg3)
	}
}
