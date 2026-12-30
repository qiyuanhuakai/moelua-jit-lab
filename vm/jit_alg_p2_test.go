//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITAlgP2R3SubringAndR5NegOuterStep(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		algFlags ir.AlgFlags
		checkFn  func(t *testing.T, rep ir.AlgReport)
	}{
		{
			name: "r3_subring_fib_and_lucas",
			src: `
local function fib(n)
  local a, b = 0, 1
  for i = n, 2, -1 do
    local t = a + b
    a = b
    b = t
  end
  return a..","..b
end
local function lucas(n)
  local a, b = 2, 1
  for i = 1, n do
    a, b = b, a + b
  end
  return a..","..b
end
return fib(100000)..":"..lucas(100000)`,
			algFlags: ir.AlgEnabled | ir.AlgR3LinRec2 | ir.AlgTrace,
			checkFn: func(t *testing.T, rep ir.AlgReport) {
				if rep.R3.Executed == 0 || rep.R3.Emitted < 2 {
					t.Fatalf("expected R3 subring Emitted>=2 Executed>0, got %+v", rep.R3)
				}
			},
		},
		{
			name: "r3_subring_general_uv_and_swapped",
			src: `
local function gen_norm(n)
  local x, y = 3, -5
  for i = 1, n do
    local nx = 2 * x + 3 * y
    local ny = 3 * x + 5 * y
    x, y = nx, ny
  end
  return x..","..y
end
local function gen_swap(n)
  local x, y = 7, 11
  for i = 1, n do
    local nx = 5 * x + 3 * y
    local ny = 3 * x + 2 * y
    x, y = nx, ny
  end
  return x..","..y
end
local function gen_neg(n)
  local x, y = 1, 2
  for i = 1, n do
    local nx = -1 * x + 4 * y
    local ny = 4 * x + 3 * y
    x, y = nx, ny
  end
  return x..","..y
end
return gen_norm(1000)..":"..gen_swap(1000)..":"..gen_neg(1000)`,
			algFlags: ir.AlgEnabled | ir.AlgR3LinRec2 | ir.AlgTrace,
			checkFn: func(t *testing.T, rep ir.AlgReport) {
				if rep.R3.Executed == 0 || rep.R3.Emitted < 3 {
					t.Fatalf("expected R3 subring general Emitted>=3 Executed>0, got %+v", rep.R3)
				}
			},
		},
		{
			name: "r3_subring_dyn_step",
			src: `
local function f(lo, hi, st)
  local a, b = 1, 3
  for i = lo, hi, st do
    a, b = b, a + b
  end
  return a..","..b
end
return f(1, 50000, 3)..":"..f(50000, 1, -4)`,
			algFlags: ir.AlgEnabled | ir.AlgR3LinRec2 | ir.AlgTrace,
			checkFn: func(t *testing.T, rep ir.AlgReport) {
				if rep.R3.Executed == 0 {
					t.Fatalf("expected R3 subring dyn-step Executed>0, got %+v", rep.R3)
				}
			},
		},
		{
			name: "r5_negative_and_stride_outer_step",
			src: `
local function fneg(a, m, n)
  local s = 13
  for i = m, 1, -2 do
    for j = 1, n do
      s = s + a[j]
    end
  end
  return s
end
local function fpos(a, m, n)
  local s = -7
  for i = 1, m, 3 do
    for j = 1, n do
      s = s + 2 * a[j]
    end
  end
  return s
end
local a = {}
for j = 1, 50 do a[j] = j * 3 - 20 end
return fneg(a, 5001, 50)..","..fneg(a, 0, 50)..","..fpos(a, 5000, 50)`,
			algFlags: ir.AlgEnabled | ir.AlgR5ArrRed | ir.AlgTrace,
			checkFn: func(t *testing.T, rep ir.AlgReport) {
				if rep.R5.Executed == 0 || rep.R5.Emitted < 2 {
					t.Fatalf("expected R5 neg/stride outer step Emitted>=2 Executed>0, got %+v", rep.R5)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			noAlg, _ := runWithAlgFlags(t, tc.src, true, 0)
			on, rep := runWithAlgFlags(t, tc.src, true, tc.algFlags)
			puc := runPUCLua(t, tc.src)
			if off != on || noAlg != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc  =%q\n  off  =%q\n  noAlg=%q\n  on   =%q", tc.name, puc, off, noAlg, on)
			}
			tc.checkFn(t, rep)
		})
	}
}

func TestJITAlgR3SubringIRCheck(t *testing.T) {
	// Verify R3Subring algebra matches both normal and swapped subrings and rejects general matrices.
	pNorm := &ir.AlgPlan{
		Kind: ir.AlgR3LinRec2Recur,
		R3AConst: true, R3AImm: 2,
		R3BConst: true, R3BImm: 3,
		R3CConst: true, R3CImm: 3,
		R3DConst: true, R3DImm: 5,
	}
	if u, v, swap, ok := pNorm.R3Subring(); !ok || u != 2 || v != 3 || swap {
		t.Fatalf("unexpected R3Subring(norm): (%d,%d,%v,%v)", u, v, swap, ok)
	}
	pSwap := &ir.AlgPlan{
		Kind: ir.AlgR3LinRec2Recur,
		R3AConst: true, R3AImm: 5,
		R3BConst: true, R3BImm: 3,
		R3CConst: true, R3CImm: 3,
		R3DConst: true, R3DImm: 2,
	}
	if u, v, swap, ok := pSwap.R3Subring(); !ok || u != 2 || v != 3 || !swap {
		t.Fatalf("unexpected R3Subring(swap): (%d,%d,%v,%v)", u, v, swap, ok)
	}
	pGen := &ir.AlgPlan{
		Kind: ir.AlgR3LinRec2Recur,
		R3AConst: true, R3AImm: 2,
		R3BConst: true, R3BImm: 3,
		R3CConst: true, R3CImm: 5,
		R3DConst: true, R3DImm: 7,
	}
	if _, _, _, ok := pGen.R3Subring(); ok {
		t.Fatalf("general asymmetric matrix must not match R3Subring")
	}
	pAff := *pNorm
	pAff.R3HasAffine = true
	if _, _, _, ok := pAff.R3Subring(); ok {
		t.Fatalf("affine recurrence must not match R3Subring")
	}
}
