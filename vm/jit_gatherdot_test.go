//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITInnerGatherDotParityAndDeopt(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{"lengths_0_to_17_and_ieee754_order", `
local function spmv(n, vy, val, row, col, vx)
  for r = 1, n do
    local sum = 0.0
    for i = row[r], row[r+1] - 1 do
      sum = sum + vx[col[i]] * val[i]
    end
    vy[r] = sum
  end
end
local n = 18
local vx, val, col, row, vy = {}, {}, {}, {}, {}
for i = 1, 64 do vx[i] = (i - 17) * 0.1 + 1e-12 * (i % 7) end
local pos = 1
row[1] = 1
for r = 1, n do
  local nr = r - 1
  for k = 0, nr - 1 do
    col[pos] = ((r * 7 + k * 5) % 64) + 1
    val[pos] = (k % 2 == 0) and (1e16 + k) or (-1e16 + 0.3 * k)
    pos = pos + 1
  end
  row[r+1] = pos
end
for p = 1, 100 do
  spmv(n, vy, val, row, col, vx)
end
local out = {}
for r = 1, n do out[r] = string.format("%.17g", vy[r]) end
return table.concat(out, ",")`},
		{"oob_col_deopt_to_nil_error", `
local function spmv(n, vy, val, row, col, vx)
  for r = 1, n do
    local sum = 0.0
    for i = row[r], row[r+1] - 1 do
      sum = sum + vx[col[i]] * val[i]
    end
    vy[r] = sum
  end
end
local vx = {1.0, 2.0, 3.0, 4.0}
local val = {1.0, 2.0, 3.0, 4.0, 5.0}
local col = {1, 2, 3, 4, 1}
local row = {1, 6}
local vy = {0.0}
for p = 1, 200 do spmv(1, vy, val, row, col, vx) end
local ok1 = pcall(spmv, 1, vy, val, row, col, vx)
col[5] = 99
local ok2 = pcall(spmv, 1, vy, val, row, col, vx)
col[5] = 1
local ok3 = pcall(spmv, 1, vy, val, row, col, vx)
return tostring(ok1) .. ":" .. tostring(ok2) .. ":" .. tostring(ok3) .. ":" .. string.format("%.17g", vy[1])`},
		{"sparse_small_20_cycles", `
local function spmv(n, cycles, vy, val, row, col, vx)
  for p = 1, cycles do
    for r = 1, n do
      local sum = 0.0
      for i = row[r], row[r+1] - 1 do
        sum = sum + vx[col[i]] * val[i]
      end
      vy[r] = sum
    end
  end
end
local n, nr = 200, 5
local vx, val, col, row, vy = {}, {}, {}, {}, {}
for i = 1, n do vx[i] = (i * 37 % 101) / 101.0 end
row[1] = 1
local pos = 1
for r = 1, n do
  local step = r // nr
  if step < 1 then step = 1 end
  row[r+1] = pos + nr
  for k = 0, nr - 1 do
    col[pos + k] = 1 + k * step
    val[pos + k] = ((pos + k) * 17 % 97) / 97.0
  end
  pos = pos + nr
end
spmv(n, 20, vy, val, row, col, vx)
local acc = 0.0
for r = 1, n do acc = acc + vy[r] end
return string.format("%.17g", acc)`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			puc := runPUCLua(t, tc.src)
			interp, _ := runWithAlgFlags(t, tc.src, false, 0)
			all, _ := runWithAlgFlags(t, tc.src, true, ir.AlgDefault)
			off, _ := runWithAlgFlags(t, tc.src, true, 0)
			if interp != puc || all != puc || off != puc {
				t.Fatalf("parity mismatch on %s:\n  puc=%q\n  interp=%q\n  all=%q\n  off=%q", tc.name, puc, interp, all, off)
			}
		})
	}
}
