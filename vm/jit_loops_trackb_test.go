//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

func runPUCParityTrackB(t *testing.T, name, src string) {
	t.Helper()
	runLua3Way(t, name, src)
	// Also compare directly against PUC Lua 5.5.1 when present in lab workspace.
	lua55 := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(lua55); err != nil {
		return
	}
	wantOut, err := exec.Command(lua55, "-e", src).CombinedOutput()
	if err != nil {
		t.Fatalf("%s lua55 failed: %v\n%s", name, err, string(wantOut))
	}
	got, err := runLuaProgram(t, src, true)
	if err != nil {
		t.Fatalf("%s jit failed: %v", name, err)
	}
	// Match print vs return conventions: wrap return in print for lua55 comparison.
	if strings.TrimSpace(got) != "" && strings.TrimSpace(string(wantOut)) == "" {
		wantOut, err = exec.Command(lua55, "-e", "print((function()\n"+src+"\nend)())").CombinedOutput()
		if err != nil {
			t.Fatalf("%s lua55 wrapped failed: %v\n%s", name, err, string(wantOut))
		}
	}
	if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
		t.Fatalf("%s PUC parity mismatch:\n  got:  %q\n  want: %q", name, strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
	}
}

func TestJITTrackBNestedLoopsParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "nested_isfor_break_and_poll_precharge",
			src: `
local function mandel(n)
  local m = 2.0 / n
  local sum = 0
  for y = 0, n - 1 do
    local ci = y * m - 1.0
    local b = 1
    for x = 0, n - 1 do
      local cr = x * m - 1.5
      local zr, zi, zrq, ziq = cr, ci, cr * cr, ci * ci
      b = b + b
      for i = 1, 49 do
        zi = zr * zi * 2.0 + ci
        zr = zrq - ziq + cr
        ziq = zi * zi
        zrq = zr * zr
        if zrq + ziq > 4.0 then
          b = b + 1
          break
        end
      end
      if b >= 256 then
        sum = sum ~ (511 - b)
        b = 1
      end
    end
    sum = sum ~ b
  end
  return sum
end
return string.format("%d,%d,%d,%d,%d", mandel(1), mandel(7), mandel(8), mandel(9), mandel(80))`,
		},
		{
			name: "nested_isfor_post_mut_store_arr_int_deopt",
			src: `
local function emit(n)
  local buf = {}
  local total = 0
  for y = 0, n - 1 do
    local b, p = 1, 0
    for x = 0, n - 1 do
      b = b + b
      for i = 1, 16 do
        if (x + y + i) % 5 == 0 then
          b = b + 1
          break
        end
      end
      if b >= 256 then
        p = p + 1
        buf[p] = 511 - b
        b = 1
      end
    end
    if b ~= 1 then
      p = p + 1
      buf[p] = b
    end
    for k = 1, p do total = total + buf[k] * k end
  end
  return total
end
return emit(64)`,
		},
		{
			name: "nested_sieve_bool_temp_reuse_and_oob_store",
			src: `
local function sieve(limit)
  local flags = {}
  for i = 1, limit do flags[i] = true end
  local prime_count = 0
  for i = 2, limit do
    if flags[i - 1] then
      prime_count = prime_count + 1
      local k = i + i
      while k <= limit do
        flags[k - 1] = false
        k = k + i
      end
    end
  end
  return prime_count
end
local s = 0
for _ = 1, 80 do s = s + sieve(500) end
return s`,
		},
		{
			name: "nested_while_reused_temp_int_float_isolation",
			src: `
local function mandel53(size)
  local sum, byte_acc, bit_num = 0, 0, 0
  local y = 0
  while y < size do
    local ci = (2.0 * y / size) - 1.0
    local x = 0
    while x < size do
      local zrzr, zizi, zi = 0.0, 0.0, 0.0
      local cr = (2.0 * x / size) - 1.5
      local z, not_done, escape = 0, true, 0
      while not_done and z < 50 do
        local zr = zrzr - zizi + cr
        zi = 2.0 * zr * zi + ci
        zrzr = zr * zr
        zizi = zi * zi
        if zrzr + zizi > 4.0 then
          not_done = false
          escape = 1
        end
        z = z + 1
      end
      byte_acc = (byte_acc << 1) + escape
      bit_num = bit_num + 1
      if bit_num == 8 then
        sum = sum ~ byte_acc
        byte_acc = 0
        bit_num = 0
      elseif x == size - 1 then
        byte_acc = byte_acc << (8 - bit_num)
        sum = sum ~ byte_acc
        byte_acc = 0
        bit_num = 0
      end
      x = x + 1
    end
    y = y + 1
  end
  return sum
end
return string.format("%d,%d,%d", mandel53(1), mandel53(15), mandel53(60))`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runPUCParityTrackB(t, tc.name, tc.src)
		})
	}
}

func TestJITTrackBSIMDAndSORParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "spectralnorm_fused_mul_i2f_and_tails",
			src: `
local function A(i, j)
  local ij = i + j - 1
  return 1.0 / (ij * (ij - 1) * 0.5 + i)
end
local function Av(x, y, N)
  for i = 1, N do
    local a = 0.0
    for j = 1, N do a = a + x[j] * A(i, j) end
    y[i] = a
  end
end
local function run(N)
  local u, v = {}, {}
  for i = 1, N do u[i] = 1.0 end
  for _ = 1, 20 do Av(u, v, N) end
  local s = 0.0
  for i = 1, N do s = s + v[i] end
  return s
end
local out = {}
for _, n in ipairs({1, 2, 3, 4, 5, 17, 63}) do
  out[#out+1] = string.format("%.17g", run(n))
end
return table.concat(out, ",")`,
		},
		{
			name: "fused_muli64_to_f64_wraparound",
			src: `
local function f(n, base)
  local a = {}
  for i = 1, n do a[i] = 1.0 end
  local acc = 0.0
  for _ = 1, 40 do
    acc = 0.0
    for j = 1, n do
      local k = base + j
      local p = k * (k + 1)
      acc = acc + a[j] * (p + 0.5)
    end
  end
  return string.format("%.17g", acc)
end
return f(17, 0x100000000) .. "," .. f(18, -0x100000001) .. "," .. f(19, 10)`,
		},
		{
			name: "sor_4x_unroll_all_tails_and_special_floats",
			src: `
local function sor_run(mat, m, n, cycles, omega)
  local om4, om1 = omega * 0.25, 1.0 - omega
  m = m - 1
  n = n - 1
  for _ = 1, cycles do
    for y = 2, m do
      local v, vp, vn = mat[y], mat[y - 1], mat[y + 1]
      for x = 2, n do
        v[x] = om4 * ((vp[x] + vn[x]) + (v[x - 1] + v[x + 1])) + om1 * v[x]
      end
    end
  end
end
local function test_w(n, special)
  local mat = {}
  for y = 1, n do
    local row = {}
    for x = 1, n do row[x] = (y * 0.25) - (x * 0.125) end
    mat[y] = row
  end
  if special == 1 then
    mat[2][3] = -0.0
    mat[2][4] = math.huge
  elseif special == 2 then
    mat[2][3] = 0.0 / 0.0
  end
  sor_run(mat, n, n, 40, 1.25)
  local s = 0.0
  for y = 1, n do
    for x = 1, n do
      local v = mat[y][x]
      if v == v then s = s + v else s = s + 999.0 end
    end
  end
  if s == 0.0 and 1.0 / s < 0 then return "-0" end
  return string.format("%.17g", s)
end
local out = {}
for _, n in ipairs({3, 4, 5, 6, 7, 8, 9, 10, 11, 20}) do
  out[#out+1] = test_w(n, 0)
end
out[#out+1] = test_w(8, 1)
out[#out+1] = test_w(8, 2)
return table.concat(out, ",")`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runPUCParityTrackB(t, tc.name, tc.src)
		})
	}
}

func TestJITTrackBOptimizeProtoInnerForFallback(t *testing.T) {
	// Outer loop contains an uninlinable dynamic call (rejected by BuildLoopRegion),
	// while inner step-1 for MUST still compile via OptimizeProto fallback!
	src := `
return function(n, fn)
  local s = 0
  for i = 1, n do
    fn(i, i + 1)
    for j = 1, n do
      s = s + j
    end
  end
  return s
end`
	p, err := compiler.Compile("=fallback", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := p.Protos[0]
	cands := ir.DiscoverLoops(fn)
	if len(cands) != 1 || cands[0].InnerWhile == nil || !cands[0].InnerWhile.IsFor {
		t.Fatalf("expected nested IsFor candidate, got %+v", cands)
	}
	regs := ir.OptimizeProto(fn, &ir.Feedback{EnableSIMD: true}, 6, 12, 32)
	if len(regs) != 1 {
		t.Fatalf("expected fallback inner loop to compile, got %d regions", len(regs))
	}
	for _, r := range regs {
		if r.EntryPC != cands[0].InnerWhile.EntryPC {
			t.Fatalf("expected inner EntryPC=%d, got %d", cands[0].InnerWhile.EntryPC, r.EntryPC)
		}
	}
}

func TestJITTrackBLiveOutOpenCallClobber(t *testing.T) {
	// Trailing open CALL C=0 followed by CALL B=0 must not leak dead inner-loop temps into outer preheader.
	src := `
local function emit(n, sink)
  local buf = {}
  for y = 0, n - 1 do
    local ci = y * 0.1 - 1.0
    local p = 0
    for x = 0, n - 1 do
      local zr = ci + x * 0.01
      for i = 1, 10 do
        local tmp = zr * zr + ci
        if tmp > 4.0 then break end
        zr = tmp
      end
      p = p + 1
      buf[p] = x
    end
    sink(string.char(table.unpack(buf, 1, p)))
  end
end
return emit`
	p, err := compiler.Compile("=opencall", src)
	if err != nil {
		t.Fatal(err)
	}
	fn := p.Protos[0]
	cands := ir.DiscoverLoops(fn)
	if len(cands) == 0 {
		t.Fatalf("expected discovered loop")
	}
	fb := &ir.Feedback{ArrKinds: map[uint8]uint8{2: ir.ArrKindInt}}
	reg := ir.BuildLoopRegion(fn, cands[0], fb)
	if reg == nil {
		t.Fatalf("expected outer loop region to build")
	}
	for _, in := range reg.Preheader {
		if in.Op == ir.OpUnboxFloat && in.Slot > 10 {
			t.Fatalf("dead inner temp slot %d leaked into outer preheader: %s", in.Slot, fmt.Sprintf("%+v", in))
		}
	}
}
