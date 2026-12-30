package vm

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/yuchanns/moelua/internal/jit/ir"
)

func TestJITUniformShapeIntBounceParity(t *testing.T) {
	src := `
local Random = {}
function Random.new() return setmetatable({seed=74755}, {__index=Random}) end
function Random:next()
  self.seed = ((self.seed * 1309) + 13849) & 65535
  return self.seed
end
local Ball = {_CLASS = 'Ball'}
local abs = math.abs
function Ball.new(random)
  local obj = {
    x = random:next() % 500,
    y = random:next() % 500,
    x_vel = (random:next() % 300) - 150,
    y_vel = (random:next() % 300) - 150,
  }
  return setmetatable(obj, {__index = Ball})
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

local function runBalls(balls, iters)
  local bounces = 0
  for _ = 1, iters do
    for i = 1, #balls do
      local ball = balls[i]
      if ball:bounce() then
        bounces = bounces + 1
      end
    end
  end
  return bounces
end

local out = {}
-- 1. Steady-state Bounce (exact 1331).
local r1 = Random.new()
local b1 = {}
for i = 1, 100 do b1[i] = Ball.new(r1) end
out[#out+1] = tostring(runBalls(b1, 50))
out[#out+1] = string.format("%d,%d,%d,%d", b1[1].x, b1[1].y, b1[50].x_vel, b1[100].y_vel)

-- 2. Float tag in one element slot must fall back cleanly.
local r2 = Random.new()
local b2 = {}
for i = 1, 20 do b2[i] = Ball.new(r2) end
b2[10].x = 123.5
out[#out+1] = tostring(runBalls(b2, 30))
out[#out+1] = string.format("%.1f", b2[10].x)

-- 3. Shape drift in one element must fall back cleanly.
local r3 = Random.new()
local b3 = {}
for i = 1, 20 do b3[i] = Ball.new(r3) end
b3[7] = setmetatable({extra=1, x=10, y=20, x_vel=5, y_vel=-5}, {__index=Ball})
out[#out+1] = tostring(runBalls(b3, 30))

-- 4. Metatable __len on array must fall back cleanly.
local r4 = Random.new()
local b4 = {}
for i = 1, 20 do b4[i] = Ball.new(r4) end
setmetatable(b4, { __len = function() return 5 end })
out[#out+1] = tostring(runBalls(b4, 30))

-- 5. External OpStoreSlotInt aliasing must not miscompile.
local r5 = Random.new()
local b5 = {}
for i = 1, 10 do b5[i] = Ball.new(r5) end
local alias = b5[3]
local bounces5 = 0
for _ = 1, 30 do
  alias.x = 499
  alias.x_vel = 5
  for i = 1, #b5 do
    if b5[i]:bounce() then bounces5 = bounces5 + 1 end
  end
end
out[#out+1] = tostring(bounces5)

-- 6. Mixed int + float field accesses must not emit uniform int guard.
local r6 = Random.new()
local b6 = {}
for i = 1, 10 do
  b6[i] = { x = i, y = 0.5, x_vel = 1, y_vel = 0.25 }
end
local sum6 = 0.0
for _ = 1, 30 do
  for i = 1, #b6 do
    local o = b6[i]
    o.x = o.x + o.x_vel
    o.y = o.y + o.y_vel
    sum6 = sum6 + o.y
  end
end
out[#out+1] = string.format("%d,%.2f", b6[1].x, sum6)

return table.concat(out, "|")
`
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(src, "=uniform_int_bounce", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resJIT, err := sJIT.Call(clJIT)
	if err != nil {
		t.Fatal(err)
	}
	gotJIT := sJIT.FormatValue(resJIT[0])

	sInterp, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sInterp.Close()
	sInterp.SetJITEnabled(false)
	clInterp, err := sInterp.loadChunkString(src, "=uniform_int_bounce", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resInterp, err := sInterp.Call(clInterp)
	if err != nil {
		t.Fatal(err)
	}
	gotInterp := sInterp.FormatValue(resInterp[0])

	if gotJIT != gotInterp {
		t.Fatalf("JIT/interp mismatch:\n  JIT:    %s\n  interp: %s", gotJIT, gotInterp)
	}
	if !strings.HasPrefix(gotJIT, "1331|") {
		t.Fatalf("expected 1331 bounces prefix, got %s", gotJIT)
	}

	luaPath := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaPath); err == nil {
		tmp := filepath.Join(t.TempDir(), "t.lua")
		if err := os.WriteFile(tmp, []byte("print((function()\n"+src+"\nend)())\n"), 0644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(luaPath, tmp).Output()
		if err != nil {
			t.Fatalf("lua55 failed: %v", err)
		}
		want := strings.TrimSpace(string(out))
		if gotJIT != want {
			t.Fatalf("JIT/PUC5.5.1 mismatch:\n  JIT:  %s\n  PUC:  %s", gotJIT, want)
		}
		t.Logf("PUC5.5.1 parity PASS: %s", gotJIT)
	}

	// Verify IR emits OpGuardArrUniformShape with int bit (ImmI&2 != 0) and BCE on all loads/guards.
	irSrc := `
local Ball = {}
local abs = math.abs
function Ball:bounce()
  local bounced = false
  self.x = self.x + self.x_vel
  self.y = self.y + self.y_vel
  if self.x > 500 then self.x = 500; self.x_vel = 0 - abs(self.x_vel); bounced = true end
  if self.x < 0 then self.x = 0; self.x_vel = abs(self.x_vel); bounced = true end
  if self.y > 500 then self.y = 500; self.y_vel = 0 - abs(self.y_vel); bounced = true end
  if self.y < 0 then self.y = 0; self.y_vel = abs(self.y_vel); bounced = true end
  return bounced
end
local function run(balls, n)
  local b = 0
  for _ = 1, n do
    for i = 1, #balls do
      local ball = balls[i]
      if ball:bounce() then b = b + 1 end
    end
  end
  return b
end
local balls = {}
for i = 1, 100 do balls[i] = setmetatable({x=i, y=i, x_vel=7, y_vel=-5}, {__index=Ball}) end
local r = run(balls, 200)
return run, balls, r
`
	sIR, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sIR.Close()
	sIR.SetJITEnabled(true)
	clIR, err := sIR.loadChunkString(irSrc, "=bounce_ir", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	resIR, err := sIR.Call(clIR)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("bounce 200x100 ran in %v\n", time.Since(t0))
	runCl := sIR.asClosure(resIR[0])
	bp := sIR.boundProtoOf(runCl)
	var regs [256]Value
	regs[0], regs[1] = resIR[1], IntValue(200)
	fb := collectJITFeedback(sIR, runCl, bp, &regs, true)
	optRegs := ir.OptimizeProto(bp.proto, fb, 6, 12, 32)
	sawIntGuard := false
	for _, rg := range optRegs {
		for _, in := range rg.Preheader {
			if !in.Dead && in.Op == ir.OpGuardArrUniformShape && in.ImmI&2 != 0 {
				sawIntGuard = true
			}
		}
		for _, blk := range rg.Blocks {
			for _, in := range blk.Insts {
				if in.Dead {
					continue
				}
				if (in.Op == ir.OpLoadArrTable || in.Op == ir.OpGuardShape || in.Op == ir.OpLoadSlotInt) && !in.BCE {
					t.Errorf("expected BCE=true for %v in Bounce loop", in.Op)
				}
			}
		}
	}
	if !sawIntGuard {
		t.Fatalf("expected OpGuardArrUniformShape with int bit (ImmI&2 != 0) for Bounce loop")
	}
}

func TestJITUniformShapeLargeArrNoCliff(t *testing.T) {
	invoiceSrc := `
local function run(rows)
  local r = 0
  for month = 1, 65 do
    for i = 1, #rows do
      local it = rows[i]
      r = r + (it.price * it.qty - it.rebate) * (month % 5 + 1)
      if i % 8 == 0 then it.qty = (it.qty + month) % 17 + 1 end
    end
  end
  return r
end
local function make(n, het)
  local rows = {}
  for i = 1, n do
    rows[i] = {price = 17 * i % 179, qty = i % 13 + 1, rebate = i % 7}
  end
  if het then rows[n].extra = 1 end
  return rows
end
local out = {}
out[#out+1] = tostring(run(make(1500, false)))
out[#out+1] = tostring(run(make(10000, false)))
out[#out+1] = tostring(run(make(100, true)))
-- Warmed small (100), then called with larger uniform arrays (1500, 10000).
local function runGrow(rows)
  local r = 0
  for month = 1, 65 do
    for i = 1, #rows do
      local it = rows[i]
      r = r + (it.price * it.qty - it.rebate) * (month % 5 + 1)
      if i % 8 == 0 then it.qty = (it.qty + month) % 17 + 1 end
    end
  end
  return r
end
out[#out+1] = tostring(runGrow(make(100, false)))
out[#out+1] = tostring(runGrow(make(1500, false)))
out[#out+1] = tostring(runGrow(make(10000, false)))
return table.concat(out, "|")
`
	sJIT, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sJIT.Close()
	sJIT.SetJITEnabled(true)
	clJIT, err := sJIT.loadChunkString(invoiceSrc, "=uniform_large_nocliff", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resJIT, err := sJIT.Call(clJIT)
	if err != nil {
		t.Fatal(err)
	}
	gotJIT := sJIT.FormatValue(resJIT[0])

	sInterp, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sInterp.Close()
	sInterp.SetJITEnabled(false)
	clInterp, err := sInterp.loadChunkString(invoiceSrc, "=uniform_large_nocliff", "t", NilValue(), false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	resInterp, err := sInterp.Call(clInterp)
	if err != nil {
		t.Fatal(err)
	}
	gotInterp := sInterp.FormatValue(resInterp[0])
	if gotJIT != gotInterp {
		t.Fatalf("JIT/interp mismatch:\n  JIT:    %s\n  interp: %s", gotJIT, gotInterp)
	}

	luaPath := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaPath); err == nil {
		tmp := filepath.Join(t.TempDir(), "t.lua")
		if err := os.WriteFile(tmp, []byte("print((function()\n"+invoiceSrc+"\nend)())\n"), 0644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(luaPath, tmp).Output()
		if err != nil {
			t.Fatalf("lua55 failed: %v", err)
		}
		want := strings.TrimSpace(string(out))
		if gotJIT != want {
			t.Fatalf("JIT/PUC5.5.1 mismatch:\n  JIT:  %s\n  PUC:  %s", gotJIT, want)
		}
		t.Logf("PUC5.5.1 parity PASS: %s", gotJIT)
	}

	// Verify IR skips OpGuardArrUniformShape for large (1500, 10000) and heterogeneous (100) arrays,
	// and still emits it with ImmI2 == 0 (no hard 256 cap) for small uniform arrays (100).
	cases := []struct {
		name      string
		n         int
		het       bool
		wantGuard bool
	}{
		{"small_uniform_100", 100, false, true},
		{"large_uniform_1500", 1500, false, false},
		{"large_uniform_10000", 10000, false, false},
		{"small_het_100", 100, true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := fmt.Sprintf(`
local function run(rows)
  local r = 0
  for month = 1, 65 do
    for i = 1, #rows do
      local it = rows[i]
      r = r + (it.price * it.qty - it.rebate) * (month %% 5 + 1)
      if i %% 8 == 0 then it.qty = (it.qty + month) %% 17 + 1 end
    end
  end
  return r
end
local rows = {}
for i = 1, %d do rows[i] = {price=17*i%%179, qty=i%%13+1, rebate=i%%7} end
if %v then rows[%d].extra = 1 end
run(rows)
run(rows)
return run, rows
`, tc.n, tc.het, tc.n)
			s, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			s.SetJITEnabled(true)
			cl, err := s.loadChunkString(src, "=ir_check", "t", NilValue(), false, false, false)
			if err != nil {
				t.Fatal(err)
			}
			res, err := s.Call(cl)
			if err != nil {
				t.Fatal(err)
			}
			fn := s.asClosure(res[0])
			bp := s.boundProtoOf(fn)
			var regs [256]Value
			regs[0] = res[1]
			fb := collectJITFeedback(s, fn, bp, &regs, true)
			optRegs := ir.OptimizeProto(bp.proto, fb, 6, 12, 32)
			sawGuard := false
			for _, rg := range optRegs {
				for _, in := range rg.Preheader {
					if !in.Dead && in.Op == ir.OpGuardArrUniformShape {
						sawGuard = true
						if in.ImmI2 != 0 {
							t.Fatalf("expected unbounded ImmI2=0 on OpGuardArrUniformShape, got %d", in.ImmI2)
						}
					}
				}
			}
			if sawGuard != tc.wantGuard {
				t.Fatalf("case %s: sawGuard=%v, want %v", tc.name, sawGuard, tc.wantGuard)
			}
		})
	}
}
