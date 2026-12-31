//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os/exec"
	"strings"
	"testing"
)

func TestJITNestedUniformShapeNBodyParity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "nested_nbody_uniform_float_structs",
			src: `
local sqrt = math.sqrt
local function makeBodies()
  return {
    {x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, mass=39.478417604357432},
    {x=4.8414, y=-1.1603, z=-0.1036, vx=0.6063, vy=2.8119, vz=-0.0252, mass=0.03769},
    {x=8.3433, y=4.1247, z=-0.4035, vx=-1.0107, vy=1.8256, vz=0.0084, mass=0.01128},
    {x=12.8943, y=-15.1111, z=-0.2233, vx=1.0827, vy=0.8687, vz=-0.0108, mass=0.00172},
    {x=15.3796, y=-25.9193, z=0.1792, vx=0.9790, vy=0.5946, vz=-0.0347, mass=0.00203},
  }
end
local function advance(bodies, nbody, dt)
  for i = 1, nbody do
    local bi = bodies[i]
    local bix, biy, biz = bi.x, bi.y, bi.z
    local bivx, bivy, bivz, bimass = bi.vx, bi.vy, bi.vz, bi.mass
    for j = i + 1, nbody do
      local bj = bodies[j]
      local dx, dy, dz = bix - bj.x, biy - bj.y, biz - bj.z
      local distance = sqrt(dx * dx + dy * dy + dz * dz)
      local mag = dt / (distance * distance * distance)
      local bim, bjm = bimass * mag, bj.mass * mag
      bivx = bivx - (dx * bjm)
      bivy = bivy - (dy * bjm)
      bivz = bivz - (dz * bjm)
      bj.vx = bj.vx + (dx * bim)
      bj.vy = bj.vy + (dy * bim)
      bj.vz = bj.vz + (dz * bim)
    end
    bi.vx = bivx
    bi.vy = bivy
    bi.vz = bivz
  end
  for i = 1, nbody do
    local bi = bodies[i]
    bi.x = bi.x + (dt * bi.vx)
    bi.y = bi.y + (dt * bi.vy)
    bi.z = bi.z + (dt * bi.vz)
  end
end
local bs = makeBodies()
for _ = 1, 2000 do advance(bs, #bs, 0.01) end
return string.format("%.15g,%.15g,%.15g,%.15g", bs[1].vx, bs[2].x, bs[3].y, bs[5].vz)`,
		},
		{
			name: "wrong_shape_and_metatable_and_int_field_fallback",
			src: `
local sqrt = math.sqrt
local function step(bodies, nbody, dt)
  for i = 1, nbody do
    local bi = bodies[i]
    local bix, biy = bi.x, bi.y
    local bivx = bi.vx
    for j = i + 1, nbody do
      local bj = bodies[j]
      local dx, dy = bix - bj.x, biy - bj.y
      local d = sqrt(dx * dx + dy * dy + 1.0)
      bivx = bivx - dx * dt / d
      bj.vx = bj.vx + dx * dt / d
    end
    bi.vx = bivx
  end
end
local ok1 = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, {x=5.0, y=6.0, vx=0.0} }
for _ = 1, 300 do step(ok1, 3, 0.01) end
-- Wrong shape on element 3
local ws = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, {y=6.0, x=5.0, vx=0.0} }
for _ = 1, 300 do step(ws, 3, 0.01) end
-- Int field on element 2
local inf = { {x=1.0, y=2.0, vx=0.0}, {x=3, y=4.0, vx=0.0}, {x=5.0, y=6.0, vx=0.0} }
for _ = 1, 300 do step(inf, 3, 0.01) end
-- Metatable on element 3
local hits = 0
local mt = { __index = function() return 0.0 end, __newindex = function(t, k, v) hits = hits + 1; rawset(t, k, v) end }
local mm = { {x=1.0, y=2.0, vx=0.0}, {x=3.0, y=4.0, vx=0.0}, setmetatable({x=5.0, y=6.0}, mt) }
step(mm, 3, 0.01)
return string.format("%.15g|%.15g|%.15g|%d", ok1[1].vx, ws[1].vx, inf[1].vx, hits)`,
		},
		{
			name: "aliased_bodies_distinct_guard_parity",
			src: `
local sqrt = math.sqrt
local function advance(bodies, dt)
  for i = 1, #bodies do
    local bi = bodies[i]
    for j = i + 1, #bodies do
      local bj = bodies[j]
      local dx, dy, dz = bi.x - bj.x, bi.y - bj.y, bi.z - bj.z
      local d2 = dx * dx + dy * dy + dz * dz + 1.0
      local mag = dt / (d2 * sqrt(d2))
      bi.vx = bi.vx - dx * bj.mass * mag
      bi.vy = bi.vy - dy * bj.mass * mag
      bi.vz = bi.vz - dz * bj.mass * mag
      bj.vx = bj.vx + dx * bi.mass * mag
      bj.vy = bj.vy + dy * bi.mass * mag
      bj.vz = bj.vz + dz * bi.mass * mag
    end
  end
end
-- Warm with distinct bodies so Tier-2 compiles with RMW promotion + distinct guard
local b1 = {x=0.0, y=0.0, z=0.0, vx=0.1, vy=0.2, vz=0.3, mass=1.0}
local b2 = {x=1.0, y=2.0, z=3.0, vx=-0.1, vy=0.4, vz=-0.2, mass=2.0}
local b3 = {x=-2.0, y=1.5, z=-1.0, vx=0.3, vy=-0.3, vz=0.1, mass=0.5}
local distinct = {b1, b2, b3}
for _ = 1, 300 do advance(distinct, 0.01) end
-- Now pass aliased array {b1, b2, b1}: distinct guard MUST reject and match PUC bit-for-bit!
local aliased = {b1, b2, b1}
for _ = 1, 50 do advance(aliased, 0.01) end
return string.format("%.15g,%.15g,%.15g,%.15g", b1.vx, b1.vy, b2.vx, b3.vz)`,
		},
		{
			name: "poll_and_hook_stress_parity",
			src: `
local sqrt = math.sqrt
local function advance(bodies, dt)
  for i = 1, #bodies do
    local bi = bodies[i]
    for j = i + 1, #bodies do
      local bj = bodies[j]
      local dx, dy, dz = bi.x - bj.x, bi.y - bj.y, bi.z - bj.z
      local d2 = dx * dx + dy * dy + dz * dz + 1.0
      local mag = dt / (d2 * sqrt(d2))
      bi.vx = bi.vx - dx * bj.mass * mag
      bi.vy = bi.vy - dy * bj.mass * mag
      bi.vz = bi.vz - dz * bj.mass * mag
      bj.vx = bj.vx + dx * bi.mass * mag
      bj.vy = bj.vy + dy * bi.mass * mag
      bj.vz = bj.vz + dz * bi.mass * mag
    end
  end
end
local bodies = {
  {x=0.0, y=0.0, z=0.0, vx=0.1, vy=0.2, vz=0.3, mass=1.0},
  {x=1.0, y=2.0, z=3.0, vx=-0.1, vy=0.4, vz=-0.2, mass=2.0},
  {x=-2.0, y=1.5, z=-1.0, vx=0.3, vy=-0.3, vz=0.1, mass=0.5},
  {x=0.5, y=-1.5, z=2.0, vx=0.2, vy=-0.1, vz=0.4, mass=1.5},
  {x=-1.0, y=-0.5, z=-2.5, vx=-0.2, vy=0.3, vz=-0.4, mass=0.8},
}
-- Run enough iterations to trigger many VM poll boundaries across the inner loop
for _ = 1, 6000 do advance(bodies, 0.01) end
-- Also exercise a count hook interrupting mid-loop
local hooks = 0
debug.sethook(function() hooks = hooks + 1 end, "", 37)
for _ = 1, 40 do advance(bodies, 0.01) end
debug.sethook()
return string.format("%.15g,%.15g,%.15g,%.15g,%d", bodies[1].vx, bodies[2].vy, bodies[3].vz, bodies[5].vx, hooks > 0 and 1 or 0)`,
		},
		{
			name: "post_inner_loop_read_and_write_rmw_slot_parity",
			src: `
local sqrt = math.sqrt
local function advance_damp(bodies, dt)
  local sum = 0.0
  for i = 1, #bodies do
    local bi = bodies[i]
    for j = i + 1, #bodies do
      local bj = bodies[j]
      local dx, dy, dz = bi.x - bj.x, bi.y - bj.y, bi.z - bj.z
      local d2 = dx * dx + dy * dy + dz * dz + 1.0
      local mag = dt / (d2 * sqrt(d2))
      bi.vx = bi.vx - dx * bj.mass * mag
      bi.vy = bi.vy - dy * bj.mass * mag
      bi.vz = bi.vz - dz * bj.mass * mag
      bj.vx = bj.vx + dx * bi.mass * mag
      bj.vy = bj.vy + dy * bi.mass * mag
      bj.vz = bj.vz + dz * bi.mass * mag
    end
    sum = sum + bi.vx
    bi.vx = bi.vx * 0.5
  end
  return sum
end
local bodies = {
  {x=0.0, y=0.0, z=0.0, vx=0.5, vy=0.2, vz=0.3, mass=1.0},
  {x=1.0, y=2.0, z=3.0, vx=-0.4, vy=0.4, vz=-0.2, mass=2.0},
  {x=-2.0, y=1.5, z=-1.0, vx=0.3, vy=-0.3, vz=0.1, mass=0.5},
  {x=0.5, y=-1.5, z=2.0, vx=0.2, vy=-0.1, vz=0.4, mass=1.5},
}
local total = 0.0
for _ = 1, 300 do total = total + advance_damp(bodies, 0.01) end
return string.format("%.15g,%.15g,%.15g,%.15g", total, bodies[1].vx, bodies[2].vx, bodies[4].vx)`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			runLua3Way(t, tc.name, tc.src)
			if lua55 := `D:\moeluajitlab\work35\lua55.exe`; fileExists(lua55) {
				wantOut, err := exec.Command(lua55, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput()
				if err != nil {
					t.Fatalf("%s lua55 failed: %v\n%s", tc.name, err, string(wantOut))
				}
				got, err := runLuaProgram(t, tc.src, true)
				if err != nil {
					t.Fatalf("%s jit failed: %v", tc.name, err)
				}
				if strings.TrimSpace(got) != strings.TrimSpace(string(wantOut)) {
					t.Fatalf("%s PUC mismatch:\ngot:  %q\nwant: %q", tc.name, strings.TrimSpace(got), strings.TrimSpace(string(wantOut)))
				}
			}
		})
	}
}
