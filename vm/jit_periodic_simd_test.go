//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import "testing"

func TestJITPeriodicAddFArrSIMDParityAndGating(t *testing.T) {
	tests := []struct {
		name             string
		src              string
		expectR4Exec     bool
		expectR4Fallback bool
	}{
		{
			name: "stride1_dyadic_exact_and_live_xmm",
			src: `
local a = {}
for i = 1, 1024 do a[i] = 1.5 end
local s, k1, k2, k3 = 0.0, 2.25, 3.5, 4.75
for i = 1, 100000 do
  s = s + a[(i - 1) % 1024 + 1]
end
return string.format("%.17g|%.17g|%.17g|%.17g", s, k1, k2, k3)`,
			expectR4Exec: true,
		},
		{
			name: "stride2_dyadic_exact_ignores_even_non_dyadic",
			src: `
local a = {}
for i = 1, 2048 do a[i] = (i % 2 == 1) and 1.25 or 0.1 end
local s = 0.0
for i = 1, 100000 do
  s = s + a[((i - 1) * 2) % 2048 + 1]
end
return string.format("%.17g", s)`,
			expectR4Exec: true,
		},
		{
			name: "stride1_mixed_with_zero",
			src: `
local a = {}
for i = 1, 16 do a[i] = (i % 4 == 0) and 0.0 or 1.5 end
local s = 0.0
for i = 1, 100000 do
  s = s + a[(i - 1) % 16 + 1]
end
return string.format("%.17g", s)`,
			expectR4Exec: true,
		},
		{
			name: "stride1_non_dyadic_fallback",
			src: `
local a = {}
for i = 1, 16 do a[i] = 0.1 end
local s = 0.0
for i = 1, 100000 do
  s = s + a[(i - 1) % 16 + 1]
end
return string.format("%.17g", s)`,
			expectR4Fallback: true,
		},
		{
			name: "stride2_mixed_exponents_fallback",
			src: `
local a = {}
for i = 1, 32 do a[i] = (i == 3) and 4.0 or 1.5 end
local s = 0.0
for i = 1, 100000 do
  s = s + a[((i - 1) * 2) % 32 + 1]
end
return string.format("%.17g", s)`,
			expectR4Fallback: true,
		},
		{
			name: "stride1_neg_zero_nan_inf_fallback",
			src: `
local function run(special)
  local a = {}
  for i = 1, 8 do a[i] = 1.5 end
  if special == 1 then a[5] = -0.0
  elseif special == 2 then a[5] = 0.0 / 0.0
  elseif special == 3 then a[5] = math.huge
  end
  local s = 0.0
  for i = 1, 40000 do
    s = s + a[(i - 1) % 8 + 1]
  end
  if s ~= s then return "nan" end
  if s == 0.0 and 1.0 / s < 0 then return "-0" end
  return string.format("%.17g", s)
end
return run(1) .. "|" .. run(2) .. "|" .. run(3)`,
			expectR4Fallback: true,
		},
		{
			name: "stride1_small_period_4_and_8_sign_mix",
			src: `
local a = {}
for i = 1, 8 do a[i] = (i % 2 == 0) and -1.25 or 1.75 end
local s = 0.0
for i = 1, 100000 do
  s = s + a[(i - 1) % 8 + 1]
end
return string.format("%.17g", s)`,
			expectR4Exec: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			verifyAlgModesAndPUC(t, tc.name, tc.src, false, tc.expectR4Exec, tc.expectR4Fallback)
		})
	}
}
