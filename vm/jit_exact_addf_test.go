package vm_test

import "testing"

func TestJITExactAddFInv(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"dyadic_524288", "local x=1.5; local s=0.0; for i=1,524288 do s=s+x end; return s"},
		{"inexact_0.1", "local x=0.1; local s=0.0; for i=1,524288 do s=s+x end; return s"},
		{"cancel_to_zero", "local x=-0.5; local s=1.5; for i=1,3 do s=s+x end; return s"},
		{"cancel_to_zero_16", "local x=-0.5; local s=8.0; for i=1,16 do s=s+x end; return s"},
		{"neg_zero_pos", "local x=1.5; local s=-0.0; for i=1,100 do s=s+x end; return s"},
		{"neg_zero_zero", "local x=0.0; local s=-0.0; for i=1,100 do s=s+x end; return s"},
		{"large_exp_delta", "local x=0.5; local s=1e16; for i=1,1000 do s=s+x end; return s"},
		{"nan_inv", "local x=0.0/0.0; local s=0.0; for i=1,100 do s=s+x end; return s"},
		{"inf_inv", "local x=math.huge; local s=0.0; for i=1,100 do s=s+x end; return s"},
		{"neg_step", "local x=1.5; local s=0.0; for i=524288,1,-1 do s=s+x end; return s"},
		{"field_inv", "local o={x=1.5}; local x=o.x; local s=0.0; for i=1,524288 do s=s+x end; return s"},
		{"nested_inv", "local t={{x=1.5}}; local s=0.0; for i=1,524288 do s=s+t[1].x end; return s"},
		{"nested_field_inv", "local t={{x=1.5}}; local o={a=t}; local s=0.0; for i=1,524288 do s=s+o.a[1].x end; return s"},
		{"s0_98304_1.5", "local x=1.5; local s=98304.0; for i=1,524288 do s=s+x end; return s"},
		{"s0_131072_1.0", "local x=1.0; local s=131072.0; for i=1,524288 do s=s+x end; return s"},
		{"delta_neg2", "local x=4.0; local s=1.0 + 2^-32; for i=1,65536 do s=s+x end; return s"},
		{"delta_neg3", "local x=8.0; local s=1.0 + 2^-32; for i=1,65536 do s=s+x end; return s"},
		{"delta_pos34", "local x=1.0 + 2^-16; local s=2.0^34; for i=1,65536 do s=s+x end; return s"},
		{"delta_pos35", "local x=1.0 + 2^-16; local s=2.0^35; for i=1,65536 do s=s+x end; return s"},
		{"idx_liveout", "local x=1.5; local s=0.0; local last_i=0; for i=1,524288 do s=s+x; last_i=i end; return s + last_i"},
		{"periodic_stride1", "local a={}; for i=1,2048 do a[i]=1.5 end; local s=0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_stride2", "local a={}; for i=1,2048 do a[i]=1.5 end; local s=0.0; for i=1,524288 do s=s+a[((i-1)*2)%2048+1] end; return s"},
		{"periodic_mixed_same_exp", "local a={}; local v={1.5,1.25,1.75,1.0}; for i=1,2048 do a[i]=v[(i-1)%4+1] end; local s=0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_mixed_diff_exp", "local a={}; for i=1,2048 do a[i]=1.5 end; a[500]=100.0; local s=0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_inexact", "local a={}; for i=1,2048 do a[i]=0.1 end; local s=0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_remainder", "local a={}; for i=1,2048 do a[i]=1.5 end; local s=0.0; for i=1,524300 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_neg_zero", "local a={}; for i=1,2048 do a[i]=1.5 end; local s=-0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_nan_elem", "local a={}; for i=1,2048 do a[i]=1.5 end; a[7]=0.0/0.0; local s=0.0; for i=1,524288 do s=s+a[(i-1)%1024+1] end; return s"},
		{"periodic_start_7", "local a={}; local v={1.5,1.25,1.75,1.0}; for i=1,2048 do a[i]=v[(i-1)%4+1] end; local s=0.0; for i=7,524300 do s=s+a[(i-1)%1024+1] end; return s"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := "local function f()\n" + tc.body + "\nend\nlocal r = f()\nif r ~= r then return 'NaN' end\nlocal b = string.pack('>d', r)\nlocal t = {}\nfor i = 1, 8 do t[i] = string.format('%02x', string.byte(b, i)) end\nreturn table.concat(t)"
			off, err := runLuaProgram(t, src, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, src, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
			}
			if off != on {
				t.Fatalf("%s bit mismatch: off=%s on=%s", tc.name, off, on)
			}
		})
	}
}
