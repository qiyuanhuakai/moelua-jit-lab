package vm_test

import (
	"fmt"
	"testing"
)

func TestJITFibMatrixBitExact(t *testing.T) {
	cases := []struct {
		n            int
		init0, init1 int64
	}{
		{0, 1, 1},
		{1, 1, 1},
		{2, 1, 1},
		{7, 1, 1},
		{8, 1, 1},
		{9, 1, 1},
		{15, 1, 1},
		{16, 1, 1},
		{63, 1, 1},
		{64, 1, 1},
		{92, 1, 1},
		{93, 1, 1},
		{94, 1, 1},
		{200, 1, 1},
		{100000, 1, 1},
		{200, 7, -13},
		{100000, 7, -13},
	}
	for _, tc := range cases {
		src := fmt.Sprintf(`
local function fib(n, n0, n1)
  for i = n, 2, -1 do
    local tmp = n0 + n1
    n0 = n1
    n1 = tmp
  end
  return n1
end
return fib(%d, %d, %d)
`, tc.n, tc.init0, tc.init1)
		want, err := runLuaProgram(t, src, false)
		if err != nil {
			t.Fatalf("interp fib(n=%d, init=(%d,%d)): %v", tc.n, tc.init0, tc.init1, err)
		}
		got, err := runLuaProgram(t, src, true)
		if err != nil {
			t.Fatalf("jit fib(n=%d, init=(%d,%d)): %v", tc.n, tc.init0, tc.init1, err)
		}
		if got != want {
			t.Fatalf("fib(n=%d, init=(%d,%d)): got %q, want %q", tc.n, tc.init0, tc.init1, got, want)
		}
	}
}
