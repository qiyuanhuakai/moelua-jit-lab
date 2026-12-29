package vm_test

import "testing"

func checkP59Parity(t *testing.T, name, body string) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		off, err := runLuaProgram(t, body, false)
		if err != nil {
			t.Fatalf("off failed: %v", err)
		}
		on, err := runLuaProgram(t, body, true)
		if err != nil {
			t.Fatalf("on failed: %v", err)
		}
		if off != on {
			t.Fatalf("%s mismatch: off=%q on=%q", name, off, on)
		}
	})
}

func TestJITP59LinkedWalkInlining(t *testing.T) {
	checkP59Parity(t, "linked_walk_and_bailouts", `
local Element = {}
local function make(n)
	local e = nil
	for i = n, 1, -1 do
		local node = { val = i, next = e }
		setmetatable(node, { __index = Element })
		e = node
	end
	return e
end

local list = {}
function list:is_shorter_than(x, y)
	local x_tail, y_tail = x, y
	while y_tail do
		if not x_tail then
			return true
		end
		x_tail = x_tail.next
		y_tail = y_tail.next
	end
	return false
end

function list:check(x, y)
	return self:is_shorter_than(x, y)
end

local a = make(5)
local b = make(5)
local c = make(3)
local d = make(9)
local out = {}

-- Warm up into Tier-2 with leafPlanLinkedWalk inlining.
for i = 1, 200 do
	assert(list:check(c, a) == true)
	assert(list:check(a, c) == false)
	assert(list:check(a, b) == false)
	assert(list:check(a, d) == true)
	assert(list:check(nil, a) == true)
	assert(list:check(a, nil) == false)
	assert(list:check(nil, nil) == false)
end
out[#out+1] = "warm"

-- Cyclic x with long finite y (length 5000): exercises poll <= 1 -> lRestore bailout!
local cyc = { val = 99, next = nil }
cyc.next = cyc
setmetatable(cyc, { __index = Element })
local longY = make(5000)
assert(list:check(cyc, longY) == false)
out[#out+1] = "cyc"

-- Non-table bailout must remain semantically exact.
local mt = { __index = { next = nil } }
local proxy = setmetatable({}, mt)
assert(list:check(proxy, a) == true)
assert(list:check(a, proxy) == false)
out[#out+1] = "proxy"

-- Mutating Element.__index (protoEpoch bump) must invalidate the fast path.
local function make_plain(n)
	local e = nil
	for i = n, 1, -1 do
		e = { val = i, next = e }
	end
	return e
end
local tail = { val = 1, next = nil }
setmetatable(tail, { __index = Element })
Element.next = make_plain(4)
assert(list:check(tail, make_plain(3)) == false)
Element.next = nil
assert(list:check(tail, make_plain(3)) == true)
out[#out+1] = "epoch"

-- GC shape collection & reuse safety.
for r = 1, 5 do
	local x, y = make(6), make(10)
	for i = 1, 80 do
		assert(list:check(x, y) == true)
	end
	collectgarbage("collect")
end
out[#out+1] = "gc"
return table.concat(out, ",")
`)
}

func TestJITP59NestedRowVecAndDeopt(t *testing.T) {
	checkP59Parity(t, "nested_copy_daxpy_alias_short", `
local function darray(n)
	local t = {}
	for i = 1, n do t[i] = 0.0 end
	return t
end

local function matrix_copy(dst, src, m, n)
	for y = 1, m do
		local vd, vs = dst[y], src[y]
		for x = 1, n do vd[x] = vs[x] end
	end
end

local function elim(a, j, m, n)
	for i = j + 1, m do
		local vi, vj = a[i], a[j]
		local eij = vi[j]
		for k = j + 1, n do vi[k] = vi[k] - eij * vj[k] end
	end
end

local function elim_add(a, j, m, n)
	for i = j + 1, m do
		local vi, vj = a[i], a[j]
		local eij = vi[j]
		for k = j + 1, n do vi[k] = eij * vj[k] + vi[k] end
	end
end

local function make_mat(m, n)
	local a = {}
	for i = 1, m do
		local r = darray(n)
		for k = 1, n do r[k] = (i * 1.25 + k * 0.5) end
		a[i] = r
	end
	return a
end

local sum = 0.0
for _, n in ipairs({1, 2, 3, 4, 5, 7, 13, 17}) do
	local m = n
	local src = make_mat(m, n)
	local dst = make_mat(m, n)
	for iter = 1, 60 do
		matrix_copy(dst, src, m, n)
	end
	for y = 1, m do
		for x = 1, n do
			assert(dst[y][x] == src[y][x])
		end
	end
	if n >= 2 then
		for iter = 1, 60 do
			matrix_copy(dst, src, m, n)
			elim(dst, 1, m, n)
		end
		sum = sum + dst[m][n]
		matrix_copy(dst, src, m, n)
		elim_add(dst, 1, m, n)
		sum = sum + dst[m][n]
	end
end

-- Aliased rows must deopt cleanly and match exact scalar sequential semantics!
local a = make_mat(5, 9)
local b = make_mat(5, 9)
for iter = 1, 60 do
	elim(a, 1, 5, 9)
end
local shared = darray(9)
for k = 1, 9 do shared[k] = k * 1.5 end
b[1] = shared
b[3] = shared
local exp = {}
for k = 1, 9 do exp[k] = shared[k] end
do
	local eij = exp[1]
	for k = 2, 9 do exp[k] = exp[k] - eij * exp[k] end
end
elim(b, 1, 5, 9)
for k = 1, 9 do
	assert(b[3][k] == exp[k], "aliased row mismatch at k=" .. k)
	sum = sum + b[3][k]
end

-- Short row on later iteration must deopt without corrupting prior rows.
local c = make_mat(5, 9)
local short = darray(4)
for k = 1, 4 do short[k] = k * 0.25 end
c[4] = short
local ok = pcall(elim, c, 1, 5, 9)
assert(not ok)

-- Empty inner loop (j == n).
local d = make_mat(4, 4)
elim(d, 4, 4, 4)
elim(d, 3, 4, 4)
return string.format("%.17g", sum)
`)
}

func TestJITP59FloatNaNInnerWhileParity(t *testing.T) {
	checkP59Parity(t, "nan_inner_while", `
local function run_nan()
	local nan = 0/0
	local total = 0
	for outer = 1, 80 do
		local i = 0
		repeat
			i = i + 1
			total = total + 1
		until (i >= 3) or (outer == 70 and not (nan <= 0))
	end
	return total
end
return tostring(run_nan())
`)
}

func TestJITP59SparseGatherDotAndDeopt(t *testing.T) {
	checkP59Parity(t, "sparse_gather_dot_and_oob_deopt", `
local function sparse_mult(n, cycles, vy, val, row, col, vx)
	for p = 1, cycles do
		for r = 1, n do
			local sum = 0
			for i = row[r], row[r+1] - 1 do
				sum = sum + vx[col[i]] * val[i]
			end
			vy[r] = sum
		end
	end
end

local acc = 0.0
for _, nr in ipairs({1, 2, 3, 4, 5, 9, 17}) do
	local n = 16
	local nz = n * nr
	local vx, val, vy, col, row = {}, {}, {}, {}, {}
	for i = 1, n do vx[i] = i * 0.25 + 0.1 end
	for i = 1, nz do val[i] = i * 0.125 - 0.3 end
	for i = 1, n do vy[i] = 0.0 end
	row[1] = 1
	for r = 1, n do
		local rr = row[r]
		row[r+1] = rr + nr
		for i = 0, nr - 1 do
			col[rr+i] = (i % n) + 1
		end
	end
	sparse_mult(n, 40, vy, val, row, col, vx)
	for r = 1, n do acc = acc + vy[r] end

	-- OOB col[i] on a later row must deopt cleanly without corrupting prior rows.
	if nr == 5 then
		local vy2 = {}
		for i = 1, n do vy2[i] = -1.0 end
		col[row[7] + 2] = 9999
		local ok = pcall(sparse_mult, n, 1, vy2, val, row, col, vx)
		assert(not ok)
		for r = 1, 6 do assert(vy2[r] == vy[r]) end
		for r = 7, n do assert(vy2[r] == -1.0) end
	end
end
return string.format("%.17g", acc)
`)
}
