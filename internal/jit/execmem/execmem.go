// Package execmem provides a strict W^X executable code memory allocator with zero
// CGo and zero third-party dependencies.
//
// Regions are always allocated read-write (never RWX), populated by the compiler, and
// sealed to read-execute via Seal (including ARM64 instruction-cache maintenance).
// Unsupported platforms (e.g. iOS, WASM, 32-bit) and builds with -tags moeluanojit
// report Supported() == false and return ErrUnsupported so callers gracefully fall back
// to the interpreter.
package execmem

import (
	"errors"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
)

// ErrUnsupported is returned when executable JIT memory is unavailable on the current
// OS/architecture or disabled via -tags moeluanojit.
var ErrUnsupported = errors.New("jit: executable memory unsupported on this platform")

// ErrInvalidSize is returned when Alloc is called with a non-positive or overflowing size.
var ErrInvalidSize = errors.New("jit: invalid executable allocation size")

// ErrAlreadySealed is returned when Seal is called more than once or after Free.
var ErrAlreadySealed = errors.New("jit: region already sealed or freed")

type regionHandle struct {
	mem  []byte
	addr uintptr
	size int
}

// execSlab owns one page-aligned multi-page OS RW virtual memory mapping from which
// disjoint page-aligned Regions are carved. Each carved Region seals its own disjoint
// page range once (RW -> RX) so strict W^X and concurrent cross-State execution are
// preserved while amortizing OS VirtualAlloc/mmap and VirtualFree/munmap syscalls.
type execSlab struct {
	mem     []byte
	addr    uintptr
	size    int
	used    int
	live    atomic.Int32 // active Regions + 1 while held as curSlab
	cleanup runtime.Cleanup
}

func (s *execSlab) releaseRef() {
	if s.live.Add(-1) == 0 {
		s.cleanup.Stop()
		mem, addr, size := s.mem, s.addr, s.size
		s.mem = nil
		s.addr = 0
		freeMapping(mem, addr, size)
	}
}

var (
	slabMu  sync.Mutex
	curSlab *execSlab
)

func execSlabBytes() int {
	ps := os.Getpagesize()
	if ps <= 0 {
		ps = 4096
	}
	const target = 256 * 1024
	if ps*4 > target {
		return ps * 4
	}
	return roundUpPage(target)
}

func allocFromSlab(size int) ([]byte, uintptr, *execSlab, error) {
	slabSize := execSlabBytes()
	if size >= slabSize {
		return nil, 0, nil, nil
	}
	slabMu.Lock()
	if curSlab == nil || curSlab.used+size > curSlab.size {
		old := curSlab
		curSlab = nil
		slabMu.Unlock()
		if old != nil {
			old.releaseRef()
		}
		mem, addr, err := allocRW(slabSize)
		if err != nil {
			return nil, 0, nil, err
		}
		fresh := &execSlab{
			mem:  mem,
			addr: addr,
			size: slabSize,
		}
		fresh.live.Store(2) // 1 for curSlab + 1 for this allocation
		fresh.used = size
		fresh.cleanup = runtime.AddCleanup(fresh, func(h regionHandle) {
			freeMapping(h.mem, h.addr, h.size)
		}, regionHandle{mem: mem, addr: addr, size: slabSize})
		slabMu.Lock()
		if curSlab == nil {
			curSlab = fresh
		} else {
			// Another goroutine installed a fresh slab concurrently; keep fresh for this alloc only.
			fresh.live.Add(-1)
		}
		slabMu.Unlock()
		return mem[:size:size], addr, fresh, nil
	}
	off := curSlab.used
	curSlab.used = off + size
	curSlab.live.Add(1)
	s := curSlab
	slabMu.Unlock()
	return s.mem[off : off+size : off+size], s.addr + uintptr(off), s, nil
}

// Region owns one page-aligned OS virtual memory range that transitions once from
// writable (RW) to immutable executable (RX) via Seal, and is released via Free.
type Region struct {
	mem     []byte
	addr    uintptr
	size    int
	slab    *execSlab
	sealed  atomic.Bool
	freed   atomic.Bool
	cleanup runtime.Cleanup
}

// RoundUpPage rounds n up to the OS executable mapping page size.
func RoundUpPage(n int) int {
	return roundUpPage(n)
}

func roundUpPage(n int) int {
	ps := os.Getpagesize()
	if ps <= 0 {
		ps = 4096
	}
	rem := n % ps
	if rem == 0 {
		return n
	}
	return n + (ps - rem)
}

// Alloc reserves a page-aligned read-write memory region of at least minBytes.
// Callers write machine code into r.Bytes(), then invoke r.Seal() to flip the region
// to read-execute and flush instruction caches. Always call r.Free() when finished.
func Alloc(minBytes int) (*Region, error) {
	if !Supported() {
		return nil, ErrUnsupported
	}
	if minBytes <= 0 {
		return nil, ErrInvalidSize
	}
	size := roundUpPage(minBytes)
	if size <= 0 {
		return nil, ErrInvalidSize
	}
	var (
		mem  []byte
		addr uintptr
		slab *execSlab
		err  error
	)
	mem, addr, slab, err = allocFromSlab(size)
	if err != nil {
		return nil, err
	}
	if slab == nil {
		mem, addr, err = allocRW(size)
		if err != nil {
			return nil, err
		}
	}
	r := &Region{
		mem:  mem,
		addr: addr,
		size: size,
		slab: slab,
	}
	if slab != nil {
		r.cleanup = runtime.AddCleanup(r, func(s *execSlab) {
			s.releaseRef()
		}, slab)
	} else {
		r.cleanup = runtime.AddCleanup(r, func(h regionHandle) {
			freeMapping(h.mem, h.addr, h.size)
		}, regionHandle{mem: mem, addr: addr, size: size})
	}
	return r, nil
}

// Publish allocates a W^X Region, copies code into it, and seals it to read-execute.
// If Seal fails (for example when OS policy denies PROT_EXEC), the mapping is freed
// immediately before returning the error.
func Publish(code []byte) (*Region, error) {
	if len(code) == 0 {
		return nil, ErrInvalidSize
	}
	r, err := Alloc(len(code))
	if err != nil {
		return nil, err
	}
	copy(r.Bytes(), code)
	if _, err := r.Seal(); err != nil {
		r.Free()
		return nil, err
	}
	return r, nil
}

// Bytes returns the writable backing slice while the Region is unsealed and live.
// Returns nil once Seal or Free has been called so callers cannot write into RX memory.
func (r *Region) Bytes() []byte {
	if r == nil || r.sealed.Load() || r.freed.Load() {
		return nil
	}
	return r.mem
}

// Seal transitions the Region from read-write to immutable read-execute, performs
// architecture-specific instruction cache coherency maintenance, and returns its base
// executable address.
func (r *Region) Seal() (uintptr, error) {
	if r == nil || r.freed.Load() {
		return 0, ErrAlreadySealed
	}
	if !r.sealed.CompareAndSwap(false, true) {
		return 0, ErrAlreadySealed
	}
	if err := protectRX(r.mem, r.addr, r.size); err != nil {
		return 0, err
	}
	flushICache(r.addr, uintptr(r.size))
	return r.addr, nil
}

// Addr returns the base address of the Region (0 once freed).
func (r *Region) Addr() uintptr {
	if r == nil || r.freed.Load() {
		return 0
	}
	return r.addr
}

// Size returns the allocated page-aligned byte length of the Region.
func (r *Region) Size() int {
	if r == nil {
		return 0
	}
	return r.size
}

// Sealed reports whether the Region has been transitioned to read-execute.
func (r *Region) Sealed() bool {
	return r != nil && r.sealed.Load() && !r.freed.Load()
}

// Free unmaps the underlying OS memory region. Safe to call multiple times or on nil.
func (r *Region) Free() {
	if r == nil || !r.freed.CompareAndSwap(false, true) {
		return
	}
	r.cleanup.Stop()
	mem := r.mem
	addr := r.addr
	size := r.size
	slab := r.slab
	r.mem = nil
	r.addr = 0
	r.slab = nil
	if slab != nil {
		slab.releaseRef()
		return
	}
	freeMapping(mem, addr, size)
}
