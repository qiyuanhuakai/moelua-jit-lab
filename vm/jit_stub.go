//go:build (!arm64 && !amd64) || moeluanojit || moeluafloatnil || moeluafaithful || moeluaregcheck

package vm

import (
	"errors"

	"github.com/yuchanns/moelua/internal/arena"
)

var errJITDisabled = errors.New("moelua: JIT and PGO are disabled in this build")

type jitFunc struct {
	tier         uint8
	hasFeedbackQ bool
}

type jitState struct {
	enabled        bool
	funcs          []*jitFunc
	singleByteRefs *[256]arena.ObjRef
}

func (j *jitState) invalidateTier2Deps(*State, *arena.Collector) {}
func (j *jitState) invalidateProto(*State, uint32)               {}
func (j *jitState) invalidateCallersOf(*State, uint32)           {}
func (j *jitState) shrinkTo(*State, int)                         {}

const (
	jitStateHeaderBytes = 0
	jitSlotBytes        = 0
	jitFuncStructBytes  = 0
)

func jitRuntimeAvailable() bool { return false }

// JITSupported reports whether the native JIT backend is supported in this build.
func JITSupported() bool { return false }

// SetJITEnabled is a no-op when the native JIT backend is excluded from this build.
func (s *State) SetJITEnabled(bool) {}

// JITEnabled always returns false when the native JIT backend is excluded from this build.
func (s *State) JITEnabled() bool { return false }

// SetJITSIMDEnabled is a no-op when the native JIT backend is excluded from this build.
func (s *State) SetJITSIMDEnabled(bool) {}

func (s *State) closeJIT() {}

func (s *State) jitMetaBytes() int64 { return 0 }

// PGOProtoHint is a stub matching the JIT-enabled PGO API surface without importing JIT/crypto/json packages.
type PGOProtoHint struct {
	Hash            string
	NumParams       uint8
	MaxStack        uint8
	IsVararg        bool
	CodeLen         int
	ObservedNatives uint16
	ArrKinds        map[uint8]uint8
	UpvalArrs       map[int]uint8
	HotLoopPCs      []int
	HasOptLoops     bool
	Tier2Hits       uint32
}

// PGOProfile is a stub matching the JIT-enabled PGO API surface without importing JIT/crypto/json packages.
type PGOProfile struct {
	Magic    string
	Version  int
	Checksum string
	Protos   map[string]*PGOProtoHint
}

// Clone returns nil when the native JIT backend is excluded from this build.
func (p *PGOProfile) Clone() *PGOProfile { return nil }

// EnablePGOTracking is a no-op when the native JIT backend is excluded from this build.
func (s *State) EnablePGOTracking() {}

// SnapshotPGOProfile returns nil when the native JIT backend is excluded from this build.
func (s *State) SnapshotPGOProfile() *PGOProfile { return nil }

// ExportPGOProfile returns an error when the native JIT backend is excluded from this build.
func (s *State) ExportPGOProfile() ([]byte, error) { return nil, errJITDisabled }

// DecodePGOProfile returns an error when the native JIT backend is excluded from this build.
func DecodePGOProfile([]byte) (*PGOProfile, error) { return nil, errJITDisabled }

// LoadPGOProfile is a no-op when the native JIT backend is excluded from this build.
func (s *State) LoadPGOProfile(*PGOProfile) {}

// ImportPGOProfile returns an error when the native JIT backend is excluded from this build.
func (s *State) ImportPGOProfile([]byte) error { return errJITDisabled }
