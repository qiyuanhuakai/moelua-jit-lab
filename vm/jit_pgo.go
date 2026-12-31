//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

const (
	pgoMagic   = "MJL-PGO"
	pgoVersion = 1
	maxPGOProtos = 4096
)

var (
	errInvalidPGOProfile = errors.New("moelua: invalid or corrupted PGO profile")
)

// PGOProtoHint stores state-independent, guard-checked Tier-2 compile hints for one
// prototype keyed strictly by normalized bytecode SHA-256 (zero names/line numbers).
// State-local Arena ObjRefs (such as ShapeRef) are intentionally never stored.
type PGOProtoHint struct {
	Hash            string         `json:"hash"`
	NumParams       uint8          `json:"num_params"`
	MaxStack        uint8          `json:"max_stack"`
	IsVararg        bool           `json:"is_vararg"`
	CodeLen         int            `json:"code_len"`
	ObservedNatives uint16         `json:"observed_natives,omitempty"`
	ArrKinds        map[uint8]uint8 `json:"arr_kinds,omitempty"`
	UpvalArrs       map[int]uint8  `json:"upval_arrs,omitempty"`
	HotLoopPCs      []int          `json:"hot_loop_pcs,omitempty"`
	HasOptLoops     bool           `json:"has_opt_loops,omitempty"`
	Tier2Hits       uint32         `json:"tier2_hits,omitempty"`
}

// PGOProfile holds a persistent, goroutine-shareable (once snapshotted) set of
// bytecode-hash-keyed Tier-2 compile hints.
type PGOProfile struct {
	Magic    string                   `json:"magic"`
	Version  int                      `json:"version"`
	Checksum string                   `json:"checksum"`
	Protos   map[string]*PGOProtoHint `json:"protos"`
}

// pgoProtoHash computes a normalized SHA-256 over a prototype's executable semantics:
// signature flags, instruction words, constant kinds/values, and upvalue descriptors.
// Source filenames, line info, and variable names are excluded intentionally.
func pgoProtoHash(p *bytecode.Proto) string {
	if p == nil {
		return ""
	}
	h := sha256.New()
	var hdr [16]byte
	hdr[0] = p.NumParams
	hdr[1] = p.MaxStackSize
	if p.IsVararg() {
		hdr[2] = 1
	}
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(len(p.Code)))
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(len(p.Consts)))
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(len(p.Upvalues)))
	h.Write(hdr[:])

	var buf [12]byte
	for _, ins := range p.Code {
		binary.LittleEndian.PutUint32(buf[:4], uint32(ins))
		h.Write(buf[:4])
	}
	for _, k := range p.Consts {
		buf[0] = byte(k.Kind)
		h.Write(buf[:1])
		switch k.Kind {
		case bytecode.ConstInt:
			binary.LittleEndian.PutUint64(buf[:8], uint64(k.Int))
			h.Write(buf[:8])
		case bytecode.ConstFloat:
			binary.LittleEndian.PutUint64(buf[:8], math.Float64bits(k.Float))
			h.Write(buf[:8])
		case bytecode.ConstString:
			var isShort byte
			if k.IsShort {
				isShort = 1
			}
			buf[0] = isShort
			binary.LittleEndian.PutUint32(buf[1:5], uint32(len(k.Str)))
			h.Write(buf[:5])
			h.Write([]byte(k.Str))
		}
	}
	for _, uv := range p.Upvalues {
		buf[0] = uv.InStack
		buf[1] = uv.Idx
		buf[2] = uv.Kind
		h.Write(buf[:3])
	}
	sum := h.Sum(nil)
	return hex.EncodeToString(sum)
}

func validPGOArrKind(ak uint8) bool {
	k := arrKind(ak)
	return k == arrInt || k == arrFloat || k == arrBool || k == arrGeneric
}

func computePGOChecksum(protos map[string]*PGOProtoHint) string {
	keys := make([]string, 0, len(protos))
	for k := range protos {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	h := sha256.New()
	for _, k := range keys {
		hint := protos[k]
		if hint == nil {
			continue
		}
		raw, _ := json.Marshal(hint)
		h.Write([]byte(k))
		h.Write([]byte{0})
		h.Write(raw)
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func clonePGOHint(src *PGOProtoHint) *PGOProtoHint {
	if src == nil {
		return nil
	}
	dst := *src
	if len(src.ArrKinds) > 0 {
		dst.ArrKinds = make(map[uint8]uint8, len(src.ArrKinds))
		for k, v := range src.ArrKinds {
			dst.ArrKinds[k] = v
		}
	}
	if len(src.UpvalArrs) > 0 {
		dst.UpvalArrs = make(map[int]uint8, len(src.UpvalArrs))
		for k, v := range src.UpvalArrs {
			dst.UpvalArrs[k] = v
		}
	}
	if len(src.HotLoopPCs) > 0 {
		dst.HotLoopPCs = slices.Clone(src.HotLoopPCs)
	}
	return &dst
}

// Clone returns an independent deep copy of p safe for sharing into another State.
func (p *PGOProfile) Clone() *PGOProfile {
	if p == nil {
		return nil
	}
	out := &PGOProfile{
		Magic:    pgoMagic,
		Version:  pgoVersion,
		Checksum: p.Checksum,
		Protos:   make(map[string]*PGOProtoHint, len(p.Protos)),
	}
	for k, v := range p.Protos {
		out.Protos[k] = clonePGOHint(v)
	}
	return out
}

func (p *PGOProfile) lookup(proto *bytecode.Proto) *PGOProtoHint {
	if p == nil || proto == nil || len(p.Protos) == 0 {
		return nil
	}
	key := pgoProtoHash(proto)
	hint, ok := p.Protos[key]
	if !ok || hint == nil {
		return nil
	}
	if hint.NumParams != proto.NumParams ||
		hint.MaxStack != proto.MaxStackSize ||
		hint.IsVararg != proto.IsVararg() ||
		hint.CodeLen != len(proto.Code) {
		return nil
	}
	return hint
}

func (p *PGOProfile) recordProto(proto *bytecode.Proto, observedNatives uint16, arrKinds map[uint8]uint8, upvalArrs map[int]uint8, hasOptLoops bool, bumpHit bool) {
	if p == nil || proto == nil || len(proto.Code) == 0 {
		return
	}
	if p.Protos == nil {
		p.Protos = make(map[string]*PGOProtoHint, 16)
	}
	key := pgoProtoHash(proto)
	hint := p.Protos[key]
	if hint == nil {
		if len(p.Protos) >= maxPGOProtos {
			return
		}
		hint = &PGOProtoHint{
			Hash:      key,
			NumParams: proto.NumParams,
			MaxStack:  proto.MaxStackSize,
			IsVararg:  proto.IsVararg(),
			CodeLen:   len(proto.Code),
		}
		for _, c := range ir.DiscoverLoops(proto) {
			if c.EntryPC >= 0 && c.EntryPC < len(proto.Code) {
				hint.HotLoopPCs = append(hint.HotLoopPCs, c.EntryPC)
			}
		}
		p.Protos[key] = hint
	}
	hint.ObservedNatives |= observedNatives
	if hasOptLoops {
		hint.HasOptLoops = true
	}
	if bumpHit {
		hint.Tier2Hits++
	}
	for slot, ak := range arrKinds {
		if int(slot) < int(proto.MaxStackSize) && validPGOArrKind(ak) {
			if hint.ArrKinds == nil {
				hint.ArrKinds = make(map[uint8]uint8, 4)
			}
			hint.ArrKinds[slot] = ak
		}
	}
	for uv, ak := range upvalArrs {
		if uv >= 0 && uv < len(proto.Upvalues) && validPGOArrKind(ak) {
			if hint.UpvalArrs == nil {
				hint.UpvalArrs = make(map[int]uint8, 4)
			}
			hint.UpvalArrs[uv] = ak
		}
	}
}

func (s *State) ensureJITStateForPGO() *jitState {
	if s.jit == nil {
		if s.memLimit > 0 && !s.mem.CanFit(jitStateHeaderBytes) {
			return nil
		}
		s.jit = &jitState{metaBytes: jitStateHeaderBytes}
		s.mem.AdjustMetadata(jitStateHeaderBytes)
	}
	return s.jit
}

// EnablePGOTracking enables recording full observed Tier-2 array-kind and native-hint
// feedback during execution for subsequent ExportPGOProfile / SnapshotPGOProfile calls.
func (s *State) EnablePGOTracking() {
	if j := s.ensureJITStateForPGO(); j != nil {
		if j.pgoRecord == nil {
			j.pgoRecord = &PGOProfile{
				Magic:   pgoMagic,
				Version: pgoVersion,
				Protos:  make(map[string]*PGOProtoHint, 16),
			}
		}
	}
}

// SnapshotPGOProfile returns a deep-copied, State-independent PGOProfile containing
// recorded feedback plus hints harvested from live compiled protos in s.
func (s *State) SnapshotPGOProfile() *PGOProfile {
	out := &PGOProfile{
		Magic:   pgoMagic,
		Version: pgoVersion,
		Protos:  make(map[string]*PGOProtoHint, 16),
	}
	if s.jit != nil && s.jit.pgoRecord != nil {
		for k, v := range s.jit.pgoRecord.Protos {
			out.Protos[k] = clonePGOHint(v)
		}
	}
	if s.jit != nil {
		for idx, f := range s.jit.funcs {
			if f == nil || f.proto == nil {
				continue
			}
			var bpObs uint16
			if idx > 0 && idx < len(s.protos) && s.protos[idx] != nil {
				bpObs = s.protos[idx].observedNatives
			}
			obs := f.observedNatives | bpObs
			var ak map[uint8]uint8
			var ua map[int]uint8
			for i := range f.depArrCount {
				dep := f.depArrKinds[i]
				if !validPGOArrKind(uint8(dep.kind)) {
					continue
				}
				if dep.isUpval {
					if ua == nil {
						ua = make(map[int]uint8, 4)
					}
					ua[int(dep.idx)] = uint8(dep.kind)
				} else {
					if ak == nil {
						ak = make(map[uint8]uint8, 4)
					}
					ak[dep.idx] = uint8(dep.kind)
				}
			}
			if f.tier >= 2 || obs != 0 || len(ak) > 0 || len(ua) > 0 {
				out.recordProto(f.proto, obs, ak, ua, f.depArrCount > 0, f.tier >= 2)
			}
		}
	}
	for idx := 1; idx < len(s.protos); idx++ {
		bp := s.protos[idx]
		if bp == nil || bp.proto == nil || bp.observedNatives == 0 {
			continue
		}
		out.recordProto(bp.proto, bp.observedNatives, nil, nil, false, false)
	}
	out.Checksum = computePGOChecksum(out.Protos)
	return out
}

// ExportPGOProfile serializes the State's PGO hints (keyed strictly by normalized
// bytecode SHA-256) into a checksummed JSON payload.
func (s *State) ExportPGOProfile() ([]byte, error) {
	prof := s.SnapshotPGOProfile()
	return json.Marshal(prof)
}

// DecodePGOProfile parses and strictly validates a serialized PGO profile.
// Corrupt, truncated, mismatched-checksum, or out-of-range entries are rejected cleanly.
func DecodePGOProfile(data []byte) (*PGOProfile, error) {
	if len(data) == 0 {
		return nil, errInvalidPGOProfile
	}
	var prof PGOProfile
	if err := json.Unmarshal(data, &prof); err != nil {
		return nil, fmt.Errorf("%w: %v", errInvalidPGOProfile, err)
	}
	if prof.Magic != pgoMagic || prof.Version != pgoVersion {
		return nil, errInvalidPGOProfile
	}
	if len(prof.Protos) > maxPGOProtos {
		return nil, errInvalidPGOProfile
	}
	for k, hint := range prof.Protos {
		if hint == nil || hint.Hash != k || len(k) != 64 || hint.CodeLen < 0 {
			return nil, errInvalidPGOProfile
		}
		if _, err := hex.DecodeString(k); err != nil {
			return nil, errInvalidPGOProfile
		}
		for slot, ak := range hint.ArrKinds {
			if int(slot) >= int(hint.MaxStack) || !validPGOArrKind(ak) {
				return nil, errInvalidPGOProfile
			}
		}
		for uv, ak := range hint.UpvalArrs {
			if uv < 0 || uv >= 256 || !validPGOArrKind(ak) {
				return nil, errInvalidPGOProfile
			}
		}
		for _, pc := range hint.HotLoopPCs {
			if pc < 0 || pc >= hint.CodeLen {
				return nil, errInvalidPGOProfile
			}
		}
	}
	if computePGOChecksum(prof.Protos) != prof.Checksum {
		return nil, errInvalidPGOProfile
	}
	return &prof, nil
}

// LoadPGOProfile installs an in-process PGOProfile clone onto s for subsequent
// Tier-2 compilations. All hints remain protected by runtime guards.
func (s *State) LoadPGOProfile(prof *PGOProfile) {
	if prof == nil {
		return
	}
	j := s.ensureJITStateForPGO()
	if j == nil {
		return
	}
	j.pgo = prof.Clone()
}

// ImportPGOProfile validates and installs a serialized PGO profile onto s.
// Returns an error without mutating s if data is invalid or corrupted.
func (s *State) ImportPGOProfile(data []byte) error {
	prof, err := DecodePGOProfile(data)
	if err != nil {
		return err
	}
	j := s.ensureJITStateForPGO()
	if j == nil {
		return nil
	}
	j.pgo = prof
	return nil
}

func (j *jitState) maybeLoadPGOFromEnv() {
	if j == nil || j.pgo != nil {
		return
	}
	if path := os.Getenv("MOELUA_JIT_PGO_LOAD"); path != "" {
		if data, err := os.ReadFile(path); err == nil {
			if prof, derr := DecodePGOProfile(data); derr == nil {
				j.pgo = prof
			}
		}
	}
	if os.Getenv("MOELUA_JIT_PGO_SAVE") != "" && j.pgoRecord == nil {
		j.pgoRecord = &PGOProfile{
			Magic:   pgoMagic,
			Version: pgoVersion,
			Protos:  make(map[string]*PGOProtoHint, 16),
		}
	}
}

func (s *State) maybeSavePGOToEnv() {
	if s == nil || s.jit == nil {
		return
	}
	path := os.Getenv("MOELUA_JIT_PGO_SAVE")
	if path == "" {
		return
	}
	data, err := s.ExportPGOProfile()
	if err != nil {
		return
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.WriteFile(path, data, 0o600)
		_ = os.Remove(tmp)
	}
}
