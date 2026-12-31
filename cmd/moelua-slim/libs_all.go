//go:build !moelualibbase

package main

import "github.com/yuchanns/moelua/vm"

const (
	slimLibMask = vm.LibAll
	slimLibName = "LibAll"
)
