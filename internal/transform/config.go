package transform

import (
	"fmt"
	"strings"
)

type Config struct {
	InputDir          string
	OutputPath        string
	Workers           int
	QueueSize         int
	FlushRows         int
	LogInterval       int64
	MinPayloadBytes   int
	AllowedEventNames []string
}

type Stats struct {
	FilesDiscovered int
	FilesProcessed  int64
	FilesSkipped    int64
	RowsRead        int64
	RowsWritten     int64
	OutputPath      string
}

func (c Config) validate() error {
	if strings.TrimSpace(c.InputDir) == "" {
		return fmt.Errorf("input-dir is required")
	}
	if strings.TrimSpace(c.OutputPath) == "" {
		return fmt.Errorf("output-path is required")
	}
	if c.Workers < 1 {
		return fmt.Errorf("workers must be >= 1")
	}
	if c.QueueSize < 1 {
		return fmt.Errorf("queue-size must be >= 1")
	}
	if c.FlushRows < 1 {
		return fmt.Errorf("flush-rows must be >= 1")
	}
	if c.LogInterval < 0 {
		return fmt.Errorf("log-interval must be >= 0")
	}
	if c.MinPayloadBytes < 0 {
		return fmt.Errorf("min-payload-bytes must be >= 0")
	}
	return nil
}
