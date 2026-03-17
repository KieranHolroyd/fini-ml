package modelrunner

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
)

type EventScorer interface {
	ScoreEvent(ctx context.Context, payload []byte, pretty bool) ([]byte, error)
}

type SubprocessScorer struct {
	modelPath    string
	scorerExec   string
	scorerModule string
	threshold    *float64
}

func NewSubprocessScorer(config Config) (*SubprocessScorer, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	return &SubprocessScorer{
		modelPath:    config.ModelPath,
		scorerExec:   config.ScorerExec,
		scorerModule: config.ScorerModule,
		threshold:    config.Threshold,
	}, nil
}

func (s *SubprocessScorer) ScoreEvent(ctx context.Context, payload []byte, pretty bool) ([]byte, error) {
	cmd := exec.CommandContext(ctx, s.scorerExec, s.commandArgs(pretty)...)
	cmd.Stdin = bytes.NewReader(payload)

	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		stderrText := strings.TrimSpace(stderr.String())
		if stderrText == "" {
			return nil, fmt.Errorf("scorer command failed: %w", err)
		}
		return nil, fmt.Errorf("scorer command failed: %w: %s", err, stderrText)
	}
	return stdout.Bytes(), nil
}

func (s *SubprocessScorer) commandArgs(pretty bool) []string {
	args := make([]string, 0, 8)
	if strings.TrimSpace(s.scorerModule) != "" {
		args = append(args, "-m", s.scorerModule)
	}
	args = append(args, "score-event", "--model-path", s.modelPath)
	if s.threshold != nil {
		args = append(args, "--threshold", strconv.FormatFloat(*s.threshold, 'f', -1, 64))
	}
	if pretty {
		args = append(args, "--pretty")
	}
	return args
}
