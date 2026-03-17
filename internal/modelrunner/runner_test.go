package modelrunner

import (
	"testing"
	"time"
)

func TestConfigValidate(t *testing.T) {
	config := Config{
		ModelPath:      "models/runs/20260317T120000Z/model.pkl",
		ScorerExec:     ".venv/bin/python",
		ScorerModule:   "fini_ml.score_cli",
		Host:           "127.0.0.1",
		Port:           8731,
		RequestTimeout: 30 * time.Second,
	}
	if err := config.Validate(); err != nil {
		t.Fatalf("Validate() error = %v", err)
	}
}

func TestCommandArgsUsesPythonModuleMode(t *testing.T) {
	threshold := 0.75
	scorer := &SubprocessScorer{
		modelPath:    "models/runs/run/model.pkl",
		scorerExec:   ".venv/bin/python",
		scorerModule: "fini_ml.score_cli",
		threshold:    &threshold,
	}

	got := scorer.commandArgs(true)
	want := []string{"-m", "fini_ml.score_cli", "score-event", "--model-path", "models/runs/run/model.pkl", "--threshold", "0.75", "--pretty"}
	if len(got) != len(want) {
		t.Fatalf("len(commandArgs()) = %d, want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("commandArgs()[%d] = %q, want %q; full=%v", i, got[i], want[i], got)
		}
	}
}

func TestCommandArgsUsesBinaryMode(t *testing.T) {
	scorer := &SubprocessScorer{
		modelPath:  "models/runs/run/model.pkl",
		scorerExec: "./dist/fini-ml-scorer",
	}

	got := scorer.commandArgs(false)
	want := []string{"score-event", "--model-path", "models/runs/run/model.pkl"}
	if len(got) != len(want) {
		t.Fatalf("len(commandArgs()) = %d, want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("commandArgs()[%d] = %q, want %q; full=%v", i, got[i], want[i], got)
		}
	}
}
