package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"time"

	"github.com/kieran/fini-ml/internal/modelrunner"
)

func main() {
	logger := log.New(os.Stderr, "model-runner: ", log.LstdFlags)
	if len(os.Args) < 2 {
		usage(os.Stderr)
		os.Exit(2)
	}

	switch os.Args[1] {
	case "serve":
		if err := runServe(logger, os.Args[2:]); err != nil {
			logger.Fatal(err)
		}
	case "score-event":
		if err := runScoreEvent(logger, os.Args[2:]); err != nil {
			logger.Fatal(err)
		}
	default:
		usage(os.Stderr)
		os.Exit(2)
	}
}

func usage(w io.Writer) {
	_, _ = fmt.Fprintln(w, "Usage: model-runner <serve|score-event> [flags]")
	_, _ = fmt.Fprintln(w, "")
	_, _ = fmt.Fprintln(w, "Commands:")
	_, _ = fmt.Fprintln(w, "  serve       Start an HTTP model runner that proxies to the Python scorer")
	_, _ = fmt.Fprintln(w, "  score-event Score a single JSON payload from stdin or a file")
}

func runServe(logger *log.Logger, args []string) error {
	config, inputPath, outputPath, pretty, err := parseCommonConfig(args, "serve")
	if err != nil {
		return err
	}
	if inputPath != "" || outputPath != "" || pretty {
		return fmt.Errorf("serve does not accept score-event-only flags")
	}
	scorer, err := modelrunner.NewSubprocessScorer(config)
	if err != nil {
		return err
	}
	server, err := modelrunner.NewServer(config, scorer, logger)
	if err != nil {
		return err
	}
	return server.ListenAndServe()
}

func runScoreEvent(_ *log.Logger, args []string) error {
	config, inputPath, outputPath, pretty, err := parseCommonConfig(args, "score-event")
	if err != nil {
		return err
	}
	scorer, err := modelrunner.NewSubprocessScorer(config)
	if err != nil {
		return err
	}

	input, err := readInput(inputPath)
	if err != nil {
		return err
	}
	ctx, cancel := contextWithTimeout(config.RequestTimeout)
	defer cancel()

	output, err := scorer.ScoreEvent(ctx, input, pretty)
	if err != nil {
		return err
	}
	return writeOutput(outputPath, output)
}

func parseCommonConfig(args []string, command string) (modelrunner.Config, string, string, bool, error) {
	fs := flag.NewFlagSet(command, flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var config modelrunner.Config
	config.Host = "127.0.0.1"
	config.Port = 8731
	config.ScorerExec = ".venv/bin/python"
	config.ScorerModule = "fini_ml.score_cli"
	config.RequestTimeout = 30 * time.Second

	var threshold float64
	var thresholdSet bool
	var inputPath string
	var outputPath string
	var pretty bool

	fs.StringVar(&config.ModelPath, "model-path", "", "path to model.pkl artifact")
	fs.StringVar(&config.ScorerExec, "scorer-exec", config.ScorerExec, "path to the scorer executable")
	fs.StringVar(&config.ScorerModule, "scorer-module", config.ScorerModule, "python module to execute; leave empty to run a scorer binary directly")
	fs.StringVar(&config.Host, "host", config.Host, "bind host for serve")
	fs.IntVar(&config.Port, "port", config.Port, "bind port for serve")
	fs.DurationVar(&config.RequestTimeout, "request-timeout", config.RequestTimeout, "timeout for each scoring request")
	fs.BoolVar(&config.LogRequests, "log-requests", false, "log HTTP requests in serve mode")
	fs.Float64Var(&threshold, "threshold", 0, "override model threshold")
	fs.StringVar(&inputPath, "input-path", "", "path to input JSON payload; defaults to stdin")
	fs.StringVar(&outputPath, "output-path", "", "path to write scored JSON; defaults to stdout")
	fs.BoolVar(&pretty, "pretty", false, "pretty-print JSON output")

	if err := fs.Parse(args); err != nil {
		return modelrunner.Config{}, "", "", false, err
	}
	for _, arg := range args {
		if arg == "--threshold" || len(arg) > len("--threshold=") && arg[:len("--threshold=")] == "--threshold=" {
			thresholdSet = true
			break
		}
	}
	if thresholdSet {
		config.Threshold = &threshold
	}
	return config, inputPath, outputPath, pretty, config.Validate()
}

func contextWithTimeout(timeout time.Duration) (context.Context, func()) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	return ctx, cancel
}

func readInput(inputPath string) ([]byte, error) {
	if inputPath == "" {
		return io.ReadAll(os.Stdin)
	}
	return os.ReadFile(inputPath)
}

func writeOutput(outputPath string, output []byte) error {
	if outputPath == "" {
		_, err := os.Stdout.Write(output)
		if err == nil && (len(output) == 0 || output[len(output)-1] != '\n') {
			_, err = os.Stdout.Write([]byte("\n"))
		}
		return err
	}
	return os.WriteFile(outputPath, output, 0o644)
}
