package transform

import (
	"compress/gzip"
	"context"
	"encoding/csv"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestRunStreamsGzipInputsToCSV(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	inputDir := filepath.Join(root, "input")
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=2"), 0o755); err != nil {
		t.Fatal(err)
	}

	writeGzipCSV(t, filepath.Join(inputDir, "serverId=1", "part-00001.csv.gz"), []string{"server_id", "event_name", "timestamp"}, [][]string{
		{"1", "join", "100"},
		{"1", "leave", "110"},
	})
	writeGzipCSV(t, filepath.Join(inputDir, "serverId=2", "part-00001.csv.gz"), []string{"server_id", "event_name", "timestamp"}, [][]string{
		{"2", "ping", "120"},
	})

	outputPath := filepath.Join(root, "output.csv")
	stats, err := Run(context.Background(), Config{
		InputDir:          inputDir,
		OutputPath:        outputPath,
		Workers:           2,
		QueueSize:         8,
		FlushRows:         2,
		AllowedEventNames: []string{"join", "leave", "ping"},
	}, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if stats.FilesDiscovered != 2 {
		t.Fatalf("expected 2 files discovered, got %d", stats.FilesDiscovered)
	}
	if stats.FilesProcessed != 2 {
		t.Fatalf("expected 2 files processed, got %d", stats.FilesProcessed)
	}
	if stats.FilesSkipped != 0 {
		t.Fatalf("expected 0 files skipped, got %d", stats.FilesSkipped)
	}
	if stats.RowsRead != 3 || stats.RowsWritten != 3 {
		t.Fatalf("unexpected row stats: %+v", stats)
	}

	records := readCSV(t, outputPath)
	expectedHeader := []string{"server_id", "event_name", "timestamp", "source_file", "source_row_number"}
	if !slices.Equal(records[0], expectedHeader) {
		t.Fatalf("unexpected header: got %v want %v", records[0], expectedHeader)
	}

	rows := records[1:]
	slices.SortFunc(rows, func(left []string, right []string) int {
		if left[0] != right[0] {
			if left[0] < right[0] {
				return -1
			}
			return 1
		}
		if left[1] < right[1] {
			return -1
		}
		if left[1] > right[1] {
			return 1
		}
		return 0
	})

	expectedRows := [][]string{
		{"1", "join", "100", filepath.Join("serverId=1", "part-00001.csv.gz"), "1"},
		{"1", "leave", "110", filepath.Join("serverId=1", "part-00001.csv.gz"), "2"},
		{"2", "ping", "120", filepath.Join("serverId=2", "part-00001.csv.gz"), "1"},
	}
	if len(rows) != len(expectedRows) {
		t.Fatalf("unexpected row count: got %d want %d", len(rows), len(expectedRows))
	}
	for index := range expectedRows {
		if !slices.Equal(rows[index], expectedRows[index]) {
			t.Fatalf("unexpected row %d: got %v want %v", index, rows[index], expectedRows[index])
		}
	}
}

func TestRunSkipsHeaderMismatch(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	inputDir := filepath.Join(root, "input")
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=2"), 0o755); err != nil {
		t.Fatal(err)
	}

	writeGzipCSV(t, filepath.Join(inputDir, "serverId=1", "part-00001.csv.gz"), []string{"server_id", "event_name"}, [][]string{{"1", "join"}})
	writeGzipCSV(t, filepath.Join(inputDir, "serverId=2", "part-00001.csv.gz"), []string{"server_id", "event_type"}, [][]string{{"2", "ping"}})

	stats, err := Run(context.Background(), Config{
		InputDir:          inputDir,
		OutputPath:        filepath.Join(root, "output.csv"),
		Workers:           1,
		QueueSize:         2,
		FlushRows:         1,
		AllowedEventNames: []string{"join"},
	}, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}
	if stats.FilesProcessed != 1 {
		t.Fatalf("expected 1 processed file, got %d", stats.FilesProcessed)
	}
	if stats.FilesSkipped != 1 {
		t.Fatalf("expected 1 skipped file, got %d", stats.FilesSkipped)
	}
}

func TestRunFiltersRowsByPayloadJSONSize(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	inputDir := filepath.Join(root, "input")
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=9"), 0o755); err != nil {
		t.Fatal(err)
	}

	smallPayload := strings.Repeat("a", 500*1024)
	largePayload := strings.Repeat("b", 500*1024+1)
	writeGzipCSV(
		t,
		filepath.Join(inputDir, "serverId=9", "part-00001.csv.gz"),
		[]string{"server_id", "payload_json", "timestamp", "event_name"},
		[][]string{
			{"9", smallPayload, "100", "payload-match"},
			{"9", largePayload, "200", "payload-match"},
		},
	)

	outputPath := filepath.Join(root, "filtered.csv")
	stats, err := Run(context.Background(), Config{
		InputDir:            inputDir,
		OutputPath:          outputPath,
		Workers:             1,
		QueueSize:           2,
		FlushRows:           1,
		MinPayloadBytes: 500 * 1024,
		AllowedEventNames:   []string{"payload-match"},
	}, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if stats.RowsRead != 2 {
		t.Fatalf("expected 2 rows read, got %d", stats.RowsRead)
	}
	if stats.RowsWritten != 1 {
		t.Fatalf("expected 1 row written, got %d", stats.RowsWritten)
	}
	if stats.FilesSkipped != 0 {
		t.Fatalf("expected 0 skipped files, got %d", stats.FilesSkipped)
	}

	records := readCSV(t, outputPath)
	if len(records) != 2 {
		t.Fatalf("expected header plus one filtered row, got %d records", len(records))
	}
	if records[1][0] != "9" || records[1][2] != "200" || records[1][3] != "payload-match" {
		t.Fatalf("unexpected filtered row: %v", records[1])
	}
	if len(records[1][1]) != 500*1024+1 {
		t.Fatalf("expected payload_json length %d, got %d", 500*1024+1, len(records[1][1]))
	}
	if records[1][4] != filepath.Join("serverId=9", "part-00001.csv.gz") {
		t.Fatalf("unexpected source_file value: %q", records[1][4])
	}
	if records[1][5] != "2" {
		t.Fatalf("expected source_row_number 2, got %q", records[1][5])
	}
}

func TestRunFiltersRowsByAllowedEventNames(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	inputDir := filepath.Join(root, "input")
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=7"), 0o755); err != nil {
		t.Fatal(err)
	}

	writeGzipCSV(t, filepath.Join(inputDir, "serverId=7", "part-00001.csv.gz"), []string{"server_id", "event_name", "timestamp"}, [][]string{
		{"7", "ignored:event", "100"},
		{"7", "qb-diving:server:TakeCoral", "110"},
		{"7", "qb-fuel:stations:server:sellstation", "120"},
	})

	outputPath := filepath.Join(root, "allowed.csv")
	stats, err := Run(context.Background(), Config{
		InputDir:          inputDir,
		OutputPath:        outputPath,
		Workers:           1,
		QueueSize:         4,
		FlushRows:         2,
		AllowedEventNames: []string{"qb-diving:server:TakeCoral", "qb-fuel:stations:server:sellstation"},
	}, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if stats.RowsRead != 3 {
		t.Fatalf("expected 3 rows read, got %d", stats.RowsRead)
	}
	if stats.RowsWritten != 2 {
		t.Fatalf("expected 2 rows written, got %d", stats.RowsWritten)
	}

	records := readCSV(t, outputPath)
	if len(records) != 3 {
		t.Fatalf("expected header plus two filtered rows, got %d records", len(records))
	}
	if records[1][1] != "qb-diving:server:TakeCoral" {
		t.Fatalf("unexpected first event_name: %q", records[1][1])
	}
	if records[2][1] != "qb-fuel:stations:server:sellstation" {
		t.Fatalf("unexpected second event_name: %q", records[2][1])
	}
}

func TestRunSkipsCorruptedGzipFile(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	inputDir := filepath.Join(root, "input")
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(inputDir, "serverId=2"), 0o755); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(inputDir, "serverId=1", "part-00001.csv.gz"), []byte("not-a-valid-gzip-stream"), 0o644); err != nil {
		t.Fatal(err)
	}

	writeGzipCSV(t, filepath.Join(inputDir, "serverId=2", "part-00001.csv.gz"), []string{"server_id", "event_name", "timestamp"}, [][]string{
		{"2", "ping", "120"},
		{"2", "pong", "121"},
	})

	outputPath := filepath.Join(root, "output.csv")
	stats, err := Run(context.Background(), Config{
		InputDir:          inputDir,
		OutputPath:        outputPath,
		Workers:           2,
		QueueSize:         8,
		FlushRows:         2,
		AllowedEventNames: []string{"ping", "pong"},
	}, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if stats.FilesProcessed != 1 {
		t.Fatalf("expected 1 processed file, got %d", stats.FilesProcessed)
	}
	if stats.FilesSkipped != 1 {
		t.Fatalf("expected 1 skipped file, got %d", stats.FilesSkipped)
	}

	records := readCSV(t, outputPath)
	if len(records) != 3 {
		t.Fatalf("expected header plus two rows, got %d records", len(records))
	}
	if records[1][0] != "2" || records[2][0] != "2" {
		t.Fatalf("unexpected output rows: %v", records[1:])
	}
}

func writeGzipCSV(t *testing.T, path string, header []string, rows [][]string) {
	t.Helper()

	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()

	gzipWriter := gzip.NewWriter(file)
	defer gzipWriter.Close()

	writer := csv.NewWriter(gzipWriter)
	if err := writer.Write(header); err != nil {
		t.Fatal(err)
	}
	for _, row := range rows {
		if err := writer.Write(row); err != nil {
			t.Fatal(err)
		}
	}
	writer.Flush()
	if err := writer.Error(); err != nil {
		t.Fatal(err)
	}
}

func readCSV(t *testing.T, path string) [][]string {
	t.Helper()

	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	records, err := reader.ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	return records
}
