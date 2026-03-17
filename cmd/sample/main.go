// sample-events randomly selects rows from the partitioned gzip CSV export.
//
// Strategy (two-pass parallel):
//
//	Pass 1: count rows in every partition concurrently (gzip decode + byte scan).
//	Pass 2: extract selected rows from each assigned partition concurrently.
//
// Both passes use a bounded worker pool (default = GOMAXPROCS).
//
// Usage:
//
// sample-events [-input-dir DIR] [-output PATH] [-total-rows N] [-sample N] [-seed N] [-workers N]
package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	defaultInputDir   = "/mnt/data2/fini-data/export"
	defaultOutputPath = "data/training/events.csv"
	defaultTotalRows  = 700_000_000
	defaultSampleSize = 12_000_000
	defaultSeed       = 42
	readBufSize       = 2 << 20 // 2 MiB read buffer per worker
)

func main() {
	inputDir := flag.String("input-dir", defaultInputDir, "root directory containing part-*.csv.gz files")
	outputPath := flag.String("output", defaultOutputPath, "output CSV path")
	totalRows := flag.Int64("total-rows", defaultTotalRows, "approximate total row count across all partitions (used only when actual count is unavailable)")
	sampleSize := flag.Int64("sample", defaultSampleSize, "number of rows to sample")
	seed := flag.Uint64("seed", defaultSeed, "random seed")
	workers := flag.Int("workers", 0, "parallel workers (0 = GOMAXPROCS)")
	flag.Parse()

	log.SetFlags(log.Ltime)
	if *workers <= 0 {
		*workers = runtime.GOMAXPROCS(0)
	}
	_ = totalRows // actual row count is derived from pass 1

	if err := run(*inputDir, *outputPath, *sampleSize, *seed, *workers); err != nil {
		log.Fatalf("error: %v", err)
	}
}

// ---------------------------------------------------------------------------
// partitionMeta holds per-file row count info discovered in pass 1.
// ---------------------------------------------------------------------------

type partitionMeta struct {
	path     string
	rowCount int64 // data rows excluding header; may be partial on corrupt file
	startRow int64 // global 0-based offset (set after prefix-sum)
}

// ---------------------------------------------------------------------------
// run orchestrates the two-pass parallel pipeline.
// ---------------------------------------------------------------------------

func run(inputDir, outputPath string, sampleSize int64, seed uint64, workers int) error {
	start := time.Now()

	log.Println("discovering partition files...")
	paths, err := discoverPartitions(inputDir)
	if err != nil {
		return err
	}
	if len(paths) == 0 {
		return fmt.Errorf("no partition files found under %s", inputDir)
	}
	log.Printf("found %d partition files, workers=%d", len(paths), workers)

	// ---- Pass 1: parallel row counting ----
	log.Println("pass 1: counting rows...")
	metas := countAllPartitions(paths, workers)

	var totalActual int64
	for i := range metas {
		metas[i].startRow = totalActual
		totalActual += metas[i].rowCount
	}
	log.Printf("pass 1 done: %d rows in %d partitions (elapsed=%s)",
		totalActual, len(metas), time.Since(start).Round(time.Second))

	if sampleSize > totalActual {
		log.Printf("clamping sample size from %d to %d (total available)", sampleSize, totalActual)
		sampleSize = totalActual
	}

	// ---- Generate sorted global indices ----
	log.Printf("generating %d sample indices (seed=%d)...", sampleSize, seed)
	indices := sampleIndices(totalActual, sampleSize, seed)
	log.Printf("generated %d indices (elapsed=%s)", len(indices), time.Since(start).Round(time.Second))

	// ---- Assign global indices to per-partition local indices ----
	type assignment struct {
		meta         partitionMeta
		localIndices []int64
	}
	var assignments []assignment
	pos := 0
	for _, m := range metas {
		if pos >= len(indices) {
			break
		}
		endRow := m.startRow + m.rowCount
		lo := pos
		for lo < len(indices) && indices[lo] < m.startRow {
			lo++
		}
		hi := lo
		for hi < len(indices) && indices[hi] < endRow {
			hi++
		}
		if lo < hi {
			local := make([]int64, hi-lo)
			for j := range local {
				local[j] = indices[lo+j] - m.startRow
			}
			assignments = append(assignments, assignment{m, local})
		}
		pos = hi
	}
	log.Printf("assigned to %d/%d partitions (elapsed=%s)",
		len(assignments), len(metas), time.Since(start).Round(time.Second))

	// ---- Pass 2: parallel row extraction ----
	log.Printf("pass 2: extracting rows from %d partitions...", len(assignments))
	type extractResult struct {
		idx  int
		rows [][]byte
		err  error
	}
	resultSlots := make([]extractResult, len(assignments))

	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	var logMu sync.Mutex
	completed := 0
	lastLog := time.Now()

	for i, a := range assignments {
		sem <- struct{}{}
		wg.Add(1)
		go func(i int, a assignment) {
			defer wg.Done()
			defer func() { <-sem }()
			rows, extractErr := extractRows(a.meta.path, a.localIndices)
			resultSlots[i] = extractResult{i, rows, extractErr}

			logMu.Lock()
			completed++
			if time.Since(lastLog) >= 30*time.Second {
				log.Printf("pass 2: %d/%d partitions done (elapsed=%s)",
					completed, len(assignments), time.Since(start).Round(time.Second))
				lastLog = time.Now()
			}
			logMu.Unlock()
		}(i, a)
	}
	wg.Wait()
	log.Printf("pass 2 done (elapsed=%s)", time.Since(start).Round(time.Second))

	// ---- Write output ----
	log.Println("writing output...")
	if err := os.MkdirAll(filepath.Dir(outputPath), 0o755); err != nil {
		return fmt.Errorf("create output dir: %w", err)
	}
	outFile, err := os.Create(outputPath)
	if err != nil {
		return fmt.Errorf("create output file: %w", err)
	}
	defer outFile.Close()
	outBuf := bufio.NewWriterSize(outFile, 8<<20)

	// Write header from first readable partition
	var header string
	for _, a := range assignments {
		h, _, closeFn, herr := openPartition(a.meta.path)
		if herr == nil {
			header = h
			closeFn()
			break
		}
	}
	if header == "" {
		return fmt.Errorf("could not read a valid header from any partition")
	}
	fmt.Fprintln(outBuf, header)

	var rowsWritten int64
	for _, r := range resultSlots {
		if r.err != nil {
			log.Printf("WARNING: extraction error partition idx=%d: %v", r.idx, r.err)
		}
		for _, row := range r.rows {
			outBuf.Write(row)
			outBuf.WriteByte('\n')
			rowsWritten++
		}
	}

	if err := outBuf.Flush(); err != nil {
		return fmt.Errorf("flush: %w", err)
	}
	if err := outFile.Close(); err != nil {
		return fmt.Errorf("close output: %w", err)
	}

	log.Printf("done: wrote %d rows to %s (elapsed=%s)",
		rowsWritten, outputPath, time.Since(start).Round(time.Second))
	return nil
}

// ---------------------------------------------------------------------------
// Pass 1: parallel row counting
// ---------------------------------------------------------------------------

func countAllPartitions(paths []string, workers int) []partitionMeta {
	type result struct {
		idx      int
		rowCount int64
	}

	jobs := make(chan int, len(paths))
	for i := range paths {
		jobs <- i
	}
	close(jobs)

	results := make([]result, len(paths))
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				n, err := countRows(paths[i])
				if err != nil && err != io.EOF {
					log.Printf("WARNING count error %s: %v", paths[i], err)
				}
				results[i] = result{i, n}
			}
		}()
	}
	wg.Wait()

	metas := make([]partitionMeta, len(paths))
	for i, r := range results {
		metas[i] = partitionMeta{path: paths[i], rowCount: r.rowCount}
	}
	return metas
}

// countRows counts data rows (excluding header) by scanning for newlines.
// Returns the partial count seen before any decompression error.
func countRows(path string) (int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	var src io.Reader
	if strings.HasSuffix(path, ".gz") {
		gz, gzErr := gzip.NewReader(bufio.NewReaderSize(f, readBufSize))
		if gzErr != nil {
			return 0, fmt.Errorf("gzip open: %w", gzErr)
		}
		defer gz.Close()
		src = gz
	} else {
		src = bufio.NewReaderSize(f, readBufSize)
	}

	buf := make([]byte, readBufSize)
	headerFound := false
	var count int64

	for {
		n, readErr := src.Read(buf)
		chunk := buf[:n]

		if !headerFound && len(chunk) > 0 {
			nl := bytes.IndexByte(chunk, '\n')
			if nl >= 0 {
				headerFound = true
				chunk = chunk[nl+1:]
			} else {
				if readErr != nil {
					break
				}
				continue
			}
		}

		if len(chunk) > 0 {
			count += int64(bytes.Count(chunk, []byte{'\n'}))
		}

		if readErr != nil {
			if readErr != io.EOF {
				return count, readErr
			}
			break
		}
	}
	return count, nil
}

// ---------------------------------------------------------------------------
// Pass 2: row extraction
// ---------------------------------------------------------------------------

// extractRows streams the partition and returns the rows at the given sorted
// 0-based local indices (relative to data rows after the header).
// Rows are returned without trailing newlines.
func extractRows(path string, localIndices []int64) ([][]byte, error) {
	_, reader, closeFn, err := openPartition(path)
	if err != nil {
		return nil, err
	}
	defer closeFn()

	rows := make([][]byte, 0, len(localIndices))
	var localRow int64
	idxPos := 0

	for idxPos < len(localIndices) {
		line, readErr := reader.ReadBytes('\n')
		if len(line) > 0 {
			if localIndices[idxPos] == localRow {
				trimmed := bytes.TrimRight(line, "\r\n")
				cp := make([]byte, len(trimmed))
				copy(cp, trimmed)
				for idxPos < len(localIndices) && localIndices[idxPos] == localRow {
					rows = append(rows, cp)
					idxPos++
				}
			}
			localRow++
		}
		if readErr != nil {
			if readErr != io.EOF {
				return rows, readErr
			}
			break
		}
	}
	return rows, nil
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

// openPartition opens a partition and returns (header, buffered reader, closeFn, err).
// The reader is positioned after the header line.
func openPartition(path string) (header string, reader *bufio.Reader, closeFn func(), err error) {
	f, err := os.Open(path)
	if err != nil {
		return "", nil, nil, err
	}

	var rc io.ReadCloser = f
	if strings.HasSuffix(path, ".gz") {
		gz, gzErr := gzip.NewReader(bufio.NewReaderSize(f, readBufSize))
		if gzErr != nil {
			f.Close()
			return "", nil, nil, fmt.Errorf("gzip open: %w", gzErr)
		}
		rc = gzReadCloser{gz, f}
	}

	buf := bufio.NewReaderSize(rc, readBufSize)
	hdrBytes, readErr := buf.ReadBytes('\n')
	if readErr != nil && readErr != io.EOF {
		rc.Close()
		return "", nil, nil, fmt.Errorf("read header: %w", readErr)
	}
	hdr := strings.TrimRight(string(hdrBytes), "\r\n")
	if hdr == "" {
		rc.Close()
		return "", nil, nil, fmt.Errorf("empty partition file")
	}
	return hdr, buf, func() { rc.Close() }, nil
}

type gzReadCloser struct {
	*gzip.Reader
	f *os.File
}

func (g gzReadCloser) Close() error {
	err := g.Reader.Close()
	if err2 := g.f.Close(); err == nil {
		err = err2
	}
	return err
}

func discoverPartitions(root string) ([]string, error) {
	var paths []string
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if !d.IsDir() && isPartitionFile(d.Name()) {
			paths = append(paths, path)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("walk %s: %w", root, err)
	}
	sort.Strings(paths)
	return paths, nil
}

func isPartitionFile(name string) bool {
	return strings.HasPrefix(name, "part-") &&
		(strings.HasSuffix(name, ".csv.gz") || strings.HasSuffix(name, ".csv"))
}

// sampleIndices uses Floyd's Algorithm F to produce k unique random indices
// uniformly distributed in [0, n), returned sorted ascending.
func sampleIndices(n, k int64, seed uint64) []int64 {
	rng := rand.New(rand.NewPCG(seed, seed^0xdeadbeefcafebabe))
	selected := make(map[int64]struct{}, k)
	for j := n - k; j < n; j++ {
		t := rng.Int64N(j + 1)
		if _, exists := selected[t]; exists {
			selected[j] = struct{}{}
		} else {
			selected[t] = struct{}{}
		}
	}
	result := make([]int64, 0, k)
	for idx := range selected {
		result = append(result, idx)
	}
	sort.Slice(result, func(i, j int) bool { return result[i] < result[j] })
	return result
}
