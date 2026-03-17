package transform

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	inputBufferSize  = 1 << 20
	outputBufferSize = 8 << 20
)

func Run(ctx context.Context, config Config, logger *log.Logger) (Stats, error) {
	if err := config.validate(); err != nil {
		return Stats{}, err
	}
	if logger == nil {
		logger = log.New(io.Discard, "", 0)
	}

	files, err := discoverInputFiles(config.InputDir, config.OutputPath)
	if err != nil {
		return Stats{}, err
	}
	if len(files) == 0 {
		return Stats{}, fmt.Errorf("no input .csv or .csv.gz files found under %s", config.InputDir)
	}

	inputHeader, skippedDuringSchema, err := findInputHeader(files, logger)
	if err != nil {
		return Stats{}, err
	}

	outputHeader, operations, err := BuildPipeline(inputHeader, DefaultOperations(config))
	if err != nil {
		return Stats{}, err
	}

	inputIndex := make(map[string]int, len(inputHeader))
	for index, column := range inputHeader {
		inputIndex[column] = index
	}

	rowPool := &sync.Pool{
		New: func() any {
			return make([]string, len(outputHeader))
		},
	}

	writer, err := newOutputWriter(config.OutputPath, outputHeader, config.FlushRows, rowPool)
	if err != nil {
		return Stats{}, err
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	resultCh := make(chan []string, config.QueueSize)
	fileCh := make(chan string, config.Workers)

	var firstErr error
	var errOnce sync.Once
	reportErr := func(err error) {
		if err == nil || errors.Is(err, context.Canceled) {
			return
		}
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}

	var rowsRead atomic.Int64
	var rowsWritten atomic.Int64
	var filesProcessed atomic.Int64
	var filesSkipped atomic.Int64
	filesSkipped.Add(int64(len(skippedDuringSchema)))

	var writerWG sync.WaitGroup
	writerWG.Add(1)
	go func() {
		defer writerWG.Done()
		defer func() {
			reportErr(writer.Close())
		}()
		for row := range resultCh {
			if err := writer.Consume(row); err != nil {
				reportErr(err)
				return
			}
			rowsWritten.Add(1)
		}
	}()

	var workerWG sync.WaitGroup
	for workerIndex := 0; workerIndex < config.Workers; workerIndex++ {
		workerWG.Add(1)
		go func() {
			defer workerWG.Done()
			for path := range fileCh {
				if _, skip := skippedDuringSchema[path]; skip {
					continue
				}
				if err := processFile(runCtx, config.InputDir, path, inputHeader, inputIndex, operations, rowPool, resultCh, &rowsRead, &rowsWritten, config.LogInterval, logger); err != nil {
					if errors.Is(err, context.Canceled) {
						return
					}
					filesSkipped.Add(1)
					logger.Printf("skipping input file path=%s error=%v", path, err)
					continue
				}
				filesProcessed.Add(1)
			}
		}()
	}

enqueueLoop:
	for _, path := range files {
		select {
		case <-runCtx.Done():
			break enqueueLoop
		case fileCh <- path:
		}
	}
	close(fileCh)

	workerWG.Wait()
	close(resultCh)
	writerWG.Wait()

	if firstErr != nil {
		return Stats{}, firstErr
	}

	return Stats{
		FilesDiscovered: len(files),
		FilesProcessed:  filesProcessed.Load(),
		FilesSkipped:    filesSkipped.Load(),
		RowsRead:        rowsRead.Load(),
		RowsWritten:     rowsWritten.Load(),
		OutputPath:      config.OutputPath,
	}, nil
}

func findInputHeader(files []string, logger *log.Logger) ([]string, map[string]struct{}, error) {
	skipped := make(map[string]struct{})
	for _, path := range files {
		header, err := readHeader(path)
		if err != nil {
			skipped[path] = struct{}{}
			logger.Printf("skipping input file path=%s error=%v", path, err)
			continue
		}
		if len(header) == 0 {
			skipped[path] = struct{}{}
			logger.Printf("skipping input file path=%s error=empty header", path)
			continue
		}
		return header, skipped, nil
	}
	return nil, skipped, fmt.Errorf("no readable input .csv or .csv.gz files found under the configured input directory")
}

func processFile(
	ctx context.Context,
	inputRoot string,
	path string,
	expectedHeader []string,
	inputIndex map[string]int,
	operations []BoundRowOperation,
	rowPool *sync.Pool,
	resultCh chan<- []string,
	rowsRead *atomic.Int64,
	rowsWritten *atomic.Int64,
	logEvery int64,
	logger *log.Logger,
) (err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("panic while processing input: %v\n%s", recovered, debug.Stack())
		}
	}()

	reader, closeReader, err := openCSVReader(path)
	if err != nil {
		return fmt.Errorf("open %s: %w", path, err)
	}
	defer closeReader.Close()

	header, err := reader.Read()
	if err != nil {
		if errors.Is(err, io.EOF) {
			return nil
		}
		return fmt.Errorf("read header from %s: %w", path, err)
	}
	if err := validateHeader(expectedHeader, header, path); err != nil {
		return err
	}

	relativePath, err := filepath.Rel(inputRoot, path)
	if err != nil {
		relativePath = path
	}

	var rowNumber int64
rowLoop:
	for {
		record, err := reader.Read()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("read row from %s: %w", path, err)
		}

		rowNumber++
		readCount := rowsRead.Add(1)
		outputRow := rowPool.Get().([]string)
		clear(outputRow)
		copy(outputRow, record)

		rowContext := RowContext{
			FilePath:     path,
			RelativePath: relativePath,
			RowNumber:    rowNumber,
			Values:       record,
			Index:        inputIndex,
		}
		for _, operation := range operations {
			if err := operation.Apply(rowContext, outputRow); err != nil {
				if errors.Is(err, ErrSkipRow) {
					rowPool.Put(outputRow)
					if logEvery > 0 && readCount%logEvery == 0 {
						logger.Printf("progress rows_read=%d rows_written=%d", readCount, rowsWritten.Load())
					}
					continue rowLoop
				}
				rowPool.Put(outputRow)
				return fmt.Errorf("apply %s to %s row %d: %w", operation.Name(), path, rowNumber, err)
			}
		}

		select {
		case <-ctx.Done():
			rowPool.Put(outputRow)
			return ctx.Err()
		case resultCh <- outputRow:
		}

		if logEvery > 0 && readCount%logEvery == 0 {
			logger.Printf("progress rows_read=%d rows_written=%d", readCount, rowsWritten.Load())
		}
	}
}

func discoverInputFiles(inputDir string, outputPath string) ([]string, error) {
	inputInfo, err := os.Stat(inputDir)
	if err != nil {
		return nil, fmt.Errorf("stat input directory: %w", err)
	}
	if !inputInfo.IsDir() {
		return nil, fmt.Errorf("input path is not a directory: %s", inputDir)
	}

	absOutputPath, err := filepath.Abs(outputPath)
	if err != nil {
		return nil, fmt.Errorf("resolve output path: %w", err)
	}

	files := make([]string, 0, 1024)
	err = filepath.WalkDir(inputDir, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			return nil
		}

		if !strings.HasSuffix(entry.Name(), ".csv") && !strings.HasSuffix(entry.Name(), ".csv.gz") {
			return nil
		}

		absPath, err := filepath.Abs(path)
		if err != nil {
			return err
		}
		if absPath == absOutputPath {
			return nil
		}

		files = append(files, path)
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("walk input directory: %w", err)
	}

	sort.Strings(files)
	return files, nil
}

func readHeader(path string) ([]string, error) {
	reader, closeReader, err := openCSVReader(path)
	if err != nil {
		return nil, err
	}
	defer closeReader.Close()

	header, err := reader.Read()
	if err != nil {
		return nil, err
	}
	return slices.Clone(header), nil
}

func validateHeader(expected []string, actual []string, path string) error {
	if len(expected) != len(actual) {
		return fmt.Errorf("header mismatch in %s: expected %d columns, got %d", path, len(expected), len(actual))
	}
	for index, column := range expected {
		if actual[index] != column {
			return fmt.Errorf("header mismatch in %s at column %d: expected %q, got %q", path, index+1, column, actual[index])
		}
	}
	return nil
}

func openCSVReader(path string) (*csv.Reader, io.Closer, error) {
	input, err := openInput(path)
	if err != nil {
		return nil, nil, err
	}
	reader := csv.NewReader(bufio.NewReaderSize(input, inputBufferSize))
	reader.ReuseRecord = true
	return reader, input, nil
}

func openInput(path string) (io.ReadCloser, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if !strings.HasSuffix(path, ".gz") {
		return file, nil
	}

	gzipReader, err := gzip.NewReader(file)
	if err != nil {
		file.Close()
		return nil, err
	}
	return &stackedReadCloser{
		Reader:  gzipReader,
		closers: []io.Closer{gzipReader, file},
	}, nil
}

type stackedReadCloser struct {
	io.Reader
	closers []io.Closer
}

func (c *stackedReadCloser) Close() error {
	var firstErr error
	for _, closer := range c.closers {
		if err := closer.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

type outputWriter struct {
	file       *os.File
	buffer     *bufio.Writer
	gzipWriter *gzip.Writer
	csvWriter  *csv.Writer
	flushRows  int
	batch      [][]string
	rowPool    *sync.Pool
}

func newOutputWriter(path string, header []string, flushRows int, rowPool *sync.Pool) (*outputWriter, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("create output directory: %w", err)
	}

	file, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("create output file: %w", err)
	}

	buffer := bufio.NewWriterSize(file, outputBufferSize)
	writer := io.Writer(buffer)
	var gzipWriter *gzip.Writer
	if strings.HasSuffix(path, ".gz") {
		gzipWriter, err = gzip.NewWriterLevel(buffer, gzip.BestSpeed)
		if err != nil {
			file.Close()
			return nil, fmt.Errorf("create gzip writer: %w", err)
		}
		writer = gzipWriter
	}

	csvWriter := csv.NewWriter(writer)
	if err := csvWriter.Write(header); err != nil {
		if gzipWriter != nil {
			gzipWriter.Close()
		}
		file.Close()
		return nil, fmt.Errorf("write output header: %w", err)
	}

	return &outputWriter{
		file:       file,
		buffer:     buffer,
		gzipWriter: gzipWriter,
		csvWriter:  csvWriter,
		flushRows:  flushRows,
		batch:      make([][]string, 0, flushRows),
		rowPool:    rowPool,
	}, nil
}

func (w *outputWriter) Consume(row []string) error {
	w.batch = append(w.batch, row)
	if len(w.batch) < w.flushRows {
		return nil
	}
	return w.flushBatch()
}

func (w *outputWriter) Close() error {
	defer w.file.Close()

	if err := w.flushBatch(); err != nil {
		return err
	}
	w.csvWriter.Flush()
	if err := w.csvWriter.Error(); err != nil {
		return err
	}
	if w.gzipWriter != nil {
		if err := w.gzipWriter.Close(); err != nil {
			return err
		}
	}
	if err := w.buffer.Flush(); err != nil {
		return err
	}
	return nil
}

func (w *outputWriter) flushBatch() error {
	for _, row := range w.batch {
		if err := w.csvWriter.Write(row); err != nil {
			return err
		}
		clear(row)
		w.rowPool.Put(row)
	}
	w.batch = w.batch[:0]
	return nil
}
