package transform

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

var ErrSkipRow = errors.New("skip row")

type RowContext struct {
	FilePath     string
	RelativePath string
	RowNumber    int64
	Values       []string
	Index        map[string]int
}

func (c RowContext) Get(column string) string {
	position, ok := c.Index[column]
	if !ok || position < 0 || position >= len(c.Values) {
		return ""
	}
	return c.Values[position]
}

type RowOperation interface {
	Name() string
	OutputColumns() []string
	Bind(outputIndex map[string]int) (BoundRowOperation, error)
}

type BoundRowOperation interface {
	Name() string
	Apply(ctx RowContext, out []string) error
}

func DefaultOperations(config Config) []RowOperation {
	operations := make([]RowOperation, 0, 3)
	if len(config.AllowedEventNames) > 0 {
		operations = append(operations, EventNameAllowListOperation{AllowedNames: config.AllowedEventNames})
	}
	if config.MinPayloadBytes > 0 {
		operations = append(operations, PayloadJSONMinSizeOperation{MinBytes: config.MinPayloadBytes})
	}
	operations = append(operations, SourceMetadataOperation{})
	return operations
}

func BuildPipeline(inputHeader []string, operations []RowOperation) ([]string, []BoundRowOperation, error) {
	outputHeader := append([]string(nil), inputHeader...)
	seen := make(map[string]struct{}, len(outputHeader))
	for _, column := range outputHeader {
		seen[column] = struct{}{}
	}

	for _, operation := range operations {
		for _, column := range operation.OutputColumns() {
			if _, exists := seen[column]; exists {
				return nil, nil, fmt.Errorf("duplicate output column %q from operation %s", column, operation.Name())
			}
			seen[column] = struct{}{}
			outputHeader = append(outputHeader, column)
		}
	}

	outputIndex := make(map[string]int, len(outputHeader))
	for index, column := range outputHeader {
		outputIndex[column] = index
	}

	bound := make([]BoundRowOperation, 0, len(operations))
	for _, operation := range operations {
		prepared, err := operation.Bind(outputIndex)
		if err != nil {
			return nil, nil, fmt.Errorf("bind %s: %w", operation.Name(), err)
		}
		bound = append(bound, prepared)
	}

	return outputHeader, bound, nil
}

type SourceMetadataOperation struct{}

type EventNameAllowListOperation struct {
	AllowedNames []string
}

type PayloadJSONMinSizeOperation struct {
	MinBytes int
}

func (o EventNameAllowListOperation) Name() string {
	return "event_name_allow_list"
}

func (o EventNameAllowListOperation) OutputColumns() []string {
	return nil
}

func (o EventNameAllowListOperation) Bind(outputIndex map[string]int) (BoundRowOperation, error) {
	_ = outputIndex
	allowed := make(map[string]struct{}, len(o.AllowedNames))
	for _, name := range o.AllowedNames {
		trimmed := strings.TrimSpace(name)
		if trimmed == "" {
			continue
		}
		allowed[trimmed] = struct{}{}
	}
	if len(allowed) == 0 {
		return nil, fmt.Errorf("allowed event name list cannot be empty")
	}
	return boundEventNameAllowListOperation{allowedNames: allowed}, nil
}

type boundEventNameAllowListOperation struct {
	allowedNames map[string]struct{}
}

func (o boundEventNameAllowListOperation) Name() string {
	return "event_name_allow_list"
}

func (o boundEventNameAllowListOperation) Apply(ctx RowContext, out []string) error {
	_ = out
	if _, ok := o.allowedNames[ctx.Get("event_name")]; !ok {
		return ErrSkipRow
	}
	return nil
}

func (o PayloadJSONMinSizeOperation) Name() string {
	return "payload_json_min_size"
}

func (o PayloadJSONMinSizeOperation) OutputColumns() []string {
	return nil
}

func (o PayloadJSONMinSizeOperation) Bind(outputIndex map[string]int) (BoundRowOperation, error) {
	_ = outputIndex
	if o.MinBytes < 0 {
		return nil, fmt.Errorf("min bytes must be >= 0")
	}
	return boundPayloadJSONMinSizeOperation{minBytes: o.MinBytes}, nil
}

type boundPayloadJSONMinSizeOperation struct {
	minBytes int
}

func (o boundPayloadJSONMinSizeOperation) Name() string {
	return "payload_json_min_size"
}

func (o boundPayloadJSONMinSizeOperation) Apply(ctx RowContext, out []string) error {
	_ = out
	if len(ctx.Get("payload_json")) <= o.minBytes {
		return ErrSkipRow
	}
	return nil
}

func (SourceMetadataOperation) Name() string {
	return "source_metadata"
}

func (SourceMetadataOperation) OutputColumns() []string {
	return []string{"source_file", "source_row_number"}
}

func (SourceMetadataOperation) Bind(outputIndex map[string]int) (BoundRowOperation, error) {
	fileIndex, ok := outputIndex["source_file"]
	if !ok {
		return nil, fmt.Errorf("missing output column source_file")
	}
	rowIndex, ok := outputIndex["source_row_number"]
	if !ok {
		return nil, fmt.Errorf("missing output column source_row_number")
	}
	return boundSourceMetadataOperation{fileIndex: fileIndex, rowIndex: rowIndex}, nil
}

type boundSourceMetadataOperation struct {
	fileIndex int
	rowIndex  int
}

func (o boundSourceMetadataOperation) Name() string {
	return "source_metadata"
}

func (o boundSourceMetadataOperation) Apply(ctx RowContext, out []string) error {
	out[o.fileIndex] = ctx.RelativePath
	out[o.rowIndex] = strconv.FormatInt(ctx.RowNumber, 10)
	return nil
}
