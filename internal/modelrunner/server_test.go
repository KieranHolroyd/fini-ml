package modelrunner

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

type stubScorer struct {
	response []byte
	err      error
	seen     [][]byte
}

func (s *stubScorer) ScoreEvent(_ context.Context, payload []byte, _ bool) ([]byte, error) {
	s.seen = append(s.seen, append([]byte(nil), payload...))
	if s.err != nil {
		return nil, s.err
	}
	return append([]byte(nil), s.response...), nil
}

func TestScoreJSONHandler(t *testing.T) {
	scorer := &stubScorer{response: []byte(`{"summary":{"totalEvents":1}}`)}
	server, err := NewServer(Config{
		ModelPath:      "models/runs/20260317T120000Z/model.pkl",
		ScorerExec:     ".venv/bin/python",
		Host:           "127.0.0.1",
		Port:           8731,
		RequestTimeout: time.Second,
	}, scorer, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("NewServer() error = %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/score-json", bytes.NewBufferString(`{"serverId":1,"events":{}}`))
	rec := httptest.NewRecorder()

	server.server.Handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body=%s", rec.Code, http.StatusOK, rec.Body.String())
	}
	if got := len(scorer.seen); got != 1 {
		t.Fatalf("scorer calls = %d, want 1", got)
	}
}

func TestScoreJSONBatchHandler(t *testing.T) {
	scorer := &stubScorer{response: []byte(`{"summary":{"totalEvents":1}}`)}
	server, err := NewServer(Config{
		ModelPath:      "models/runs/20260317T120000Z/model.pkl",
		ScorerExec:     ".venv/bin/python",
		Host:           "127.0.0.1",
		Port:           8731,
		RequestTimeout: time.Second,
	}, scorer, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("NewServer() error = %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/score-json-batch", bytes.NewBufferString(`[{"serverId":1,"events":{}},{"serverId":2,"events":{}}]`))
	rec := httptest.NewRecorder()

	server.server.Handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body=%s", rec.Code, http.StatusOK, rec.Body.String())
	}
	if got := len(scorer.seen); got != 2 {
		t.Fatalf("scorer calls = %d, want 2", got)
	}
}

func TestScoreJSONHandlerReturnsBadGatewayOnScorerError(t *testing.T) {
	scorer := &stubScorer{err: errors.New("boom")}
	server, err := NewServer(Config{
		ModelPath:      "models/runs/20260317T120000Z/model.pkl",
		ScorerExec:     ".venv/bin/python",
		Host:           "127.0.0.1",
		Port:           8731,
		RequestTimeout: time.Second,
	}, scorer, log.New(io.Discard, "", 0))
	if err != nil {
		t.Fatalf("NewServer() error = %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/score-json", bytes.NewBufferString(`{"serverId":1,"events":{}}`))
	rec := httptest.NewRecorder()

	server.server.Handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want %d; body=%s", rec.Code, http.StatusBadGateway, rec.Body.String())
	}
}
