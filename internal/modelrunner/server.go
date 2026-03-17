package modelrunner

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"time"
)

type Server struct {
	scorer         EventScorer
	metadata       Metadata
	requestTimeout time.Duration
	logRequests    bool
	logger         *log.Logger
	server         *http.Server
}

func NewServer(config Config, scorer EventScorer, logger *log.Logger) (*Server, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if scorer == nil {
		return nil, fmt.Errorf("scorer is required")
	}
	if logger == nil {
		return nil, fmt.Errorf("logger is required")
	}

	server := &Server{
		scorer:         scorer,
		metadata:       LoadMetadata(config.ModelPath, config.Threshold),
		requestTimeout: config.RequestTimeout,
		logRequests:    config.LogRequests,
		logger:         logger,
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", server.handleHealth)
	mux.HandleFunc("/score-json", server.handleScoreJSON)
	mux.HandleFunc("/score-json-batch", server.handleScoreJSONBatch)

	server.server = &http.Server{
		Addr:    fmt.Sprintf("%s:%d", config.Host, config.Port),
		Handler: mux,
	}
	return server, nil
}

func (s *Server) ListenAndServe() error {
	s.logger.Printf("model runner listening on http://%s", s.server.Addr)
	s.logger.Printf("  POST /score-json")
	s.logger.Printf("  POST /score-json-batch")
	s.logger.Printf("  GET  /health")
	return s.server.ListenAndServe()
}

func (s *Server) Close() error {
	if s.server == nil {
		return nil
	}
	return s.server.Close()
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		s.respondJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	response := map[string]any{
		"status":         "ok",
		"requestTimeout": s.requestTimeout.String(),
		"metadata":       s.metadata,
	}
	s.respondJSON(w, http.StatusOK, response)
}

func (s *Server) handleScoreJSON(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.respondJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	payload, err := s.readJSONBody(r)
	if err != nil {
		s.respondJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}

	t0 := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), s.requestTimeout)
	defer cancel()

	result, err := s.scorer.ScoreEvent(ctx, payload, false)
	if err != nil {
		s.logger.Printf("score-json failed: %v", err)
		s.respondJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
		return
	}
	if s.logRequests {
		s.logger.Printf("score-json completed elapsed_ms=%.1f", float64(time.Since(t0).Microseconds())/1000.0)
	}
	s.respondRawJSON(w, http.StatusOK, result)
}

func (s *Server) handleScoreJSONBatch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.respondJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	payload, err := s.readJSONBody(r)
	if err != nil {
		s.respondJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}

	var batch []json.RawMessage
	if err := json.Unmarshal(payload, &batch); err != nil {
		s.respondJSON(w, http.StatusBadRequest, map[string]any{"error": "body must be a JSON array of payloads"})
		return
	}

	results := make([]json.RawMessage, 0, len(batch))
	t0 := time.Now()
	for _, item := range batch {
		ctx, cancel := context.WithTimeout(r.Context(), s.requestTimeout)
		result, scoreErr := s.scorer.ScoreEvent(ctx, item, false)
		cancel()
		if scoreErr != nil {
			s.logger.Printf("score-json-batch failed: %v", scoreErr)
			s.respondJSON(w, http.StatusBadGateway, map[string]any{"error": scoreErr.Error()})
			return
		}
		results = append(results, append(json.RawMessage(nil), result...))
	}
	if s.logRequests {
		s.logger.Printf("score-json-batch completed count=%d elapsed_ms=%.1f", len(results), float64(time.Since(t0).Microseconds())/1000.0)
	}
	s.respondJSON(w, http.StatusOK, results)
}

func (s *Server) readJSONBody(r *http.Request) ([]byte, error) {
	defer r.Body.Close()
	var payload json.RawMessage
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	return []byte(payload), nil
}

func (s *Server) respondJSON(w http.ResponseWriter, status int, body any) {
	encoded, err := json.Marshal(body)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"failed to encode response"}`))
		return
	}
	s.respondRawJSON(w, status, encoded)
}

func (s *Server) respondRawJSON(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
	_, _ = w.Write([]byte("\n"))
}
