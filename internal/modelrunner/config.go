package modelrunner

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Config struct {
	ModelPath      string
	ScorerExec     string
	ScorerModule   string
	Host           string
	Port           int
	Threshold      *float64
	RequestTimeout time.Duration
	LogRequests    bool
}

func (c Config) Validate() error {
	if strings.TrimSpace(c.ModelPath) == "" {
		return fmt.Errorf("model-path is required")
	}
	if strings.TrimSpace(c.ScorerExec) == "" {
		return fmt.Errorf("scorer-exec is required")
	}
	if c.Port < 1 || c.Port > 65535 {
		return fmt.Errorf("port must be between 1 and 65535")
	}
	if c.RequestTimeout <= 0 {
		return fmt.Errorf("request-timeout must be > 0")
	}
	return nil
}

type Metadata struct {
	ModelPath            string   `json:"modelPath"`
	Threshold            *float64 `json:"threshold,omitempty"`
	ManifestPath         string   `json:"manifestPath,omitempty"`
	ConfigPath           string   `json:"configPath,omitempty"`
	Mode                 string   `json:"mode,omitempty"`
	FeatureSchemaVersion string   `json:"featureSchemaVersion,omitempty"`
	CreatedAt            string   `json:"createdAt,omitempty"`
	ConfiguredModel      string   `json:"configuredModel,omitempty"`
}

func LoadMetadata(modelPath string, threshold *float64) Metadata {
	metadata := Metadata{
		ModelPath: modelPath,
		Threshold: threshold,
	}

	baseDir := filepath.Dir(modelPath)
	manifestPath := filepath.Join(baseDir, "manifest.json")
	configPath := filepath.Join(baseDir, "config.json")

	if manifestBytes, err := os.ReadFile(manifestPath); err == nil {
		var manifest struct {
			Mode                 string `json:"mode"`
			FeatureSchemaVersion string `json:"feature_schema_version"`
			CreatedAt            string `json:"created_at"`
		}
		if json.Unmarshal(manifestBytes, &manifest) == nil {
			metadata.ManifestPath = manifestPath
			metadata.Mode = manifest.Mode
			metadata.FeatureSchemaVersion = manifest.FeatureSchemaVersion
			metadata.CreatedAt = manifest.CreatedAt
		}
	}

	if configBytes, err := os.ReadFile(configPath); err == nil {
		var cfg struct {
			Model string `json:"model"`
		}
		if json.Unmarshal(configBytes, &cfg) == nil {
			metadata.ConfigPath = configPath
			metadata.ConfiguredModel = cfg.Model
		}
	}

	return metadata
}
