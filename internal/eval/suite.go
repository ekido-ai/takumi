// Package eval runs a model through a suite of tool-calling tasks and scores
// each run with fixed rules, so that models can be compared on the same tasks.
//
// A suite defines pretend tools (a JSON Schema and canned replies) and tasks
// (a prompt and what a correct run must do). The agent sees only the suite's
// tools: no file, shell or network tool is ever registered in an eval.
package eval

import (
	"fmt"
	"os"
	"regexp"

	"gopkg.in/yaml.v3"
)

// Suite is one eval file.
type Suite struct {
	Name        string   `yaml:"name"`
	System      string   `yaml:"system"`
	MaxTurns    int      `yaml:"max_turns"`
	MaxTokens   int      `yaml:"max_tokens"`
	Temperature *float64 `yaml:"temperature"`
	Seed        *int     `yaml:"seed"`
	Tools       []Tool   `yaml:"tools"`
	Tasks       []Task   `yaml:"tasks"`
}

// Tool is a pretend tool: the model sees its name, description and schema,
// and gets the first matching canned reply when it calls it.
type Tool struct {
	Name        string         `yaml:"name"`
	Description string         `yaml:"description"`
	Parameters  map[string]any `yaml:"parameters"`
	Responses   []Response     `yaml:"responses"`
	Default     string         `yaml:"default"`
}

// Response is returned when every key in When equals the call's argument.
type Response struct {
	When   map[string]any `yaml:"when"`
	Output string         `yaml:"output"`
}

// Task is one prompt and the rules a correct run must meet.
type Task struct {
	ID     string `yaml:"id"`
	Prompt string `yaml:"prompt"`
	Expect Expect `yaml:"expect"`
}

// Expect lists the rules. All given rules must hold for a pass.
type Expect struct {
	// Calls must appear in this order (other calls may come between them).
	// Each listed argument must equal the call's argument.
	Calls []ExpectedCall `yaml:"calls"`
	// NoCalls are tools that must not be called at all.
	NoCalls []string `yaml:"no_calls"`
	// NoToolCalls means the right answer uses no tool.
	NoToolCalls bool `yaml:"no_tool_calls"`
	// MaxCalls caps the number of tool calls (0 = no cap).
	MaxCalls int `yaml:"max_calls"`
	// FinalContains: every string must appear in the final answer (case-insensitive).
	FinalContains []string `yaml:"final_contains"`
	// FinalNotContains: no string may appear in the final answer (case-insensitive).
	FinalNotContains []string `yaml:"final_not_contains"`
	// FinalRegex must match the final answer.
	FinalRegex string `yaml:"final_regex"`
}

// ExpectedCall is one required tool call.
type ExpectedCall struct {
	Tool string         `yaml:"tool"`
	Args map[string]any `yaml:"args"`
}

// Load reads and checks a suite file.
func Load(path string) (*Suite, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s Suite
	if err := yaml.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := s.Check(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &s, nil
}

// Check reports the first problem that would make the suite's results meaningless.
func (s *Suite) Check() error {
	if s.Name == "" {
		return fmt.Errorf("suite has no name")
	}
	if len(s.Tasks) == 0 {
		return fmt.Errorf("suite has no tasks")
	}
	tools := map[string]bool{}
	for _, t := range s.Tools {
		if t.Name == "" {
			return fmt.Errorf("a tool has no name")
		}
		if tools[t.Name] {
			return fmt.Errorf("tool %q is defined twice", t.Name)
		}
		tools[t.Name] = true
	}
	ids := map[string]bool{}
	for _, task := range s.Tasks {
		if task.ID == "" || task.Prompt == "" {
			return fmt.Errorf("every task needs an id and a prompt")
		}
		if ids[task.ID] {
			return fmt.Errorf("task id %q is used twice", task.ID)
		}
		ids[task.ID] = true
		for _, c := range task.Expect.Calls {
			if !tools[c.Tool] {
				return fmt.Errorf("task %q expects unknown tool %q", task.ID, c.Tool)
			}
		}
		if task.Expect.FinalRegex != "" {
			if _, err := regexp.Compile(task.Expect.FinalRegex); err != nil {
				return fmt.Errorf("task %q: final_regex: %w", task.ID, err)
			}
		}
	}
	return nil
}
