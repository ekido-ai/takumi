package core

import (
	"context"
	"sort"
	"strings"
	"sync"
	"testing"

	"takumi/internal/providers"
	"takumi/internal/tools"
)

// recordingProvider serves scripted turns and keeps every request.
type recordingProvider struct {
	mu    sync.Mutex
	turns [][]providers.StreamEvent
	reqs  []providers.ChatRequest
}

func (r *recordingProvider) Name() string { return "recording" }
func (r *recordingProvider) Stream(_ context.Context, req providers.ChatRequest) (<-chan providers.StreamEvent, error) {
	r.mu.Lock()
	n := len(r.reqs)
	r.reqs = append(r.reqs, req)
	r.mu.Unlock()
	ch := make(chan providers.StreamEvent, 8)
	go func() {
		defer close(ch)
		if n < len(r.turns) {
			for _, e := range r.turns[n] {
				ch <- e
			}
			return
		}
		ch <- providers.StreamEvent{Type: providers.TypeDone, StopReason: "end_turn"}
	}()
	return ch, nil
}

func toolTurn(name, args string) []providers.StreamEvent {
	return []providers.StreamEvent{
		{Type: providers.TypeToolCall, ToolCall: providers.ToolCall{ID: "c1", Name: name, Arguments: args}},
		{Type: providers.TypeDone, StopReason: "tool_use"},
	}
}

func TestSmallModeRequest(t *testing.T) {
	reg := tools.DefaultRegistry()
	p := &recordingProvider{}
	a := NewAgent(p, reg, &tools.Context{Workdir: t.TempDir(), MutQueue: tools.NewMutationQueue()}, "", 3)
	a.SetSmall()
	if _, err := a.Run(context.Background(), []providers.Message{{Role: providers.RoleUser, Content: "hi"}}, func(Event) {}); err != nil {
		t.Fatal(err)
	}
	req := p.reqs[0]
	var names []string
	for _, d := range req.Tools {
		names = append(names, d.Name)
	}
	sort.Strings(names)
	if strings.Join(names, ",") != "bash,edit,glob,grep,read,write" {
		t.Errorf("tools sent = %v", names)
	}
	if !strings.HasPrefix(req.System, "You are Takumi, a coding assistant") {
		t.Errorf("system prompt is not the small one: %.60q", req.System)
	}
	if req.ParallelToolCalls == nil || *req.ParallelToolCalls {
		t.Errorf("parallel tool calls should be false")
	}
}

func TestSmallModeKeepsCustomPrompt(t *testing.T) {
	a := NewAgent(&recordingProvider{}, tools.DefaultRegistry(), &tools.Context{Workdir: t.TempDir()}, "custom", 3)
	a.SetSmall()
	if a.system != "custom" {
		t.Errorf("custom prompt replaced: %q", a.system)
	}
}

func TestSmallModeHints(t *testing.T) {
	p := &recordingProvider{turns: [][]providers.StreamEvent{
		toolTurn("read", `{"file":"x.go"}`),
		toolTurn("open_file", `{}`),
	}}
	a := NewAgent(p, tools.DefaultRegistry(), &tools.Context{Workdir: t.TempDir(), MutQueue: tools.NewMutationQueue()}, "", 4)
	a.SetSmall()
	var outputs []string
	_, _ = a.Run(context.Background(), []providers.Message{{Role: providers.RoleUser, Content: "read x.go"}}, func(e Event) {
		if e.Type == EventToolResult {
			outputs = append(outputs, e.Output)
		}
	})
	if len(outputs) < 2 {
		t.Fatalf("outputs = %v", outputs)
	}
	if !strings.Contains(outputs[0], "must be a JSON object matching this schema") || !strings.Contains(outputs[0], "path") {
		t.Errorf("no schema hint on a wrong read call: %q", outputs[0])
	}
	if !strings.Contains(outputs[1], "Available tools: bash, edit, glob, grep, read, write") {
		t.Errorf("no tool list on an unknown tool: %q", outputs[1])
	}
}

func TestNormalModeHasNoHints(t *testing.T) {
	p := &recordingProvider{turns: [][]providers.StreamEvent{toolTurn("open_file", `{}`)}}
	a := NewAgent(p, tools.DefaultRegistry(), &tools.Context{Workdir: t.TempDir()}, "", 2)
	var out string
	_, _ = a.Run(context.Background(), []providers.Message{{Role: providers.RoleUser, Content: "x"}}, func(e Event) {
		if e.Type == EventToolResult {
			out = e.Output
		}
	})
	if strings.Contains(out, "Available tools") || p.reqs[0].ParallelToolCalls != nil {
		t.Errorf("normal mode changed: %q %v", out, p.reqs[0].ParallelToolCalls)
	}
}
