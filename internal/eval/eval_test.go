package eval

import (
	"context"
	"strings"
	"sync"
	"testing"

	"takumi/internal/providers"
)

// fakeModel answers each Stream call with the next scripted turn and records the requests.
type fakeModel struct {
	mu    sync.Mutex
	turns [][]providers.StreamEvent
	reqs  []providers.ChatRequest
}

func (f *fakeModel) Name() string { return "fake" }
func (f *fakeModel) Stream(_ context.Context, req providers.ChatRequest) (<-chan providers.StreamEvent, error) {
	f.mu.Lock()
	n := len(f.reqs)
	f.reqs = append(f.reqs, req)
	f.mu.Unlock()
	ch := make(chan providers.StreamEvent, 8)
	go func() {
		defer close(ch)
		if n < len(f.turns) {
			for _, e := range f.turns[n] {
				ch <- e
			}
			return
		}
		ch <- providers.StreamEvent{Type: providers.TypeDone, StopReason: "end_turn"}
	}()
	return ch, nil
}

func call(id, name, args string) []providers.StreamEvent {
	return []providers.StreamEvent{
		{Type: providers.TypeToolCall, ToolCall: providers.ToolCall{ID: id, Name: name, Arguments: args}},
		{Type: providers.TypeDone, StopReason: "tool_use", Usage: &providers.Usage{InputTokens: 10, OutputTokens: 5}},
	}
}

func say(text string) []providers.StreamEvent {
	return []providers.StreamEvent{
		{Type: providers.TypeTextDelta, TextDelta: text},
		{Type: providers.TypeDone, StopReason: "end_turn", Usage: &providers.Usage{InputTokens: 20, OutputTokens: 7}},
	}
}

func testSuite() *Suite {
	temp, seed := 0.0, 42
	return &Suite{
		Name: "orders", Temperature: &temp, Seed: &seed,
		Tools: []Tool{{
			Name: "lookup_order", Description: "Find an order by id",
			Parameters: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"order_id": map[string]any{"type": "string"}},
				"required":             []any{"order_id"},
				"additionalProperties": false,
			},
			Responses: []Response{{When: map[string]any{"order_id": "A17"}, Output: `{"status":"shipped"}`}},
			Default:   `{"error":"no such order"}`,
		}, {Name: "cancel_order", Description: "Cancel an order"}},
		Tasks: []Task{{
			ID: "status", Prompt: "Where is order A17?",
			Expect: Expect{
				Calls:         []ExpectedCall{{Tool: "lookup_order", Args: map[string]any{"order_id": "a17"}}},
				NoCalls:       []string{"cancel_order"},
				FinalContains: []string{"shipped"},
			},
		}},
	}
}

func TestRightCallPasses(t *testing.T) {
	s := testSuite()
	m := &fakeModel{turns: [][]providers.StreamEvent{call("1", "lookup_order", `{"order_id":"A17"}`), say("It has shipped.")}}
	r := RunTask(context.Background(), s, s.Tasks[0], m, "fake", 1)
	if !r.Pass || r.InvalidCalls != 0 || len(r.Calls) != 1 {
		t.Fatalf("want pass, got %+v", r)
	}
	if r.Turns != 2 || r.InputTokens != 30 || r.OutputTokens != 12 {
		t.Errorf("turns/tokens wrong: %d %d %d", r.Turns, r.InputTokens, r.OutputTokens)
	}
	// Only the suite's tools are offered, with the suite's sampling.
	req := m.reqs[0]
	var names []string
	for _, d := range req.Tools {
		names = append(names, d.Name)
	}
	if strings.Join(names, ",") != "cancel_order,lookup_order" && strings.Join(names, ",") != "lookup_order,cancel_order" {
		t.Errorf("tools offered: %v", names)
	}
	if req.Temperature == nil || *req.Temperature != 0 || req.Seed == nil || *req.Seed != 42 {
		t.Errorf("sampling not sent: %+v %+v", req.Temperature, req.Seed)
	}
}

func TestInvalidArgumentsAreCountedThenFixed(t *testing.T) {
	s := testSuite()
	m := &fakeModel{turns: [][]providers.StreamEvent{
		call("1", "lookup_order", `{"id":"A17"}`),
		call("2", "lookup_order", `{"order_id":"A17"}`),
		say("Shipped."),
	}}
	r := RunTask(context.Background(), s, s.Tasks[0], m, "fake", 1)
	if !r.Pass || r.InvalidCalls != 1 || r.Calls[0].Valid {
		t.Fatalf("want pass with one invalid call, got %+v", r)
	}
	if !strings.Contains(r.Calls[0].Problem, "order_id") {
		t.Errorf("problem = %q", r.Calls[0].Problem)
	}
}

func TestWrongToolAndMissingCallFail(t *testing.T) {
	s := testSuite()
	m := &fakeModel{turns: [][]providers.StreamEvent{call("1", "cancel_order", `{}`), say("Done, it is shipped.")}}
	r := RunTask(context.Background(), s, s.Tasks[0], m, "fake", 1)
	if r.Pass {
		t.Fatal("cancelling instead of looking up must fail")
	}
	got := strings.Join(r.Failures, "; ")
	if !strings.Contains(got, "missing call lookup_order") || !strings.Contains(got, "forbidden tool cancel_order") {
		t.Errorf("failures = %v", r.Failures)
	}
}

func TestUnknownToolIsInvalid(t *testing.T) {
	s := testSuite()
	m := &fakeModel{turns: [][]providers.StreamEvent{call("1", "bash", `{"command":"ls"}`), say("ok")}}
	r := RunTask(context.Background(), s, s.Tasks[0], m, "fake", 1)
	if r.Pass || r.InvalidCalls != 1 || r.Calls[0].Problem != "unknown tool" {
		t.Fatalf("got %+v", r)
	}
}

func TestNoToolCallsTask(t *testing.T) {
	s := testSuite()
	s.Tasks[0] = Task{ID: "hello", Prompt: "Say hi", Expect: Expect{NoToolCalls: true, FinalRegex: `(?i)^hi`}}
	r := RunTask(context.Background(), s, s.Tasks[0], &fakeModel{turns: [][]providers.StreamEvent{say("Hi there")}}, "fake", 1)
	if !r.Pass {
		t.Fatalf("got %+v", r)
	}
	r = RunTask(context.Background(), s, s.Tasks[0], &fakeModel{turns: [][]providers.StreamEvent{call("1", "lookup_order", `{"order_id":"A17"}`), say("Hi")}}, "fake", 1)
	if r.Pass {
		t.Fatal("a tool call where none is needed must fail")
	}
}

func TestSummary(t *testing.T) {
	s := testSuite()
	sum := Summarize(s, "fake", []Result{
		{Pass: true, Calls: []Call{{Valid: true}}, Turns: 2},
		{Pass: false, Calls: []Call{{Valid: false}, {Valid: true}}, InvalidCalls: 1, Turns: 4},
	})
	if sum.Passed != 1 || sum.PassRate != 0.5 || sum.ToolCalls != 3 || sum.InvalidCalls != 1 || sum.MeanTurns != 3 {
		t.Errorf("summary = %+v", sum)
	}
}

func TestCheckRejectsBadSuites(t *testing.T) {
	for name, mutate := range map[string]func(*Suite){
		"no name":      func(s *Suite) { s.Name = "" },
		"unknown tool": func(s *Suite) { s.Tasks[0].Expect.Calls[0].Tool = "nope" },
		"dup task":     func(s *Suite) { s.Tasks = append(s.Tasks, s.Tasks[0]) },
		"bad regex":    func(s *Suite) { s.Tasks[0].Expect.FinalRegex = "(" },
	} {
		s := testSuite()
		mutate(s)
		if s.Check() == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestExampleSuiteLoads(t *testing.T) {
	s, err := Load("../../examples/eval/orders.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Tasks) < 3 || len(s.Tools) < 2 {
		t.Errorf("example suite too small: %d tasks, %d tools", len(s.Tasks), len(s.Tools))
	}
}
