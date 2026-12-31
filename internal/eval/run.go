package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
	"time"

	"takumi/internal/core"
	"takumi/internal/providers"
	"takumi/internal/tools"
)

// Call is one tool call the model made.
type Call struct {
	Tool    string `json:"tool"`
	Args    string `json:"args"`
	Valid   bool   `json:"valid"`
	Problem string `json:"problem,omitempty"`
	done    bool
}

// Result is the record of one task run.
type Result struct {
	Suite        string   `json:"suite"`
	Task         string   `json:"task"`
	Run          int      `json:"run"`
	Model        string   `json:"model"`
	Pass         bool     `json:"pass"`
	Failures     []string `json:"failures,omitempty"`
	Calls        []Call   `json:"calls"`
	InvalidCalls int      `json:"invalid_calls"`
	Turns        int      `json:"turns"`
	Final        string   `json:"final"`
	InputTokens  int      `json:"input_tokens"`
	OutputTokens int      `json:"output_tokens"`
	Seconds      float64  `json:"seconds"`
	Error        string   `json:"error,omitempty"`
}

// Summary is the result of a whole suite run.
type Summary struct {
	Suite            string  `json:"suite"`
	Model            string  `json:"model"`
	Tasks            int     `json:"tasks"`
	Runs             int     `json:"runs"`
	Passed           int     `json:"passed"`
	PassRate         float64 `json:"pass_rate"`
	ToolCalls        int     `json:"tool_calls"`
	InvalidCalls     int     `json:"invalid_calls"`
	ValidCallRate    float64 `json:"valid_call_rate"`
	Errors           int     `json:"errors"`
	MeanTurns        float64 `json:"mean_turns"`
	MeanSeconds      float64 `json:"mean_seconds"`
	TotalInputTokens int     `json:"total_input_tokens"`
	TotalOutTokens   int     `json:"total_output_tokens"`
}

// Options change how a task is run.
type Options struct {
	// Small runs the agent in small-model mode (one call per turn, schema
	// hints on wrong calls). The suite's own system prompt is kept.
	Small bool
}

// RunTask runs one task with a fresh agent, registry and temporary workdir.
func RunTask(ctx context.Context, s *Suite, task Task, p providers.Provider, model string, run int, opts ...Options) Result {
	res := Result{Suite: s.Name, Task: task.ID, Run: run, Model: model, Calls: []Call{}}
	dir, err := os.MkdirTemp("", "takumi-eval-*")
	if err != nil {
		res.Error = err.Error()
		return res
	}
	defer os.RemoveAll(dir)

	reg := tools.NewRegistry()
	names := make([]string, 0, len(s.Tools))
	for _, t := range s.Tools {
		reg.Register(&suiteTool{def: t})
		names = append(names, t.Name)
	}
	maxTurns := s.MaxTurns
	if maxTurns <= 0 {
		maxTurns = 8
	}
	system := s.System
	if system == "" {
		system = "You are a helpful assistant. Use the tools when they are needed to answer correctly."
	}
	agent := core.NewAgent(p, reg, &tools.Context{Workdir: dir, MutQueue: tools.NewMutationQueue()}, system, maxTurns)
	// The registry holds only the suite's pretend tools (plus the agent's
	// own tool_search, which is never sent to the model), so no policy is
	// needed: nothing here can touch files, a shell or the network.
	agent.SetPolicy(nil, nil)
	if len(opts) > 0 && opts[0].Small {
		agent.SetSmall() // before ExposeOnly, which then sets the suite's tools
	}
	agent.ExposeOnly(names...)
	agent.SetSampling(s.Temperature, s.Seed)
	if s.MaxTokens > 0 {
		agent.SetMaxTokens(s.MaxTokens)
	}

	var final strings.Builder
	began := time.Now()
	_, runErr := agent.Run(ctx, []providers.Message{{Role: providers.RoleUser, Content: task.Prompt}}, func(e core.Event) {
		switch e.Type {
		case core.EventToolStart:
			res.Calls = append(res.Calls, Call{Tool: e.ToolName, Args: e.ToolArgs, Valid: true})
		case core.EventToolResult:
			// Calls in one batch run in parallel: give the result to the
			// first call of that tool still waiting for one.
			for i := range res.Calls {
				c := &res.Calls[i]
				if c.done || c.Tool != e.ToolName {
					continue
				}
				c.done = true
				if problem := callProblem(e, names); problem != "" {
					c.Valid, c.Problem = false, problem
				}
				break
			}
		case core.EventTextDelta:
			final.WriteString(e.Text)
		case core.EventTurnEnd:
			res.Turns = e.Turn
			final.Reset() // keep only the last turn's text as the final answer
		case core.EventDone:
			if e.Final != "" {
				final.Reset()
				final.WriteString(e.Final)
			}
			if e.Turns > 0 {
				res.Turns = e.Turns
			}
			if e.Total != nil {
				res.InputTokens = e.Total.InputTokens
				res.OutputTokens = e.Total.OutputTokens
			}
		}
	})
	res.Seconds = time.Since(began).Seconds()
	res.Final = strings.TrimSpace(final.String())
	if runErr != nil {
		res.Error = runErr.Error()
	}
	for _, c := range res.Calls {
		if !c.Valid {
			res.InvalidCalls++
		}
	}
	res.Failures = score(task.Expect, res)
	res.Pass = len(res.Failures) == 0 && res.Error == ""
	return res
}

// callProblem tells whether a finished call was invalid: an unknown tool, or
// arguments the tool refused.
func callProblem(e core.Event, names []string) string {
	known := false
	for _, n := range names {
		if n == e.ToolName {
			known = true
			break
		}
	}
	if !known {
		return "unknown tool"
	}
	if e.ToolErr != nil {
		return e.ToolErr.Error()
	}
	if strings.HasPrefix(e.Output, "error: ") {
		return strings.TrimPrefix(e.Output, "error: ")
	}
	return ""
}

// score returns why a run failed its task's rules ("" list = passed).
func score(x Expect, r Result) []string {
	var fails []string
	valid := make([]Call, 0, len(r.Calls))
	for _, c := range r.Calls {
		if c.Valid {
			valid = append(valid, c)
		}
	}
	// Required calls, in order, among valid calls.
	next := 0
	for _, c := range valid {
		if next < len(x.Calls) && c.Tool == x.Calls[next].Tool && callArgsMatch(x.Calls[next].Args, c.Args) {
			next++
		}
	}
	if next < len(x.Calls) {
		want := x.Calls[next]
		fails = append(fails, fmt.Sprintf("missing call %s %s", want.Tool, compact(want.Args)))
	}
	for _, banned := range x.NoCalls {
		for _, c := range r.Calls {
			if c.Tool == banned {
				fails = append(fails, "called forbidden tool "+banned)
				break
			}
		}
	}
	if x.NoToolCalls && len(r.Calls) > 0 {
		fails = append(fails, fmt.Sprintf("used %d tool calls where none were needed", len(r.Calls)))
	}
	if x.MaxCalls > 0 && len(r.Calls) > x.MaxCalls {
		fails = append(fails, fmt.Sprintf("%d tool calls, more than %d", len(r.Calls), x.MaxCalls))
	}
	low := strings.ToLower(r.Final)
	for _, s := range x.FinalContains {
		if !strings.Contains(low, strings.ToLower(s)) {
			fails = append(fails, fmt.Sprintf("final answer lacks %q", s))
		}
	}
	for _, s := range x.FinalNotContains {
		if strings.Contains(low, strings.ToLower(s)) {
			fails = append(fails, fmt.Sprintf("final answer contains %q", s))
		}
	}
	if x.FinalRegex != "" && !regexp.MustCompile(x.FinalRegex).MatchString(r.Final) {
		fails = append(fails, "final answer does not match "+x.FinalRegex)
	}
	return fails
}

func callArgsMatch(want map[string]any, raw string) bool {
	if len(want) == 0 {
		return true
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		return false
	}
	return argsMatch(want, got)
}

func compact(m map[string]any) string {
	if len(m) == 0 {
		return ""
	}
	b, _ := json.Marshal(normalize(m))
	return string(b)
}

// Summarize totals a set of results.
func Summarize(s *Suite, model string, results []Result) Summary {
	sum := Summary{Suite: s.Name, Model: model, Tasks: len(s.Tasks), Runs: len(results)}
	var turns, secs float64
	for _, r := range results {
		if r.Pass {
			sum.Passed++
		}
		if r.Error != "" {
			sum.Errors++
		}
		sum.ToolCalls += len(r.Calls)
		sum.InvalidCalls += r.InvalidCalls
		turns += float64(r.Turns)
		secs += r.Seconds
		sum.TotalInputTokens += r.InputTokens
		sum.TotalOutTokens += r.OutputTokens
	}
	if n := float64(len(results)); n > 0 {
		sum.PassRate = float64(sum.Passed) / n
		sum.MeanTurns = turns / n
		sum.MeanSeconds = secs / n
	}
	if sum.ToolCalls > 0 {
		sum.ValidCallRate = float64(sum.ToolCalls-sum.InvalidCalls) / float64(sum.ToolCalls)
	} else {
		sum.ValidCallRate = 1
	}
	return sum
}
