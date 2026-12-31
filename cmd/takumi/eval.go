package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"

	"takumi/internal/eval"
	"takumi/internal/providers"
)

// cmdEval runs a suite of tool-calling tasks against one model and writes one
// JSON file per run plus a summary. It needs no config file, so it can point
// straight at a local server (llama.cpp, Ollama, vLLM) or a hosted API.
func cmdEval(args []string) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	providerName := fs.String("provider", "openai", "provider protocol: openai (any OpenAI-compatible server) | anthropic")
	baseURL := fs.String("base-url", "http://127.0.0.1:8080/v1", "server base URL")
	model := fs.String("model", "local", "model name sent to the server")
	keyEnv := fs.String("api-key-env", "", "environment variable that holds the API key (empty for local servers)")
	out := fs.String("out", "eval-results", "directory for the result files")
	repeat := fs.Int("repeat", 1, "runs per task")
	offline := fs.Bool("offline", false, "refuse any server that is not on this machine")
	small := fs.Bool("small", false, "small-model mode: one tool call at a time, schema hints on wrong calls")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return errUsageShown
	}
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: takumi eval [options] suite.yaml")
	}
	suite, err := eval.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	key := ""
	if *keyEnv != "" {
		key = os.Getenv(*keyEnv)
		if key == "" {
			return fmt.Errorf("%s is empty", *keyEnv)
		}
	}
	if *offline {
		if err := providers.CheckLocalURL(*baseURL); err != nil {
			return err
		}
		providers.SetOffline(true)
	}
	p := providers.New(*providerName, key, *baseURL, *model)
	if p == nil {
		return fmt.Errorf("unknown provider %q", *providerName)
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var results []eval.Result
	for _, task := range suite.Tasks {
		for run := 1; run <= *repeat; run++ {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			r := eval.RunTask(ctx, suite, task, p, *model, run, eval.Options{Small: *small})
			results = append(results, r)
			mark := "PASS"
			if !r.Pass {
				mark = "FAIL"
			}
			fmt.Printf("%s %s #%d  calls=%d invalid=%d turns=%d %.1fs\n", mark, task.ID, run, len(r.Calls), r.InvalidCalls, r.Turns, r.Seconds)
			for _, f := range r.Failures {
				fmt.Printf("     - %s\n", f)
			}
			if r.Error != "" {
				fmt.Printf("     ! %s\n", r.Error)
			}
			if err := writeJSON(filepath.Join(*out, fmt.Sprintf("%s__r%d.json", task.ID, run)), r); err != nil {
				return err
			}
		}
	}
	sum := eval.Summarize(suite, *model, results)
	if err := writeJSON(filepath.Join(*out, "summary.json"), sum); err != nil {
		return err
	}
	fmt.Printf("\n%s · %s: %d/%d passed (%.0f%%), valid tool calls %.0f%%, mean %.1f turns, %.1fs\n",
		sum.Suite, sum.Model, sum.Passed, sum.Runs, 100*sum.PassRate, 100*sum.ValidCallRate, sum.MeanTurns, sum.MeanSeconds)
	return nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}
