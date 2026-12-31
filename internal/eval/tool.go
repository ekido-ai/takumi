package eval

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"

	"takumi/internal/tools"
)

// suiteTool serves a pretend tool. A call whose arguments break the tool's
// schema gets an error back, and the run records it as an invalid call.
type suiteTool struct {
	def Tool
}

func (t *suiteTool) Name() string        { return t.def.Name }
func (t *suiteTool) Description() string { return t.def.Description }
func (t *suiteTool) Schema() map[string]any {
	if t.def.Parameters == nil {
		return map[string]any{"type": "object", "properties": map[string]any{}}
	}
	return normalize(t.def.Parameters).(map[string]any)
}
func (t *suiteTool) IsReadOnly() bool        { return true }
func (t *suiteTool) IsConcurrencySafe() bool { return true }

func (t *suiteTool) Execute(_ context.Context, _ *tools.Context, raw json.RawMessage) (string, error) {
	var args map[string]any
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("arguments are not a JSON object: %v", err)
	}
	if problem := checkArgs(t.Schema(), args); problem != "" {
		return "", fmt.Errorf("invalid arguments: %s", problem)
	}
	for _, r := range t.def.Responses {
		if argsMatch(r.When, args) {
			return r.Output, nil
		}
	}
	if t.def.Default != "" {
		return t.def.Default, nil
	}
	return `{"result":"ok"}`, nil
}

// checkArgs applies the parts of JSON Schema that tool calls need: required
// keys, top-level types, enums, and additionalProperties: false. It returns
// "" when the arguments are fine.
func checkArgs(schema map[string]any, args map[string]any) string {
	props, _ := schema["properties"].(map[string]any)
	if req, ok := schema["required"].([]any); ok {
		for _, k := range req {
			name, _ := k.(string)
			if _, present := args[name]; !present {
				return fmt.Sprintf("missing required %q", name)
			}
		}
	}
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		p, known := props[k].(map[string]any)
		if !known {
			if ap, ok := schema["additionalProperties"].(bool); ok && !ap {
				return fmt.Sprintf("unknown argument %q", k)
			}
			continue
		}
		if want, ok := p["type"].(string); ok && !typeOK(want, args[k]) {
			return fmt.Sprintf("%q should be %s", k, want)
		}
		if enum, ok := p["enum"].([]any); ok {
			found := false
			for _, e := range enum {
				if equal(e, args[k]) {
					found = true
					break
				}
			}
			if !found {
				return fmt.Sprintf("%q is not one of the allowed values", k)
			}
		}
	}
	return ""
}

func typeOK(want string, v any) bool {
	switch want {
	case "string":
		_, ok := v.(string)
		return ok
	case "number":
		_, ok := v.(float64)
		return ok
	case "integer":
		f, ok := v.(float64)
		return ok && f == math.Trunc(f)
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "null":
		return v == nil
	}
	return true
}

// argsMatch reports whether every key in want equals the argument in got.
// Strings compare case-insensitively after trimming spaces.
func argsMatch(want, got map[string]any) bool {
	for k, w := range want {
		g, ok := got[k]
		if !ok || !equal(normalize(w), g) {
			return false
		}
	}
	return true
}

func equal(a, b any) bool {
	if as, ok := a.(string); ok {
		bs, ok := b.(string)
		return ok && strings.EqualFold(strings.TrimSpace(as), strings.TrimSpace(bs))
	}
	aj, _ := json.Marshal(normalize(a))
	bj, _ := json.Marshal(normalize(b))
	return string(aj) == string(bj)
}

// normalize turns YAML-decoded values (int, map[string]any with nested
// []any) into the shapes encoding/json produces, so they compare cleanly.
func normalize(v any) any {
	switch x := v.(type) {
	case int:
		return float64(x)
	case int64:
		return float64(x)
	case float32:
		return float64(x)
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = normalize(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = normalize(val)
		}
		return out
	}
	return v
}
