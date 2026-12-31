package providers

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCheckLocalURL(t *testing.T) {
	for _, ok := range []string{"http://127.0.0.1:8080/v1", "http://localhost:11434/v1", "http://[::1]:8080", "https://127.0.0.2/v1"} {
		if err := CheckLocalURL(ok); err != nil {
			t.Errorf("%s: %v", ok, err)
		}
	}
	for _, bad := range []string{"https://api.openai.com/v1", "http://192.168.1.5:8080", "http://localhost.example.com", "ftp://127.0.0.1", "http://0.0.0.0:8080"} {
		if err := CheckLocalURL(bad); err == nil {
			t.Errorf("%s: want an error", bad)
		}
	}
}

func TestOfflineClientTalksToLocalhostOnly(t *testing.T) {
	SetOffline(true)
	defer SetOffline(false)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	local := New("local", "", srv.URL, "m")
	ch, err := local.Stream(context.Background(), ChatRequest{Messages: []Message{{Role: RoleUser, Content: "hi"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range collectEvents(t, ch) {
		if e.Type == TypeError {
			t.Fatalf("local server refused: %v", e.Err)
		}
	}

	// A non-loopback address is refused by the dialer itself (TEST-NET-1, never routed).
	remote := New("openai", "k", "http://192.0.2.1/v1", "m")
	ch, err = remote.Stream(context.Background(), ChatRequest{Messages: []Message{{Role: RoleUser, Content: "hi"}}})
	if err == nil {
		var got error
		for _, e := range collectEvents(t, ch) {
			if e.Type == TypeError {
				got = e.Err
			}
		}
		err = got
	}
	if err == nil || !strings.Contains(err.Error(), "offline: refused") {
		t.Fatalf("want an offline refusal, got %v", err)
	}
}
