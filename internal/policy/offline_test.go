package policy

import (
	"encoding/json"
	"testing"
)

func TestUsesNetwork(t *testing.T) {
	yes := []string{
		"curl https://x.io", "wget -q http://a", "ls && curl x", "echo hi | nc host 80", "sudo apt-get install jq",
		"git push origin main", "git -C repo fetch", "pip install requests", "python -m pip install x", "npm i left-pad",
		"go get example.com/m", "FOO=1 /usr/bin/curl x", "docker pull alpine", "echo $(curl -s x)", "ssh box ls",
		"Invoke-WebRequest https://x", "curl.exe https://x",
	}
	no := []string{
		"ls -la", "go test ./...", "git status", "git commit -m 'curl is a word'", "npm test", "cat curl.txt",
		"python script.py", "go build ./...", "pip list", "docker ps", "grep -r wget .",
	}
	for _, c := range yes {
		if !UsesNetwork(c) {
			t.Errorf("should reach the network: %q", c)
		}
	}
	for _, c := range no {
		if UsesNetwork(c) {
			t.Errorf("should be local: %q", c)
		}
	}
}

func bashArgs(cmd string) string {
	b, _ := json.Marshal(map[string]string{"command": cmd})
	return string(b)
}

func TestOfflineDeniesNetworkEvenWithStickyAllow(t *testing.T) {
	p := New("auto")
	p.Offline = true
	p.Sticky[stickyKey("bash", bashArgs("curl https://x.io"))] = true
	if got := p.Check("bash", bashArgs("curl https://x.io")); got != Deny {
		t.Errorf("offline curl = %v, want Deny", got)
	}
	if got := p.Check("bash", bashArgs("go test ./...")); got != Allow {
		t.Errorf("offline go test = %v, want Allow", got)
	}
	p.Offline = false
	if got := p.Check("bash", bashArgs("curl https://x.io")); got == Deny {
		t.Errorf("online curl should not be denied by the offline screen")
	}
}
