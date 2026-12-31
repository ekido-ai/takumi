package policy

import (
	"regexp"
	"strings"
)

// In offline mode, bash commands that plainly reach the network are denied
// before any sticky answer or mode applies. This is a screen, not a
// sandbox: a program can still open a socket by itself. Takumi's own
// traffic is held to localhost by the provider client.

var netCommands = map[string]bool{
	"curl": true, "wget": true, "ssh": true, "scp": true, "sftp": true, "ftp": true,
	"telnet": true, "nc": true, "ncat": true, "netcat": true, "socat": true, "rsync": true,
	"invoke-webrequest": true, "iwr": true, "invoke-restmethod": true, "irm": true,
	"aria2c": true, "http": true, "https": true, "xh": true,
}

// subcommands that fetch or publish, per tool.
var netSubcommands = map[string]map[string]bool{
	"git":             {"push": true, "pull": true, "fetch": true, "clone": true, "ls-remote": true, "submodule": true, "remote": true},
	"go":              {"get": true, "install": true, "mod": true},
	"pip":             {"install": true, "download": true},
	"pip3":            {"install": true, "download": true},
	"uv":              {"pip": true, "add": true, "sync": true, "tool": true},
	"npm":             {"install": true, "i": true, "ci": true, "add": true, "publish": true, "update": true},
	"pnpm":            {"install": true, "i": true, "add": true, "publish": true, "update": true},
	"yarn":            {"install": true, "add": true, "publish": true, "upgrade": true},
	"cargo":           {"install": true, "fetch": true, "publish": true, "update": true, "add": true},
	"gem":             {"install": true, "push": true, "update": true},
	"docker":          {"pull": true, "push": true, "login": true},
	"apt":             {"install": true, "update": true, "upgrade": true},
	"apt-get":         {"install": true, "update": true, "upgrade": true},
	"brew":            {"install": true, "update": true, "upgrade": true},
	"winget":          {"install": true, "upgrade": true},
	"gh":              {"api": true, "pr": true, "issue": true, "repo": true, "release": true},
	"huggingface-cli": {"download": true, "upload": true},
	"hf":              {"download": true, "upload": true},
}

var cmdSplit = regexp.MustCompile("&&|\\|\\||[;|\\n`]|\\$\\(")

// UsesNetwork reports whether any command in a shell line is one that plainly
// reaches the network.
func UsesNetwork(line string) bool {
	for _, part := range cmdSplit.Split(line, -1) {
		words := strings.Fields(strings.TrimLeft(part, " \t({"))
		// skip env assignments and wrappers: FOO=1 sudo env curl ...
		for len(words) > 0 && (strings.Contains(words[0], "=") || words[0] == "sudo" || words[0] == "env" ||
			words[0] == "exec" || words[0] == "time" || words[0] == "nohup" || words[0] == "command") {
			words = words[1:]
		}
		if len(words) == 0 {
			continue
		}
		name := strings.ToLower(words[0])
		if i := strings.LastIndexAny(name, `/\`); i >= 0 {
			name = name[i+1:]
		}
		name = strings.TrimSuffix(name, ".exe")
		if netCommands[name] {
			return true
		}
		if subs, ok := netSubcommands[name]; ok {
			rest := words[1:]
			for i := 0; i < len(rest); i++ {
				w := rest[i]
				if w == "-C" || w == "-c" || w == "--git-dir" || w == "--work-tree" {
					i++ // these flags take a value
					continue
				}
				if strings.HasPrefix(w, "-") {
					continue
				}
				if subs[strings.ToLower(w)] {
					return true
				}
				break // only the first non-flag word is the subcommand
			}
		}
		// python -m pip install ...
		if (name == "python" || name == "python3" || name == "py") && strings.Contains(part, "-m pip install") {
			return true
		}
	}
	return false
}
