package providers

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"
	"time"
)

// offline, when set, makes every provider client refuse to connect to any
// address that is not on this machine. It is set once at startup by
// --offline (or offline: true in the config), before providers are built.
var offline atomic.Bool

// SetOffline turns offline mode on or off for clients built afterwards.
func SetOffline(on bool) { offline.Store(on) }

// Offline reports whether offline mode is on.
func Offline() bool { return offline.Load() }

// CheckLocalURL returns an error unless raw is an http(s) URL whose host is
// loopback (localhost, 127.0.0.0/8 or ::1).
func CheckLocalURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("offline: bad URL %q: %v", raw, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("offline: %q is not an http(s) URL", raw)
	}
	if !isLoopbackHost(u.Hostname()) {
		return fmt.Errorf("offline: %s is not on this machine; offline mode only talks to localhost", u.Host)
	}
	return nil
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// newHTTPClient builds a provider's client. In offline mode it ignores proxy
// settings and its dialer refuses every address that does not resolve to
// loopback only, so a redirect or a DNS answer cannot take traffic off the
// machine.
func newHTTPClient() *http.Client {
	if !Offline() {
		return &http.Client{Timeout: 0}
	}
	dialer := &net.Dialer{Timeout: 10 * time.Second}
	tr := &http.Transport{
		Proxy:             nil,
		ForceAttemptHTTP2: true,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil {
				return nil, err
			}
			if len(ips) == 0 {
				return nil, fmt.Errorf("offline: %s did not resolve", host)
			}
			for _, ip := range ips {
				if !ip.IP.IsLoopback() {
					return nil, fmt.Errorf("offline: refused %s (%s is not on this machine)", addr, ip.IP)
				}
			}
			return dialer.DialContext(ctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
	}
	return &http.Client{Timeout: 0, Transport: tr}
}
