package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"
	"time"
)

type cacheEntry struct {
	payload   []byte
	expiresAt time.Time
	lastUsed  time.Time
}

// QueryCache is a thread-safe TTL in-memory cache with bounded size.
type QueryCache struct {
	mu         sync.RWMutex
	entries    map[string]cacheEntry
	ttl        time.Duration
	maxEntries int
	hits       uint64
	misses     uint64
}

// CacheStats summarizes cache utilization and efficiency.
type CacheStats struct {
	Hits       uint64  `json:"hits"`
	Misses     uint64  `json:"misses"`
	Entries    int     `json:"entries"`
	MaxEntries int     `json:"max_entries"`
	TTLSeconds int64   `json:"ttl_seconds"`
	HitRatePct float64 `json:"hit_rate_pct"`
}

// NewQueryCache creates a QueryCache with the given TTL and maximum item capacity.
func NewQueryCache(ttl time.Duration, maxEntries int) *QueryCache {
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	if maxEntries <= 0 {
		maxEntries = 500
	}
	return &QueryCache{
		entries:    make(map[string]cacheEntry),
		ttl:        ttl,
		maxEntries: maxEntries,
	}
}

// BuildCacheKey creates a deterministic SHA-256 cache key for a RAG request.
func BuildCacheKey(query, model string, topK int, useNorm, hybrid bool, provider, llmModel string) string {
	raw := fmt.Sprintf("%s|%s|%d|%t|%t|%s|%s", query, model, topK, useNorm, hybrid, provider, llmModel)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

// Get retrieves a cached JSON payload if present and unexpired.
func (c *QueryCache) Get(key string) ([]byte, bool) {
	now := time.Now()
	c.mu.Lock()
	defer c.mu.Unlock()

	entry, ok := c.entries[key]
	if !ok {
		c.misses++
		return nil, false
	}
	if now.After(entry.expiresAt) {
		delete(c.entries, key)
		c.misses++
		return nil, false
	}
	entry.lastUsed = now
	c.entries[key] = entry
	c.hits++

	cp := make([]byte, len(entry.payload))
	copy(cp, entry.payload)
	return cp, true
}

// Set inserts or updates a cached JSON payload, evicting the oldest entry if full.
func (c *QueryCache) Set(key string, payload []byte) {
	now := time.Now()
	cp := make([]byte, len(payload))
	copy(cp, payload)

	c.mu.Lock()
	defer c.mu.Unlock()

	if _, exists := c.entries[key]; !exists && len(c.entries) >= c.maxEntries {
		c.evictOldestLocked(now)
	}
	c.entries[key] = cacheEntry{
		payload:   cp,
		expiresAt: now.Add(c.ttl),
		lastUsed:  now,
	}
}

func (c *QueryCache) evictOldestLocked(now time.Time) {
	var oldestKey string
	var oldestTime time.Time
	first := true

	for k, v := range c.entries {
		if now.After(v.expiresAt) {
			delete(c.entries, k)
			return
		}
		if first || v.lastUsed.Before(oldestTime) {
			oldestKey = k
			oldestTime = v.lastUsed
			first = false
		}
	}
	if oldestKey != "" {
		delete(c.entries, oldestKey)
	}
}

// Clear removes all cached responses (e.g. when the active corpus model changes).
func (c *QueryCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = make(map[string]cacheEntry)
}

// Stats returns thread-safe hit/miss metrics.
func (c *QueryCache) Stats() CacheStats {
	c.mu.RLock()
	defer c.mu.RUnlock()

	total := c.hits + c.misses
	rate := 0.0
	if total > 0 {
		rate = float64(c.hits) * 100.0 / float64(total)
	}
	return CacheStats{
		Hits:       c.hits,
		Misses:     c.misses,
		Entries:    len(c.entries),
		MaxEntries: c.maxEntries,
		TTLSeconds: int64(c.ttl.Seconds()),
		HitRatePct: float64(int(rate*100)) / 100,
	}
}
