# Quick Start Guide

## Installation

```bash
bun install
```

## Run Examples

```bash
# 1. Hello World - Basic setup and search
bun run example1

# 2. Indexing - Compare HNSW vs Flat
bun run example2

# 3. Similarity Metrics - Cosine vs L2
bun run example3

# 4. Metadata Filtering - JSON vs YAML
bun run example4

# 5. Two-Pass Chunking - KB + Cache
bun run example5

# 6. Interactive CLI - Memory recall tool
bun run recall
```

## Example 6 Commands

```
> Your question here              # Search memories
/store fact | tags                # Add memory
/update old >> new                # Update memory
/list                             # Show all
/exit                             # Quit
```

## Troubleshooting

```bash
# Reinstall dependencies
bun install

# Reset database
rm -rf data/lancedb

# Check Bun version
bun --version
```
