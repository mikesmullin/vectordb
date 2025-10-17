# LanceDB Learning Examples

A comprehensive collection of examples to learn **LanceDB** vector database using **Bun** runtime.

## 🎯 Overview

This workspace contains 6 progressive examples that teach you how to use LanceDB for building AI-powered applications with vector search, embeddings, and memory systems.

## 📋 Prerequisites

- [Bun](https://bun.sh/) runtime installed
- Basic understanding of JavaScript/TypeScript
- Familiarity with embeddings and vector databases (helpful but not required)

## 🚀 Getting Started

### Installation

```bash
# Install dependencies
bun install
```

### Running Examples

Each example can be run individually:

```bash
# Example 1: Hello World
bun run example1

# Example 2: Indexing Structures
bun run example2

# Example 3: Similarity Metrics
bun run example3

# Example 4: Metadata Filtering
bun run example4

# Example 5: Two-Pass Chunking
bun run example5

# Example 6: Interactive CLI
bun run recall
```

## 📚 Examples

### Example 1: Hello World (`example1.mjs`)

**What you'll learn:**
- Basic LanceDB setup and connection
- Creating embeddings with Xenova/Transformers
- Storing facts in a vector database
- Performing semantic search queries
- Understanding vector distances

**Key concepts:**
- Embedding generation
- Vector storage
- Semantic similarity search
- Distance metrics

**Run it:**
```bash
bun run example1
```

---

### Example 2: Indexing Structures (`example2.mjs`)

**What you'll learn:**
- Flat (brute-force) indexing
- HNSW (Hierarchical Navigable Small World) indexing
- Performance comparison between index types
- When to use each index type

**Key concepts:**
- Approximate Nearest Neighbor (ANN) search
- Index building and configuration
- Speed vs accuracy trade-offs
- Scalability considerations

**Run it:**
```bash
bun run example2
```

**Output includes:**
- Search time comparisons
- Index build times
- Performance recommendations

---

### Example 3: Similarity Metrics (`example3.mjs`)

**What you'll learn:**
- Cosine similarity (via L2 on normalized vectors)
- Euclidean (L2) distance
- When to use each metric
- Impact on search results

**Key concepts:**
- Vector normalization
- Distance vs similarity
- Magnitude importance
- Metric selection for different use cases

**Run it:**
```bash
bun run example3
```

**Covers:**
- Text similarity (cosine)
- Spatial distance (L2)
- Comparative ranking

---

### Example 4: Metadata Filtering (`example4.mjs`)

**What you'll learn:**
- JSON metadata structure
- YAML metadata structure
- Filtering queries with predicates
- Hybrid metadata approaches

**Key concepts:**
- Structured vs semi-structured metadata
- SQL-like filtering
- Schema design
- Performance optimization

**Run it:**
```bash
bun run example4
```

**Demonstrates:**
- Category/topic filtering
- Date range queries
- Attribute-based search
- Metadata best practices

---

### Example 5: Two-Pass Chunking (`example5.mjs`)

**What you'll learn:**
- Knowledge base with doc-at-once embeddings
- Short-lived chunk cache
- Hybrid retrieval strategy
- Cache compaction

**Key concepts:**
- Long-term vs short-term memory
- Recency boosting
- TTL-based expiration
- Memory management

**Run it:**
```bash
bun run example5
```

**Based on:** [Two-pass chunking strategy](https://x.com/NainaChaturved8/status/1978219849194107129)

**Use cases:**
- Conversational AI
- RAG systems with session context
- Multi-turn dialogue systems

---

### Example 6: Interactive CLI (`example6-recall.mjs`)

**What you'll learn:**
- Building an interactive memory system
- Real-time vector search
- Memory storage and updates
- Formatted CLI output

**Key features:**
- 💬 Natural language queries
- 🧠 Memory retrieval with relevance scores
- 📝 Store new memories
- ✏️ Update existing memories
- 📋 List all memories
- ⏱️ Performance timing

**Run it:**
```bash
bun run recall
```

**Commands:**
```
> What is my name?                    # Query memories
/store <fact> | <tags>                # Store new memory
/update <old fact> >> <new fact>      # Update memory
/list                                 # List all memories
/clear                                # Clear screen
/exit                                 # Exit
```

**Example interaction:**
```
> Hi do you know my name?
───
0.24s | Retrieved memories:
      | - fact: `User's name is AVB.`, relevance: 0.39, tags: 'personal, identity, name'
      | - fact: `User's YouTube channel is called 'Neural Breakdown'.`, relevance: 0.29, tags: 'personal_profile, projects, youtube'
      
0.26s | Assistant
      | Yes, I do. Your name is AVB.

> User's name is AVB. >> User's name is Avishek.
───
0.30s | Updated memory:
      | - original: `User's name is AVB.`
      | - updated: `User's name is Avishek.`
```

---

## 🗂️ Project Structure

```
.
├── src/
│   ├── example1.mjs          # Hello World
│   ├── example2.mjs          # Indexing Structures
│   ├── example3.mjs          # Similarity Metrics
│   ├── example4.mjs          # Metadata Filtering
│   ├── example5.mjs          # Two-Pass Chunking
│   └── example6-recall.mjs   # Interactive CLI
├── data/
│   └── lancedb/              # LanceDB storage (auto-created)
├── package.json
├── PROMPT.md
└── README.md
```

## 🧠 Key Concepts Covered

### Vector Embeddings
- Text to vector conversion
- Semantic representation
- Normalized vs unnormalized vectors

### Indexing
- **Flat**: Exact search, slower but 100% accurate
- **HNSW**: Fast approximate search, scales well

### Distance Metrics
- **Cosine Similarity**: Best for text/semantic search
- **L2 (Euclidean)**: Best for spatial data

### Metadata
- **JSON**: Structured, fast filtering
- **YAML**: Human-readable, flexible

### Memory Strategies
- **Long-term KB**: Stable knowledge base
- **Short-term Cache**: Recent context with TTL
- **Hybrid Retrieval**: Best of both worlds

## 📊 Use Cases

These examples prepare you for building:

- 🤖 **RAG Systems**: Retrieval-Augmented Generation
- 💬 **Chatbots**: With long-term memory
- 🔍 **Semantic Search**: Beyond keyword matching
- 🧠 **Personal AI**: Remembering user preferences
- 📚 **Knowledge Bases**: Intelligent documentation
- 🎯 **Recommendation Engines**: Content similarity

## 🔧 Technical Stack

- **Runtime**: Bun (faster than Node.js)
- **Vector DB**: LanceDB (embedded, serverless)
- **Embeddings**: Xenova/Transformers (ONNX)
- **Model**: all-MiniLM-L6-v2 (384 dimensions)
- **Format**: ES6 modules (`.mjs`)

## 💡 Tips & Best Practices

### Performance
- Use HNSW for datasets > 10K vectors
- Normalize vectors for cosine similarity
- Create indexes after bulk inserts
- Monitor cache size in two-pass systems

### Metadata
- Index frequently filtered fields
- Use JSON for structured data
- Use YAML for human-readable configs
- Combine both in hybrid approach

### Memory Management
- Set appropriate TTLs for cache
- Regularly compact expired entries
- Migrate important cache to KB
- Monitor database size

### Embeddings
- Use consistent models
- Normalize for cosine similarity
- Cache embeddings when possible
- Choose model based on use case

## 🐛 Troubleshooting

### "Cannot find module"
```bash
bun install
```

### Slow embedding generation
- First run downloads the model (~90MB)
- Subsequent runs use cached model
- Consider using GPU for large datasets

### Database errors
```bash
# Remove database and start fresh
rm -rf data/lancedb
```

## 📖 Further Reading

- [LanceDB Documentation](https://lancedb.github.io/lancedb/)
- [Vector Databases Explained](https://www.pinecone.io/learn/vector-database/)
- [RAG Systems Guide](https://www.anthropic.com/index/retrieval-augmented-generation)
- [Embeddings Overview](https://platform.openai.com/docs/guides/embeddings)

## 🎓 Learning Path

1. **Start with Example 1**: Understand basics
2. **Example 2 & 3**: Learn about performance
3. **Example 4**: Master metadata
4. **Example 5**: Advanced memory strategies
5. **Example 6**: Build interactive applications

## 🚀 Next Steps

After completing these examples, you can:

1. **Integrate a real LLM**: Replace mock responses with OpenAI/Anthropic
2. **Add persistence**: Save conversation history
3. **Scale up**: Handle larger datasets (millions of vectors)
4. **Deploy**: Build a production RAG system
5. **Optimize**: Fine-tune for your specific use case

## 📝 Notes

- All examples include verbose logging for learning
- Database files are created in `data/lancedb/`
- Examples are independent and can run in any order
- Data is persisted between runs (except Example 6 which resets)

## 🤝 Contributing

This is a learning project. Feel free to:
- Experiment with the code
- Try different embedding models
- Add more examples
- Share your learnings

## 📄 License

MIT - Feel free to use for learning and building!

---

**Happy Learning! 🎉**

Built with ❤️ using LanceDB and Bun
