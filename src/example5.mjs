/**
 * Example 5: Two-Pass Chunking Strategy
 * 
 * This example demonstrates:
 * - Pass 1: Knowledge base with doc-at-once embeddings (long-term)
 * - Pass 2: Short-lived compacted chunk cache (recent context)
 * - Hybrid retrieval combining both sources
 * 
 * Based on the concept from: https://x.com/NainaChaturved8/status/1978219849194107129
 * 
 * Strategy:
 * - Long-term KB: Full documents embedded as single units
 * - Short-term cache: Recent conversation chunks, frequently compacted
 * - Search both, merge results by relevance
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';

console.log('🚀 Starting LanceDB Two-Pass Chunking Example\n');

// Initialize embedding model
console.log('📦 Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Embedding model loaded\n');

// Connect to LanceDB
console.log('🔌 Connecting to LanceDB...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected to LanceDB\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📚 PASS 1: KNOWLEDGE BASE (Doc-at-Once)');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('📝 Preparing knowledge base documents...');
console.log('   Strategy: Embed entire documents as single units\n');

// Simulate knowledge base documents (full documents)
const knowledgeBaseDocs = [
  {
    title: "Python Programming Guide",
    content: `Python is a high-level, interpreted programming language known for its simplicity and readability. 
Created by Guido van Rossum in 1991, Python emphasizes code readability with significant whitespace. 
It supports multiple programming paradigms including procedural, object-oriented, and functional programming. 
Python is widely used for web development, data science, artificial intelligence, and automation.`,
    type: "guide",
    category: "programming",
    created: "2024-01-15"
  },
  {
    title: "Machine Learning Basics",
    content: `Machine learning is a subset of artificial intelligence that enables systems to learn from data. 
It involves training algorithms to recognize patterns and make decisions without explicit programming. 
Common types include supervised learning, unsupervised learning, and reinforcement learning. 
Applications range from image recognition to natural language processing.`,
    type: "tutorial",
    category: "ai",
    created: "2024-02-10"
  },
  {
    title: "Vector Database Overview",
    content: `Vector databases store and query high-dimensional vectors efficiently. They are essential for 
similarity search in AI applications. Unlike traditional databases, vector databases use specialized 
indexing structures like HNSW and IVF. They enable fast approximate nearest neighbor search, making 
them ideal for RAG systems, recommendation engines, and semantic search.`,
    type: "documentation",
    category: "database",
    created: "2024-03-05"
  }
];

console.log(`📊 Knowledge base documents: ${knowledgeBaseDocs.length}\n`);

// Create embeddings for full documents
console.log('🧮 Generating doc-at-once embeddings...');
const kbData = [];

for (let i = 0; i < knowledgeBaseDocs.length; i++) {
  const doc = knowledgeBaseDocs[i];

  console.log(`   Processing: "${doc.title}"`);
  console.log(`   ↳ Content length: ${doc.content.length} characters`);

  // Embed the entire document content
  const output = await embedder(doc.content, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  kbData.push({
    id: `kb_${i + 1}`,
    title: doc.title,
    content: doc.content,
    type: doc.type,
    category: doc.category,
    created: doc.created,
    source: "knowledge_base",
    vector: embedding
  });

  console.log(`   ✅ Embedded as single vector\n`);
}

// Create knowledge base table
console.log('💾 Creating knowledge base table...');
const kbTableName = 'knowledge_base';
try {
  await db.dropTable(kbTableName);
} catch (e) { }
const kbTable = await db.createTable(kbTableName, kbData);
console.log(`✅ Knowledge base table created with ${kbData.length} documents\n`);

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('💬 PASS 2: CHUNK CACHE (Short-Lived Context)');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('📝 Preparing chunk cache...');
console.log('   Strategy: Recent conversation/interaction chunks\n');

// Simulate recent conversation chunks (short-lived cache)
const conversationChunks = [
  {
    text: "User asked about Python's simplicity and readability features",
    context: "Recent conversation about programming languages",
    timestamp: Date.now() - 300000, // 5 minutes ago
    session_id: "session_123",
    ttl: 3600 // 1 hour TTL
  },
  {
    text: "Discussion about vector databases and their use in RAG systems",
    context: "Technical discussion about AI infrastructure",
    timestamp: Date.now() - 120000, // 2 minutes ago
    session_id: "session_123",
    ttl: 3600
  },
  {
    text: "User wants to implement semantic search for their app",
    context: "Project planning conversation",
    timestamp: Date.now() - 60000, // 1 minute ago
    session_id: "session_123",
    ttl: 3600
  },
  {
    text: "Comparing HNSW and Flat indexing strategies",
    context: "Performance optimization discussion",
    timestamp: Date.now() - 30000, // 30 seconds ago
    session_id: "session_123",
    ttl: 3600
  }
];

console.log(`📊 Chunk cache entries: ${conversationChunks.length}\n`);

// Create embeddings for chunks
console.log('🧮 Generating chunk embeddings...');
const chunkData = [];

for (let i = 0; i < conversationChunks.length; i++) {
  const chunk = conversationChunks[i];

  const ageSeconds = Math.floor((Date.now() - chunk.timestamp) / 1000);
  console.log(`   Chunk ${i + 1}: "${chunk.text.substring(0, 50)}..."`);
  console.log(`   ↳ Age: ${ageSeconds}s | TTL: ${chunk.ttl}s`);

  const output = await embedder(chunk.text, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  chunkData.push({
    id: `chunk_${i + 1}`,
    text: chunk.text,
    context: chunk.context,
    timestamp: chunk.timestamp,
    session_id: chunk.session_id,
    ttl: chunk.ttl,
    source: "chunk_cache",
    vector: embedding
  });

  console.log(`   ✅ Embedded\n`);
}

// Create chunk cache table
console.log('💾 Creating chunk cache table...');
const chunkTableName = 'chunk_cache';
try {
  await db.dropTable(chunkTableName);
} catch (e) { }
const chunkTable = await db.createTable(chunkTableName, chunkData);
console.log(`✅ Chunk cache table created with ${chunkData.length} chunks\n`);

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🔍 HYBRID RETRIEVAL: Querying Both Sources');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

const testQueries = [
  "How do vector databases work?",
  "What was discussed about indexing recently?"
];

for (const query of testQueries) {
  console.log(`\n📋 Query: "${query}"`);
  console.log('─────────────────────────────────────────\n');

  // Generate query embedding
  const queryOutput = await embedder(query, { pooling: 'mean', normalize: true });
  const queryVector = Array.from(queryOutput.data);

  console.log('🔎 Searching knowledge base (Pass 1)...');
  const kbResults = await kbTable
    .vectorSearch(queryVector)
    .limit(2)
    .toArray();

  console.log(`   Found ${kbResults.length} results from KB:\n`);
  kbResults.forEach((result, idx) => {
    console.log(`   ${idx + 1}. "${result.title}"`);
    console.log(`      Distance: ${result._distance.toFixed(6)}`);
    console.log(`      Type: ${result.type} | Category: ${result.category}`);
    console.log(`      Source: ${result.source} (long-term)`);
  });
  console.log();

  console.log('🔎 Searching chunk cache (Pass 2)...');
  const chunkResults = await chunkTable
    .vectorSearch(queryVector)
    .limit(2)
    .toArray();

  console.log(`   Found ${chunkResults.length} results from cache:\n`);
  chunkResults.forEach((result, idx) => {
    const ageSeconds = Math.floor((Date.now() - result.timestamp) / 1000);
    console.log(`   ${idx + 1}. "${result.text}"`);
    console.log(`      Distance: ${result._distance.toFixed(6)}`);
    console.log(`      Age: ${ageSeconds}s | Context: ${result.context}`);
    console.log(`      Source: ${result.source} (short-term)`);
  });
  console.log();

  console.log('🔄 Merging results by relevance...');

  // Combine and sort by distance
  const allResults = [
    ...kbResults.map(r => ({ ...r, boost: 1.0 })), // KB results
    ...chunkResults.map(r => ({
      ...r,
      boost: 1.2 // Boost recent chunks slightly
    }))
  ];

  // Apply recency boost to chunks
  const scoredResults = allResults.map(result => {
    let score = result._distance;

    if (result.source === 'chunk_cache') {
      // Boost recent chunks
      const ageSeconds = (Date.now() - result.timestamp) / 1000;
      const recencyBoost = Math.max(0, 1 - (ageSeconds / result.ttl)) * 0.1;
      score = score * (1 - recencyBoost);
    }

    return {
      ...result,
      final_score: score
    };
  });

  // Sort by final score
  scoredResults.sort((a, b) => a.final_score - b.final_score);

  console.log('\n   📊 Merged results (top 3):\n');
  scoredResults.slice(0, 3).forEach((result, idx) => {
    console.log(`   ${idx + 1}. [${result.source}] ${result.title || result.text.substring(0, 50) + '...'}`);
    console.log(`      Original distance: ${result._distance.toFixed(6)}`);
    console.log(`      Final score: ${result.final_score.toFixed(6)}`);
    if (result.source === 'chunk_cache') {
      const ageSeconds = Math.floor((Date.now() - result.timestamp) / 1000);
      console.log(`      Recency bonus applied (age: ${ageSeconds}s)`);
    }
  });

  console.log('\n' + '─'.repeat(60));
}

console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🧹 CACHE COMPACTION SIMULATION');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('💡 Cache Compaction Strategy:');
console.log('   1. Remove expired chunks (TTL exceeded)');
console.log('   2. Summarize old chunks into KB documents');
console.log('   3. Keep only recent N chunks (e.g., last 100)');
console.log('   4. Merge similar chunks to reduce redundancy\n');

// Simulate compaction
const now = Date.now();
const expiredChunks = chunkData.filter(chunk => {
  const age = (now - chunk.timestamp) / 1000;
  return age > chunk.ttl;
});

const activeChunks = chunkData.filter(chunk => {
  const age = (now - chunk.timestamp) / 1000;
  return age <= chunk.ttl;
});

console.log(`📊 Before compaction:`);
console.log(`   Total chunks: ${chunkData.length}`);
console.log(`   Active chunks: ${activeChunks.length}`);
console.log(`   Expired chunks: ${expiredChunks.length}\n`);

console.log(`🧹 After compaction (simulated):`);
console.log(`   Kept: ${activeChunks.length} active chunks`);
console.log(`   Removed: ${expiredChunks.length} expired chunks`);
console.log(`   Action: Expired chunks could be summarized and moved to KB\n`);

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📊 STRATEGY SUMMARY');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('🎯 Benefits of Two-Pass Approach:');
console.log('   ✓ Long-term KB provides stable, comprehensive knowledge');
console.log('   ✓ Short-term cache captures recent context and interactions');
console.log('   ✓ Hybrid retrieval balances relevance and recency');
console.log('   ✓ Cache compaction prevents unlimited growth');
console.log('   ✓ Automatic migration from cache to KB over time\n');

console.log('🔧 Implementation Tips:');
console.log('   1. Use different TTLs for different chunk types');
console.log('   2. Apply recency boosting to cache results');
console.log('   3. Periodically compact cache (e.g., hourly)');
console.log('   4. Summarize important cache content to KB');
console.log('   5. Monitor cache size and performance\n');

console.log('📈 Use Cases:');
console.log('   • Conversational AI with long-term memory');
console.log('   • RAG systems with session context');
console.log('   • Chatbots that remember recent interactions');
console.log('   • Multi-turn dialogue systems');
console.log('   • Personal AI assistants\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🎉 Example 5 completed successfully!');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
