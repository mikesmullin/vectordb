/**
 * Example 3: Similarity Metrics
 * 
 * This example demonstrates:
 * - Cosine similarity (default for normalized vectors)
 * - Euclidean (L2) distance
 * - Comparison of ranking differences between metrics
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';

console.log('🚀 Starting LanceDB Similarity Metrics Example\n');

// Initialize embedding model
console.log('📦 Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Embedding model loaded\n');

// Connect to LanceDB
console.log('🔌 Connecting to LanceDB...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected to LanceDB\n');

// Prepare dataset
console.log('📝 Preparing dataset...');
const facts = [
  "The sky appears blue due to light scattering",
  "Azure is a shade of blue color",
  "The ocean looks blue from a distance",
  "Red is a primary color",
  "Water boils at 100 degrees Celsius at sea level",
  "Ice melts at 0 degrees Celsius",
  "Python is an interpreted programming language",
  "JavaScript is used for web development",
  "Java is an object-oriented programming language",
  "The Earth orbits the Sun once per year",
  "Mars takes 687 days to orbit the Sun",
  "Venus is the second planet from the Sun",
  "Dogs are loyal companions",
  "Cats are independent animals",
  "Birds can fly using their wings"
];

console.log(`📊 Dataset size: ${facts.length} facts\n`);

// Generate embeddings
console.log('🧮 Generating embeddings...');
const data = [];

for (let i = 0; i < facts.length; i++) {
  const fact = facts[i];
  const output = await embedder(fact, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  data.push({
    id: i + 1,
    text: fact,
    vector: embedding
  });
}
console.log(`✅ Generated ${data.length} embeddings\n`);

// Test queries
const queries = [
  "What color is the sky?",
  "Tell me about programming languages",
  "Information about planets"
];

for (const query of queries) {
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log(`📋 Query: "${query}"`);
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

  // Generate query embedding
  const queryOutput = await embedder(query, { pooling: 'mean', normalize: true });
  const queryVector = Array.from(queryOutput.data);

  console.log('🔍 METRIC 1: COSINE SIMILARITY (via L2 distance on normalized vectors)');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

  // Create table with L2 distance (default)
  const cosineTableName = `facts_cosine_${Date.now()}`;
  const cosineTable = await db.createTable(cosineTableName, data);

  console.log('📋 Cosine Similarity Characteristics:');
  console.log('   • Measures: Angular similarity between vectors');
  console.log('   • Range: 0 (identical) to 2 (opposite direction)');
  console.log('   • Normalized: Yes (magnitude-independent)');
  console.log('   • Best for: Text, semantic similarity, direction matters');
  console.log('   • Note: L2 on normalized vectors = Cosine similarity\n');

  console.log('🔎 Searching with Cosine similarity (L2 + normalized)...');
  const cosineResults = await cosineTable
    .vectorSearch(queryVector)
    .distanceType('l2') // L2 on normalized vectors = cosine
    .limit(5)
    .toArray();

  console.log(`✅ Found ${cosineResults.length} results:\n`);
  cosineResults.forEach((result, idx) => {
    const similarity = (1 - result._distance / 2).toFixed(4); // Convert L2 distance to cosine similarity
    console.log(`   ${idx + 1}. Distance: ${result._distance.toFixed(6)} | Similarity: ${similarity}`);
    console.log(`      "${result.text}"`);
  });
  console.log();

  await db.dropTable(cosineTableName);

  console.log('🔍 METRIC 2: EUCLIDEAN (L2) DISTANCE (on non-normalized vectors)');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

  // For L2, we'll use non-normalized embeddings to see the difference
  console.log('🧮 Generating non-normalized embeddings for L2 comparison...');
  const unnormalizedData = [];

  for (let i = 0; i < facts.length; i++) {
    const fact = facts[i];
    const output = await embedder(fact, { pooling: 'mean', normalize: false });
    const embedding = Array.from(output.data);

    unnormalizedData.push({
      id: i + 1,
      text: fact,
      vector: embedding
    });
  }

  // Generate unnormalized query vector
  const unnormalizedQueryOutput = await embedder(query, { pooling: 'mean', normalize: false });
  const unnormalizedQueryVector = Array.from(unnormalizedQueryOutput.data);

  const l2TableName = `facts_l2_${Date.now()}`;
  const l2Table = await db.createTable(l2TableName, unnormalizedData);

  console.log('📋 Euclidean Distance Characteristics:');
  console.log('   • Measures: Straight-line distance in vector space');
  console.log('   • Range: 0 (identical) to ∞ (unbounded)');
  console.log('   • Normalized: No (magnitude matters)');
  console.log('   • Best for: When magnitude is important, spatial data');
  console.log('   • Formula: sqrt(Σ(qi - di)²)\n');

  console.log('🔎 Searching with Euclidean (L2) distance...');
  const l2Results = await l2Table
    .vectorSearch(unnormalizedQueryVector)
    .distanceType('l2')
    .limit(5)
    .toArray();

  console.log(`✅ Found ${l2Results.length} results:\n`);
  l2Results.forEach((result, idx) => {
    console.log(`   ${idx + 1}. Distance: ${result._distance.toFixed(6)}`);
    console.log(`      "${result.text}"`);
  });
  console.log();

  await db.dropTable(l2TableName);

  console.log('📊 COMPARISON: Ranking Differences');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

  console.log('Top 3 by Cosine Similarity:');
  cosineResults.slice(0, 3).forEach((result, idx) => {
    console.log(`   ${idx + 1}. "${result.text.substring(0, 50)}..."`);
  });

  console.log('\nTop 3 by Euclidean Distance:');
  l2Results.slice(0, 3).forEach((result, idx) => {
    console.log(`   ${idx + 1}. "${result.text.substring(0, 50)}..."`);
  });

  console.log('\n💡 Insights:');
  console.log('   • Both metrics often produce similar rankings for text');
  console.log('   • Cosine ignores magnitude (length of vectors)');
  console.log('   • L2 considers both direction AND magnitude');
  console.log('   • For normalized embeddings, results are nearly identical\n');
}

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📈 SUMMARY: When to Use Each Metric');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('✨ Cosine Similarity (L2 on normalized):');
console.log('   ✓ Text and document similarity');
console.log('   ✓ Semantic search');
console.log('   ✓ When direction matters more than magnitude');
console.log('   ✓ Comparing items of different "sizes"\n');

console.log('📏 Euclidean (L2) Distance:');
console.log('   ✓ Spatial data and coordinates');
console.log('   ✓ When magnitude is meaningful');
console.log('   ✓ Physical measurements');
console.log('   ✓ Image embeddings (sometimes)\n');

console.log('🎯 For RAG/Memory Systems:');
console.log('   → Use Cosine Similarity (default choice)');
console.log('   → Most embedding models are trained with cosine similarity');
console.log('   → Better semantic understanding\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🎉 Example 3 completed successfully!');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
