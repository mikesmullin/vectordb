/**
 * Example 2: Indexing (ANN Search) Structures
 * 
 * This example demonstrates:
 * - HNSW (Hierarchical Navigable Small World) indexing
 * - Flat (brute-force) indexing
 * - Performance comparison between different index types
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';

console.log('🚀 Starting LanceDB Indexing Structures Example\n');

// Initialize embedding model
console.log('📦 Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Embedding model loaded\n');

// Connect to LanceDB
console.log('🔌 Connecting to LanceDB...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected to LanceDB\n');

// Prepare a larger dataset for meaningful comparison
console.log('📝 Preparing dataset with 50 facts...');
const facts = [
  "The sky is blue during the day",
  "Water boils at 100 degrees Celsius",
  "Python is a programming language",
  "The Earth orbits around the Sun",
  "LanceDB is a vector database",
  "JavaScript runs in web browsers",
  "Cats are common household pets",
  "The Pacific Ocean is the largest ocean",
  "Mount Everest is the tallest mountain",
  "London is the capital of England",
  "Coffee contains caffeine",
  "The speed of light is 299,792,458 m/s",
  "DNA stores genetic information",
  "Gold is a precious metal",
  "Trees produce oxygen through photosynthesis",
  "The Nile is one of the longest rivers",
  "Shakespeare wrote Hamlet",
  "Computers use binary code",
  "The human body has 206 bones",
  "Mars is called the Red Planet",
  "Bees make honey",
  "Einstein developed the theory of relativity",
  "The Moon affects ocean tides",
  "Diamonds are formed under pressure",
  "Birds can fly due to hollow bones",
  "Vaccines help prevent diseases",
  "The Great Wall of China is visible from space",
  "Antarctica is the coldest continent",
  "Photosynthesis requires sunlight",
  "The Statue of Liberty is in New York",
  "Rainbows form after rainfall",
  "Whales are marine mammals",
  "Electricity powers modern devices",
  "The Amazon rainforest produces oxygen",
  "Butterflies undergo metamorphosis",
  "The Sahara is the largest hot desert",
  "Mozart was a classical composer",
  "Hurricanes form over warm ocean waters",
  "The Great Pyramid is in Egypt",
  "Pandas eat bamboo",
  "The Internet connects computers worldwide",
  "Volcanoes erupt molten lava",
  "The Taj Mahal is in India",
  "Penguins live in Antarctica",
  "The Eiffel Tower is in Paris",
  "Coral reefs support marine biodiversity",
  "The Northern Lights are aurora borealis",
  "Chocolate comes from cacao beans",
  "The Milky Way is our galaxy",
  "Dolphins are intelligent marine animals"
];

console.log(`📊 Dataset size: ${facts.length} facts\n`);

// Generate embeddings
console.log('🧮 Generating embeddings for all facts...');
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

  if ((i + 1) % 10 === 0) {
    console.log(`   ↳ Processed ${i + 1}/${facts.length} facts...`);
  }
}
console.log(`✅ Generated ${data.length} embeddings\n`);

// Test query
const testQuery = "What is the largest body of water?";
console.log(`🔍 Test Query: "${testQuery}"\n`);

const queryOutput = await embedder(testQuery, { pooling: 'mean', normalize: true });
const queryVector = Array.from(queryOutput.data);

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📊 INDEX TYPE 1: FLAT (Brute-Force)');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

// Create table with Flat index (default)
const flatTableName = 'facts_flat';
try {
  await db.dropTable(flatTableName);
} catch (e) {
  // Table doesn't exist
}

console.log('💾 Creating table with Flat index...');
const flatTable = await db.createTable(flatTableName, data);
console.log('✅ Table created\n');

console.log('📋 Flat Index Characteristics:');
console.log('   • Type: Brute-force search (no index)');
console.log('   • Accuracy: 100% (exact search)');
console.log('   • Speed: Slower for large datasets');
console.log('   • Memory: Lower memory overhead');
console.log('   • Best for: Small datasets or when accuracy is critical\n');

console.log('🔎 Searching with Flat index...');
const flatStartTime = performance.now();
const flatResults = await flatTable
  .vectorSearch(queryVector)
  .limit(3)
  .toArray();
const flatEndTime = performance.now();
const flatDuration = (flatEndTime - flatStartTime).toFixed(2);

console.log(`⏱️  Search completed in: ${flatDuration}ms\n`);
console.log('📊 Top 3 Results:');
flatResults.forEach((result, idx) => {
  console.log(`   ${idx + 1}. "${result.text}"`);
  console.log(`      Distance: ${result._distance.toFixed(6)}`);
});
console.log();

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📊 INDEX TYPE 2: HNSW (Hierarchical Navigable Small World)');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

// Create table with HNSW index
const hnswTableName = 'facts_hnsw';
try {
  await db.dropTable(hnswTableName);
} catch (e) {
  // Table doesn't exist
}

console.log('💾 Creating table for HNSW index...');
const hnswTable = await db.createTable(hnswTableName, data);
console.log('✅ Table created\n');

console.log('🏗️  Building HNSW index...');
console.log('   Parameters:');
console.log('   • M: 16 (number of connections per layer)');
console.log('   • ef_construction: 200 (size of dynamic candidate list)');
console.log('   • ef_search: 100 (size of search candidate list)');

const indexStartTime = performance.now();
await hnswTable.createIndex('vector', {
  config: lancedb.Index.hnsw({
    M: 16,
    efConstruction: 200,
  })
});
const indexEndTime = performance.now();
const indexBuildTime = (indexEndTime - indexStartTime).toFixed(2);

console.log(`✅ HNSW index built in: ${indexBuildTime}ms\n`);

console.log('📋 HNSW Index Characteristics:');
console.log('   • Type: Approximate Nearest Neighbor (ANN)');
console.log('   • Accuracy: ~99% (configurable)');
console.log('   • Speed: Much faster for large datasets');
console.log('   • Memory: Higher memory overhead for graph structure');
console.log('   • Best for: Large datasets where speed is critical\n');

console.log('🔎 Searching with HNSW index...');
const hnswStartTime = performance.now();
const hnswResults = await hnswTable
  .vectorSearch(queryVector)
  .limit(3)
  .toArray();
const hnswEndTime = performance.now();
const hnswDuration = (hnswEndTime - hnswStartTime).toFixed(2);

console.log(`⏱️  Search completed in: ${hnswDuration}ms\n`);
console.log('📊 Top 3 Results:');
hnswResults.forEach((result, idx) => {
  console.log(`   ${idx + 1}. "${result.text}"`);
  console.log(`      Distance: ${result._distance.toFixed(6)}`);
});
console.log();

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📈 PERFORMANCE COMPARISON');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('⏱️  Search Time:');
console.log(`   • Flat:  ${flatDuration}ms`);
console.log(`   • HNSW:  ${hnswDuration}ms`);
console.log(`   • Speedup: ${(parseFloat(flatDuration) / parseFloat(hnswDuration)).toFixed(2)}x faster\n`);

console.log('🏗️  Index Build Time:');
console.log(`   • Flat:  0ms (no index)`);
console.log(`   • HNSW:  ${indexBuildTime}ms\n`);

console.log('💡 Key Insights:');
console.log('   • Flat is best for: datasets < 10K vectors, exact matches required');
console.log('   • HNSW is best for: datasets > 10K vectors, speed critical');
console.log('   • Trade-off: HNSW trades slight accuracy for much faster search');
console.log('   • Scalability: HNSW advantage grows with dataset size\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🎉 Example 2 completed successfully!');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
