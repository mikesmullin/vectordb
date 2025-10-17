/**
 * Example 1: LanceDB Hello World
 * 
 * This example demonstrates:
 * - Basic LanceDB setup
 * - Storing facts with embeddings
 * - Querying/searching for facts
 * - Verbose logging of all operations
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';

console.log('🚀 Starting LanceDB Hello World Example\n');

// Step 1: Initialize embedding model
console.log('📦 Step 1: Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Embedding model loaded: Xenova/all-MiniLM-L6-v2\n');

// Step 2: Connect to LanceDB
console.log('🔌 Step 2: Connecting to LanceDB...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected to LanceDB at: data/lancedb\n');

// Step 3: Prepare facts to store
console.log('📝 Step 3: Preparing facts...');
const facts = [
  "The sky is blue during the day",
  "Water boils at 100 degrees Celsius",
  "Python is a programming language",
  "The Earth orbits around the Sun",
  "LanceDB is a vector database"
];

console.log(`📊 Facts to store (${facts.length} total):`);
facts.forEach((fact, idx) => {
  console.log(`   ${idx + 1}. "${fact}"`);
});
console.log();

// Step 4: Generate embeddings for each fact
console.log('🧮 Step 4: Generating embeddings...');
const data = [];

for (let i = 0; i < facts.length; i++) {
  const fact = facts[i];
  console.log(`   Processing fact ${i + 1}/${facts.length}: "${fact}"`);

  const output = await embedder(fact, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  console.log(`   ↳ Generated embedding vector (dim: ${embedding.length})`);
  console.log(`   ↳ First 5 values: [${embedding.slice(0, 5).map(v => v.toFixed(4)).join(', ')}...]`);

  data.push({
    id: i + 1,
    text: fact,
    vector: embedding
  });
}
console.log(`✅ Generated ${data.length} embeddings\n`);

// Step 5: Create table and insert data
console.log('💾 Step 5: Creating table and inserting data...');
const tableName = 'facts';

// Drop table if exists
try {
  await db.dropTable(tableName);
  console.log(`   ↳ Dropped existing table: ${tableName}`);
} catch (e) {
  console.log(`   ↳ No existing table to drop`);
}

const table = await db.createTable(tableName, data);
console.log(`✅ Created table '${tableName}' with ${data.length} records\n`);

// Step 6: Query the database
console.log('🔍 Step 6: Querying the database...\n');

const queries = [
  "What color is the sky?",
  "Tell me about programming",
  "How hot does water get when it boils?"
];

for (const query of queries) {
  console.log(`━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━`);
  console.log(`📋 Query: "${query}"`);
  console.log(`━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━`);

  // Generate embedding for query
  console.log('   🧮 Generating query embedding...');
  const queryOutput = await embedder(query, { pooling: 'mean', normalize: true });
  const queryVector = Array.from(queryOutput.data);
  console.log(`   ↳ Query embedding vector (dim: ${queryVector.length})`);
  console.log(`   ↳ First 5 values: [${queryVector.slice(0, 5).map(v => v.toFixed(4)).join(', ')}...]`);

  // Search
  console.log('   🔎 Searching for similar facts...');
  const results = await table
    .vectorSearch(queryVector)
    .limit(3)
    .toArray();

  console.log(`   ✅ Found ${results.length} results:\n`);

  results.forEach((result, idx) => {
    console.log(`   Result #${idx + 1}:`);
    console.log(`      📄 Text: "${result.text}"`);
    console.log(`      📊 Distance: ${result._distance.toFixed(6)}`);
    console.log(`      🆔 ID: ${result.id}`);
    console.log();
  });
}

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🎉 Example 1 completed successfully!');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
