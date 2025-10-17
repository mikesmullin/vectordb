/**
 * Example 4: Metadata Filtering Strategies
 * 
 * This example demonstrates:
 * - JSON metadata structure
 * - YAML metadata structure
 * - Filtering queries with metadata predicates
 * - Comparison of both approaches
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';
import YAML from 'yaml';

console.log('🚀 Starting LanceDB Metadata Filtering Example\n');

// Initialize embedding model
console.log('📦 Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Embedding model loaded\n');

// Connect to LanceDB
console.log('🔌 Connecting to LanceDB...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected to LanceDB\n');

// Prepare dataset with rich metadata
console.log('📝 Preparing dataset with metadata...');
const factsWithMetadata = [
  {
    text: "Python is an interpreted programming language",
    category: "technology",
    topic: "programming",
    difficulty: "beginner",
    year: 1991,
    popularity: 9.5
  },
  {
    text: "JavaScript runs in web browsers",
    category: "technology",
    topic: "programming",
    difficulty: "beginner",
    year: 1995,
    popularity: 9.8
  },
  {
    text: "Machine learning is a subset of AI",
    category: "technology",
    topic: "ai",
    difficulty: "advanced",
    year: 1959,
    popularity: 9.0
  },
  {
    text: "The Eiffel Tower is in Paris",
    category: "geography",
    topic: "landmarks",
    difficulty: "beginner",
    year: 1889,
    popularity: 8.5
  },
  {
    text: "Mount Everest is the tallest mountain",
    category: "geography",
    topic: "nature",
    difficulty: "beginner",
    year: null,
    popularity: 8.0
  },
  {
    text: "Shakespeare wrote Hamlet",
    category: "literature",
    topic: "classics",
    difficulty: "intermediate",
    year: 1600,
    popularity: 7.5
  },
  {
    text: "The speed of light is 299,792,458 m/s",
    category: "science",
    topic: "physics",
    difficulty: "intermediate",
    year: 1676,
    popularity: 7.0
  },
  {
    text: "DNA stores genetic information",
    category: "science",
    topic: "biology",
    difficulty: "intermediate",
    year: 1953,
    popularity: 8.5
  },
  {
    text: "React is a JavaScript library for UIs",
    category: "technology",
    topic: "programming",
    difficulty: "intermediate",
    year: 2013,
    popularity: 9.2
  },
  {
    text: "The Great Wall of China is very long",
    category: "geography",
    topic: "landmarks",
    difficulty: "beginner",
    year: -220,
    popularity: 9.0
  }
];

console.log(`📊 Dataset size: ${factsWithMetadata.length} facts\n`);

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📋 STRATEGY 1: JSON METADATA STRUCTURE');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('🧮 Generating embeddings with JSON metadata...');
const jsonData = [];

for (let i = 0; i < factsWithMetadata.length; i++) {
  const fact = factsWithMetadata[i];
  const output = await embedder(fact.text, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  jsonData.push({
    id: i + 1,
    text: fact.text,
    vector: embedding,
    // JSON metadata - stored as separate columns
    category: fact.category,
    topic: fact.topic,
    difficulty: fact.difficulty,
    year: fact.year,
    popularity: fact.popularity,
    // Also store as JSON object for comparison
    metadata_json: JSON.stringify({
      category: fact.category,
      topic: fact.topic,
      difficulty: fact.difficulty,
      year: fact.year,
      popularity: fact.popularity
    })
  });
}

console.log(`✅ Generated ${jsonData.length} records\n`);

console.log('💾 Creating table with JSON metadata structure...');
const jsonTableName = 'facts_json_metadata';
try {
  await db.dropTable(jsonTableName);
} catch (e) { }
const jsonTable = await db.createTable(jsonTableName, jsonData);
console.log('✅ Table created\n');

console.log('📋 Sample Record Structure (JSON):');
console.log(JSON.stringify(jsonData[0], null, 2));
console.log();

console.log('🔍 Test Query 1: Find programming-related facts (beginner level)');
const query1 = "How do I start coding?";
const query1Output = await embedder(query1, { pooling: 'mean', normalize: true });
const query1Vector = Array.from(query1Output.data);

const jsonResults1 = await jsonTable
  .vectorSearch(query1Vector)
  .where("category = 'technology' AND topic = 'programming' AND difficulty = 'beginner'")
  .limit(3)
  .toArray();

console.log(`📊 Found ${jsonResults1.length} results:\n`);
jsonResults1.forEach((result, idx) => {
  console.log(`   ${idx + 1}. "${result.text}"`);
  console.log(`      Category: ${result.category} | Topic: ${result.topic} | Difficulty: ${result.difficulty}`);
  console.log(`      Distance: ${result._distance.toFixed(6)}`);
});
console.log();

console.log('🔍 Test Query 2: Find recent facts (after year 2000)');
const query2 = "What are modern technologies?";
const query2Output = await embedder(query2, { pooling: 'mean', normalize: true });
const query2Vector = Array.from(query2Output.data);

const jsonResults2 = await jsonTable
  .vectorSearch(query2Vector)
  .where("year > 2000")
  .limit(3)
  .toArray();

console.log(`📊 Found ${jsonResults2.length} results:\n`);
jsonResults2.forEach((result, idx) => {
  console.log(`   ${idx + 1}. "${result.text}"`);
  console.log(`      Year: ${result.year} | Popularity: ${result.popularity}`);
  console.log(`      Distance: ${result._distance.toFixed(6)}`);
});
console.log();

console.log('✅ JSON Metadata Advantages:');
console.log('   • Native SQL-like filtering support');
console.log('   • Strongly typed columns');
console.log('   • Efficient indexing possible');
console.log('   • Easy to query with WHERE clauses');
console.log('   • Better performance for structured data\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📋 STRATEGY 2: YAML METADATA STRUCTURE');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('🧮 Generating embeddings with YAML metadata...');
const yamlData = [];

for (let i = 0; i < factsWithMetadata.length; i++) {
  const fact = factsWithMetadata[i];
  const output = await embedder(fact.text, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  // Create YAML metadata string
  const yamlMetadata = YAML.stringify({
    category: fact.category,
    topic: fact.topic,
    difficulty: fact.difficulty,
    year: fact.year,
    popularity: fact.popularity,
    tags: [fact.category, fact.topic, fact.difficulty],
    info: {
      'created_date': '2024-01-01',
      'source': 'knowledge_base',
      'verified': true
    }
  });

  yamlData.push({
    id: i + 1,
    text: fact.text,
    vector: embedding,
    metadata_yaml: yamlMetadata,
    // Still keep searchable fields for filtering
    category: fact.category,
    difficulty: fact.difficulty
  });
}

console.log(`✅ Generated ${yamlData.length} records\n`);

console.log('💾 Creating table with YAML metadata structure...');
const yamlTableName = 'facts_yaml_metadata';
try {
  await db.dropTable(yamlTableName);
} catch (e) { }
const yamlTable = await db.createTable(yamlTableName, yamlData);
console.log('✅ Table created\n');

console.log('📋 Sample Record with YAML Metadata:');
console.log(`ID: ${yamlData[0].id}`);
console.log(`Text: ${yamlData[0].text}`);
console.log('YAML Metadata:');
console.log(yamlData[0].metadata_yaml);

console.log('🔍 Test Query 1: Find technology facts (using searchable fields)');
const yamlResults1 = await yamlTable
  .vectorSearch(query1Vector)
  .where("category = 'technology' AND difficulty = 'beginner'")
  .limit(3)
  .toArray();

console.log(`📊 Found ${yamlResults1.length} results:\n`);
yamlResults1.forEach((result, idx) => {
  console.log(`   ${idx + 1}. "${result.text}"`);
  console.log(`      Distance: ${result._distance.toFixed(6)}`);
  console.log('      Metadata (YAML):');
  const metadata = YAML.parse(result.metadata_yaml);
  console.log(`      ${JSON.stringify(metadata, null, 6).split('\n').join('\n      ')}`);
});
console.log();

console.log('✅ YAML Metadata Advantages:');
console.log('   • Human-readable format');
console.log('   • Better for complex nested structures');
console.log('   • Comments and documentation inline');
console.log('   • Flexible schema (schema-on-read)');
console.log('   • Good for configuration-like metadata\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('📊 COMPARISON & RECOMMENDATIONS');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

console.log('🎯 Use JSON Metadata When:');
console.log('   ✓ You need fast filtering on specific fields');
console.log('   ✓ Schema is well-defined and stable');
console.log('   ✓ Working with structured data');
console.log('   ✓ Performance is critical');
console.log('   ✓ Using programmatic access primarily\n');

console.log('🎯 Use YAML Metadata When:');
console.log('   ✓ Metadata needs to be human-readable');
console.log('   ✓ Schema is evolving or flexible');
console.log('   ✓ You want inline documentation/comments');
console.log('   ✓ Complex nested configurations');
console.log('   ✓ Primarily manual configuration\n');

console.log('💡 Hybrid Approach (Recommended for RAG):');
console.log('   1. Store frequently filtered fields as columns (JSON style)');
console.log('   2. Store additional metadata as YAML/JSON blob');
console.log('   3. Parse YAML only when displaying to users');
console.log('   4. Index important fields for fast filtering');
console.log('   5. Keep blob for flexibility and documentation\n');

console.log('🔧 Example Hybrid Schema:');
console.log('   {');
console.log('     text: string,              // Main content');
console.log('     vector: float[],           // Embedding');
console.log('     category: string,          // Indexed, filterable');
console.log('     topic: string,             // Indexed, filterable');
console.log('     difficulty: string,        // Indexed, filterable');
console.log('     created_at: timestamp,     // Indexed, filterable');
console.log('     metadata_yaml: string      // Full metadata blob');
console.log('   }\n');

console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
console.log('🎉 Example 4 completed successfully!');
console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
