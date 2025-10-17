/**
 * Example 6: Interactive Memory Recall CLI
 * 
 * This example demonstrates:
 * - Interactive CLI for querying vector database
 * - Memory retrieval with relevance scores and metadata
 * - Memory storage/update capabilities
 * - Mock LLM integration (placeholder for real LLM)
 * - Formatted output with timestamps and visual separators
 */

import * as lancedb from '@lancedb/lancedb';
import { pipeline } from '@xenova/transformers';
import * as readline from 'readline';

// ANSI color codes for better output
const colors = {
  reset: '\x1b[0m',
  bright: '\x1b[1m',
  dim: '\x1b[2m',
  cyan: '\x1b[36m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  blue: '\x1b[34m',
  magenta: '\x1b[35m',
  gray: '\x1b[90m'
};

// Utility to format elapsed time
function formatTime(ms) {
  const seconds = Math.floor(ms / 1000);
  const milliseconds = Math.floor(ms % 1000).toString().padStart(2, '0');
  return `${seconds}.${milliseconds}s`;
}

// Utility to print with gutter
function printWithGutter(text, indent = '        ') {
  const lines = text.split('\n');
  lines.forEach(line => {
    console.log(`${colors.gray}${indent}|${colors.reset} ${line}`);
  });
}

// Initialize system
console.log(`${colors.bright}${colors.cyan}🧠 Memory Recall System${colors.reset}\n`);
console.log('Initializing...\n');

const startTime = performance.now();

// Load embedding model
console.log('📦 Loading embedding model...');
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');
console.log('✅ Model loaded\n');

// Connect to LanceDB
console.log('🔌 Connecting to memory database...');
const db = await lancedb.connect('data/lancedb');
console.log('✅ Connected\n');

// Initialize memories table
const memoryTableName = 'user_memories';
let memoryTable;

try {
  memoryTable = await db.openTable(memoryTableName);
  const count = await memoryTable.countRows();
  console.log(`✅ Loaded existing memory database (${count} memories)\n`);
} catch (e) {
  console.log('📝 Creating new memory database...');

  // Create initial memories
  const initialMemories = [
    {
      fact: "User's name is AVB.",
      tags: "personal, identity, name",
      context: "User introduction",
      created: new Date().toISOString()
    },
    {
      fact: "User's YouTube channel is called 'Neural Breakdown'.",
      tags: "personal_profile, projects, youtube",
      context: "Social media information",
      created: new Date().toISOString()
    },
    {
      fact: "User is from India.",
      tags: "personal_profile, location",
      context: "Geographic information",
      created: new Date().toISOString()
    },
    {
      fact: "User has a YouTube channel.",
      tags: "hobbies, projects, personal profile",
      context: "Personal interests",
      created: new Date().toISOString()
    },
    {
      fact: "User is learning about vector databases.",
      tags: "learning, technology, interests",
      context: "Current activities",
      created: new Date().toISOString()
    }
  ];

  const memoryData = [];
  for (let i = 0; i < initialMemories.length; i++) {
    const memory = initialMemories[i];
    const output = await embedder(memory.fact, { pooling: 'mean', normalize: true });
    const embedding = Array.from(output.data);

    memoryData.push({
      id: i + 1,
      fact: memory.fact,
      tags: memory.tags,
      context: memory.context,
      created: memory.created,
      updated: memory.created,
      vector: embedding
    });
  }

  memoryTable = await db.createTable(memoryTableName, memoryData);
  console.log(`✅ Created with ${initialMemories.length} initial memories\n`);
}

const initTime = performance.now() - startTime;
console.log(`${colors.green}✨ System ready in ${formatTime(initTime)}${colors.reset}\n`);
console.log('─'.repeat(80));
console.log(`${colors.dim}Commands:${colors.reset}`);
console.log(`  ${colors.cyan}/store <fact> | <tags>${colors.reset}  - Store a new memory`);
console.log(`  ${colors.cyan}/update <old> >> <new>${colors.reset}  - Update an existing memory`);
console.log(`  ${colors.cyan}/list${colors.reset}                   - List all memories`);
console.log(`  ${colors.cyan}/clear${colors.reset}                  - Clear the screen`);
console.log(`  ${colors.cyan}/exit${colors.reset}                   - Exit the program`);
console.log(`  ${colors.dim}Or just type a question to search memories${colors.reset}`);
console.log('─'.repeat(80));
console.log();

// Create readline interface
const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
  prompt: `${colors.bright}${colors.blue}>${colors.reset} `
});

// Search memories
async function searchMemories(query) {
  const queryStart = performance.now();

  // Generate query embedding
  const queryOutput = await embedder(query, { pooling: 'mean', normalize: true });
  const queryVector = Array.from(queryOutput.data);

  // Search for relevant memories
  const results = await memoryTable
    .vectorSearch(queryVector)
    .limit(5)
    .toArray();

  const queryTime = performance.now() - queryStart;

  if (results.length === 0) {
    console.log(`${colors.yellow}${formatTime(queryTime)}${colors.reset} ${colors.gray}|${colors.reset} ${colors.dim}No memories found${colors.reset}\n`);
    return null;
  }

  // Display retrieved memories
  console.log(`${colors.yellow}${formatTime(queryTime)}${colors.reset} ${colors.gray}|${colors.reset} ${colors.bright}Retrieved memories:${colors.reset}`);

  results.forEach((result, idx) => {
    // Calculate relevance score (0-1, where 1 is perfect match)
    // Distance is between 0-2 for normalized vectors with L2
    const relevance = Math.max(0, 1 - result._distance / 2).toFixed(2);

    printWithGutter(
      `${colors.dim}- fact:${colors.reset} ${colors.cyan}\`${result.fact}\`${colors.reset}, ` +
      `relevance: ${colors.green}${relevance}${colors.reset}, ` +
      `tags: ${colors.magenta}'${result.tags}'${colors.reset}`
    );
  });

  return results;
}

// Mock LLM response
function generateMockResponse(query, memories) {
  const queryLower = query.toLowerCase();

  // Simple pattern matching for mock responses
  if (queryLower.includes('name') || queryLower.includes('who are you') || queryLower.includes('who am i')) {
    if (memories && memories.length > 0) {
      const nameMemory = memories.find(m => m.fact.toLowerCase().includes('name'));
      if (nameMemory) {
        const match = nameMemory.fact.match(/name is ([^.]+)/i);
        if (match) {
          return `Yes, I do. Your name is ${match[1]}.`;
        }
      }
    }
    return "I don't have that information in my memory.";
  }

  if (queryLower.includes('youtube') || queryLower.includes('channel')) {
    if (memories && memories.length > 0) {
      const channelMemory = memories.find(m => m.fact.toLowerCase().includes('youtube') && m.fact.toLowerCase().includes('channel'));
      if (channelMemory) {
        return "Yes, you have a YouTube channel called 'Neural Breakdown'.";
      }
    }
    return "I don't have information about your YouTube channel.";
  }

  if (queryLower.includes('where') || queryLower.includes('location') || queryLower.includes('from')) {
    if (memories && memories.length > 0) {
      const locationMemory = memories.find(m => m.fact.toLowerCase().includes('from') || m.fact.toLowerCase().includes('location'));
      if (locationMemory) {
        return "You're from India.";
      }
    }
  }

  if (queryLower.includes('learning') || queryLower.includes('studying')) {
    if (memories && memories.length > 0) {
      const learningMemory = memories.find(m => m.fact.toLowerCase().includes('learning'));
      if (learningMemory) {
        return "You're learning about vector databases.";
      }
    }
  }

  // Default response
  if (memories && memories.length > 0) {
    return `Based on my memory, ${memories[0].fact}`;
  }

  return "I don't have enough information to answer that question.";
}

// Store new memory
async function storeMemory(fact, tags) {
  const storeStart = performance.now();

  // Generate embedding
  const output = await embedder(fact, { pooling: 'mean', normalize: true });
  const embedding = Array.from(output.data);

  // Get current max ID
  const allMemories = await memoryTable.query().limit(1000).toArray();
  const maxId = Math.max(...allMemories.map(m => m.id), 0);

  // Add new memory
  const newMemory = {
    id: maxId + 1,
    fact: fact,
    tags: tags,
    context: "User provided",
    created: new Date().toISOString(),
    updated: new Date().toISOString(),
    vector: embedding
  };

  await memoryTable.add([newMemory]);

  const storeTime = performance.now() - storeStart;

  console.log(`${colors.yellow}${formatTime(storeTime)}${colors.reset} ${colors.gray}|${colors.reset} ${colors.bright}Stored memory:${colors.reset}`);
  printWithGutter(`${colors.dim}- fact:${colors.reset} ${colors.cyan}\`${fact}\`${colors.reset}`);
  printWithGutter(`${colors.dim}- tags:${colors.reset} ${colors.magenta}'${tags}'${colors.reset}`);
  console.log();
}

// Update memory
async function updateMemory(oldFact, newFact) {
  const updateStart = performance.now();

  // Find the old memory
  const oldOutput = await embedder(oldFact, { pooling: 'mean', normalize: true });
  const oldVector = Array.from(oldOutput.data);

  const results = await memoryTable
    .vectorSearch(oldVector)
    .limit(1)
    .toArray();

  if (results.length === 0) {
    console.log(`${colors.yellow}⚠️${colors.reset} Memory not found: "${oldFact}"\n`);
    return;
  }

  const oldMemory = results[0];

  // Generate new embedding
  const newOutput = await embedder(newFact, { pooling: 'mean', normalize: true });
  const newVector = Array.from(newOutput.data);

  // Delete old and add new (LanceDB doesn't support in-place updates easily)
  await memoryTable.delete(`id = ${oldMemory.id}`);

  const updatedMemory = {
    id: oldMemory.id,
    fact: newFact,
    tags: oldMemory.tags,
    context: oldMemory.context,
    created: oldMemory.created,
    updated: new Date().toISOString(),
    vector: newVector
  };

  await memoryTable.add([updatedMemory]);

  const updateTime = performance.now() - updateStart;

  console.log(`${colors.yellow}${formatTime(updateTime)}${colors.reset} ${colors.gray}|${colors.reset} ${colors.bright}Updated memory:${colors.reset}`);
  printWithGutter(`${colors.dim}- original:${colors.reset} ${colors.cyan}\`${oldMemory.fact}\`${colors.reset}`);
  printWithGutter(`${colors.dim}- updated:${colors.reset} ${colors.green}\`${newFact}\`${colors.reset}`);
  console.log();
}

// List all memories
async function listMemories() {
  const memories = await memoryTable.query().limit(1000).toArray();

  console.log(`${colors.bright}All Memories (${memories.length} total):${colors.reset}\n`);

  memories.forEach((memory, idx) => {
    console.log(`${colors.dim}${idx + 1}.${colors.reset} ${colors.cyan}\`${memory.fact}\`${colors.reset}`);
    console.log(`   Tags: ${colors.magenta}${memory.tags}${colors.reset} | Created: ${colors.gray}${memory.created}${colors.reset}`);
  });
  console.log();
}

// Handle user input
rl.on('line', async (line) => {
  const input = line.trim();

  if (!input) {
    rl.prompt();
    return;
  }

  console.log(`${colors.dim}───${colors.reset}`);

  // Handle commands
  if (input === '/exit') {
    console.log(`\n${colors.cyan}👋 Goodbye!${colors.reset}\n`);
    process.exit(0);
  }

  if (input === '/clear') {
    console.clear();
    rl.prompt();
    return;
  }

  if (input === '/list') {
    await listMemories();
    rl.prompt();
    return;
  }

  if (input.startsWith('/store ')) {
    const parts = input.substring(7).split('|').map(s => s.trim());
    if (parts.length !== 2) {
      console.log(`${colors.yellow}⚠️${colors.reset} Usage: /store <fact> | <tags>\n`);
    } else {
      await storeMemory(parts[0], parts[1]);
    }
    rl.prompt();
    return;
  }

  if (input.includes(' >> ')) {
    const parts = input.split('>>').map(s => s.trim());
    if (parts.length !== 2) {
      console.log(`${colors.yellow}⚠️${colors.reset} Usage: /update <old fact> >> <new fact>\n`);
    } else {
      await updateMemory(parts[0], parts[1]);
    }
    rl.prompt();
    return;
  }

  // Regular query
  const responseStart = performance.now();

  // Search memories
  const memories = await searchMemories(input);

  // Generate mock response
  if (memories) {
    console.log();
    const response = generateMockResponse(input, memories);
    const responseTime = performance.now() - responseStart;

    console.log(`${colors.yellow}${formatTime(responseTime)}${colors.reset} ${colors.gray}|${colors.reset} ${colors.bright}Assistant${colors.reset}`);
    printWithGutter(response);
  }

  console.log();
  rl.prompt();
});

rl.on('close', () => {
  console.log(`\n${colors.cyan}👋 Goodbye!${colors.reset}\n`);
  process.exit(0);
});

// Start the prompt
rl.prompt();
