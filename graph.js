//**
// 1. Bring the LLM
// 2. Build the graph
// 3. Invoke the graph
// 4. Add the memory
//  */
import readline from "node:readline/promises";
import { ChatGroq } from "@langchain/groq";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import {
  StateGraph,
  MessagesAnnotation,
  MemorySaver,
} from "@langchain/langgraph";
import * as z from "zod";
import { tool } from "langchain";
import { printGraph } from "./utils.js";

// Memory
const checkpointer = new MemorySaver();

// Tools

// Search tool
const search = new TavilySearch({
  maxResults: 3,
  topic: "general",
});

// Calendar event tool
const calendarEvent = tool(
  async ({ query }) => {
    return JSON.stringify([
      { title: "meeting with Akshay", time: "2 PM", location: "Gmeet" },
    ]);
  },
  {
    name: "get-calandar-events",
    description: "Call to get the calandar event",
    schema: z.object({
      query: z.string().describe("query to use in your calandar event search"),
    }),
  },
);

const tools = [search, calendarEvent];

// Initializing the LLM
const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
}).bindTools(tools);

// Build the graph nodes

// LLM node
async function callModel(state) {
  console.log("calling the llm...");
  const response = await llm.invoke(state.messages);
  return { messages: [response] };
}

// Tool node
const toolNode = new ToolNode(tools);

// Conditional Edge
function shouldContinue(state) {
  const lastMessage = state.messages[state.messages.length - 1];

  if (lastMessage.tool_calls?.length) {
    return "tools";
  }

  return "__end__";
}

// Build the graph
const graph = new StateGraph(MessagesAnnotation)
  .addNode("llm", callModel)
  .addNode("tools", toolNode)
  .addEdge("__start__", "llm")
  .addEdge("tools", "llm")
  .addConditionalEdges("llm", shouldContinue, {
    __end__: END,
    tools: "tools",
  });

const app = graph.compile({
  checkpointer,
});

async function main() {
  const config = { configurable: { thread_id: 1 } };
  // Print the graph
  await printGraph(app, "./customgraph.png");

  // Read user input
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  while (true) {
    const userQuery = await rl.question("You: ");

    if (userQuery === "/bye") {
      break;
    }

    const result = await app.invoke(
      {
        messages: [
          {
            role: "system",
            content: `You are a personal assistant. Use provided tools to get the information if you don't have it. Current date and time: ${new Date().toUTCString()}`,
          },
          {
            role: "user",
            content: userQuery,
          },
        ],
      },
      config,
    );

    const messages = result.messages;
    const finalMessage = messages[messages.length - 1];

    console.log("final", finalMessage.content);
  }

  rl.close();
}

main();
