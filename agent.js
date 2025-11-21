import { writeFileSync } from "node:fs";
import readline from "node:readline/promises";
import { ChatGroq } from "@langchain/groq";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import { tool } from "langchain";
import * as z from "zod";
import { MemorySaver } from "@langchain/langgraph";
import { ConfigurableModel } from "langchain/chat_models/universal";

async function main() {
  const model = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
    maxRetries: 5,
  });

  const search = new TavilySearch({
    maxResults: 3,
    topic: "general",
  });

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
        query: z
          .string()
          .describe("query to use in your calandar event search"),
      }),
    },
  );

  const checkpointer = new MemorySaver();
  console.log(checkpointer, "***** checkpointer *****");
  const agent = createReactAgent({
    llm: model,
    tools: [search, calendarEvent],
    checkpointer,
  });

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  while (true) {
    const userQuery = await rl.question("You: ");

    if (userQuery === "/bye") {
      break;
    }

    const result = await agent.invoke(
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
      { configurable: { thread_id: 1 } },
    );

    // const drawableGraphGraphState = await agent.getGraph();
    // const graphStateImage = await drawableGraphGraphState.drawMermaidPng();
    // const graphStateArrayBuffer = await graphStateImage.arrayBuffer();

    // const filePath = "./graphState.png";
    // writeFileSync(filePath, new Uint8Array(graphStateArrayBuffer));

    // console.log(result, "***** Result *****");
    console.log(result.messages[result.messages.length - 1].content);
  }

  rl.close();
}

main();
