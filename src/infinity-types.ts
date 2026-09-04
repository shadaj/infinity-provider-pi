import type { Tool } from "@earendil-works/pi-ai";

// TypeScript mirrors of infinity-provider-protocol's serde wire shapes.

export interface InfinityModelEntry {
  model_id: string;
  display_name: string;
  context_window: number;
  max_output_tokens: number | null;
  supports_image_input: boolean;
}

export type InfinityProviderRequest =
  | "ListModels"
  | { InvokeModel: { model_id: string; request: InfinityCompletionRequest } };

export type InfinityProviderResponse =
  | { Models: InfinityModelEntry[] }
  | "InvokeStarted"
  | { Chunk: InfinityStreamResult }
  | "StreamEnd"
  | { Error: string };

export type InfinityStreamResult =
  | { Ok: InfinityStreamChunk }
  | { Err: string };

export interface InfinityCompletionRequest {
  preamble: string | null;
  chat_history: InfinityMessage[];
  tools: InfinityToolDefinition[];
  max_tokens: number | null;
  additional_params: Record<string, unknown> | null;
}

export type InfinityMessage = InfinityUserMessage | InfinityAssistantMessage;

export interface InfinityUserMessage {
  role: "user";
  content: InfinityUserContent[];
}

export interface InfinityAssistantMessage {
  role: "assistant";
  content: InfinityAssistantContent[];
}

export type InfinityUserContent =
  | ({ type: "text" } & InfinityTextContent)
  | ({ type: "toolresult" } & InfinityToolResult)
  | ({ type: "image" } & InfinityImage);

// AssistantContent is untagged in the Rust protocol. These interfaces match
// the three possible inner object shapes.
export type InfinityAssistantContent =
  | InfinityTextContent
  | InfinityToolCall
  | InfinityReasoning;

export interface InfinityTextContent {
  text: string;
}

export interface InfinityToolCall {
  id: string;
  call_id?: string | null;
  function: {
    name: string;
    arguments: Record<string, unknown>;
  };
}

export interface InfinityToolResult {
  id: string;
  call_id?: string | null;
  content: InfinityToolResultContent[];
}

export type InfinityToolResultContent =
  | ({ type: "text" } & InfinityTextContent)
  | ({ type: "image" } & InfinityImage);

export interface InfinityReasoning {
  id: string | null;
  content: InfinityReasoningContent[];
}

export type InfinityReasoningContent =
  | {
      type: "text";
      content: { text: string; signature?: string | null };
    }
  | { type: "encrypted"; content: string }
  | { type: "redacted"; content: { data: string } }
  | { type: "summary"; content: string };

export interface InfinityImage {
  data: InfinityImageSource;
  media_type?: InfinityImageMediaType | null;
}

export type InfinityImageSource =
  | { type: "url"; value: string }
  | { type: "base64"; value: string };

export type InfinityImageMediaType =
  | "jpeg"
  | "png"
  | "gif"
  | "webp"
  | "heic"
  | "heif"
  | "svg";

export interface InfinityToolDefinition {
  name: string;
  description: string;
  parameters: Tool["parameters"];
}

export type InfinityStreamChunk =
  | { Text: string }
  | { ToolCall: InfinityToolCall }
  | { ToolCallDelta: InfinityToolCallDelta }
  | { Reasoning: InfinityReasoning }
  | { ReasoningDelta: { id: string | null; text: string } }
  | { Final: { usage: InfinityUsage | null } };

export interface InfinityToolCallDelta {
  id: string;
  content: InfinityToolCallDeltaContent;
}

export type InfinityToolCallDeltaContent =
  | { Name: string }
  | { Delta: string };

export interface InfinityUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cached_input_tokens: number;
}
