//! OpenAI-compatible wire types shared by the HTTP handlers and their clients.
//!
//! Every type derives `Serialize`, `Deserialize` and `utoipa::ToSchema`; types without floating
//! point fields also derive `PartialEq` and `Eq` so fixtures can be compared exactly. Unknown JSON
//! fields are ignored on deserialization, as required by the OpenAI compatibility contract.

pub mod chat;
pub mod common;
pub mod completion;
pub mod embedding;
pub mod error;
pub mod model;
pub mod ollama;
pub mod system;

pub use chat::{
    ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
    ChatMessage, ChatStreamChoice, ContentPart, FunctionDefinition, FunctionReference, ImageUrl,
    InputAudio, NamedToolChoice, Tool, ToolCall, ToolCallDelta, ToolCallFunction,
    ToolCallFunctionDelta, ToolChoice, ToolChoiceMode,
};
pub use common::StringOrList;
pub use completion::{CompletionChoice, CompletionRequest, CompletionResponse, Usage};
pub use embedding::{
    EmbeddingList, EmbeddingObject, EmbeddingPayload, EmbeddingRequest, EmbeddingUsage,
    EncodingFormat, RerankRequest, RerankResponse, RerankResult,
};
pub use error::{ErrorDetail, ErrorEnvelope};
pub use model::{Model, ModelList};
pub use ollama::{
    OllamaChatMessage, OllamaChatRequest, OllamaChatResponse, OllamaCopyRequest,
    OllamaDeleteRequest, OllamaEmbedRequest, OllamaEmbedResponse, OllamaGenerateRequest,
    OllamaGenerateResponse, OllamaModelDetails, OllamaOptions, OllamaPsModel, OllamaPsResponse,
    OllamaPullRequest, OllamaPullStatus, OllamaShowRequest, OllamaShowResponse, OllamaTagModel,
    OllamaTagsResponse, OllamaVersionResponse,
};
pub use system::{HealthResponse, ReadyResponse};
