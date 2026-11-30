//! OpenAPI 3.1 contract generated from the real axum handlers.
//!
//! The DTOs themselves live in `quarrel-api`; they are re-exported here for backwards compatibility
//! with earlier versions of this crate.

use utoipa::OpenApi;

pub use quarrel_api::{
    ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
    ChatMessage, ChatStreamChoice, CompletionChoice, CompletionRequest, CompletionResponse,
    ContentPart, EmbeddingList, EmbeddingObject, EmbeddingPayload, EmbeddingRequest,
    EmbeddingUsage, EncodingFormat, ErrorDetail, ErrorEnvelope, FunctionDefinition,
    FunctionReference, HealthResponse, ImageUrl, InputAudio, Model, ModelList, NamedToolChoice,
    OllamaChatMessage, OllamaChatRequest, OllamaChatResponse, OllamaCopyRequest,
    OllamaDeleteRequest, OllamaEmbedRequest, OllamaEmbedResponse, OllamaGenerateRequest,
    OllamaGenerateResponse, OllamaModelDetails, OllamaOptions, OllamaPsModel, OllamaPsResponse,
    OllamaPullRequest, OllamaPullStatus, OllamaShowRequest, OllamaShowResponse, OllamaTagModel,
    OllamaTagsResponse, OllamaVersionResponse, ReadyResponse, StringOrList, Tool, ToolCall,
    ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, ToolChoice, ToolChoiceMode, Usage,
};

/// Description embedded in the generated document; also asserted by the drift test.
pub const API_DESCRIPTION: &str = "OpenAI-compatible inference API, Ollama-compatible shims and \
operations endpoints. Real GGUF models execute through quarrel-runtime's mmap-backed CPU/CUDA \
engine, while synthetic/placeholder fixtures fall back to quarrel-engine's deterministic \
ReferenceBackend; OpenAI streaming emits chat.completion.chunk events and the Ollama shims emit \
newline-delimited JSON.";

/// Generated OpenAPI document for the whole control plane.
#[derive(Debug, OpenApi)]
#[openapi(
    info(
        title = "quarrel-rs API",
        version = "0.1.0",
        description = API_DESCRIPTION
    ),
    paths(
        crate::api::root,
        crate::api::healthz,
        crate::api::readyz,
        crate::api::models,
        crate::api::chat_completions,
        crate::api::completions,
        crate::api::embeddings,
        crate::api::rerank,
        crate::api::ollama_generate,
        crate::api::ollama_chat,
        crate::api::ollama_tags,
        crate::api::ollama_show,
        crate::api::ollama_pull,
        crate::api::ollama_ps,
        crate::api::ollama_version,
        crate::api::ollama_embed,
        crate::api::ollama_copy,
        crate::api::ollama_delete,
        crate::api::metrics,
        crate::api::openapi_json,
        crate::api::docs,
    ),
    components(schemas(
        ErrorEnvelope,
        ErrorDetail,
        Model,
        ModelList,
        ChatMessage,
        ContentPart,
        ImageUrl,
        InputAudio,
        ChatChoice,
        ChatCompletionRequest,
        ChatCompletionResponse,
        ChatDelta,
        ChatStreamChoice,
        ChatCompletionChunk,
        Tool,
        FunctionDefinition,
        ToolChoice,
        ToolChoiceMode,
        NamedToolChoice,
        FunctionReference,
        ToolCall,
        ToolCallFunction,
        ToolCallDelta,
        ToolCallFunctionDelta,
        CompletionRequest,
        CompletionChoice,
        CompletionResponse,
        Usage,
        StringOrList,
        EmbeddingRequest,
        EmbeddingObject,
        EmbeddingPayload,
        EmbeddingList,
        EmbeddingUsage,
        EncodingFormat,
        HealthResponse,
        ReadyResponse,
        OllamaOptions,
        OllamaGenerateRequest,
        OllamaGenerateResponse,
        OllamaChatMessage,
        OllamaChatRequest,
        OllamaChatResponse,
        OllamaModelDetails,
        OllamaTagModel,
        OllamaTagsResponse,
        OllamaShowRequest,
        OllamaShowResponse,
        OllamaPullRequest,
        OllamaPullStatus,
        OllamaPsModel,
        OllamaPsResponse,
        OllamaVersionResponse,
        OllamaCopyRequest,
        OllamaDeleteRequest,
        OllamaEmbedRequest,
        OllamaEmbedResponse,
    )),
    tags(
        (name = "system", description = "Liveness, readiness and metrics"),
        (name = "openai", description = "OpenAI-compatible inference endpoints backed by quarrel-runtime (with ReferenceBackend fallback)"),
        (name = "ollama", description = "Ollama-compatible shims backed by quarrel-runtime (with ReferenceBackend fallback)"),
    )
)]
pub struct ApiDoc;

#[cfg(test)]
mod tests {
    use super::{API_DESCRIPTION, ApiDoc};
    use utoipa::OpenApi;

    #[test]
    fn document_is_valid_and_covers_all_endpoints() {
        let doc = ApiDoc::openapi();
        let json = serde_json::to_value(&doc).unwrap();
        assert_eq!(json["openapi"], "3.1.0");
        assert_eq!(json["info"]["description"], API_DESCRIPTION);
        assert!(
            json["info"]["description"]
                .as_str()
                .unwrap()
                .contains("quarrel-runtime")
        );
        assert!(
            json["info"]["description"]
                .as_str()
                .unwrap()
                .contains("ReferenceBackend")
        );
        let paths = json["paths"].as_object().unwrap();
        for path in [
            "/",
            "/healthz",
            "/readyz",
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/rerank",
            "/api/generate",
            "/api/chat",
            "/api/tags",
            "/api/show",
            "/api/pull",
            "/api/ps",
            "/api/version",
            "/api/embed",
            "/api/copy",
            "/api/delete",
            "/metrics",
            "/openapi.json",
            "/docs",
        ] {
            assert!(paths.contains_key(path), "missing OpenAPI path {path}");
        }
        assert!(!json.to_string().contains("501"));
    }

    #[test]
    fn all_dtos_are_registered_as_schemas() {
        let doc = serde_json::to_value(ApiDoc::openapi()).unwrap();
        let schemas = doc["components"]["schemas"].as_object().unwrap();
        for name in [
            "ChatCompletionRequest",
            "ChatCompletionResponse",
            "ChatCompletionChunk",
            "ContentPart",
            "ImageUrl",
            "InputAudio",
            "Tool",
            "FunctionDefinition",
            "ToolChoice",
            "ToolChoiceMode",
            "NamedToolChoice",
            "FunctionReference",
            "ToolCall",
            "ToolCallFunction",
            "ToolCallDelta",
            "ToolCallFunctionDelta",
            "CompletionRequest",
            "CompletionResponse",
            "EmbeddingList",
            "ModelList",
            "OllamaGenerateRequest",
            "OllamaGenerateResponse",
            "OllamaChatRequest",
            "OllamaChatResponse",
            "OllamaTagsResponse",
            "OllamaShowResponse",
            "OllamaPullStatus",
            "OllamaPsResponse",
            "OllamaVersionResponse",
            "OllamaEmbedResponse",
            "ErrorEnvelope",
        ] {
            assert!(schemas.contains_key(name), "missing schema {name}");
        }
    }
}
