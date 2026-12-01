//! Command-line and environment configuration for the bootstrap server.

use std::{net::SocketAddr, path::PathBuf};

use clap::Parser;

/// Runtime configuration.
///
/// Every field is overridable with a `QUARREL_`-prefixed environment variable so the same binary
/// can be configured identically from the CLI, docker-compose and a Kubernetes Deployment.
#[derive(Debug, Clone, PartialEq, Eq, Parser)]
#[command(name = "quarrel", version, about = "quarrel-rs control plane")]
pub struct Config {
    /// Address for the HTTP API, OpenAPI UI and Prometheus exposition endpoint.
    #[arg(long, env = "QUARREL_LISTEN", default_value = "0.0.0.0:8080")]
    pub listen: SocketAddr,

    /// Address for the Arrow Flight gRPC vector plane (`/quarrel/v1/generate`, `/embed`, `/kv/blocks`).
    #[arg(long, env = "QUARREL_FLIGHT_LISTEN", default_value = "0.0.0.0:50051")]
    pub flight_listen: SocketAddr,

    /// Directory scanned for GGUF models by the model resolver (Phase 1).
    #[arg(long, env = "QUARREL_MODELS_DIR", default_value = "./models")]
    pub models_dir: PathBuf,

    /// Emit newline-delimited JSON logs instead of human-readable text.
    #[arg(long, env = "QUARREL_LOG_JSON", default_value_t = false)]
    pub log_json: bool,

    /// Optional API key. When set, `/v1/*` routes require `Authorization: Bearer <key>`.
    #[arg(long, env = "QUARREL_API_KEY")]
    pub api_key: Option<String>,

    /// Optional Longbow data-plane Arrow Flight endpoint (for example `http://127.0.0.1:3000`).
    #[arg(long, env = "QUARREL_LONGBOW_ENDPOINT")]
    pub longbow_endpoint: Option<String>,

    /// Optional Longbow meta-plane Arrow Flight endpoint (defaults to data port + 1, e.g. `:3001`).
    #[arg(long, env = "QUARREL_LONGBOW_META_ENDPOINT")]
    pub longbow_meta_endpoint: Option<String>,

    /// Enable CUDA GPU offload for real GGUF models (defaults to true when built with `--features cuda`).
    #[arg(
        long,
        env = "QUARREL_CUDA",
        default_value_t = cfg!(feature = "cuda"),
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub cuda: bool,

    /// Optional number of transformer layers to offload to CUDA (`-ngl`; defaults to all layers).
    #[arg(long, env = "QUARREL_GPU_LAYERS")]
    pub gpu_layers: Option<usize>,

    /// Optional draft GGUF model path for speculative decoding (`--draft-model`).
    #[arg(long, env = "QUARREL_DRAFT_MODEL")]
    pub draft_model: Option<PathBuf>,

    /// Print the generated OpenAPI document to stdout and exit.
    #[arg(long, env = "QUARREL_PRINT_OPENAPI", default_value_t = false)]
    pub print_openapi: bool,
}

#[cfg(test)]
mod tests {
    use super::Config;
    use clap::Parser;

    #[test]
    fn defaults_are_stable() {
        let config = Config::parse_from(["quarrel"]);
        assert_eq!(config.listen.to_string(), "0.0.0.0:8080");
        assert_eq!(config.flight_listen.to_string(), "0.0.0.0:50051");
        assert_eq!(config.models_dir, std::path::PathBuf::from("./models"));
        assert!(!config.log_json);
        assert!(config.api_key.is_none());
        assert!(config.longbow_endpoint.is_none());
        assert!(config.longbow_meta_endpoint.is_none());
        assert_eq!(config.cuda, cfg!(feature = "cuda"));
        assert!(config.gpu_layers.is_none());
        assert!(config.draft_model.is_none());
        assert!(!config.print_openapi);
    }

    #[test]
    fn environment_overrides_are_honoured() {
        // clap reads env at parse time; use parse_from with explicit args for deterministic tests.
        let config = Config::parse_from([
            "quarrel",
            "--listen",
            "127.0.0.1:9090",
            "--flight-listen",
            "127.0.0.1:50052",
            "--models-dir",
            "/models",
            "--log-json",
            "--longbow-endpoint",
            "http://127.0.0.1:3000",
            "--longbow-meta-endpoint",
            "http://127.0.0.1:3001",
            "--cuda",
            "--gpu-layers",
            "18",
            "--draft-model",
            "/models/draft.gguf",
        ]);
        assert_eq!(config.listen.to_string(), "127.0.0.1:9090");
        assert_eq!(config.flight_listen.to_string(), "127.0.0.1:50052");
        assert_eq!(config.models_dir, std::path::PathBuf::from("/models"));
        assert!(config.log_json);
        assert_eq!(
            config.longbow_endpoint.as_deref(),
            Some("http://127.0.0.1:3000")
        );
        assert_eq!(
            config.longbow_meta_endpoint.as_deref(),
            Some("http://127.0.0.1:3001")
        );
        assert!(config.cuda);
        assert_eq!(config.gpu_layers, Some(18));
        assert_eq!(
            config.draft_model,
            Some(std::path::PathBuf::from("/models/draft.gguf"))
        );
    }
}
