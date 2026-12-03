//! Generate tokens from a real GGUF model using the native Rust runtime.

#![forbid(unsafe_code)]

use clap::Parser;
use quarrel_runtime::{
    ChatMessage, GenerationOptions, InferenceSession, Model, Tokenizer, generate,
};
use std::error::Error;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "quarrel-generate",
    version,
    about = "Generate text from a Gemma 3 or SmolLM2 Q4_K_M GGUF in pure Rust"
)]
struct Args {
    /// Path to a GGUF model file.
    model: PathBuf,

    /// Prompt text.
    prompt: String,

    /// Apply the model's chat template around the prompt.
    #[arg(long)]
    chat: bool,

    /// Maximum number of new tokens.
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,

    /// Sampling temperature; zero selects greedy decoding.
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Deterministic sampling seed.
    #[arg(long, default_value_t = 0x9E37_79B9_7F4A_7C15)]
    seed: u64,

    /// Print generated token ids to stderr.
    #[arg(long)]
    ids: bool,

    /// Execute using the CUDA GPU-resident forward pass (requires `--features cuda`).
    #[arg(long)]
    cuda: bool,

    /// Number of transformer layers to offload to CUDA (`-ngl`; defaults to all layers with `--cuda`).
    #[arg(long, short = 'n')]
    gpu_layers: Option<usize>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let model = Model::open(&args.model)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let prompt = if args.chat {
        tokenizer.encode_chat(&[ChatMessage::new("user", &args.prompt)])?
    } else {
        let mut tokens = Vec::new();
        if tokenizer.adds_bos() || tokenizer.bos_id() != 0 {
            tokens.push(tokenizer.bos_id());
        }
        tokens.extend_from_slice(&tokenizer.encode(&args.prompt, true)?);
        tokens
    };
    let options = GenerationOptions {
        max_new_tokens: args.max_tokens,
        temperature: args.temperature,
        seed: args.seed,
        ..GenerationOptions::default()
    };

    let tokens = if args.cuda || args.gpu_layers.is_some() {
        run_cuda(&model, &prompt, &options, args.gpu_layers)?
    } else {
        let mut session = InferenceSession::new(&model);
        generate(&mut session, &prompt, &options)?
    };
    if args.ids {
        eprintln!("generated ids: {tokens:?}");
    }
    println!("{}", tokenizer.decode(&tokens));
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_cuda(
    model: &Model,
    prompt: &[u32],
    options: &GenerationOptions,
    gpu_layers: Option<usize>,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let layers = gpu_layers.unwrap_or(model.config().block_count);
    let mut session = quarrel_runtime::GpuForwardPass::with_gpu_layers(model, layers)?;
    Ok(quarrel_runtime::generate_gpu(
        &mut session,
        prompt,
        options,
    )?)
}

#[cfg(not(feature = "cuda"))]
fn run_cuda(
    _model: &Model,
    _prompt: &[u32],
    _options: &GenerationOptions,
    _gpu_layers: Option<usize>,
) -> Result<Vec<u32>, Box<dyn Error>> {
    Err("CUDA support was not compiled in; rebuild with `--features cuda`".into())
}
