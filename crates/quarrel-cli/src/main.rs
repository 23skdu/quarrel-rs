//! Unified `quarrel` command-line interface.
//!
//! Subcommands: `serve`, `generate`, `tokens`, `quantize`, `bench`.

#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use quarrel_gguf::DType;
use quarrel_gguf::writer::requantize_gguf;
use quarrel_runtime::{
    ChatMessage, GenerationOptions, InferenceSession, Model, Tokenizer, generate,
};
use quarrel_server::config::Config;
use std::error::Error;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "quarrel", version, about = "Unified quarrel-rs CLI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the HTTP + Arrow Flight server.
    Serve(Config),
    /// Generate text from a GGUF model.
    Generate(GenerateArgs),
    /// Print GGUF prompt token ids.
    Tokens(TokensArgs),
    /// Requantize a GGUF file.
    Quantize(QuantizeArgs),
    /// Print benchmark guidance.
    Bench,
}

#[derive(Debug, clap::Args)]
struct GenerateArgs {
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
    print_tokens: bool,
}

#[derive(Debug, clap::Args)]
struct TokensArgs {
    /// Path to a GGUF model file.
    model: PathBuf,
    /// Text to tokenize.
    text: String,
    /// Apply the model's chat template around the text.
    #[arg(long)]
    chat: bool,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum TargetDType {
    #[value(name = "f32")]
    F32,
    #[value(name = "f16")]
    F16,
    #[value(name = "q8_0")]
    Q8Zero,
    #[value(name = "q4_k")]
    Q4K,
    #[value(name = "q6_k")]
    Q6K,
}

impl From<TargetDType> for DType {
    fn from(value: TargetDType) -> Self {
        match value {
            TargetDType::F32 => Self::F32,
            TargetDType::F16 => Self::F16,
            TargetDType::Q8Zero => Self::Q8_0,
            TargetDType::Q4K => Self::Q4_K,
            TargetDType::Q6K => Self::Q6_K,
        }
    }
}

#[derive(Debug, clap::Args)]
struct QuantizeArgs {
    /// Input GGUF file.
    input: PathBuf,
    /// Output GGUF file.
    output: PathBuf,
    /// Target dtype.
    #[arg(long, value_enum)]
    dtype: TargetDType,
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Serve(config) => {
            tokio::runtime::Runtime::new()?.block_on(quarrel_server::run_with_config(config))?;
        }
        Command::Generate(args) => {
            run_generate(args)?;
        }
        Command::Tokens(args) => {
            run_tokens(args)?;
        }
        Command::Quantize(args) => {
            let bytes = std::fs::read(&args.input)?;
            let output = requantize_gguf(&bytes, args.dtype.into())?;
            std::fs::write(&args.output, output)?;
            println!("wrote {}", args.output.display());
        }
        Command::Bench => {
            println!(
                "Run benchmarks via: make bench-criterion / make bench-iai, or scripts/bench_compare.py"
            );
        }
    }
    Ok(())
}

fn run_generate(args: GenerateArgs) -> Result<(), Box<dyn Error>> {
    let model = Model::open(&args.model)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let prompt_tokens = if args.chat {
        tokenizer.encode_chat(&[ChatMessage::new("user", &args.prompt)])?
    } else {
        tokenizer.encode(&args.prompt, true)?
    };
    let mut session = InferenceSession::new(&model);
    let options = GenerationOptions {
        max_new_tokens: args.max_tokens,
        temperature: args.temperature,
        seed: args.seed,
        ..GenerationOptions::default()
    };
    let ids = generate(&mut session, &prompt_tokens, &options)?;
    let text = tokenizer.decode(&ids);
    println!("{text}");
    if args.print_tokens {
        eprintln!("tokens: {ids:?}");
    }
    Ok(())
}

fn run_tokens(args: TokensArgs) -> Result<(), Box<dyn Error>> {
    let model = Model::open(&args.model)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let tokens = if args.chat {
        tokenizer.encode_chat(&[ChatMessage::new("user", &args.text)])?
    } else {
        tokenizer.encode(&args.text, true)?
    };
    for (index, token) in tokens.iter().enumerate() {
        println!("{index:4}: {token:6} -> {:?}", tokenizer.decode(&[*token]));
    }
    println!("total: {}", tokens.len());
    Ok(())
}
