//! Deterministic generation checks against real public Q4_K_M GGUFs.
//!
//! The model files are deliberately not stored in this repository. Set
//! `QUARREL_MODEL_DIR` to a directory containing the two files below to enable
//! the checks; without that variable both tests are skipped so the ordinary
//! workspace test suite stays fast and offline.

#[cfg(feature = "cuda")]
use quarrel_runtime::GpuForwardPass;
use quarrel_runtime::{
    ChatMessage, GenerationOptions, InferenceSession, LoraAdapter, Model, Tokenizer,
};
use std::error::Error;
use std::path::{Path, PathBuf};

fn model_dir() -> Option<PathBuf> {
    std::env::var_os("QUARREL_MODEL_DIR").map(PathBuf::from)
}

fn generate(path: &Path, max_new_tokens: usize) -> (Vec<u32>, String) {
    let model = Model::open(path).expect("open GGUF model");
    let tokenizer = Tokenizer::from_header(model.header()).expect("build tokenizer");
    let prompt = tokenizer
        .encode_chat(&[ChatMessage::new("user", "What is the capital of France?")])
        .expect("encode chat prompt");
    let mut session = InferenceSession::new(&model);
    let options = GenerationOptions {
        max_new_tokens,
        ..GenerationOptions::default()
    };
    let ids = quarrel_runtime::generate(&mut session, &prompt, &options).expect("generate");
    let text = tokenizer.decode(&ids);
    (ids, text)
}

#[test]
fn smollm2_360m_chat_greedy_tokens() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping SmolLM2 golden test: QUARREL_MODEL_DIR is not set");
        return;
    };
    let path = dir.join("smollm2-360m-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("skipping SmolLM2 golden test: {} is absent", path.display());
        return;
    }
    let (ids, text) = generate(&path, 8);
    assert_eq!(
        ids,
        [504, 3575, 282, 4649, 314, 7042, 30],
        "greedy SmolLM2 token ids"
    );
    assert_eq!(text, "The capital of France is Paris.");
}

#[test]
fn gemma_3_270m_chat_greedy_tokens() {
    let Some(dir) = model_dir() else {
        eprintln!("skipping Gemma 3 golden test: QUARREL_MODEL_DIR is not set");
        return;
    };
    let path = dir.join("gemma-3-270m-it-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("skipping Gemma 3 golden test: {} is absent", path.display());
        return;
    }
    let (ids, text) = generate(&path, 12);
    assert_eq!(
        ids,
        [818, 5279, 529, 7001, 563, 9079, 236761, 107],
        "greedy Gemma 3 token ids"
    );
    assert_eq!(text, "The capital of France is Paris.\n");
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_forward_pass_matches_cpu_logits() -> Result<(), Box<dyn Error>> {
    let Some(dir) = model_dir() else {
        eprintln!("skipping: QUARREL_MODEL_DIR not set");
        return Ok(());
    };
    let path = dir.join("smollm2-360m-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("skipping: {} absent", path.display());
        return Ok(());
    }
    let model = Model::open(&path)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let prompt = tokenizer
        .encode_chat(&[ChatMessage::new("user", "What is the capital of France?")])
        .expect("encode");

    // CPU reference logits
    let mut cpu_session = InferenceSession::new(&model);
    let cpu_logits = cpu_session.forward(prompt[0], 0).expect("cpu fwd");

    // GPU
    let mut gpu = GpuForwardPass::new(&model).expect("gpu fwd");
    let gpu_logits = gpu.forward(prompt[0], 0).expect("gpu fwd");

    // Compare lengths
    assert_eq!(gpu_logits.len(), model.config().vocab_size);
    assert_eq!(cpu_logits.len(), gpu_logits.len());

    // argmax should match
    let gpu_argmax = gpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let cpu_argmax = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    assert_eq!(gpu_argmax, cpu_argmax, "argmax mismatch");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn gemma_3_270m_gpu_forward_pass_matches_cpu_logits() -> Result<(), Box<dyn Error>> {
    let Some(dir) = model_dir() else {
        eprintln!("skipping Gemma 3 GPU parity test: QUARREL_MODEL_DIR not set");
        return Ok(());
    };
    let path = dir.join("gemma-3-270m-it-q4_k_m.gguf");
    if !path.exists() {
        eprintln!(
            "skipping Gemma 3 GPU parity test: {} absent",
            path.display()
        );
        return Ok(());
    }
    let model = Model::open(&path)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let prompt = tokenizer
        .encode_chat(&[ChatMessage::new("user", "What is the capital of France?")])
        .expect("encode");

    let mut cpu_session = InferenceSession::new(&model);
    let mut gpu = GpuForwardPass::new(&model).expect("gpu fwd");
    let mut cpu_logits = Vec::new();
    let mut gpu_logits = Vec::new();
    for (pos, &tok) in prompt.iter().take(4).enumerate() {
        cpu_logits = cpu_session.forward(tok, pos).expect("cpu fwd");
        gpu_logits = gpu.forward(tok, pos).expect("gpu fwd");
    }

    assert_eq!(cpu_logits.len(), gpu_logits.len());
    let gpu_argmax = gpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let cpu_argmax = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(gpu_argmax, cpu_argmax, "Gemma 3 argmax mismatch");
    for (idx, (c, g)) in cpu_logits.iter().zip(&gpu_logits).enumerate() {
        assert!(
            (c - g).abs() < 5e-2,
            "Gemma 3 logit[{idx}] diverged: cpu={c} gpu={g}"
        );
    }

    // Full greedy generation parity across CPU InferenceSession and CUDA GpuForwardPass (P10-04).
    let opts = GenerationOptions {
        max_new_tokens: 12,
        ..GenerationOptions::default()
    };
    let cpu_tokens = quarrel_runtime::generate(&mut cpu_session, &prompt, &opts)?;
    let gpu_tokens = quarrel_runtime::generate_gpu(&mut gpu, &prompt, &opts)?;
    assert_eq!(
        gpu_tokens, cpu_tokens,
        "Gemma 3 GPU greedy generation diverged from CPU"
    );
    assert_eq!(
        gpu_tokens,
        [818, 5279, 529, 7001, 563, 9079, 236761, 107],
        "Gemma 3 GPU golden token ids"
    );
    assert_eq!(
        tokenizer.decode(&gpu_tokens),
        "The capital of France is Paris.\n"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_generation_matches_cpu_on_smollm2() -> Result<(), Box<dyn Error>> {
    let Some(dir) = model_dir() else {
        eprintln!("skipping CUDA test: QUARREL_MODEL_DIR is not set");
        return Ok(());
    };
    let path = dir.join("smollm2-360m-q4_k_m.gguf");
    if !path.exists() {
        eprintln!("skipping CUDA test: {} is absent", path.display());
        return Ok(());
    }
    let model = Model::open(&path)?;
    let tokenizer = Tokenizer::from_header(model.header())?;
    let prompt = tokenizer
        .encode_chat(&[ChatMessage::new("user", "What is the capital of France?")])
        .expect("encode chat prompt");

    let opts = GenerationOptions {
        max_new_tokens: 8,
        ..GenerationOptions::default()
    };

    // CPU
    let mut cpu_session = InferenceSession::new(&model);
    let cpu_tokens = quarrel_runtime::generate(&mut cpu_session, &prompt, &opts).expect("cpu gen");

    // GPU
    let mut gpu_session = InferenceSession::new(&model);
    gpu_session.enable_cuda();
    if !gpu_session.cuda_active() {
        eprintln!("skipping CUDA test: no device");
        return Ok(());
    }
    let gpu_tokens = quarrel_runtime::generate(&mut gpu_session, &prompt, &opts).expect("gpu gen");

    assert_eq!(cpu_tokens, gpu_tokens);
    Ok(())
}

#[test]
fn lora_zero_update_installs_and_swaps_on_a_real_model() -> Result<(), Box<dyn Error>> {
    let Some(dir) = model_dir() else {
        eprintln!("skipping LoRA real-model test: QUARREL_MODEL_DIR is not set");
        return Ok(());
    };
    let path = dir.join("smollm2-360m-q4_k_m.gguf");
    if !path.exists() {
        eprintln!(
            "skipping LoRA real-model test: {} is absent",
            path.display()
        );
        return Ok(());
    }

    let model = Model::open(&path)?;
    let target = model
        .header()
        .tensors
        .iter()
        .find(|descriptor| descriptor.name.contains("blk.0.attn_q.weight"))
        .ok_or("SmolLM2 GGUF has no block-0 attention query projection")?;
    let shape = &target.shape;
    if shape.len() != 2 {
        return Err(format!("{} has shape {shape:?}, expected 2-D", target.name).into());
    }
    let in_features = usize::try_from(shape[0])?;
    let out_features = usize::try_from(shape[1])?;
    let adapter = LoraAdapter::new(
        target.name.clone(),
        1,
        1.0,
        vec![0.0; in_features],
        vec![0.0; out_features],
    )?;

    model.install_lora("zero", vec![adapter])?;
    assert_eq!(model.active_lora()?.as_deref(), Some("zero"));
    assert_eq!(model.installed_lora_sets()?, ["zero"]);

    model.install_lora("other", Vec::new())?;
    model.activate_lora("other")?;
    assert_eq!(model.active_lora()?.as_deref(), Some("other"));
    assert_eq!(model.installed_lora_sets()?, ["other", "zero"]);

    model.deactivate_lora()?;
    assert_eq!(model.active_lora()?, None);
    Ok(())
}
