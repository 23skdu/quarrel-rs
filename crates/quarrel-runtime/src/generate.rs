//! Deterministic and bounded sampling over the native model session.

use crate::error::RuntimeError;
use crate::forward::InferenceSession;
#[cfg(feature = "cuda")]
use crate::gpu_forward::GpuForwardPass;

/// Controls token generation after the prompt has been consumed.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationOptions {
    /// Maximum number of tokens to emit.
    pub max_new_tokens: usize,
    /// Sampling temperature; values `<= 0.0` select deterministic argmax.
    pub temperature: f32,
    /// Keep only the `top_k` highest logits when sampling.
    pub top_k: usize,
    /// Keep the smallest top logit set whose cumulative probability reaches `top_p`.
    pub top_p: f32,
    /// Stop before emitting the model's EOS token.
    pub stop_on_eos: bool,
    /// Seed for temperature sampling.
    pub seed: u64,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_on_eos: true,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl GenerationOptions {
    /// Validate sampling parameters.
    ///
    /// # Errors
    ///
    /// Returns an error for negative temperature, negative `top_p`, or a
    /// `top_p` greater than one.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(RuntimeError::Generation(
                "temperature must be finite and non-negative".to_owned(),
            ));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) {
            return Err(RuntimeError::Generation(
                "top_p must be between zero and one".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Generate tokens from an already-encoded prompt using a CPU/hybrid session.
///
/// The prompt is fed through the model in order, then at most
/// [`GenerationOptions::max_new_tokens`] tokens are sampled. The returned slice
/// contains generated tokens only; the prompt tokens are not repeated.
///
/// # Errors
///
/// Propagates forward-pass, parameter and context-length errors.
pub fn generate(
    session: &mut InferenceSession<'_>,
    prompt: &[u32],
    options: &GenerationOptions,
) -> Result<Vec<u32>, RuntimeError> {
    generate_stream(session, prompt, options, |_| true)
}

/// Generate tokens incrementally from a CPU/hybrid session, invoking `on_token`
/// as soon as each token is sampled.
///
/// Returning `false` from `on_token` cancels generation immediately and returns
/// the tokens produced so far.
///
/// # Errors
///
/// Propagates forward-pass, parameter and context-length errors.
pub fn generate_stream<F>(
    session: &mut InferenceSession<'_>,
    prompt: &[u32],
    options: &GenerationOptions,
    on_token: F,
) -> Result<Vec<u32>, RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    let config = session.model().config();
    let context_length = config.context_length;
    let eos_token = config.eos_token;
    let eot_token = config.eot_token;
    session.reset();
    generate_with(
        prompt,
        options,
        context_length,
        eos_token,
        eot_token,
        |token, position| session.forward(token, position),
        on_token,
    )
}

/// Generate tokens from an already-encoded prompt using a GPU-resident session.
///
/// Prefills prompt tokens `0..prompt.len() - 1` without invoking the final
/// `lm_head` projection, and uses device-side argmax when `options.temperature <= 0.0`
/// so greedy decoding never downloads the full vocabulary logits over PCIe.
///
/// # Errors
///
/// Propagates forward-pass, parameter and context-length errors.
#[cfg(feature = "cuda")]
pub fn generate_gpu(
    session: &mut GpuForwardPass<'_>,
    prompt: &[u32],
    options: &GenerationOptions,
) -> Result<Vec<u32>, RuntimeError> {
    generate_gpu_stream(session, prompt, options, |_| true)
}

/// Generate tokens incrementally from a GPU-resident session, invoking `on_token`
/// immediately after each decoded token so streaming clients observe true TTFT.
///
/// Returning `false` from `on_token` cancels generation immediately and returns
/// the tokens produced so far.
///
/// # Errors
///
/// Propagates forward-pass, parameter and context-length errors.
#[cfg(feature = "cuda")]
pub fn generate_gpu_stream<F>(
    session: &mut GpuForwardPass<'_>,
    prompt: &[u32],
    options: &GenerationOptions,
    mut on_token: F,
) -> Result<Vec<u32>, RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    options.validate()?;
    if prompt.is_empty() {
        return Err(RuntimeError::Generation(
            "prompt must contain at least one token".to_owned(),
        ));
    }
    let config = session.model().config();
    let context_length = if session.offload_plan().gpu_layers() > 0 {
        session.max_seq().min(config.context_length)
    } else {
        config.context_length
    };
    if prompt.len() > context_length {
        return Err(RuntimeError::ContextLength {
            actual: prompt.len(),
            limit: context_length,
        });
    }
    let eos_token = config.eos_token;
    let eot_token = config.eot_token;

    // Reuse any matching KV prefix already resident on GPU, then prefill the
    // remaining prompt prefix tokens (`common..prompt.len() - 1`) in batches
    // without running `lm_head`.
    let prefill_len = prompt.len() - 1;
    let common = session.reuse_prefix(&prompt[..prefill_len])?;
    if prefill_len > common {
        session.forward_prefill_batch(&prompt[common..prefill_len], common)?;
    }
    let mut position = prefill_len;

    // Fast greedy path: device-side argmax avoids downloading vocab logits.
    if options.temperature <= 0.0 {
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        if options.max_new_tokens == 0 {
            return Ok(generated);
        }
        let mut next = session.forward_greedy(prompt[prompt.len() - 1], position)?;
        position += 1;
        for step in 0..options.max_new_tokens {
            if options.stop_on_eos && (next == eos_token || eot_token == Some(next)) {
                break;
            }
            generated.push(next);
            if !on_token(next) {
                break;
            }
            if step + 1 >= options.max_new_tokens || position >= context_length {
                break;
            }
            next = session.forward_greedy(next, position)?;
            position += 1;
        }
        return Ok(generated);
    }

    // Temperature/top-k/top-p sampling path: download logits for host sampler.
    let mut generated = Vec::with_capacity(options.max_new_tokens);
    if options.max_new_tokens == 0 {
        return Ok(generated);
    }
    let mut logits = session.forward(prompt[prompt.len() - 1], position)?;
    position += 1;
    let mut rng = Rng::new(options.seed);
    for step in 0..options.max_new_tokens {
        let next = sample(&logits, options, &mut rng)?;
        if options.stop_on_eos && (next == eos_token || eot_token == Some(next)) {
            break;
        }
        generated.push(next);
        if !on_token(next) {
            break;
        }
        if step + 1 >= options.max_new_tokens || position >= context_length {
            break;
        }
        logits = session.forward(next, position)?;
        position += 1;
    }
    Ok(generated)
}

fn generate_with<F, G>(
    prompt: &[u32],
    options: &GenerationOptions,
    context_length: usize,
    eos_token: u32,
    eot_token: Option<u32>,
    mut forward: F,
    mut on_token: G,
) -> Result<Vec<u32>, RuntimeError>
where
    F: FnMut(u32, usize) -> Result<Vec<f32>, RuntimeError>,
    G: FnMut(u32) -> bool,
{
    options.validate()?;
    if prompt.is_empty() {
        return Err(RuntimeError::Generation(
            "prompt must contain at least one token".to_owned(),
        ));
    }
    if prompt.len() > context_length {
        return Err(RuntimeError::ContextLength {
            actual: prompt.len(),
            limit: context_length,
        });
    }

    let mut position = 0;
    let mut logits = Vec::new();
    for &token in prompt {
        logits = forward(token, position)?;
        position += 1;
    }

    let mut rng = Rng::new(options.seed);
    let mut generated = Vec::with_capacity(options.max_new_tokens);
    for step in 0..options.max_new_tokens {
        let next = sample(&logits, options, &mut rng)?;
        if options.stop_on_eos && (next == eos_token || eot_token == Some(next)) {
            break;
        }
        generated.push(next);
        if !on_token(next) {
            break;
        }
        if step + 1 >= options.max_new_tokens || position >= context_length {
            break;
        }
        logits = forward(next, position)?;
        position += 1;
    }
    Ok(generated)
}

fn sample(logits: &[f32], options: &GenerationOptions, rng: &mut Rng) -> Result<u32, RuntimeError> {
    match quarrel_engine::health::audit_logits(logits) {
        quarrel_engine::health::HealthStatus::Unhealthy(reason) => {
            return Err(RuntimeError::Generation(format!(
                "model returned unhealthy logits: {reason}"
            )));
        }
        quarrel_engine::health::HealthStatus::Suspicious(_)
        | quarrel_engine::health::HealthStatus::Healthy => {}
    }
    if logits.is_empty() || logits.iter().any(|value| !value.is_finite()) {
        return Err(RuntimeError::Generation(
            "model returned empty or non-finite logits".to_owned(),
        ));
    }
    if options.temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
            .map(|(index, _)| index as u32)
            .ok_or_else(|| RuntimeError::Generation("no logits to sample".to_owned()));
    }

    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(index, &value)| (index, value))
        .collect();
    candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    if options.top_k > 0 {
        candidates.truncate(options.top_k.min(candidates.len()));
    }
    let tempered: Vec<f32> = candidates
        .iter()
        .map(|(_, value)| *value / options.temperature)
        .collect();
    let max = tempered.first().copied().unwrap_or(0.0);
    let mut weights: Vec<(usize, f32)> = candidates
        .iter()
        .zip(tempered)
        .map(|((index, _), value)| (*index, (value - max).exp()))
        .collect();
    let total: f64 = weights
        .iter()
        .fold(0.0, |acc, (_, weight)| acc + f64::from(*weight));
    if total <= 0.0 || !total.is_finite() {
        return Err(RuntimeError::Generation(
            "temperature sampling produced an empty distribution".to_owned(),
        ));
    }
    if options.top_p < 1.0 {
        let mut cumulative = 0.0;
        let mut keep = 0;
        for (index, (_, weight)) in weights.iter().enumerate() {
            cumulative += f64::from(*weight) / total;
            keep = index + 1;
            if cumulative >= f64::from(options.top_p) {
                break;
            }
        }
        weights.truncate(keep);
    }
    let total: f64 = weights
        .iter()
        .fold(0.0, |acc, (_, weight)| acc + f64::from(*weight));
    let mut threshold = rng.next_f64() * total;
    let mut chosen = 0usize;
    for (index, weight) in weights {
        chosen = index;
        threshold -= f64::from(weight);
        if threshold <= 0.0 {
            break;
        }
    }
    Ok(chosen as u32)
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Generate tokens constrained by a [`quarrel_engine::grammar::Grammar`].
///
/// # Errors
///
/// Propagates forward-pass, parameter and grammar errors.
pub fn generate_with_grammar(
    session: &mut InferenceSession<'_>,
    prompt: &[u32],
    grammar: &quarrel_engine::grammar::Grammar,
    alphabet: &quarrel_engine::grammar::TokenAlphabet,
    options: &GenerationOptions,
) -> Result<quarrel_engine::grammar::GrammarOutput, RuntimeError> {
    let context_length = session.model().config().context_length;
    run_grammar_decode(prompt, context_length, grammar, alphabet, options, |ctx| {
        session.reset();
        let mut logits = Vec::new();
        let mut position = 0usize;
        for &t in prompt {
            logits = session.forward(t, position).map_err(|_| {
                quarrel_engine::EngineError::InvalidParams {
                    reason: "forward failed",
                }
            })?;
            position += 1;
        }
        for &t in ctx {
            logits = session.forward(t as u32, position).map_err(|_| {
                quarrel_engine::EngineError::InvalidParams {
                    reason: "forward failed",
                }
            })?;
            position += 1;
        }
        Ok(logits)
    })
}

/// Generate tokens constrained by a [`quarrel_engine::grammar::Grammar`] on GPU.
///
/// # Errors
///
/// Propagates forward-pass, parameter and grammar errors.
#[cfg(feature = "cuda")]
pub fn generate_gpu_with_grammar(
    session: &mut GpuForwardPass<'_>,
    prompt: &[u32],
    grammar: &quarrel_engine::grammar::Grammar,
    alphabet: &quarrel_engine::grammar::TokenAlphabet,
    options: &GenerationOptions,
) -> Result<quarrel_engine::grammar::GrammarOutput, RuntimeError> {
    let config = session.model().config();
    let context_length = if session.offload_plan().gpu_layers() > 0 {
        session.max_seq().min(config.context_length)
    } else {
        config.context_length
    };
    run_grammar_decode(prompt, context_length, grammar, alphabet, options, |ctx| {
        let mut full = Vec::with_capacity(prompt.len() + ctx.len());
        full.extend_from_slice(prompt);
        full.extend(ctx.iter().map(|&id| id as u32));
        let prefill_len = full.len() - 1;
        let common = session.reuse_prefix(&full[..prefill_len]).map_err(|_| {
            quarrel_engine::EngineError::InvalidParams {
                reason: "gpu prefix reuse failed",
            }
        })?;
        if prefill_len > common {
            session
                .forward_prefill_batch(&full[common..prefill_len], common)
                .map_err(|_| quarrel_engine::EngineError::InvalidParams {
                    reason: "gpu prefill failed",
                })?;
        }
        let last = full[prefill_len];
        session
            .forward(last, prefill_len)
            .map_err(|_| quarrel_engine::EngineError::InvalidParams {
                reason: "gpu forward failed",
            })
    })
}

fn run_grammar_decode<F>(
    prompt: &[u32],
    context_length: usize,
    grammar: &quarrel_engine::grammar::Grammar,
    alphabet: &quarrel_engine::grammar::TokenAlphabet,
    options: &GenerationOptions,
    logits_for: F,
) -> Result<quarrel_engine::grammar::GrammarOutput, RuntimeError>
where
    F: FnMut(&[i32]) -> Result<Vec<f32>, quarrel_engine::EngineError>,
{
    if prompt.is_empty() || prompt.len() > context_length {
        return Err(RuntimeError::Generation("invalid prompt".to_owned()));
    }
    let params = quarrel_core::SamplingParams {
        temperature: options.temperature,
        top_p: options.top_p,
        top_k: options.top_k as u32,
        repetition_penalty: 1.0,
        max_tokens: options.max_new_tokens as u32,
        stop_token_ids: Vec::new(),
    };
    quarrel_engine::grammar::generate_with_grammar(
        logits_for,
        &params,
        options.seed,
        options.max_new_tokens,
        alphabet,
        grammar,
    )
    .map_err(|e| RuntimeError::Generation(e.to_string()))
}

/// Generate tokens using speculative decoding over a target and draft [`Model`].
///
/// Wraps [`crate::SessionBackend`] with [`quarrel_engine::speculative::speculative_generate`].
///
/// # Errors
///
/// Propagates option validation, prompt-length, and speculative decoding errors.
pub fn generate_speculative(
    target: &crate::Model,
    draft: &crate::Model,
    prompt: &[u32],
    options: &GenerationOptions,
    draft_len: usize,
) -> Result<Vec<u32>, RuntimeError> {
    options.validate()?;
    if prompt.is_empty() || prompt.len() > target.config().context_length {
        return Err(RuntimeError::Generation("invalid prompt".to_owned()));
    }
    let target_backend = crate::SessionBackend::new(crate::InferenceSession::new(target));
    let draft_backend = crate::SessionBackend::new(crate::InferenceSession::new(draft));
    let config = quarrel_engine::speculative::SpeculativeConfig {
        temperature: f64::from(options.temperature),
        draft_len,
        seed: options.seed,
        max_tokens: options.max_new_tokens,
    };
    let prompt_i32: Vec<i32> = prompt
        .iter()
        .map(|&id| {
            i32::try_from(id).map_err(|_| RuntimeError::Generation("token id overflow".to_owned()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let generated = quarrel_engine::speculative::speculative_generate(
        &target_backend,
        &draft_backend,
        &prompt_i32,
        &config,
    )
    .map_err(|e| RuntimeError::Generation(e.to_string()))?;
    let eos = target.config().eos_token;
    let eot = target.config().eot_token;
    let mut out = Vec::with_capacity(generated.len());
    for id in generated {
        let tok = u32::try_from(id)
            .map_err(|_| RuntimeError::Generation("negative token id".to_owned()))?;
        if options.stop_on_eos && (tok == eos || eot == Some(tok)) {
            break;
        }
        out.push(tok);
    }
    Ok(out)
}

/// Request item for [`generate_continuous_batch`].
#[derive(Debug, Clone)]
pub struct BatchGenerationRequest {
    /// Prompt token IDs for this sequence.
    pub prompt: Vec<u32>,
    /// Generation and sampling options for this sequence.
    pub options: GenerationOptions,
}

/// Runs multiple generation requests through [`quarrel_engine::scheduler::SequenceScheduler`]
/// backed by [`crate::SessionBackend`] and its paged `BlockTableKvCache`.
///
/// Returns generated token IDs per request in input order.
///
/// # Errors
///
/// Propagates option validation, prompt-length, scheduler, and forward-pass errors.
pub fn generate_continuous_batch(
    model: &crate::Model,
    requests: &[BatchGenerationRequest],
    scheduler_config: quarrel_engine::scheduler::SchedulerConfig,
) -> Result<Vec<Vec<u32>>, RuntimeError> {
    use quarrel_engine::scheduler::{GenerationRequest, SequenceScheduler, StepOutcome};
    use std::collections::HashMap;

    if requests.is_empty() {
        return Ok(Vec::new());
    }
    let config = model.config();
    let mut scheduler = SequenceScheduler::new(scheduler_config)
        .map_err(|e| RuntimeError::Generation(e.to_string()))?;
    let mut seq_to_idx = HashMap::with_capacity(requests.len());

    for (idx, req) in requests.iter().enumerate() {
        req.options.validate()?;
        if req.prompt.is_empty() || req.prompt.len() > config.context_length {
            return Err(RuntimeError::Generation("invalid prompt".to_owned()));
        }
        let prompt_i32: Vec<i32> = req
            .prompt
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| RuntimeError::Generation("token id overflow".to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut stop_token_ids = Vec::new();
        if req.options.stop_on_eos {
            stop_token_ids.push(config.eos_token as i32);
            if let Some(eot) = config.eot_token {
                stop_token_ids.push(eot as i32);
            }
        }
        let params = quarrel_core::SamplingParams {
            temperature: req.options.temperature,
            top_p: req.options.top_p,
            top_k: req.options.top_k as u32,
            repetition_penalty: 1.0,
            max_tokens: req.options.max_new_tokens as u32,
            stop_token_ids,
        };
        let req_id = quarrel_core::RequestId::new(&format!("batch-{idx}"))
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        let gen_req = GenerationRequest::new(
            req_id,
            prompt_i32,
            req.options.max_new_tokens,
            params,
            req.options.seed,
        );
        let seq = scheduler
            .submit(gen_req)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?;
        seq_to_idx.insert(seq, idx);
    }

    let backend = crate::SessionBackend::new(crate::InferenceSession::new(model));
    let mut results = vec![Vec::new(); requests.len()];
    let mut completed = 0usize;

    while completed < requests.len() {
        match scheduler
            .step(&backend)
            .map_err(|e| RuntimeError::Generation(e.to_string()))?
        {
            StepOutcome::Progress { .. } => {}
            StepOutcome::Completed { seq, tokens, .. } => {
                if let Some(&idx) = seq_to_idx.get(&seq) {
                    results[idx] = tokens.into_iter().map(|t| t.id as u32).collect();
                    completed += 1;
                }
            }
            StepOutcome::Idle { .. } => break,
            StepOutcome::Blocked { queued, running } => {
                return Err(RuntimeError::Generation(format!(
                    "continuous batch scheduler blocked (queued={queued}, running={running})"
                )));
            }
            _ => {}
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_validation_rejects_invalid_values() {
        assert!(GenerationOptions::default().validate().is_ok());
        for bad_temp in [-0.1, f32::NAN, f32::INFINITY] {
            let opts = GenerationOptions {
                temperature: bad_temp,
                ..GenerationOptions::default()
            };
            assert!(opts.validate().is_err());
        }
        for bad_p in [-0.01, 1.01, f32::NAN, f32::NEG_INFINITY] {
            let opts = GenerationOptions {
                top_p: bad_p,
                ..GenerationOptions::default()
            };
            assert!(opts.validate().is_err());
        }
    }

    #[test]
    fn rng_next_f64_stays_in_unit_interval() {
        let mut rng = Rng::new(42);
        let mut saw_low = false;
        let mut saw_high = false;
        for _ in 0..1000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "out of unit interval: {v}");
            if v < 0.25 {
                saw_low = true;
            }
            if v > 0.75 {
                saw_high = true;
            }
        }
        assert!(saw_low && saw_high, "RNG should cover [0, 1)");
    }

    #[test]
    fn sample_handles_greedy_top_k_top_p_and_errors() {
        let mut rng = Rng::new(7);
        let greedy = GenerationOptions::default();
        // Tie breaks toward the lowest index.
        assert_eq!(sample(&[1.0, 2.0, 2.0], &greedy, &mut rng).unwrap(), 1);
        assert!(sample(&[], &greedy, &mut rng).is_err());
        assert!(sample(&[1.0, f32::NAN], &greedy, &mut rng).is_err());
        assert!(sample(&[f32::INFINITY, 0.0], &greedy, &mut rng).is_err());

        // top_k = 1 always selects argmax even with temperature > 0.
        let top1 = GenerationOptions {
            temperature: 1.5,
            top_k: 1,
            ..GenerationOptions::default()
        };
        for _ in 0..16 {
            assert_eq!(sample(&[0.1, 3.0, 0.2], &top1, &mut rng).unwrap(), 1);
        }

        // top_p small keeps only the dominant token.
        let low_p = GenerationOptions {
            temperature: 0.5,
            top_p: 0.1,
            ..GenerationOptions::default()
        };
        assert_eq!(sample(&[-5.0, 10.0, -5.0], &low_p, &mut rng).unwrap(), 1);
    }

    #[test]
    fn generate_with_respects_eos_context_limit_and_empty_prompt() {
        let opts = GenerationOptions {
            max_new_tokens: 10,
            stop_on_eos: true,
            ..GenerationOptions::default()
        };
        // Empty prompt rejected.
        assert!(generate_with(&[], &opts, 8, 99, None, |_, _| Ok(vec![1.0]), |_| true).is_err());
        // Prompt exceeding context limit rejected.
        assert!(matches!(
            generate_with(
                &[1, 2, 3],
                &opts,
                2,
                99,
                None,
                |_, _| Ok(vec![1.0]),
                |_| true
            ),
            Err(RuntimeError::ContextLength {
                actual: 3,
                limit: 2
            })
        ));
        // Stops cleanly on EOS token (id 2).
        let ids = generate_with(
            &[0],
            &opts,
            8,
            2,
            None,
            |_tok, pos| {
                let mut logits = vec![0.0f32; 4];
                logits[(pos + 1).min(2)] = 5.0;
                Ok(logits)
            },
            |_| true,
        )
        .unwrap();
        assert_eq!(ids, vec![1]);
        // Also stops cleanly on EOT token (id 3) even when eos_token is 99.
        let ids_eot = generate_with(
            &[0],
            &opts,
            8,
            99,
            Some(3),
            |_tok, pos| {
                let mut logits = vec![0.0f32; 4];
                logits[(pos + 1).min(3)] = 5.0;
                Ok(logits)
            },
            |_| true,
        )
        .unwrap();
        assert_eq!(ids_eot, vec![1, 2]);
        // Callback returning false cancels generation immediately.
        let mut streamed = Vec::new();
        let cancelled = generate_with(
            &[0],
            &opts,
            8,
            99,
            None,
            |_tok, pos| {
                let mut logits = vec![0.0f32; 4];
                logits[(pos + 1).min(3)] = 5.0;
                Ok(logits)
            },
            |tok| {
                streamed.push(tok);
                false
            },
        )
        .unwrap();
        assert_eq!(streamed, vec![1]);
        assert_eq!(cancelled, vec![1]);
    }

    #[test]
    fn generate_speculative_matches_greedy_reference() {
        use quarrel_gguf::{DType, GgufVersion, GgufWriter, MetadataValue};
        let path =
            std::env::temp_dir().join(format!("quarrel-spec-test-{}.gguf", std::process::id()));
        let vocab = 8usize;
        let hidden = 8usize;
        let intermediate = 16usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;

        let mut writer = GgufWriter::new(GgufVersion::V3);
        writer
            .set_metadata(
                "general.architecture",
                MetadataValue::String("llama".to_owned()),
            )
            .unwrap();
        writer
            .set_metadata("llama.block_count", MetadataValue::Uint32(1))
            .unwrap();
        writer
            .set_metadata(
                "llama.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.feed_forward_length",
                MetadataValue::Uint32(intermediate as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.head_count_kv",
                MetadataValue::Uint32(kv_heads as u32),
            )
            .unwrap();
        writer
            .set_metadata("llama.context_length", MetadataValue::Uint32(16))
            .unwrap();
        writer
            .set_metadata("llama.vocab_size", MetadataValue::Uint32(vocab as u32))
            .unwrap();
        writer
            .set_metadata("llama.rope.freq_base", MetadataValue::Float32(10_000.0))
            .unwrap();
        writer
            .set_metadata(
                "llama.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            )
            .unwrap();
        writer
            .set_metadata(
                "tokenizer.ggml.model",
                MetadataValue::String("llama".to_owned()),
            )
            .unwrap();
        let tokens: Vec<MetadataValue> = (0..vocab)
            .map(|i| MetadataValue::String(format!("t{i}")))
            .collect();
        writer
            .set_metadata("tokenizer.ggml.tokens", MetadataValue::Array(tokens))
            .unwrap();

        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        let zeros_hh = f32_bytes(&vec![0.05f32; hidden * hidden]);
        let zeros_hi = f32_bytes(&vec![0.05f32; hidden * intermediate]);
        writer
            .add_tensor(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                DType::F32,
                f32_bytes(
                    &(0..vocab * hidden)
                        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
                        .collect::<Vec<_>>(),
                ),
            )
            .unwrap();
        writer
            .add_tensor(
                "output_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                DType::F32,
                ones_h,
            )
            .unwrap();
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
        ] {
            writer
                .add_tensor(
                    name,
                    vec![hidden as u64, hidden as u64],
                    DType::F32,
                    zeros_hh.clone(),
                )
                .unwrap();
        }
        writer
            .add_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                zeros_hi.clone(),
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, intermediate as u64],
                DType::F32,
                zeros_hi,
            )
            .unwrap();
        writer
            .add_tensor(
                "blk.0.ffn_down.weight",
                vec![intermediate as u64, hidden as u64],
                DType::F32,
                f32_bytes(&vec![0.05f32; intermediate * hidden]),
            )
            .unwrap();
        let _ = head_dim;
        let mut f = std::fs::File::create(&path).unwrap();
        writer.write_to(&mut f).unwrap();

        let model = crate::Model::open(&path).unwrap();
        let opts = GenerationOptions {
            max_new_tokens: 4,
            temperature: 0.0,
            stop_on_eos: false,
            ..GenerationOptions::default()
        };
        let mut sess = crate::InferenceSession::new(&model);
        let greedy = generate(&mut sess, &[1, 2], &opts).unwrap();
        let spec = generate_speculative(&model, &model, &[1, 2], &opts, 2).unwrap();
        assert_eq!(spec, greedy);

        // Also verify continuous batching over two concurrent prompts matches single-request runs.
        let greedy_second = generate(&mut sess, &[2, 3], &opts).unwrap();
        let batched = generate_continuous_batch(
            &model,
            &[
                BatchGenerationRequest {
                    prompt: vec![1, 2],
                    options: opts.clone(),
                },
                BatchGenerationRequest {
                    prompt: vec![2, 3],
                    options: opts,
                },
            ],
            quarrel_engine::scheduler::SchedulerConfig::new(4, 2, 4, 16),
        )
        .unwrap();
        assert_eq!(batched, vec![greedy, greedy_second]);

        let _ = std::fs::remove_file(&path);
    }
}
