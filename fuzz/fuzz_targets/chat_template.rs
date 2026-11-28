#![no_main]

use libfuzzer_sys::fuzz_target;
use quarrel_core::chat_template::{ChatMessage, fallback, render};
use std::collections::BTreeMap;

// Chat templates come from untrusted GGUF metadata (`tokenizer.chat_template`).
// Tokenising, parsing and evaluating arbitrary templates must never panic or
// hang; invalid syntax must yield CoreError::Template.
fuzz_target!(|data: &[u8]| {
    if data.len() > 2048 {
        return;
    }
    if let Ok(template) = std::str::from_utf8(data) {
        let messages = [
            ChatMessage {
                role: "system".to_owned(),
                content: "be concise".to_owned(),
            },
            ChatMessage {
                role: "user".to_owned(),
                content: template.chars().take(32).collect(),
            },
        ];
        let mut vars = BTreeMap::new();
        vars.insert("bos_token".to_owned(), "<s>".to_owned());
        vars.insert("add_generation_prompt".to_owned(), "true".to_owned());
        let _ = render(template, &vars, &messages);
        let _ = fallback(&messages);
    }
});
