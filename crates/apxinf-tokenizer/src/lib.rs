//! Native tokenizer adapters for Hugging Face `tokenizer.json` and, behind the
//! `sentencepiece` feature, SentencePiece `.model` checkpoints.

use std::path::Path;

use apxinf_core::{Error, Result};
use minijinja::Environment;
use serde::{Deserialize, Serialize};
use tokenizers::{AddedToken, Tokenizer as HfTokenizer};

/// Transformers overrides Jinja's HTML-oriented `tojson` with Python
/// json.dumps: Unicode is preserved by default, HTML is not escaped, object
/// insertion order is retained, and default separators include spaces.
fn hf_tojson(
    value: minijinja::Value,
    arguments: minijinja::value::Rest<minijinja::Value>,
) -> std::result::Result<String, minijinja::Error> {
    use minijinja::{
        value::{from_args, Kwargs, Value},
        ErrorKind,
    };
    let invalid =
        |message: &str| minijinja::Error::new(ErrorKind::InvalidOperation, message.to_owned());
    let (args, kwargs) = from_args::<(&[Value], Kwargs)>(&arguments)?;
    if args.len() > 4 {
        return Err(invalid("tojson accepts at most four options"));
    }
    let get = |index: usize, name: &str| -> std::result::Result<Option<Value>, minijinja::Error> {
        let keyword: Option<Value> = kwargs.get(name)?;
        if args.get(index).is_some() && keyword.is_some() {
            return Err(invalid("duplicate tojson option"));
        }
        Ok(args.get(index).cloned().or(keyword))
    };
    let ascii = get(0, "ensure_ascii")?.map_or(false, |v| v.is_true());
    let indent = match get(1, "indent")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(if let Some(s) = v.as_str() {
            s.to_owned()
        } else if v.kind() == minijinja::value::ValueKind::Bool {
            if v.is_true() { " " } else { "" }.to_owned()
        } else {
            let n = i64::try_from(v)
                .map_err(|_| invalid("tojson indent must be an integer, string, or none"))?;
            " ".repeat(usize::try_from(n.max(0)).map_err(|_| invalid("indent exceeds usize"))?)
        }),
    };
    let separators = match get(2, "separators")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => {
            let items: Vec<String> = serde_json::from_value(
                serde_json::to_value(v).map_err(|e| invalid(&e.to_string()))?,
            )
            .map_err(|_| invalid("tojson separators must be two strings"))?;
            if items.len() != 2 {
                return Err(invalid("tojson separators must be two strings"));
            }
            Some((items[0].clone(), items[1].clone()))
        }
    };
    let sort_keys = get(3, "sort_keys")?.map_or(false, |v| v.is_true());
    kwargs.assert_all_used()?;
    let (item_separator, key_separator) = separators.unwrap_or_else(|| {
        (
            if indent.is_some() { "," } else { ", " }.to_owned(),
            ": ".to_owned(),
        )
    });
    let value = serde_json::to_value(value).map_err(|e| invalid(&e.to_string()))?;
    fn string(value: &str, ascii: bool) -> String {
        let escaped = serde_json::to_string(value).expect("strings serialize to JSON");
        if !ascii {
            return escaped;
        }
        let mut out = String::new();
        for c in escaped.chars() {
            if c <= '\u{7e}' {
                out.push(c);
            } else {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    use std::fmt::Write;
                    write!(&mut out, "\\u{unit:04x}").unwrap();
                }
            }
        }
        out
    }
    fn render(
        value: &serde_json::Value,
        ascii: bool,
        indent: Option<&str>,
        item: &str,
        key: &str,
        sort: bool,
        depth: usize,
    ) -> String {
        use serde_json::Value as J;
        let (open, close, entries): (&str, &str, Vec<String>) = match value {
            J::Array(values) => (
                "[",
                "]",
                values
                    .iter()
                    .map(|v| render(v, ascii, indent, item, key, sort, depth + 1))
                    .collect(),
            ),
            J::Object(values) => {
                let mut keys = values.keys().collect::<Vec<_>>();
                if sort {
                    keys.sort();
                }
                (
                    "{",
                    "}",
                    keys.into_iter()
                        .map(|k| {
                            format!(
                                "{}{}{}",
                                string(k, ascii),
                                key,
                                render(&values[k], ascii, indent, item, key, sort, depth + 1)
                            )
                        })
                        .collect(),
                )
            }
            J::String(s) => return string(s, ascii),
            J::Number(n) if n.is_f64() => {
                // Python's repr uses scientific notation below 1e-4 or at
                // 1e16, and pads exponent magnitudes to at least two digits.
                let raw = n.to_string();
                let sign = if raw.starts_with('-') { "-" } else { "" };
                let unsigned = raw.trim_start_matches('-');
                let (mantissa, exponent) = unsigned
                    .split_once(['e', 'E'])
                    .map_or((unsigned, 0), |(m, e)| (m, e.parse::<i32>().unwrap()));
                let point = mantissa.find('.').unwrap_or(mantissa.len());
                let digits = mantissa.replace('.', "");
                if let Some(first) = digits.find(|c| c != '0') {
                    let exponent = exponent + point as i32 - first as i32 - 1;
                    if exponent < -4 || exponent >= 16 {
                        let digits = digits[first..].trim_end_matches('0');
                        let fraction = if digits.len() > 1 {
                            format!(".{}", &digits[1..])
                        } else {
                            String::new()
                        };
                        return format!(
                            "{sign}{}{fraction}e{}{:02}",
                            &digits[..1],
                            if exponent < 0 { '-' } else { '+' },
                            exponent.unsigned_abs()
                        );
                    }
                }
                return raw;
            }
            _ => return value.to_string(),
        };
        if entries.is_empty() {
            return format!("{open}{close}");
        }
        match indent {
            None => format!("{open}{}{close}", entries.join(item)),
            Some(unit) => {
                let pad = unit.repeat(depth + 1);
                format!(
                    "{open}\n{pad}{}\n{}{close}",
                    entries.join(&format!("{item}\n{pad}")),
                    unit.repeat(depth)
                )
            }
        }
    }
    Ok(render(
        &value,
        ascii,
        indent.as_deref(),
        &item_separator,
        &key_separator,
        sort_keys,
        0,
    ))
}

#[cfg(feature = "sentencepiece")]
use sentencepiece::SentencePieceProcessor;

/// Chat message for template rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    /// Create a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    /// Create an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }

    /// Create a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }
}

/// Transformers 5 `Qwen2Tokenizer` pre-tokenization pattern.
const QWEN2_PRETOKENIZE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Function payload attached to an assistant message in a tool-use turn.
///
/// Hugging Face provider templates expect `arguments` as an object even though
/// OpenAI carries the same value as a JSON string on the wire. The serving layer
/// validates and parses that string before constructing this representation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatToolCallFunction {
    pub name: String,
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

/// A previous assistant tool call rendered back into a provider chat template.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub function: ChatToolCallFunction,
}

/// Rich chat message used by network serving and multi-turn tool use.
///
/// The original [`ChatMessage`] remains the compact, source-compatible text
/// API. This type adds the fields consumed by modern Hugging Face templates:
/// nullable content, assistant `tool_calls`, tool response IDs, and optional
/// reasoning content.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatTemplateMessage {
    pub role: String,
    pub content: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatTemplateMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(serde_json::Value::String(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant_tool_calls(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ChatToolCall>,
    ) -> Self {
        Self {
            role: "assistant".into(),
            content: content.map(serde_json::Value::String),
            reasoning_content,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
        }
    }

    pub fn tool(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(serde_json::Value::String(content.into())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Configuration loaded from tokenizer_config.json.
#[derive(Debug, Deserialize, Default)]
struct TokenizerConfig {
    chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
}

/// Wrapper around HuggingFace tokenizer with chat template support.
pub struct Tokenizer {
    inner: HfTokenizer,
    config: TokenizerConfig,
    chat_template: Option<String>,
}

/// Emits stable byte-level segments and checks contextual decoder prefixes.
pub struct IncrementalDecoder<'a> {
    tokenizer: &'a Tokenizer,
    tokens: Vec<u32>,
    pending: Vec<u32>,
    emitted: String,
    skip_special_tokens: bool,
    byte_level: bool,
}

impl IncrementalDecoder<'_> {
    pub fn push(&mut self, token: u32) -> Result<String> {
        self.tokens.push(token);
        let text = if self.byte_level {
            self.pending.push(token);
            let decoded = self.tokenizer.decode_with_options(&self.pending, self.skip_special_tokens)?;
            if decoded.ends_with('\u{fffd}') {
                return Ok(String::new());
            }
            self.pending.clear();
            decoded
        } else {
            let decoded = self.tokenizer.decode_with_options(&self.tokens, self.skip_special_tokens)?;
            if decoded.ends_with('\u{fffd}') {
                return Ok(String::new());
            }
            decoded.strip_prefix(&self.emitted)
                .ok_or_else(|| Error::Other("tokenizer changed published text".into()))?
                .to_owned()
        };
        self.emitted.push_str(&text);
        Ok(text)
    }

    /// Verify the complete output once and return its unpublished suffix.
    pub fn finish(self) -> Result<String> {
        let decoded = self.tokenizer.decode_with_options(&self.tokens, self.skip_special_tokens)?;
        decoded.strip_prefix(&self.emitted).map(str::to_owned)
            .ok_or_else(|| Error::Other("tokenizer changed published text".into()))
    }
}

impl Tokenizer {
    /// Load tokenizer from tokenizer.json, optionally loading tokenizer_config.json
    /// from the same directory for chat template and special tokens.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let inner = HfTokenizer::from_file(path_ref)
            .map_err(|e| Error::Other(format!("tokenizer load: {e}")))?;

        // Try to load tokenizer_config.json from same directory
        let config_path = path_ref
            .parent()
            .map(|p| p.join("tokenizer_config.json"))
            .unwrap_or_else(|| path_ref.with_extension("config.json"));

        let config = if config_path.exists() {
            std::fs::read_to_string(&config_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            TokenizerConfig::default()
        };

        // Store chat template separately (we'll create env on demand).
        // Newer HF checkpoints ship the template as a standalone
        // chat_template.jinja next to tokenizer.json instead of a field in
        // tokenizer_config.json; accept both, preferring the config field.
        let chat_template = config.chat_template.clone().or_else(|| {
            path_ref
                .parent()
                .map(|parent| parent.join("chat_template.jinja"))
                .filter(|candidate| candidate.exists())
                .and_then(|candidate| std::fs::read_to_string(candidate).ok())
        });

        Ok(Self {
            inner,
            config,
            chat_template,
        })
    }

    /// Load packaged tokenizer assets without filesystem or network access.
    pub fn from_json_assets(tokenizer: &[u8], config: &[u8], template: Option<&str>) -> Result<Self> {
        let inner=HfTokenizer::from_bytes(tokenizer).map_err(|e| Error::Other(format!("tokenizer load: {e}")))?;
        let config:TokenizerConfig=serde_json::from_slice(config).map_err(|e| Error::Other(format!("tokenizer config: {e}")))?;
        let chat_template=config.chat_template.clone().or_else(|| template.map(str::to_owned));
        Ok(Self {inner,config,chat_template})
    }

    /// Build the byte-level BPE tokenizer that Transformers 5 `Qwen2Tokenizer`
    /// constructs from `vocab.json`, `merges.txt` and the added tokens of
    /// `tokenizer_config.json`, for Qwen checkpoints that ship no
    /// `tokenizer.json`: NFC, the Qwen2 split pattern, byte-level BPE.
    /// Added tokens keep their configured ids; a mismatch fails loading.
    pub fn from_qwen2_vocab<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .map_err(|e| Error::Other(format!("read {}: {e}", dir.join(name).display())))
        };
        let parse = |name: &str| -> Result<serde_json::Value> {
            serde_json::from_str(&read(name)?)
                .map_err(|e| Error::Other(format!("parse {}: {e}", dir.join(name).display())))
        };
        let raw = parse("tokenizer_config.json")?;
        if raw.get("tokenizer_class").and_then(|v| v.as_str()) != Some("Qwen2Tokenizer")
            || raw.get("add_prefix_space").and_then(|v| v.as_bool()) == Some(true)
        {
            return Err(Error::Other(
                "vocab.json/merges.txt loading supports Qwen2Tokenizer without add_prefix_space"
                    .into(),
            ));
        }
        let merges = read("merges.txt")?
            .lines()
            .filter(|line| !line.starts_with("#version"))
            .map(|line| match line.split(' ').collect::<Vec<_>>()[..] {
                [_, _] => Ok(serde_json::Value::from(line)),
                _ => Err(Error::Other(format!("malformed merge `{line}`"))),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut added = Vec::new();
        if let Some(map) = raw.get("added_tokens_decoder").and_then(|v| v.as_object()) {
            for (id, token) in map {
                let id: u32 = id.parse().map_err(|_| {
                    Error::Other(format!("added token id `{id}` is not an integer"))
                })?;
                let mut token = token.clone();
                token["id"] = id.into();
                added.push((id, token));
            }
        }
        added.sort_by_key(|(id, _)| *id);
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>(),
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN2_PRETOKENIZE},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                 "use_regex": false},
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
                        "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": "", "end_of_word_suffix": "",
                      "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": parse("vocab.json")?, "merges": merges},
        });
        let inner: HfTokenizer = json
            .to_string()
            .parse()
            .map_err(|e| Error::Other(format!("tokenizer build: {e}")))?;
        for (id, token) in &added {
            let content = token["content"].as_str().unwrap_or_default();
            if inner.token_to_id(content) != Some(*id) {
                return Err(Error::Other(format!(
                    "added token `{content}` did not receive its configured id {id}"
                )));
            }
        }
        let config: TokenizerConfig = serde_json::from_value(raw).unwrap_or_default();
        let template = dir.join("chat_template.jinja");
        let chat_template = config
            .chat_template
            .clone()
            .or_else(|| std::fs::read_to_string(template).ok());
        Ok(Self {
            inner,
            config,
            chat_template,
        })
    }

    /// Encode text to token IDs.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_special_tokens(text, false)
    }

    /// Encode text, optionally applying the tokenizer's post-processor.
    pub fn encode_with_special_tokens(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| Error::Other(format!("tokenizer encode: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Add ordinary model tokens and return the number newly inserted.
    pub fn add_tokens(&mut self, tokens: &[String]) -> usize {
        let tokens = tokens
            .iter()
            .cloned()
            .map(|token| AddedToken::from(token, false))
            .collect::<Vec<_>>();
        self.inner.add_tokens(&tokens)
    }

    /// Resolve one token to its vocabulary ID.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn incremental_decoder(&self, skip_special_tokens: bool) -> IncrementalDecoder<'_> {
        IncrementalDecoder {
            tokenizer: self,
            tokens: Vec::new(),
            pending: Vec::new(),
            emitted: String::new(),
            skip_special_tokens,
            byte_level: matches!(self.inner.get_decoder(), Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))),
        }
    }

    /// Decode token IDs to text.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.decode_with_options(tokens, true)
    }

    /// Decode with explicit special-token handling. Set `skip_special_tokens`
    /// to false when protocol markers such as tool-call XML are meaningful.
    pub fn decode_with_options(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(tokens, skip_special_tokens)
            .map_err(|e| Error::Other(format!("tokenizer decode: {e}")))
    }

    /// Get the vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Get the EOS token ID.
    /// First checks tokenizer_config.json, then falls back to vocabulary search.
    pub fn eos_token_id(&self) -> Option<u32> {
        // Prefer explicit ID from config
        if let Some(id) = self.config.eos_token_id {
            return Some(id);
        }

        // Try to find by token name from config
        if let Some(token) = &self.config.eos_token {
            if let Some(&id) = self.inner.get_vocab(true).get(token) {
                return Some(id);
            }
        }

        // Fallback: search vocabulary for common EOS tokens
        self.inner
            .get_vocab(true)
            .iter()
            .find(|(token, _)| {
                *token == "</s>" || *token == "<|eot_id|>" || *token == "<|end_of_text|>"
            })
            .map(|(_, &id)| id)
    }

    /// Get the BOS (beginning-of-sequence) token ID.
    /// First checks tokenizer_config.json, then falls back to vocabulary search.
    pub fn bos_token_id(&self) -> Option<u32> {
        // Prefer explicit ID from config
        if let Some(id) = self.config.bos_token_id {
            return Some(id);
        }

        // Try to find by token name from config
        if let Some(token) = &self.config.bos_token {
            if let Some(&id) = self.inner.get_vocab(true).get(token) {
                return Some(id);
            }
        }

        // Fallback: search vocabulary for common BOS tokens
        self.inner
            .get_vocab(true)
            .iter()
            .find(|(token, _)| *token == "<s>" || *token == "<|begin_of_text|>")
            .map(|(_, &id)| id)
    }

    /// Check if a chat template is available.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Apply chat template to messages, returning formatted prompt string.
    ///
    /// Requires tokenizer_config.json with `chat_template` field.
    /// Uses minijinja to render the Jinja2 template.
    pub fn apply_chat_template(&self, messages: &[ChatMessage]) -> Result<String> {
        let result = self.render_chat_template(messages, &serde_json::Map::new(), false)?;
        // Retain historic normalization for legacy callers. Explicit template
        // options use the exact rendered bytes instead.
        let mut normalized = String::new();
        let mut prev_was_newline = false;
        for c in result.trim().chars() {
            if c == '\n' {
                if !prev_was_newline {
                    normalized.push('\n');
                    prev_was_newline = true;
                }
            } else {
                normalized.push(c);
                prev_was_newline = false;
            }
        }

        // Ensure trailing newline (matching PyTorch behavior)
        if !normalized.ends_with('\n') {
            normalized.push('\n');
        }

        Ok(normalized)
    }

    /// Render the checkpoint template exactly, preserving all whitespace.
    /// Options such as `enable_thinking` and `tools` are application inputs;
    /// they cannot replace messages or reserved generation/template fields.
    pub fn apply_chat_template_with_options(
        &self,
        messages: &[ChatMessage],
        options: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        self.render_chat_template(messages, options, true)
    }

    /// Render rich multi-turn messages exactly as the checkpoint template sees
    /// them. This is the serving counterpart of
    /// [`Self::apply_chat_template_with_options`].
    pub fn apply_chat_template_messages_with_options(
        &self,
        messages: &[ChatTemplateMessage],
        options: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        self.render_chat_template(messages, options, true)
    }

    /// Render checked structured messages without flattening tool arguments.
    pub fn apply_rich_chat_template(
        &self,
        messages: &[serde_json::Value],
        options: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String> {
        self.render_chat_template(messages, options, true)
    }

    fn render_chat_template<T: Serialize + ?Sized>(
        &self,
        messages: &T,
        options: &serde_json::Map<String, serde_json::Value>,
        hf_whitespace: bool,
    ) -> Result<String> {
        let template_str = self.chat_template.as_ref()
            .ok_or_else(|| Error::Other("no chat template available (missing tokenizer_config.json with chat_template field)".to_string()))?;

        // Create environment and template on demand
        let mut env = Environment::new();
        if hf_whitespace {
            env.set_trim_blocks(true);
            env.set_lstrip_blocks(true);
            env.add_filter("tojson", hf_tojson);
            env.add_function(
                "raise_exception",
                |message: String| -> std::result::Result<String, minijinja::Error> {
                    Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        message,
                    ))
                },
            );
        }
        // HF chat templates are written for Jinja2 and freely use Python
        // methods (str.startswith etc.); enable minijinja's pycompat shims.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template("chat", template_str)
            .map_err(|e| Error::Other(format!("template error: {e}")))?;

        let tmpl = env
            .get_template("chat")
            .map_err(|e| Error::Other(format!("template error: {e}")))?;

        // Build template context
        let resolve = |configured: Option<&str>, spellings: &[&str]| -> String {
            if let Some(token) = configured {
                return token.to_owned();
            }
            let mut matches = spellings
                .iter()
                .copied()
                .filter(|token| self.inner.token_to_id(token).is_some());
            let Some(first) = matches.next() else {
                return String::new();
            };
            if matches.next().is_none() {
                return first.to_owned();
            }
            // Preserve legacy map-iteration selection for ambiguous spellings.
            self.inner
                .get_vocab(true)
                .iter()
                .find(|(token, _)| spellings.contains(&token.as_str()))
                .map(|(token, _)| token.clone())
                .unwrap_or_default()
        };
        let bos = resolve(
            self.config.bos_token.as_deref(),
            &["<s>", "<|begin_of_text|>"],
        );
        let eos = resolve(
            self.config.eos_token.as_deref(),
            &["</s>", "<|eot_id|>", "<|end_of_text|>"],
        );

        // Create context as serde Value (map)
        let mut context = serde_json::json!({
            "messages": messages,
            "bos_token": bos,
            "eos_token": eos,
            "add_generation_prompt": true,
        });

        for (key, value) in options {
            if [
                "messages",
                "bos_token",
                "eos_token",
                "add_generation_prompt",
            ]
            .contains(&key.as_str())
            {
                return Err(Error::Other(format!(
                    "reserved chat template option: {key}"
                )));
            }
            context[key] = value.clone();
        }

        let result = tmpl
            .render(context)
            .map_err(|e| Error::Other(format!("template render error: {e}")))?;

        Ok(result)
    }

    /// Encode messages using chat template.
    /// Convenience method that applies template and encodes the result.
    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        let prompt = self.apply_chat_template(messages)?;
        println!("Formatted prompt:\n{}", prompt);
        self.encode(&prompt)
    }
}

/// Native SentencePiece tokenizer for checkpoints that carry a `.model` file.
///
/// This adapter deliberately exposes only deterministic inference. Training and
/// subword sampling remain outside the ApxInf runtime.
#[cfg(feature = "sentencepiece")]
pub struct SentencePieceTokenizer {
    inner: SentencePieceProcessor,
}

#[cfg(feature = "sentencepiece")]
impl SentencePieceTokenizer {
    /// Load a native SentencePiece protobuf model.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let inner = SentencePieceProcessor::open(path_ref)
            .map_err(|error| Error::Other(format!("sentencepiece load: {error}")))?;
        Ok(Self { inner })
    }

    /// Encode text to IDs, optionally prefixing the model-declared BOS token.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let pieces = self
            .inner
            .encode(text)
            .map_err(|error| Error::Other(format!("sentencepiece encode: {error}")))?;
        let mut ids = Vec::with_capacity(pieces.len() + usize::from(add_bos));
        if add_bos {
            let bos = self.inner.bos_id().ok_or_else(|| {
                Error::Other("sentencepiece model does not declare a BOS token".to_string())
            })?;
            ids.push(bos);
        }
        ids.extend(pieces.into_iter().map(|piece| piece.id));
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tokenizers::models::wordlevel::WordLevel;

    fn render_json_filter(template: &str) -> String {
        let mut env = Environment::new();
        env.add_filter("tojson", hf_tojson);
        let data: serde_json::Value = serde_json::from_str(
            r#"{"z":"中文<&'😀","a":{"b":true,"a":null},"v":[1,2.0,0.00001,1e20]}"#,
        )
        .unwrap();
        env.render_str(template, serde_json::json!({"data":data}))
            .unwrap()
    }

    fn qwen2_dir(name: &str, config: serde_json::Value) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("apxinf-qwen2-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vocab = [
            "h", "i", "t", "e", "r", "Ġ", "hi", "Ġt", "Ġth", "er", "Ġther", "Ġthere", "!",
        ];
        let vocab: serde_json::Map<_, _> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), serde_json::Value::from(i)))
            .collect();
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::Value::from(vocab).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("merges.txt"),
            "#version: 0.2\nh i\nĠ t\nĠt h\ne r\nĠth er\nĠther e\n",
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
        dir
    }

    fn qwen2_config(first_added: u32) -> serde_json::Value {
        let token = |content: &str, special: bool| {
            serde_json::json!({"content": content, "lstrip": false, "rstrip": false,
                               "normalized": false, "single_word": false, "special": special})
        };
        serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "add_prefix_space": false,
            "eos_token": "<|im_end|>",
            "added_tokens_decoder": {
                first_added.to_string(): token("<|im_start|>", true),
                (first_added + 1).to_string(): token("<|im_end|>", true),
                (first_added + 2).to_string(): token("<think>", false),
            }
        })
    }

    #[test]
    fn qwen2_vocab_files_build_the_transformers_tokenizer() {
        let dir = qwen2_dir("ok", qwen2_config(13));
        let tokenizer = Tokenizer::from_qwen2_vocab(&dir).unwrap();
        // Special and ordinary added tokens split before BPE; byte-level maps
        // the space to Ġ and the merges join "Ġthere".
        assert_eq!(
            tokenizer
                .encode_with_special_tokens("<|im_start|>hi there!<think><|im_end|>", true)
                .unwrap(),
            [13, 6, 11, 12, 15, 14]
        );
        assert_eq!(tokenizer.token_to_id("<think>"), Some(15));
        assert_eq!(tokenizer.eos_token_id(), Some(14));
        assert_eq!(tokenizer.decode(&[6, 11]).unwrap(), "hi there");
        std::fs::remove_dir_all(dir).unwrap();

        // Added tokens must receive their configured ids.
        let dir = qwen2_dir("gap", qwen2_config(20));
        assert!(Tokenizer::from_qwen2_vocab(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
        let mut other = qwen2_config(13);
        other["tokenizer_class"] = "GPT2Tokenizer".into();
        let dir = qwen2_dir("class", other);
        assert!(Tokenizer::from_qwen2_vocab(&dir).is_err());
        std::fs::write(
            dir.join("tokenizer_config.json"),
            qwen2_config(13).to_string(),
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "h i x\n").unwrap();
        assert!(Tokenizer::from_qwen2_vocab(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hf_json_unicode_order_and_spacing_match_python_defaults() {
        assert_eq!(
            render_json_filter("{{ data | tojson }}"),
            r#"{"z": "中文<&'😀", "a": {"b": true, "a": null}, "v": [1, 2.0, 1e-05, 1e+20]}"#
        );
        assert_eq!(
            render_json_filter("{{ data.z | tojson(ensure_ascii=True) }}"),
            r#""\u4e2d\u6587<&'\ud83d\ude00""#
        );
        assert_eq!(
            render_json_filter("{{ data.a | tojson(False, None, [',', ':'], True) }}"),
            r#"{"a":null,"b":true}"#
        );
        assert_eq!(
            render_json_filter("{{ data.a | tojson(indent=2, sort_keys=True) }}"),
            "{\n  \"a\": null,\n  \"b\": true\n}"
        );
        assert_eq!(
            render_json_filter("{{ data.a | tojson(indent='\t', separators=[',', ':']) }}"),
            "{\n\t\"b\":true,\n\t\"a\":null\n}"
        );
        assert_eq!(
            render_json_filter("{{ data.a | tojson(indent=-1) }}"),
            "{\n\"b\": true,\n\"a\": null\n}"
        );
    }

    #[test]
    fn hf_json_rejects_unknown_or_duplicate_options() {
        let mut env = Environment::new();
        env.add_filter("tojson", hf_tojson);
        for source in [
            "{{ {}|tojson(unsupported=True) }}",
            "{{ {}|tojson(True, ensure_ascii=False) }}",
            "{{ {}|tojson(separators=[':']) }}",
        ] {
            assert!(env.render_str(source, ()).is_err());
        }
    }

    #[test]
    fn hf_helpers_are_only_registered_for_explicit_template_options() {
        let mut tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: Some("{{ 'a<&' | tojson }}".into()),
        };
        // Compare the legacy path to the unmodified upstream environment,
        // including builds that enable MiniJinja's optional builtin tojson.
        let source = tokenizer.chat_template.as_ref().unwrap();
        let upstream = Environment::new().render_str(source, ());
        let legacy = tokenizer.apply_chat_template(&[]);
        match upstream {
            Ok(bytes) => assert_eq!(legacy.unwrap(), format!("{bytes}\n")),
            Err(_) => assert!(legacy.is_err()),
        }
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&[], &serde_json::Map::new())
                .unwrap(),
            r#""a<&""#,
        );
        tokenizer.chat_template = Some("{{ raise_exception is defined }}".into());
        assert_eq!(tokenizer.apply_chat_template(&[]).unwrap(), "False\n");
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&[], &serde_json::Map::new())
                .unwrap(),
            "True",
        );
    }

    #[test]
    fn explicit_template_uses_hf_block_whitespace_without_changing_legacy() {
        let tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: Some("before\n   {% if true %}\nafter\n   {% endif %}\nend".into()),
        };
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&[], &serde_json::Map::new())
                .unwrap(),
            "before\nafter\nend"
        );
        assert_eq!(
            tokenizer.apply_chat_template(&[]).unwrap(),
            "before\n   \nafter\n   \nend\n"
        );
    }

    #[test]
    fn explicit_template_options_preserve_exact_prompt_bytes() {
        let tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: Some("{{ messages[0].content }}\n\n{% if enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}".into()),
        };
        let messages = [ChatMessage::user("hello")];
        let mut options = serde_json::Map::new();
        options.insert("enable_thinking".into(), false.into());
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&messages, &options)
                .unwrap(),
            "hello\n\n<think>\n\n</think>\n\n"
        );
        assert_eq!(tokenizer.apply_chat_template(&messages).unwrap(), "hello\n");
        options.insert("messages".into(), serde_json::json!([]));
        assert!(tokenizer
            .apply_chat_template_with_options(&messages, &options)
            .is_err());
    }

    fn special_token_template(tokens: &[&str]) -> Tokenizer {
        let vocab = tokens
            .iter()
            .copied()
            .chain(std::iter::once("[UNK]"))
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_owned())
            .build()
            .unwrap();
        Tokenizer {
            inner: HfTokenizer::new(model),
            config: TokenizerConfig::default(),
            chat_template: Some("{{ bos_token }}|{{ eos_token }}".to_owned()),
        }
    }

    #[test]
    fn incremental_decoder_preserves_semantic_tokens_and_complete_text() {
        let mut tokenizer = special_token_template(&["hello", "world", "<function>", "</function>"]);
        tokenizer.inner.add_special_tokens(&[AddedToken::from("<function>", true), AddedToken::from("</function>", true)]);
        let ids = [0, 2, 1, 3];
        let expected = tokenizer.decode_with_options(&ids, false).unwrap();
        let mut decoder = tokenizer.incremental_decoder(false);
        let mut actual = String::new();
        for id in ids { actual.push_str(&decoder.push(id).unwrap()); }
        actual.push_str(&decoder.finish().unwrap());
        assert_eq!(actual, expected);
        assert!(actual.contains("<function>"));
    }

    #[test]
    fn incremental_decoder_keeps_partial_utf8_until_it_is_complete() {
        let mut tokenizer = special_token_template(&["<0xE4>", "<0xB8>", "<0xAD>", "<function>"]);
        tokenizer.inner.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::new()));
        let mut decoder = tokenizer.incremental_decoder(false);
        assert_eq!(decoder.push(0).unwrap(), "");
        assert_eq!(decoder.push(1).unwrap(), "");
        assert_eq!(decoder.push(2).unwrap(), "中");
        assert_eq!(decoder.finish().unwrap(), "");
        let mut decoder = tokenizer.incremental_decoder(false);
        assert_eq!(decoder.push(0).unwrap(), "");
        assert_eq!(decoder.finish().unwrap(), "�");
    }

    #[test]
    fn incremental_byte_level_matches_full_decode_over_long_sequences() {
        let mut tokenizer = special_token_template(&["A", "Ġcache", "Ġstores", "Ġdata", ".", "<function>", "</function>"]);
        tokenizer.inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let ids = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 6].repeat(20);
        let mut decoder = tokenizer.incremental_decoder(false);
        let mut actual = String::new();
        for (index, &id) in ids.iter().enumerate() {
            actual.push_str(&decoder.push(id).unwrap());
            assert_eq!(actual, tokenizer.decode_with_options(&ids[..=index], false).unwrap());
        }
        actual.push_str(&decoder.finish().unwrap());
        assert_eq!(actual, tokenizer.decode_with_options(&ids, false).unwrap());
        assert!(actual.contains("<function>"));
    }

    #[test]
    fn incremental_byte_level_preserves_split_utf8_and_literal_replacement() {
        let mut tokenizer = special_token_template(&["ä", "¸", "Ń", "<function>", "ï", "¿", "½"]);
        tokenizer.inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let mut decoder = tokenizer.incremental_decoder(false);
        assert_eq!(decoder.push(0).unwrap(), "");
        assert_eq!(decoder.push(1).unwrap(), "");
        assert_eq!(decoder.push(2).unwrap(), "中");
        assert_eq!(decoder.push(3).unwrap(), "<function>");
        assert_eq!(decoder.push(4).unwrap(), "");
        assert_eq!(decoder.push(5).unwrap(), "");
        assert_eq!(decoder.push(6).unwrap(), "");
        assert_eq!(decoder.finish().unwrap(), "�");
        assert_eq!(tokenizer.decode_with_options(&[0, 1, 2, 3, 4, 5, 6], false).unwrap(), "中<function>�");
    }

    fn legacy_fallback_prompt(tokenizer: &Tokenizer) -> String {
        let snapshot = || {
            tokenizer
                .inner
                .get_vocab(true)
                .iter()
                .map(|(token, id)| (token.clone(), *id))
                .collect::<Vec<_>>()
        };
        let order = snapshot();
        for _ in 0..3 {
            assert_eq!(
                snapshot(),
                order,
                "legacy oracle requires stable snapshot traversal on this unchanged fixture"
            );
        }
        let bos = tokenizer
            .inner
            .get_vocab(true)
            .iter()
            .find(|(t, _)| *t == "<s>" || *t == "<|begin_of_text|>")
            .map(|(t, _)| t.clone())
            .unwrap_or_default();
        let eos = tokenizer
            .inner
            .get_vocab(true)
            .iter()
            .find(|(t, _)| *t == "</s>" || *t == "<|eot_id|>" || *t == "<|end_of_text|>")
            .map(|(t, _)| t.clone())
            .unwrap_or_default();
        format!("{bos}|{eos}")
    }

    #[test]
    fn template_special_tokens_preserve_configured_strings() {
        for tokens in [
            &[][..],
            &["<s>", "</s>"][..],
            &[
                "<s>",
                "<|begin_of_text|>",
                "</s>",
                "<|eot_id|>",
                "<|end_of_text|>",
            ][..],
        ] {
            let mut tokenizer = special_token_template(tokens);
            tokenizer.config.bos_token = Some("configured-bos".to_owned());
            tokenizer.config.eos_token = Some("configured-eos".to_owned());
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                "configured-bos|configured-eos"
            );
            tokenizer.config.bos_token = Some(String::new());
            tokenizer.config.eos_token = Some(String::new());
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                "|"
            );
        }
    }

    #[test]
    fn template_special_tokens_return_empty_without_candidates() {
        let tokenizer = special_token_template(&[]);
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&[], &serde_json::Map::new())
                .unwrap(),
            "|"
        );
    }

    #[test]
    fn template_special_tokens_resolve_each_sole_spelling_at_id_zero() {
        for spelling in ["<s>", "<|begin_of_text|>"] {
            let mut tokenizer = special_token_template(&[spelling]);
            tokenizer.config.eos_token = Some("configured-eos".to_owned());
            assert_eq!(tokenizer.token_to_id(spelling), Some(0));
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                format!("{spelling}|configured-eos")
            );
        }
        for spelling in ["</s>", "<|eot_id|>", "<|end_of_text|>"] {
            let mut tokenizer = special_token_template(&[spelling]);
            tokenizer.config.bos_token = Some("configured-bos".to_owned());
            assert_eq!(tokenizer.token_to_id(spelling), Some(0));
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                format!("configured-bos|{spelling}")
            );
        }
    }

    #[test]
    fn template_special_tokens_keep_legacy_selection_for_ambiguous_vocabularies() {
        for tokens in [
            &["<s>", "<|begin_of_text|>"][..],
            &["</s>", "<|eot_id|>"][..],
            &["</s>", "<|end_of_text|>"][..],
            &["<|eot_id|>", "<|end_of_text|>"][..],
            &["</s>", "<|eot_id|>", "<|end_of_text|>"][..],
            &[
                "<s>",
                "<|begin_of_text|>",
                "</s>",
                "<|eot_id|>",
                "<|end_of_text|>",
            ][..],
        ] {
            let tokenizer = special_token_template(tokens);
            let expected = legacy_fallback_prompt(&tokenizer);
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                expected,
                "{tokens:?}"
            );
        }
    }

    #[test]
    fn template_special_tokens_follow_added_token_mutations() {
        for (first, second, unique_prompt) in [
            ("<s>", "<|begin_of_text|>", "<s>|"),
            ("<|begin_of_text|>", "<s>", "<|begin_of_text|>|"),
            ("</s>", "<|eot_id|>", "|</s>"),
            ("<|eot_id|>", "<|end_of_text|>", "|<|eot_id|>"),
            ("<|end_of_text|>", "</s>", "|<|end_of_text|>"),
        ] {
            let mut tokenizer = special_token_template(&[]);
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                "|"
            );
            assert_eq!(tokenizer.add_tokens(&[first.to_owned()]), 1);
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                unique_prompt
            );
            assert_eq!(tokenizer.add_tokens(&[second.to_owned()]), 1);
            let expected = legacy_fallback_prompt(&tokenizer);
            assert_eq!(
                tokenizer
                    .apply_chat_template_with_options(&[], &serde_json::Map::new())
                    .unwrap(),
                expected,
                "{first}, {second}"
            );
        }
    }

    #[test]
    fn template_special_tokens_allow_base_and_added_overlap() {
        for spelling in [
            "<s>",
            "<|begin_of_text|>",
            "</s>",
            "<|eot_id|>",
            "<|end_of_text|>",
        ] {
            let mut tokenizer = special_token_template(&[spelling]);
            tokenizer.chat_template = Some("{{ bos_token }}{{ eos_token }}".to_owned());
            assert_eq!(tokenizer.add_tokens(&[spelling.to_owned()]), 1);
            let prompt = tokenizer
                .apply_chat_template_with_options(&[], &serde_json::Map::new())
                .unwrap();
            assert_eq!(prompt, spelling);
            assert_eq!(tokenizer.token_to_id(&prompt), Some(0));
            assert_eq!(tokenizer.encode(&prompt).unwrap(), [0]);
        }
    }

    #[test]
    fn template_special_tokens_preserve_legacy_whitespace() {
        let mut tokenizer = special_token_template(&["<s>", "</s>"]);
        tokenizer.chat_template = Some(
            " \n{{ bos_token }}\n\n{{ messages[0].content }}\n\n{{ eos_token }}\n\n ".to_owned(),
        );
        let messages = [ChatMessage::user("hello")];
        assert_eq!(
            tokenizer
                .apply_chat_template_with_options(&messages, &serde_json::Map::new())
                .unwrap(),
            " \n<s>\n\nhello\n\n</s>\n\n "
        );
        assert_eq!(
            tokenizer.apply_chat_template(&messages).unwrap(),
            "<s>\nhello\n</s>\n"
        );
    }

    #[test]
    fn rich_messages_render_tool_calls_and_tool_responses() {
        let tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: Some(
                "{{ messages[0].role }}|{{ messages[0].tool_calls[0].function.name }}|{{ messages[0].tool_calls[0].function.arguments.city }}|{{ messages[1].role }}|{{ messages[1].tool_call_id }}|{{ messages[1].content }}"
                    .into(),
            ),
        };
        let messages = [
            ChatTemplateMessage::assistant_tool_calls(
                None,
                Some("checking weather".into()),
                vec![ChatToolCall {
                    id: Some("call-1".into()),
                    kind: Some("function".into()),
                    function: ChatToolCallFunction {
                        name: "weather.get".into(),
                        arguments: serde_json::Map::from_iter([(
                            "city".into(),
                            serde_json::Value::String("上海".into()),
                        )]),
                    },
                }],
            ),
            ChatTemplateMessage::tool(r#"{"temperature":21}"#, "call-1"),
        ];
        assert_eq!(
            tokenizer
                .apply_chat_template_messages_with_options(&messages, &serde_json::Map::new())
                .unwrap(),
            r#"assistant|weather.get|上海|tool|call-1|{"temperature":21}"#
        );
    }

    #[test]
    fn test_chat_message_constructors() {
        let user = ChatMessage::user("Hello");
        assert_eq!(user.role, "user");
        assert_eq!(user.content, "Hello");

        let assistant = ChatMessage::assistant("Hi there");
        assert_eq!(assistant.role, "assistant");

        let system = ChatMessage::system("You are helpful");
        assert_eq!(system.role, "system");
    }

    #[test]
    fn rich_template_preserves_argument_objects_and_tool_result_identity() {
        let tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: Some("{{ messages[0].tool_calls[0].function.arguments.path }}|{{ messages[1].role }}|{{ messages[1].tool_call_id }}|{{ messages[1].content }}".into()),
        };
        let messages = vec![
            serde_json::json!({"role":"assistant","content":"","tool_calls":[{"id":"call1","type":"function","function":{"name":"Read","arguments":{"path":"brief.txt"}}}]}),
            serde_json::json!({"role":"tool","content":"Draw a bicycle.","tool_call_id":"call1"}),
        ];
        assert_eq!(
            tokenizer
                .apply_rich_chat_template(&messages, &serde_json::Map::new())
                .unwrap(),
            "brief.txt|tool|call1|Draw a bicycle."
        );
    }

    #[test]
    fn added_tokens_are_encoded_and_resolved() {
        let vocab = HashMap::from([("[UNK]".to_string(), 0), ("<|image_pad|>".to_string(), 1)]);
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer {
            inner: HfTokenizer::new(model),
            config: TokenizerConfig::default(),
            chat_template: None,
        };

        assert_eq!(
            tokenizer.add_tokens(&["<|propri|>".to_string(), "<|action|>".to_string()]),
            2
        );
        assert_eq!(tokenizer.token_to_id("<|image_pad|>"), Some(1));
        assert_eq!(tokenizer.token_to_id("<|propri|>"), Some(2));
        assert_eq!(tokenizer.token_to_id("<|action|>"), Some(3));
        assert_eq!(tokenizer.encode("<|action|>").unwrap(), vec![3]);
    }

    #[test]
    fn explicit_decode_keeps_tool_protocol_special_tokens() {
        let mut tokenizer = Tokenizer {
            inner: HfTokenizer::new(WordLevel::default()),
            config: TokenizerConfig::default(),
            chat_template: None,
        };
        tokenizer
            .inner
            .add_special_tokens(&[AddedToken::from("<function>", true)]);
        let id = tokenizer.token_to_id("<function>").unwrap();
        assert_eq!(tokenizer.decode(&[id]).unwrap(), "");
        assert_eq!(tokenizer.decode_with_options(&[id], true).unwrap(), "");
        assert_eq!(
            tokenizer.decode_with_options(&[id], false).unwrap(),
            "<function>"
        );
    }
}
