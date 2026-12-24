use std::path::PathBuf;

use pyo3::prelude::*;

use apxinf_tokenizer::{SentencePieceTokenizer as NativeSentencePiece, Tokenizer as NativeHf};

use crate::runtime_err;

/// Hugging Face `tokenizer.json` runtime backed by the Rust `tokenizers` crate.
#[pyclass(name = "HfTokenizer", unsendable)]
pub struct HfTokenizer {
    inner: NativeHf,
}

#[pymethods]
impl HfTokenizer {
    #[staticmethod]
    fn from_file(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: NativeHf::from_file(path).map_err(runtime_err)?,
        })
    }

    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        self.inner.encode(text).map_err(runtime_err)
    }

    #[pyo3(name = "encode_with_special_tokens", signature = (text, add_special_tokens))]
    fn encode_with_special_tokens(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> PyResult<Vec<u32>> {
        self.inner
            .encode_with_special_tokens(text, add_special_tokens)
            .map_err(runtime_err)
    }

    fn decode(&self, token_ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode(&token_ids).map_err(runtime_err)
    }

    fn add_tokens(&mut self, tokens: Vec<String>) -> usize {
        self.inner.add_tokens(&tokens)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

/// Native SentencePiece `.model` runtime used by PI0.5 processors.
#[pyclass(name = "SentencePieceTokenizer", unsendable)]
pub struct PySentencePieceTokenizer {
    inner: NativeSentencePiece,
}

#[pymethods]
impl PySentencePieceTokenizer {
    #[staticmethod]
    fn from_file(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: NativeSentencePiece::from_file(path).map_err(runtime_err)?,
        })
    }

    #[pyo3(signature = (text, add_bos=false))]
    fn encode(&self, text: &str, add_bos: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_bos).map_err(runtime_err)
    }
}
