use std::path::PathBuf;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use apxinf_core::Device;
use apxinf_model::{
    AutoModel, DecisionInput, DecisionOutput, DecisionSchema, LoadOptions, LoadedModel,
    SchemaDecisionAnswer,
};

use crate::{parse_device, runtime_err};

fn decision_output_to_python<'py>(
    py: Python<'py>,
    answer: &DecisionOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let scores = PyList::empty_bound(py);
    for score in &answer.scores {
        let score_dict = PyDict::new_bound(py);
        score_dict.set_item("code", &score.code)?;
        score_dict.set_item("token_id", score.token_id)?;
        score_dict.set_item("probability", score.probability)?;
        scores.append(score_dict)?;
    }
    let result = PyDict::new_bound(py);
    result.set_item("selected_index", answer.selected_index)?;
    result.set_item("scores", scores)?;
    Ok(result)
}

fn schema_answer_to_python<'py>(
    py: Python<'py>,
    answer: &SchemaDecisionAnswer,
) -> PyResult<Bound<'py, PyDict>> {
    let scores = PyList::empty_bound(py);
    for score in &answer.scores {
        let score_dict = PyDict::new_bound(py);
        score_dict.set_item("code", &score.code)?;
        score_dict.set_item("token_id", py.None())?;
        score_dict.set_item("probability", score.probability)?;
        scores.append(score_dict)?;
    }
    let result = PyDict::new_bound(py);
    result.set_item("question_id", &answer.question_id)?;
    result.set_item("selected_index", answer.selected_index)?;
    result.set_item("scores", scores)?;
    Ok(result)
}

/// Decision model runner (d3-mini, Clef, etc.). Loads via `AutoModel` and exposes
/// encoded-prompt and schema requests through the same model handle.
#[pyclass(unsendable)]
pub struct DecisionRunner {
    model: LoadedModel,
    device: Device,
    model_path: PathBuf,
}

#[pymethods]
impl DecisionRunner {
    /// Load a decision model checkpoint.
    ///
    /// * `model_path` — checkpoint directory detected by `AutoModel`.
    /// * `device` — defaults to `cuda:0`; Clef requires `metal:N` and `mlx` support.
    /// * `autotune` — tune missing GEMM recipes from the first request.
    /// * `tuning_dir` — directory to persist tuning recipes.
    #[staticmethod]
    #[pyo3(signature = (model_path, device="cuda:0", autotune=false, tuning_dir=None))]
    fn load(
        model_path: PathBuf,
        device: &str,
        autotune: bool,
        tuning_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let device = parse_device(device)?;
        let options = LoadOptions {
            autotune,
            tuning_path: tuning_dir,
            ..LoadOptions::default()
        };
        let model = AutoModel::load_model(device, &model_path, &options).map_err(runtime_err)?;
        // Verify this is actually a decision model.
        model.decision_capabilities().map_err(|_| {
            PyValueError::new_err(format!(
                "apxinf_py.DecisionRunner.load: {:?} is not a decision model",
                model_path
            ))
        })?;
        Ok(Self {
            model,
            device,
            model_path,
        })
    }

    /// Run a text decision and return scored codes.
    ///
    /// * `token_ids` — 1-D uint32 numpy array of tokenized prompt.
    /// * `candidate_count` — number of leading codes to score.
    ///
    /// Returns a dict with:
    /// * `selected_index` — index of the highest-probability code.
    /// * `scores` — list of `{"code": str, "token_id": int, "probability": float}`.
    fn decide(
        &mut self,
        token_ids: PyReadonlyArray1<'_, u32>,
        candidate_count: usize,
    ) -> PyResult<PyObject> {
        let ids = token_ids.as_slice().map_err(|_| {
            PyValueError::new_err(
                "apxinf_py.DecisionRunner.decide: token_ids must be a 1-D uint32 contiguous array",
            )
        })?;
        let output = self
            .model
            .decide(DecisionInput::text(ids, candidate_count))
            .map_err(runtime_err)?;
        Python::with_gil(|py| Ok(decision_output_to_python(py, &output)?.into()))
    }

    fn decide_schema(&mut self, request_json: &str) -> PyResult<PyObject> {
        let schema = DecisionSchema::from_json(request_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let output = self.model.decide_schema(&schema).map_err(runtime_err)?;
        Python::with_gil(|py| {
            let answers = PyList::empty_bound(py);
            for answer in &output.answers {
                answers.append(schema_answer_to_python(py, answer)?)?;
            }
            let result = PyDict::new_bound(py);
            result.set_item("answers", answers)?;
            Ok(result.into())
        })
    }

    /// Available code names in the package code table.
    #[getter]
    fn codes(&self) -> PyResult<Vec<String>> {
        self.model
            .decision_code_names()
            .map(|names| names.to_vec())
            .map_err(runtime_err)
    }

    /// Total number of codes in the package.
    #[getter]
    fn num_codes(&self) -> PyResult<usize> {
        self.model
            .decision_code_names()
            .map(|names| names.len())
            .map_err(runtime_err)
    }

    #[getter]
    fn device(&self) -> String {
        self.device.to_string()
    }

    #[getter]
    fn model_path(&self) -> String {
        self.model_path.display().to_string()
    }

    fn __repr__(&self) -> String {
        let num = self
            .model
            .decision_code_names()
            .map(|names| names.len())
            .unwrap_or(0);
        format!(
            "DecisionRunner(device={}, codes={num}, path={:?})",
            self.device(),
            self.model_path
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::IntoPyArray;
    use pyo3::exceptions::PyRuntimeError;
    use apxinf_model::{
        CodeDecisionRuntime, DecisionModel, DecisionOutput, DecisionSchema, DecisionScore,
        LlmCapabilities, SchemaDecisionAnswer, SchemaDecisionOutput, SchemaDecisionRuntime,
        SchemaDecisionScore,
    };

        const REQUEST: &str = include_str!("../../../verification/fixtures/decision/schema.json");

        struct StubCodeRuntime {
            output: Option<apxinf_core::Result<DecisionOutput>>,
        }

        impl CodeDecisionRuntime for StubCodeRuntime {
            fn capabilities(&self) -> LlmCapabilities {
                LlmCapabilities::TEXT_ONLY
            }

            fn decide(&mut self, input: DecisionInput<'_>) -> apxinf_core::Result<DecisionOutput> {
                assert_eq!(input.token_ids, [17, 42]);
                assert!(input.image.is_none());
                assert_eq!(input.candidate_count, 2);
                self.output.take().expect("unexpected inference call")
            }

            fn code_names(&self) -> &[String] {
                &[]
            }

            fn token_ids(&self) -> &[u32] {
                &[]
            }
        }

        struct StubSchemaRuntime {
            schema: DecisionSchema,
            output: Option<apxinf_core::Result<SchemaDecisionOutput>>,
        }

        impl SchemaDecisionRuntime for StubSchemaRuntime {
            fn capabilities(&self) -> LlmCapabilities {
                LlmCapabilities::TEXT_ONLY
            }

            fn decide_schema(
                &mut self,
                schema: &DecisionSchema,
            ) -> apxinf_core::Result<SchemaDecisionOutput> {
                assert_eq!(*schema, self.schema);
                assert_eq!(
                    schema
                        .questions
                        .iter()
                        .map(|question| question.id.as_str())
                        .collect::<Vec<_>>(),
                    ["zeta", "alpha"]
                );
                self.output.take().expect("unexpected schema call")
            }
        }

        fn schema_runner(output: apxinf_core::Result<SchemaDecisionOutput>) -> DecisionRunner {
            DecisionRunner {
                model: LoadedModel::Decision(DecisionModel::Schema(Box::new(StubSchemaRuntime {
                    schema: DecisionSchema::from_json(REQUEST).unwrap(),
                    output: Some(output),
                }))),
                device: Device::Cpu,
                model_path: PathBuf::from("/unused-checkpoint"),
            }
        }

        fn code_runner(output: apxinf_core::Result<DecisionOutput>) -> DecisionRunner {
            DecisionRunner {
                model: LoadedModel::Decision(DecisionModel::Code(Box::new(StubCodeRuntime {
                    output: Some(output),
                }))),
                device: Device::Cpu,
                model_path: PathBuf::from("/unused-checkpoint"),
            }
        }

        fn schema_output() -> SchemaDecisionOutput {
            SchemaDecisionOutput {
                answers: vec![
                    SchemaDecisionAnswer {
                        question_id: "zeta".into(),
                        selected_index: 1,
                        scores: vec![
                            SchemaDecisionScore {
                                code: "go".into(),
                                probability: 0.25,
                            },
                            SchemaDecisionScore {
                                code: "stay".into(),
                                probability: 0.75,
                            },
                        ],
                    },
                    SchemaDecisionAnswer {
                        question_id: "alpha".into(),
                        selected_index: 1,
                        scores: vec![
                            SchemaDecisionScore {
                                code: "low".into(),
                                probability: 0.125,
                            },
                            SchemaDecisionScore {
                                code: "medium".into(),
                                probability: 0.5,
                            },
                            SchemaDecisionScore {
                                code: "high".into(),
                                probability: 0.375,
                            },
                        ],
                    },
                ],
            }
        }

        #[test]
        fn schema_dispatch_preserves_question_order_and_scores() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let runner = Py::new(py, schema_runner(Ok(schema_output()))).unwrap();
                let kwargs = PyDict::new_bound(py);
                kwargs.set_item("request_json", REQUEST).unwrap();
                let result = runner
                    .bind(py)
                    .call_method("decide_schema", (), Some(&kwargs))
                    .unwrap();
                let locals = PyDict::new_bound(py);
                locals.set_item("result", result).unwrap();
                py.run_bound(
                    "assert result == {'answers': [\n\
                        {'question_id': 'zeta', 'selected_index': 1, 'scores': [\n\
                            {'code': 'go', 'token_id': None, 'probability': 0.25},\n\
                            {'code': 'stay', 'token_id': None, 'probability': 0.75}]},\n\
                        {'question_id': 'alpha', 'selected_index': 1, 'scores': [\n\
                            {'code': 'low', 'token_id': None, 'probability': 0.125},\n\
                            {'code': 'medium', 'token_id': None, 'probability': 0.5},\n\
                            {'code': 'high', 'token_id': None, 'probability': 0.375}]}]}",
                    None,
                    Some(&locals),
                )
                .unwrap();
            });
        }

        #[test]
        fn encoded_decision_keeps_existing_output() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let output = DecisionOutput {
                    selected_index: 1,
                    scores: vec![
                        DecisionScore {
                            code: "A".into(),
                            token_id: 101,
                            probability: 0.25,
                        },
                        DecisionScore {
                            code: "B".into(),
                            token_id: 102,
                            probability: 0.75,
                        },
                    ],
                };
                let runner = Py::new(py, code_runner(Ok(output))).unwrap();
                let token_ids = vec![17u32, 42].into_pyarray_bound(py);
                let result = runner
                    .bind(py)
                    .call_method1("decide", (token_ids, 2))
                    .unwrap();
                let locals = PyDict::new_bound(py);
                locals.set_item("result", result).unwrap();
                py.run_bound(
                    "assert result == {'selected_index': 1, 'scores': [\n\
                        {'code': 'A', 'token_id': 101, 'probability': 0.25},\n\
                        {'code': 'B', 'token_id': 102, 'probability': 0.75}]}",
                    None,
                    Some(&locals),
                )
                .unwrap();
            });
        }

        #[test]
        fn decision_protocol_rejects_the_wrong_python_method() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let schema = Py::new(py, schema_runner(Ok(schema_output()))).unwrap();
                let token_ids = vec![17u32, 42].into_pyarray_bound(py);
                let error = schema
                    .bind(py)
                    .call_method1("decide", (token_ids, 2))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("decision model takes schema requests, not encoded prompts"),
                    "{error}"
                );

                let code = Py::new(
                    py,
                    code_runner(Err(apxinf_core::Error::Other(
                        "unexpected code inference".into(),
                    ))),
                )
                .unwrap();
                let error = code
                    .bind(py)
                    .call_method1("decide_schema", (REQUEST,))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("decision model takes encoded prompts, not schema requests"),
                    "{error}"
                );
            });
        }

        #[test]
        fn schema_errors_reach_python() {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(|py| {
                let runner = Py::new(
                    py,
                    schema_runner(Err(apxinf_core::Error::Other(
                        "schema rejected by runtime".into(),
                    ))),
                )
                .unwrap();
                for invalid in [
                    "not JSON",
                    r#"{"state": {}, "questions": {}}"#,
                    r#"{"state": {}, "questions": {"q": {"type": "choice"}, "q": {"type": "score"}}}"#,
                    r#"{"state": {}, "questions": {"q": {"type": "choice", "unknown": true}}}"#,
                ] {
                    let error = runner
                        .bind(py)
                        .call_method1("decide_schema", (invalid,))
                        .unwrap_err();
                    assert!(error.is_instance_of::<PyValueError>(py), "{error}");
                    assert!(error.to_string().contains("decision request:"), "{error}");
                }
                let error = runner
                    .bind(py)
                    .call_method1("decide_schema", (REQUEST,))
                    .unwrap_err();
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                assert!(
                    error.to_string().contains("schema rejected by runtime"),
                    "{error}"
                );
            });
        }
}
