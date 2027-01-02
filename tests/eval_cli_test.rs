use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = CLI_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "crushml-eval-cli-{label}-{}-{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn crushml_bin() -> &'static str {
    env!("CARGO_BIN_EXE_crushml")
}

#[test]
fn eval_rejects_two_output_formats() {
    let out = Command::new(crushml_bin())
        .args([
            "eval",
            "model",
            "--corpus",
            "c",
            "--queries",
            "q",
            "--json",
            "--markdown",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(error.contains("--json") && error.contains("--markdown"));
}

#[cfg(not(feature = "eval"))]
#[test]
fn eval_subcommand_exits_nonzero_with_actionable_message_without_feature() {
    let dir = temp_dir("no-feature");
    let corpus = dir.join("corpus.txt");
    let queries = dir.join("queries.txt");
    std::fs::write(
        &corpus,
        "alpha
beta
",
    )
    .unwrap();
    std::fs::write(
        &queries, "alpha
",
    )
    .unwrap();

    let out = Command::new(crushml_bin())
        .args([
            "eval",
            dir.to_str().unwrap(),
            "--corpus",
            corpus.to_str().unwrap(),
            "--queries",
            queries.to_str().unwrap(),
        ])
        .output()
        .expect("run crushml eval");

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--features eval"),
        "expected actionable --features eval message, got: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "eval")]
mod eval_feature_tests {
    use super::*;
    use crushml::eval::{
        cosine_similarity_f32, BertEmbeddingModel, EvalConfig, EvalVariant, PoolingStrategy,
        RetrievalEvalReport, EVALUATION_MODE,
    };
    use crushml::safetensors::{write_safetensors, TensorData};
    use std::collections::{BTreeMap, HashSet};
    use std::path::Path;

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
            (bits * 2.0 - 1.0) * 1.2
        }
    }

    fn build_synthetic_bert_tensors(inject_outlier_damage: bool) -> Vec<TensorData> {
        let vocab = 24usize;
        let hidden = 16usize;
        let max_pos = 32usize;
        let type_vocab = 2usize;
        let inter = 32usize;
        let mut rng = Lcg::new(0xC0DE_5EED);

        let mut make = |name: &str, shape: Vec<usize>, ones: bool| {
            let n: usize = shape.iter().product();
            let mut vals: Vec<f32> = if ones {
                vec![1.0; n]
            } else {
                (0..n).map(|_| rng.next_f32()).collect()
            };
            if inject_outlier_damage && name == "embeddings.word_embeddings.weight" {
                // Keep normal token embeddings in [-1.2, 1.2] while putting an extreme
                // outlier in the unused pad/special row so per-tensor INT8 collapses all
                // normal token rows to zero, destroying retrieval recall@k.
                for v in vals.iter_mut() {
                    *v *= 0.25;
                }
                vals[0] = 5_000.0;
            }
            TensorData::from_f32(name, shape, &vals)
        };

        vec![
            make(
                "embeddings.word_embeddings.weight",
                vec![vocab, hidden],
                false,
            ),
            make(
                "embeddings.position_embeddings.weight",
                vec![max_pos, hidden],
                false,
            ),
            make(
                "embeddings.token_type_embeddings.weight",
                vec![type_vocab, hidden],
                false,
            ),
            make("embeddings.LayerNorm.weight", vec![hidden], true),
            make("embeddings.LayerNorm.bias", vec![hidden], false),
            make(
                "encoder.layer.0.attention.self.query.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.query.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.key.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.key.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.value.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.self.value.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.dense.weight",
                vec![hidden, hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.dense.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.attention.output.LayerNorm.weight",
                vec![hidden],
                true,
            ),
            make(
                "encoder.layer.0.attention.output.LayerNorm.bias",
                vec![hidden],
                false,
            ),
            make(
                "encoder.layer.0.intermediate.dense.weight",
                vec![inter, hidden],
                false,
            ),
            make(
                "encoder.layer.0.intermediate.dense.bias",
                vec![inter],
                false,
            ),
            make(
                "encoder.layer.0.output.dense.weight",
                vec![hidden, inter],
                false,
            ),
            make("encoder.layer.0.output.dense.bias", vec![hidden], false),
            make(
                "encoder.layer.0.output.LayerNorm.weight",
                vec![hidden],
                true,
            ),
            make("encoder.layer.0.output.LayerNorm.bias", vec![hidden], false),
        ]
    }

    fn write_synthetic_bert_dir(dir: &Path, inject_outlier_damage: bool) {
        let config_json = serde_json::json!({
            "vocab_size": 24,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "initializer_range": 0.02,
            "layer_norm_eps": 1e-12,
            "pad_token_id": 0,
            "position_embedding_type": "absolute",
            "use_cache": false
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config_json).unwrap(),
        )
        .unwrap();

        let tokens = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "rust", "quantize", "model", "fast", "edge",
            "tensor", "bert", "recall", "search", "query", "vector", "cosine", "index", "cache",
            "layer", "weight", "token", "embed", "scale", "block",
        ];
        let mut vocab = BTreeMap::new();
        for (i, tok) in tokens.iter().enumerate() {
            vocab.insert((*tok).to_string(), i as u32);
        }

        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": false,
                "strip_accents": false,
                "lowercase": true
            },
            "pre_tokenizer": {
                "type": "WhitespaceSplit"
            },
            "post_processor": {
                "type": "BertProcessing",
                "sep": ["[SEP]", 3],
                "cls": ["[CLS]", 2]
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "[UNK]"
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tokenizer_json).unwrap(),
        )
        .unwrap();

        let tensors = build_synthetic_bert_tensors(inject_outlier_damage);
        write_safetensors(&dir.join("model.safetensors"), &tensors, None).unwrap();
    }

    fn sample_corpus_12() -> Vec<&'static str> {
        vec![
            "rust quantize model",
            "fast edge tensor",
            "bert recall search",
            "query vector cosine",
            "index cache layer",
            "weight token embed",
            "scale block tensor",
            "rust fast search",
            "quantize weight block",
            "bert embed vector",
            "cosine recall index",
            "edge model cache",
        ]
    }

    fn sample_queries_6() -> Vec<&'static str> {
        vec![
            "rust quantize",
            "bert recall",
            "vector cosine",
            "layer weight",
            "fast edge",
            "scale block",
        ]
    }

    #[test]
    fn fp32_self_recall_is_one_and_json_matches_computed_top_k() {
        let dir = temp_dir("fp32-self");
        write_synthetic_bert_dir(&dir, false);
        let corpus_lines = sample_corpus_12();
        let query_lines = sample_queries_6();
        let corpus_path = dir.join("corpus.txt");
        let queries_path = dir.join("queries.txt");
        std::fs::write(
            &corpus_path,
            format!(
                "{}

",
                corpus_lines.join(
                    "
"
                )
            ),
        )
        .unwrap();
        std::fs::write(
            &queries_path,
            format!(
                "
{}
",
                query_lines.join(
                    "
"
                )
            ),
        )
        .unwrap();

        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus_path.to_str().unwrap(),
                "--queries",
                queries_path.to_str().unwrap(),
                "--variant",
                "fp32_baseline",
                "--min-recall",
                "1.0",
                "--json",
            ])
            .output()
            .expect("run crushml eval");

        assert!(
            out.status.success(),
            "expected success, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: RetrievalEvalReport =
            serde_json::from_slice(&out.stdout).expect("parse RetrievalEvalReport JSON");

        assert_eq!(report.evaluation_mode, EVALUATION_MODE);
        assert_eq!(report.corpus_size, 12);
        assert_eq!(report.query_count, 6);
        assert_eq!(report.k, 10);
        assert_eq!(report.metric_label, "recall@10");
        assert!((report.baseline_self_recall - 1.0).abs() < 1e-12);
        assert!(report.passed);
        assert_eq!(report.variants.len(), 1);
        let v = &report.variants[0];
        assert_eq!(v.variant, EvalVariant::Fp32);
        assert!((v.recall_at_k - 1.0).abs() < 1e-12);
        assert_eq!(v.mrr_at_k, 1.0);
        assert_eq!(v.ndcg_at_k, 1.0);
        for q in &v.worst_queries {
            assert_eq!(q.mrr_at_k, 1.0);
            assert_eq!(q.ndcg_at_k, 1.0);
        }
        assert!(v.mean_rank_displacement.abs() < 1e-12);
        assert_eq!(v.worst_queries.len(), 5);

        // Independently recompute FP32 embeddings and top-10 for query 0 and verify exact match.
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let cfg = EvalConfig {
            pooling: PoolingStrategy::Mean,
            ..EvalConfig::default()
        };
        let c_emb = model.embed(&corpus_lines, EvalVariant::Fp32, &cfg).unwrap();
        let q_emb = model.embed(&query_lines, EvalVariant::Fp32, &cfg).unwrap();
        let mut expected: Vec<(usize, f64)> = c_emb
            .embeddings
            .iter()
            .enumerate()
            .map(|(i, d)| (i, cosine_similarity_f32(&q_emb.embeddings[0], d)))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        expected.truncate(10);

        let q0 = v
            .worst_queries
            .iter()
            .find(|q| q.query_index == 0)
            .expect("query 0 present in worst-5 tie-break");
        assert_eq!(q0.fp32_top_k.len(), 10);
        for (got, (exp_idx, exp_score)) in q0.fp32_top_k.iter().zip(expected.iter()) {
            assert_eq!(got.corpus_index, *exp_idx);
            assert!((got.score - exp_score).abs() < 1e-9);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batched_embeddings_match_unbatched_in_input_order() {
        let dir = temp_dir("batch-equivalence");
        write_synthetic_bert_dir(&dir, false);
        let model = BertEmbeddingModel::from_dir(&dir).unwrap();
        let texts = [
            "rust",
            "bert recall search",
            "fast edge tensor model",
            "query vector",
            "scale block",
        ];

        for pooling in [PoolingStrategy::Mean, PoolingStrategy::Cls] {
            for variant in [EvalVariant::Fp32, EvalVariant::Int8Tensor] {
                let config = EvalConfig {
                    pooling,
                    ..EvalConfig::default()
                };
                let expected = model.embed(&texts, variant, &config).unwrap();
                for size in [1, 2, 10] {
                    let batched = model
                        .embed(
                            &texts,
                            variant,
                            &EvalConfig {
                                batch_size: Some(size),
                                ..config.clone()
                            },
                        )
                        .unwrap();
                    assert_eq!(batched.embeddings.len(), texts.len());
                    for (actual, expected) in batched.embeddings.iter().zip(&expected.embeddings) {
                        assert_eq!(actual.len(), expected.len());
                        for (a, b) in actual.iter().zip(expected) {
                            assert!((a - b).abs() < 1e-5, "batch size {size}: {a} != {b}");
                        }
                    }
                }
            }
        }

        let invalid = EvalConfig {
            batch_size: Some(0),
            ..EvalConfig::default()
        };
        assert!(model.embed(&texts, EvalVariant::Fp32, &invalid).is_err());
        assert!(model
            .embed::<&str>(&[], EvalVariant::Fp32, &invalid)
            .is_err());
        let empty = model
            .embed::<&str>(&[], EvalVariant::Fp32, &EvalConfig::default())
            .unwrap();
        assert!(empty.embeddings.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_size_cli_validates_and_evaluates_corpus_and_queries() {
        let dir = temp_dir("batch-cli");
        write_synthetic_bert_dir(&dir, false);
        let corpus = dir.join("corpus.txt");
        let queries = dir.join("queries.txt");
        std::fs::write(
            &corpus,
            "rust quantize\nbert recall search\nfast edge tensor\n",
        )
        .unwrap();
        std::fs::write(&queries, "rust\nbert recall\nfast edge\n").unwrap();
        let run = |size: Option<&str>| {
            let mut command = Command::new(crushml_bin());
            command.args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--queries",
                queries.to_str().unwrap(),
                "--variant",
                "fp32_baseline",
                "--json",
            ]);
            if let Some(size) = size {
                command.args(["--batch-size", size]);
            }
            command.output().unwrap()
        };
        for size in ["0", "-1", "abc"] {
            let output = run(Some(size));
            assert!(!output.status.success(), "accepted invalid size {size}");
            assert!(String::from_utf8_lossy(&output.stderr).contains("--batch-size"));
        }
        let unbatched = run(None);
        let batched = run(Some("2"));
        for output in [&unbatched, &batched] {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let expected: RetrievalEvalReport = serde_json::from_slice(&unbatched.stdout).unwrap();
        let actual: RetrievalEvalReport = serde_json::from_slice(&batched.stdout).unwrap();
        assert_eq!(actual.corpus_size, expected.corpus_size);
        assert_eq!(actual.query_count, expected.query_count);
        assert_eq!(
            actual.variants[0].recall_at_k,
            expected.variants[0].recall_at_k
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn small_corpus_labels_recall_at_k_and_evaluates_all_quantized_variants() {
        let dir = temp_dir("small-corpus");
        write_synthetic_bert_dir(&dir, false);
        let corpus_path = dir.join("corpus.txt");
        let queries_path = dir.join("queries.txt");
        std::fs::write(
            &corpus_path,
            "rust quantize model
fast edge tensor
bert recall search
query vector cosine
",
        )
        .unwrap();
        std::fs::write(
            &queries_path,
            "rust quantize
bert recall
",
        )
        .unwrap();

        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus_path.to_str().unwrap(),
                "--queries",
                queries_path.to_str().unwrap(),
                "--pooling",
                "cls",
                "--json",
            ])
            .output()
            .expect("run crushml eval");

        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: RetrievalEvalReport = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report.evaluation_mode, EVALUATION_MODE);
        assert_eq!(report.k, 4);
        assert_eq!(report.metric_label, "recall@4");
        assert_eq!(report.pooling, PoolingStrategy::Cls);
        let names: HashSet<EvalVariant> = report.variants.iter().map(|v| v.variant).collect();
        assert_eq!(names.len(), 4);
        assert!(names.contains(&EvalVariant::Fp16));
        assert!(names.contains(&EvalVariant::Int8Tensor));
        assert!(names.contains(&EvalVariant::Int8Channel));
        assert!(names.contains(&EvalVariant::Int4Packed));

        // Both queries fit within the worst-query limit. Independently recompute
        // their gains from ranked corpus indices and compare the aggregate JSON fields.
        for v in &report.variants {
            assert_eq!(v.worst_queries.len(), 2);
            let mut reciprocal_sum = 0.0;
            let mut ndcg_sum = 0.0;
            for q in &v.worst_queries {
                let rank = q
                    .variant_top_k
                    .iter()
                    .position(|doc| doc.corpus_index == q.fp32_top_k[0].corpus_index)
                    .unwrap();
                let reciprocal = 1.0 / (rank + 1) as f64;
                let gains = [4.0, 3.0, 2.0, 1.0];
                let ideal = 4.0 + 3.0 / 3.0_f64.log2() + 1.0 + 1.0 / 5.0_f64.log2();
                let dcg: f64 = q
                    .variant_top_k
                    .iter()
                    .enumerate()
                    .map(|(rank, doc)| {
                        let reference_rank = q
                            .fp32_top_k
                            .iter()
                            .position(|reference| reference.corpus_index == doc.corpus_index)
                            .unwrap();
                        gains[reference_rank] / (rank as f64 + 2.0).log2()
                    })
                    .sum();
                let ndcg = dcg / ideal;
                assert!((q.mrr_at_k - reciprocal).abs() < 1e-12);
                assert!((q.ndcg_at_k - ndcg).abs() < 1e-12);
                reciprocal_sum += reciprocal;
                ndcg_sum += ndcg;
            }
            assert!((v.mrr_at_k - reciprocal_sum / 2.0).abs() < 1e-12);
            assert!((v.ndcg_at_k - ndcg_sum / 2.0).abs() < 1e-12);
        }

        // Also check human-readable text includes the ranking metrics and cutoff.
        let text_out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus_path.to_str().unwrap(),
                "--queries",
                queries_path.to_str().unwrap(),
            ])
            .output()
            .expect("run crushml eval text");
        assert!(text_out.status.success());
        let stdout = String::from_utf8_lossy(&text_out.stdout);
        assert!(stdout.contains("dequantized_f32_weights"));
        assert!(stdout.contains("recall@4"));
        assert!(stdout.contains("mrr@4"));
        assert!(stdout.contains("ndcg@4"));
        assert!(stdout.contains("mrr@4="));
        assert!(stdout.contains("ndcg@4="));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_weight_fixture_drops_recall_and_fails_min_recall_gate() {
        let dir = temp_dir("damaged");
        write_synthetic_bert_dir(&dir, true);
        let corpus_path = dir.join("corpus.txt");
        let queries_path = dir.join("queries.txt");
        std::fs::write(
            &corpus_path,
            sample_corpus_12().join(
                "
",
            ),
        )
        .unwrap();
        std::fs::write(
            &queries_path,
            sample_queries_6().join(
                "
",
            ),
        )
        .unwrap();

        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus_path.to_str().unwrap(),
                "--queries",
                queries_path.to_str().unwrap(),
                "--variant",
                "int8_tensor",
                "--min-recall",
                "0.99",
                "--json",
            ])
            .output()
            .expect("run crushml eval on damaged weights");

        assert_eq!(
            out.status.code(),
            Some(1),
            "expected non-zero exit when recall drops below --min-recall, stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let report: RetrievalEvalReport =
            serde_json::from_slice(&out.stdout).expect("JSON still emitted on threshold failure");
        let markdown = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus_path.to_str().unwrap(),
                "--queries",
                queries_path.to_str().unwrap(),
                "--variant",
                "int8_tensor",
                "--min-recall",
                "0.99",
                "--markdown",
            ])
            .output()
            .unwrap();
        assert_eq!(markdown.status.code(), Some(1));
        let text = String::from_utf8(markdown.stdout).unwrap();
        assert!(text.contains("evaluation_mode: dequantized_f32_weights"));
        assert!(text.contains(&report.metric_label));
        assert!(text.contains("Mean rank displacement"));
        assert!(text.contains("Worst 5 changed queries"));
        assert_eq!(text.matches("* q").count(), 5);
        for q in &report.variants[0].worst_queries {
            assert!(text.contains(&format!("* q{}:", q.query_index)));
        }
        assert!(!report.passed);
        assert_eq!(report.failing_variants, vec![EvalVariant::Int8Tensor]);
        assert!(
            report.variants[0].recall_at_k < 0.99,
            "expected damaged fixture recall < 0.99, got {}",
            report.variants[0].recall_at_k
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_inputs_fail_cleanly() {
        let dir = temp_dir("invalid");
        write_synthetic_bert_dir(&dir, false);
        let valid_corpus = dir.join("corpus.txt");
        let valid_queries = dir.join("queries.txt");
        let empty_file = dir.join("empty.txt");
        let missing_file = dir.join("does_not_exist.txt");
        std::fs::write(
            &valid_corpus,
            "rust quantize
fast edge
",
        )
        .unwrap();
        std::fs::write(
            &valid_queries,
            "rust quantize
",
        )
        .unwrap();
        std::fs::write(
            &empty_file,
            "   

	
",
        )
        .unwrap();

        // 1. Missing corpus file
        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                missing_file.to_str().unwrap(),
                "--queries",
                valid_queries.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));

        // 2. Empty corpus file
        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                empty_file.to_str().unwrap(),
                "--queries",
                valid_queries.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));

        // 3. Empty queries file
        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                valid_corpus.to_str().unwrap(),
                "--queries",
                empty_file.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));

        // 4. Out-of-range and non-finite --min-recall values
        for bad in ["-0.1", "1.5", "NaN", "inf"] {
            let out = Command::new(crushml_bin())
                .args([
                    "eval",
                    dir.to_str().unwrap(),
                    "--corpus",
                    valid_corpus.to_str().unwrap(),
                    "--queries",
                    valid_queries.to_str().unwrap(),
                    "--min-recall",
                    bad,
                ])
                .output()
                .unwrap();
            assert_eq!(
                out.status.code(),
                Some(1),
                "expected exit code 1 for --min-recall {bad}"
            );
        }

        // 5. Missing model directory
        let missing_dir = dir.join("no_such_model_dir");
        let out = Command::new(crushml_bin())
            .args([
                "eval",
                missing_dir.to_str().unwrap(),
                "--corpus",
                valid_corpus.to_str().unwrap(),
                "--queries",
                valid_queries.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eval_int4_clip_search_flag_wires_through_without_changing_defaults() {
        assert!(!EvalConfig::default().int4_clip_search);

        let dir = temp_dir("int4-clip-search");
        write_synthetic_bert_dir(&dir, false);

        let corpus = dir.join("corpus.txt");
        let queries = dir.join("queries.txt");
        std::fs::write(&corpus, "alpha\nbeta\ngamma\n").unwrap();
        std::fs::write(&queries, "alpha\nbeta\n").unwrap();

        let out = Command::new(crushml_bin())
            .args([
                "eval",
                dir.to_str().unwrap(),
                "--corpus",
                corpus.to_str().unwrap(),
                "--queries",
                queries.to_str().unwrap(),
                "--variant",
                "int4_packed",
                "--int4-clip-search",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "expected success, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: RetrievalEvalReport =
            serde_json::from_slice(&out.stdout).expect("parse JSON report");
        assert_eq!(report.evaluation_mode, EVALUATION_MODE);
        assert_eq!(report.variants.len(), 1);
        assert_eq!(report.variants[0].variant, EvalVariant::Int4Packed);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
