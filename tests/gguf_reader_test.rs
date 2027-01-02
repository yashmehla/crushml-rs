use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crushml::gguf::{write_gguf, GgufQuantization};
use crushml::gguf_reader::{
    dequantize_q4_0, dequantize_q4_1, dequantize_q5_0, dequantize_q8_0, dequantize_q8_1,
    gguf_to_safetensors, parse_gguf, read_gguf, GgufType, MetaValue, BLOCK_LEN,
};
use crushml::quantize::{cosine_similarity, max_abs_diff};
use crushml::safetensors::{read_safetensors, write_safetensors, DType, TensorData};
use half::{bf16, f16};

const F32: u32 = 0;
const Q4_0: u32 = 2;
const Q4_1: u32 = 3;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;
const Q8_1: u32 = 9;

/// Writes GGUF bytes field by field, so the reader is not checked against its own code.
struct Builder {
    version: u32,
    alignment: usize,
    kv: Vec<(String, u32, Vec<u8>)>,
    /// Name, dimensions in file order, type, data.
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

fn string(s: &str) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(s.as_bytes());
    out
}

impl Builder {
    fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv(mut self, key: &str, value_type: u32, value: impl AsRef<[u8]>) -> Self {
        self.kv
            .push((key.into(), value_type, value.as_ref().to_vec()));
        self
    }

    fn tensor(mut self, name: &str, dims: &[u64], kind: u32, data: Vec<u8>) -> Self {
        self.tensors.push((name.into(), dims.to_vec(), kind, data));
        self
    }

    fn build(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.kv.len() as u64).to_le_bytes());
        for (key, value_type, value) in &self.kv {
            out.extend(string(key));
            out.extend(value_type.to_le_bytes());
            out.extend(value);
        }
        let mut data = Vec::new();
        for (name, dims, kind, raw) in &self.tensors {
            out.extend(string(name));
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(kind.to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            data.extend(raw);
            data.resize(data.len().next_multiple_of(self.alignment), 0);
        }
        out.resize(out.len().next_multiple_of(self.alignment), 0);
        out.extend(data);
        out
    }
}

/// The reference ggml `Q8_0` quantizer.
fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in values.chunks_exact(BLOCK_LEN) {
        let max = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let scale = max / 127.0;
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        out.extend(f16::from_f32(scale).to_le_bytes());
        out.extend(block.iter().map(|v| (v * inverse).round() as i8 as u8));
    }
    out
}

/// The reference ggml `Q4_0` quantizer.
fn quantize_q4_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in values.chunks_exact(BLOCK_LEN) {
        let max = block
            .iter()
            .fold(0.0_f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let scale = max / -8.0;
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let nibble = |v: f32| ((v * inverse + 8.5) as u8).min(15);
        out.extend(f16::from_f32(scale).to_le_bytes());
        out.extend((0..16).map(|i| nibble(block[i]) | (nibble(block[i + 16]) << 4)));
    }
    out
}

fn weights(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 * 0.37).sin() * 0.5 + (i as f32 * 0.011).cos() * 0.1)
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A file with metadata, a plain tensor that needs padding, and both block types.
fn sample() -> Vec<u8> {
    let w = weights(128);
    Builder::new()
        .kv("general.architecture", 8, string("bert"))
        .kv("general.file_type", 4, 7_u32.to_le_bytes())
        .tensor("norm", &[3], F32, f32_bytes(&[1.0, -2.0, 0.5]))
        .tensor("q8", &[64, 2], Q8_0, quantize_q8_0(&w))
        .tensor("q4", &[32, 4], Q4_0, quantize_q4_0(&w))
        .build()
}

#[test]
fn reads_header_and_tensor_descriptors() {
    let path = std::env::temp_dir().join(format!("crushml-gguf-{}.gguf", std::process::id()));
    std::fs::write(&path, sample()).unwrap();
    let file = read_gguf(&path);
    std::fs::remove_file(&path).unwrap();
    let file = file.unwrap();

    assert_eq!((file.version, file.alignment), (3, 32));
    assert_eq!(
        file.metadata["general.architecture"],
        MetaValue::String("bert".into())
    );
    assert_eq!(file.metadata["general.file_type"], MetaValue::U32(7));

    let summary: Vec<_> = file
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                t.dtype.clone(),
                t.shape.clone(),
                t.offset,
                t.raw.len(),
            )
        })
        .collect();
    // 12 bytes are padded to 32. The 4 blocks of 34 bytes are padded from 136 to 160.
    assert_eq!(
        summary,
        [
            ("norm", GgufType::Plain(DType::F32), vec![3], 0, 12),
            ("q8", GgufType::Q8_0, vec![2, 64], 32, 136),
            ("q4", GgufType::Q4_0, vec![4, 32], 192, 72),
        ]
    );
    assert_eq!(
        file.tensor("norm").unwrap().to_f32().unwrap(),
        [1.0, -2.0, 0.5]
    );
    assert!(file.tensor("missing").is_none());
}

#[test]
fn reads_every_metadata_type() {
    let mut strings = 8_u32.to_le_bytes().to_vec();
    strings.extend(2_u64.to_le_bytes());
    strings.extend(string("a"));
    strings.extend(string("é"));
    let bytes = Builder::new()
        .kv("u8", 0, [200])
        .kv("i8", 1, (-5_i8).to_le_bytes())
        .kv("u16", 2, 60_000_u16.to_le_bytes())
        .kv("i16", 3, (-300_i16).to_le_bytes())
        .kv("u32", 4, 4_000_000_000_u32.to_le_bytes())
        .kv("i32", 5, (-70_000_i32).to_le_bytes())
        .kv("f32", 6, 1.5_f32.to_le_bytes())
        .kv("bool", 7, [1])
        .kv("strings", 9, strings)
        .kv("u64", 10, u64::MAX.to_le_bytes())
        .kv("i64", 11, i64::MIN.to_le_bytes())
        .kv("f64", 12, 0.1_f64.to_le_bytes())
        .build();
    let meta = parse_gguf(&bytes).unwrap().metadata;
    let expected = [
        ("u8", MetaValue::U8(200)),
        ("i8", MetaValue::I8(-5)),
        ("u16", MetaValue::U16(60_000)),
        ("i16", MetaValue::I16(-300)),
        ("u32", MetaValue::U32(4_000_000_000)),
        ("i32", MetaValue::I32(-70_000)),
        ("f32", MetaValue::F32(1.5)),
        ("bool", MetaValue::Bool(true)),
        (
            "strings",
            MetaValue::Array(vec![
                MetaValue::String("a".into()),
                MetaValue::String("é".into()),
            ]),
        ),
        ("u64", MetaValue::U64(u64::MAX)),
        ("i64", MetaValue::I64(i64::MIN)),
        ("f64", MetaValue::F64(0.1)),
    ];
    assert_eq!(meta.len(), expected.len());
    for (key, value) in expected {
        assert_eq!(meta[key], value, "{key}");
    }
}

#[test]
fn dequantizes_known_blocks() {
    let mut q8 = f16::from_f32(0.5).to_le_bytes().to_vec();
    q8.extend((0..32).map(|i| (i - 16_i8) as u8));
    let expected: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect();
    assert_eq!(dequantize_q8_0(&q8), expected);

    // Low nibbles count up from 0 and high nibbles count down from 15.
    let mut q4 = f16::from_f32(-0.25).to_le_bytes().to_vec();
    q4.extend((0..16_u8).map(|i| i | ((15 - i) << 4)));
    let expected: Vec<f32> = (0..16)
        .chain((0..16).rev())
        .map(|n| (n - 8) as f32 * -0.25)
        .collect();
    assert_eq!(dequantize_q4_0(&q4), expected);

    // Independent hand-constructed Q4_1 block: d = 0.5, m = -3.0.
    // Low nibbles count up from 0 and high nibbles count down from 15.
    let mut q4_1 = f16::from_f32(0.5).to_le_bytes().to_vec();
    q4_1.extend(f16::from_f32(-3.0).to_le_bytes());
    q4_1.extend((0..16_u8).map(|i| i | ((15 - i) << 4)));
    let expected_q4_1: Vec<f32> = (0..16)
        .chain((0..16).rev())
        .map(|n| n as f32 * 0.5 - 3.0)
        .collect();
    assert_eq!(dequantize_q4_1(&q4_1), expected_q4_1);

    // Independent hand-constructed Q8_1 block: d = 0.25, arbitrary nonzero s = 99.0.
    // Element reconstruction MUST compute `q * d` and ignore `s`.
    let mut q8_1 = f16::from_f32(0.25).to_le_bytes().to_vec();
    q8_1.extend(f16::from_f32(99.0).to_le_bytes());
    q8_1.extend((0..32).map(|i| (i - 16_i8) as u8));
    let expected_q8_1: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.25).collect();
    assert_eq!(dequantize_q8_1(&q8_1), expected_q8_1);

    // Trailing bytes that do not fill a complete block are ignored by direct decoders.
    q4_1.extend([0xAA; 19]);
    q8_1.extend([0xBB; 35]);
    assert_eq!(dequantize_q4_1(&q4_1), expected_q4_1);
    assert_eq!(dequantize_q8_1(&q8_1), expected_q8_1);
}

#[test]
fn reads_external_ggml_q4_1_and_q8_1_fixtures_and_alignment() {
    // Bytes generated independently by compiling GGML `quantize_row_q4_1_ref` and
    // `quantize_row_q8_1_ref` from:
    // https://github.com/ggml-org/llama.cpp/blob/1eaa3059aaa0c7d61c950bf6a35657cec2582816/ggml/src/ggml-quants.c#L147-L333
    // Inputs:
    //   block 0: 10.0 + i * 0.25 (i in 0..32)
    //   block 1: -12.0 + (i - 32) * 0.5 (i in 32..64)
    let q4_1_ref = vec![
        0x22, 0x38, 0x00, 0x49, 0x80, 0x80, 0x91, 0x91, 0xa2, 0xa2, 0xb3, 0xb3, 0xc4, 0xc4, 0xd5,
        0xd5, 0xe6, 0xe6, 0xf7, 0xf7, 0x22, 0x3c, 0x00, 0xca, 0x80, 0x80, 0x91, 0x91, 0xa2, 0xa2,
        0xb3, 0xb3, 0xc4, 0xc4, 0xd5, 0xd5, 0xe6, 0xe6, 0xf7, 0xf7,
    ];
    let q8_1_ref = vec![
        0x79, 0x30, 0xf0, 0x5e, 0x48, 0x49, 0x4b, 0x4d, 0x4f, 0x50, 0x52, 0x54, 0x56, 0x58, 0x59,
        0x5b, 0x5d, 0x5f, 0x61, 0x62, 0x64, 0x66, 0x68, 0x6a, 0x6b, 0x6d, 0x6f, 0x71, 0x72, 0x74,
        0x76, 0x78, 0x7a, 0x7b, 0x7d, 0x7f, 0x0c, 0x2e, 0x41, 0xd8, 0x81, 0x86, 0x8c, 0x91, 0x96,
        0x9b, 0xa1, 0xa6, 0xab, 0xb1, 0xb6, 0xbb, 0xc0, 0xc6, 0xcb, 0xd0, 0xd6, 0xdb, 0xe0, 0xe6,
        0xeb, 0xf0, 0xf5, 0xfb, 0x00, 0x05, 0x0b, 0x10, 0x15, 0x1a, 0x20, 0x25,
    ];
    let original: Vec<f32> = (0..64)
        .map(|i| {
            if i < 32 {
                10.0 + i as f32 * 0.25
            } else {
                -12.0 + (i - 32) as f32 * 0.5
            }
        })
        .collect();

    // Verify 32-byte offset padding: 20 B -> next offset 32; 36 B -> next offset 64;
    // 40 B -> next offset 64.
    let bytes = Builder::new()
        .tensor("q4_1_one", &[32], Q4_1, q4_1_ref[..20].to_vec())
        .tensor("q8_1_one", &[32], Q8_1, q8_1_ref[..36].to_vec())
        .tensor("q4_1_two", &[32, 2], Q4_1, q4_1_ref)
        .tensor("q8_1_two", &[32, 2], Q8_1, q8_1_ref)
        .build();

    let file = parse_gguf(&bytes).unwrap();
    let summary: Vec<_> = file
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                &t.dtype,
                t.shape.as_slice(),
                t.offset,
                t.raw.len(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            ("q4_1_one", &GgufType::Q4_1, [32].as_slice(), 0, 20),
            ("q8_1_one", &GgufType::Q8_1, [32].as_slice(), 32, 36),
            ("q4_1_two", &GgufType::Q4_1, [2, 32].as_slice(), 96, 40),
            ("q8_1_two", &GgufType::Q8_1, [2, 32].as_slice(), 160, 72),
        ]
    );

    let d4 = file.tensor("q4_1_two").unwrap().to_f32().unwrap();
    let d8 = file.tensor("q8_1_two").unwrap().to_f32().unwrap();
    assert!(max_abs_diff(&original, &d4) <= 0.501);
    assert!(max_abs_diff(&original, &d8) <= 0.08);
    assert!(cosine_similarity(&original, &d4) > 0.999);
    assert!(cosine_similarity(&original, &d8) > 0.99999);
}

#[test]
fn rejects_invalid_and_truncated_q4_1_and_q8_1_tensors() {
    let cases = [
        (
            "not a multiple of 32",
            Builder::new()
                .tensor("t", &[16, 2], Q4_1, vec![0; 20])
                .build(),
        ),
        (
            "not a multiple of 32",
            Builder::new()
                .tensor("t", &[16, 2], Q8_1, vec![0; 36])
                .build(),
        ),
        (
            "past the end of the file",
            Builder::new().tensor("t", &[64], Q4_1, vec![0; 19]).build(),
        ),
        (
            "past the end of the file",
            Builder::new().tensor("t", &[64], Q8_1, vec![0; 35]).build(),
        ),
    ];
    for (expected, bytes) in cases {
        let err = parse_gguf(&bytes).expect_err(expected);
        assert!(err.contains(expected), "expected '{expected}', got '{err}'");
    }

    // Truncating a valid single-block file before the final block byte fails.
    for (kind, raw_len) in [(Q4_1, 20), (Q8_1, 36)] {
        let full = Builder::new()
            .tensor("t", &[32], kind, vec![0; raw_len])
            .build();
        let padding = raw_len.next_multiple_of(32) - raw_len;
        let truncated = &full[..full.len() - padding - 1];
        assert!(parse_gguf(truncated).is_err(), "kind {kind}");
    }
}

#[test]
fn dequantizes_hand_built_q5_0_block() {
    // d = 0.5. Value i has low nibble i (or 15 - i) and alternating fifth bits.
    let mut block = f16::from_f32(0.5).to_le_bytes().to_vec();
    block.extend(0xAAAA_5555_u32.to_le_bytes());
    block.extend((0..16_u8).map(|i| i | ((15 - i) << 4)));

    let first = (0..16).map(|i| i + if i % 2 == 0 { 16 } else { 0 });
    let second = (0..16).map(|i| 15 - i + if i % 2 == 1 { 16 } else { 0 });
    let expected: Vec<f32> = first
        .chain(second)
        .map(|q: i32| (q - 16) as f32 * 0.5)
        .collect();
    assert_eq!(dequantize_q5_0(&block), expected);

    // Trailing bytes that do not fill a block are ignored.
    block.extend([0xCC; 21]);
    assert_eq!(dequantize_q5_0(&block), expected);
}

#[test]
fn rejects_invalid_and_truncated_q5_0_tensors() {
    let cases = [
        (
            "not a multiple of 32",
            Builder::new()
                .tensor("t", &[16, 2], Q5_0, vec![0; 22])
                .build(),
        ),
        (
            "past the end of the file",
            Builder::new().tensor("t", &[64], Q5_0, vec![0; 22]).build(),
        ),
    ];
    for (expected, bytes) in cases {
        let err = parse_gguf(&bytes).expect_err(expected);
        assert!(err.contains(expected), "expected '{expected}', got '{err}'");
    }

    // A valid file parses, and cutting its last block byte fails.
    let full = Builder::new().tensor("t", &[32], Q5_0, vec![0; 22]).build();
    let file = parse_gguf(&full).unwrap();
    assert_eq!(file.tensors[0].dtype, GgufType::Q5_0);
    assert_eq!(file.tensors[0].raw.len(), 22);
    let padding = 22_usize.next_multiple_of(32) - 22;
    assert!(parse_gguf(&full[..full.len() - padding - 1]).is_err());
}

#[test]
fn q5_0_accuracy_is_between_q4_0_and_q8_0() {
    let dir = TempDir::new("crushml_gguf_q5_0_accuracy");
    let original: Vec<f32> = (0..256)
        .map(|i| (i as f32 * 0.29).sin() * 1.2 + (i as f32 * 0.07).cos() * 0.4)
        .collect();
    let tensor = TensorData::from_f32("w", vec![8, 32], &original);

    let squared_error = |quantization| {
        let path = dir.path().join("w.gguf");
        write_gguf(&path, std::slice::from_ref(&tensor), quantization).unwrap();
        let decoded = read_gguf(&path)
            .unwrap()
            .tensor("w")
            .unwrap()
            .to_f32()
            .unwrap();
        original
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
    };
    let q4 = squared_error(GgufQuantization::Q4_0);
    let q5 = squared_error(GgufQuantization::Q5_0);
    let q8 = squared_error(GgufQuantization::Q8_0);
    assert!(q8 < q5 && q5 < q4, "q8 {q8}, q5 {q5}, q4 {q4}");
}

#[test]
fn quantized_tensors_stay_close_to_the_weights() {
    let file = parse_gguf(&sample()).unwrap();
    let original = weights(128);
    for (name, min_cosine, max_diff) in [("q8", 0.9999, 0.003), ("q4", 0.995, 0.08)] {
        let decoded = file.tensor(name).unwrap().to_f32().unwrap();
        assert_eq!(decoded.len(), original.len(), "{name}");
        let cosine = cosine_similarity(&original, &decoded);
        assert!(cosine > min_cosine, "{name} cosine {cosine}");
        let diff = max_abs_diff(&original, &decoded);
        assert!(diff < max_diff, "{name} max diff {diff}");
    }
}

#[test]
fn honours_general_alignment() {
    let mut builder = Builder::new()
        .kv("general.alignment", 4, 64_u32.to_le_bytes())
        .tensor("a", &[1], F32, f32_bytes(&[1.0]))
        .tensor("b", &[1], F32, f32_bytes(&[2.0]));
    builder.alignment = 64;
    let file = parse_gguf(&builder.build()).unwrap();
    assert_eq!(file.alignment, 64);
    assert_eq!(file.tensor("b").unwrap().offset, 64);
    assert_eq!(file.tensor("b").unwrap().to_f32().unwrap(), [2.0]);

    // Offsets written for 32 do not fit a file that says 64.
    builder.alignment = 32;
    let err = parse_gguf(&builder.build()).unwrap_err();
    assert!(err.contains("offset 32, expected 64"), "{err}");
}

#[test]
fn rejects_malformed_files() {
    let one = || f32_bytes(&[1.0]);
    let mut old = Builder::new();
    old.version = 1;
    let mut big_endian = Builder::new();
    big_endian.version = 3_u32.swap_bytes();
    let mut nested = 9_u32.to_le_bytes().to_vec();
    nested.extend(1_u64.to_le_bytes());
    let mut endless = 0_u32.to_le_bytes().to_vec();
    endless.extend(u64::MAX.to_le_bytes());

    let cases = [
        ("wrong magic", b"GGML\x03\0\0\0".to_vec()),
        ("version 1", old.build()),
        ("little-endian", big_endian.build()),
        (
            "Unknown GGUF metadata type 13",
            Builder::new().kv("k", 13, []).build(),
        ),
        (
            "Invalid GGUF bool 2",
            Builder::new().kv("k", 7, [2]).build(),
        ),
        ("Nested", Builder::new().kv("k", 9, nested).build()),
        ("Truncated", Builder::new().kv("k", 9, endless).build()),
        (
            "Truncated",
            Builder::new().kv("k", 8, u64::MAX.to_le_bytes()).build(),
        ),
        (
            "Duplicate GGUF metadata key",
            Builder::new().kv("k", 0, [1]).kv("k", 0, [2]).build(),
        ),
        (
            "Invalid general.alignment",
            Builder::new()
                .kv("general.alignment", 4, 0_u32.to_le_bytes())
                .build(),
        ),
        (
            "Duplicate GGUF tensor",
            Builder::new()
                .tensor("t", &[1], F32, one())
                .tensor("t", &[1], F32, one())
                .build(),
        ),
        (
            "Unsupported ggml type 12",
            Builder::new().tensor("t", &[1], 12, one()).build(),
        ),
        (
            "5 dimensions",
            Builder::new().tensor("t", &[1; 5], F32, one()).build(),
        ),
        (
            "not a multiple of 32",
            Builder::new()
                .tensor("t", &[16, 2], Q8_0, vec![0; 34])
                .build(),
        ),
        (
            "too large",
            Builder::new()
                .tensor("t", &[u64::MAX, 2], F32, one())
                .build(),
        ),
        (
            "past the end of the file",
            Builder::new().tensor("t", &[64], F32, one()).build(),
        ),
    ];
    for (expected, bytes) in cases {
        let err = parse_gguf(&bytes).expect_err(expected);
        assert!(err.contains(expected), "expected '{expected}', got '{err}'");
    }
}

#[test]
fn damaged_files_never_panic() {
    let good = sample();
    let last = parse_gguf(&good).unwrap();
    let last = last.tensors.last().unwrap();
    let padding = last.raw.len().next_multiple_of(32) - last.raw.len();
    // Only the padding after the last tensor may be missing.
    for len in 0..good.len() - padding {
        assert!(parse_gguf(&good[..len]).is_err(), "cut at {len}");
    }
    for i in 0..good.len() {
        for value in [0x00, 0x7F, 0xFF] {
            let mut bad = good.clone();
            bad[i] = value;
            let _ = parse_gguf(&bad);
        }
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mixed_round_trip_tensors() -> Vec<TensorData> {
    // Non-square 2D weight with negative and positive values.
    let w2d: Vec<f32> = (0..128)
        .map(|i| (i as f32 * 0.29).sin() * 1.2 + (i as f32 * 0.07).cos() * 0.4)
        .collect();
    // Non-square 3D weight with asymmetric positive/negative blocks (checks no double reverse).
    let w3d: Vec<f32> = (0..192)
        .map(|i| {
            let block = i / 32;
            let offset = (i % 32) as f32 * 0.1;
            match block % 3 {
                0 => 2.0 + offset,
                1 => -5.0 + offset,
                _ => -1.5 + offset * 0.8,
            }
        })
        .collect();
    let zeros = vec![0.0_f32; 64];
    let bias = vec![0.25_f32, -1.5, 3.0, 0.0, 0.75];
    let f16_raw: Vec<u8> = [0.5_f32, -2.25, 1.0, 0.0]
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_le_bytes())
        .collect();
    // Values beyond f32 precision to guarantee plain integers never pass through f32.
    let i64_raw: Vec<u8> = [
        0_i64,
        1,
        -42,
        i64::MAX - 1,
        i64::MIN + 3,
        123_456_789_012_345,
    ]
    .into_iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    let i32_raw: Vec<u8> = [i32::MIN, -7, 0, i32::MAX]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    vec![
        TensorData::from_f32("attn.proj.weight", vec![2, 64], &w2d),
        TensorData::from_f32("mlp.tensor3d.weight", vec![2, 3, 32], &w3d),
        TensorData::from_f32("zero.weight", vec![2, 32], &zeros),
        TensorData::from_f32("attn.bias", vec![5], &bias),
        TensorData {
            name: "norm.scale_f16".into(),
            dtype: DType::F16,
            shape: vec![4],
            raw: f16_raw,
        },
        TensorData {
            name: "embeddings.position_ids".into(),
            dtype: DType::I64,
            shape: vec![2, 3],
            raw: i64_raw,
        },
        TensorData {
            name: "routing.indices".into(),
            dtype: DType::I32,
            shape: vec![4],
            raw: i32_raw,
        },
    ]
}

#[test]
fn round_trips_all_quantization_formats_with_expected_fidelity() {
    let dir = TempDir::new("crushml_gguf_rt_all");
    let original = mixed_round_trip_tensors();
    let orig_st = dir.path().join("original.safetensors");
    write_safetensors(&orig_st, &original, None).unwrap();

    // (format, label, min_cosine, max_diff_2d, max_diff_3d)
    let cases = [
        (GgufQuantization::Q4_0, "q4_0", 0.99, 0.25, 0.85),
        (GgufQuantization::Q4_1, "q4_1", 0.995, 0.16, 0.25),
        (GgufQuantization::Q5_0, "q5_0", 0.995, 0.13, 0.42),
        (GgufQuantization::Q8_0, "q8_0", 0.9999, 0.02, 0.06),
        (GgufQuantization::Q8_1, "q8_1", 0.9999, 0.02, 0.06),
    ];

    for (quant, label, min_cosine, max_diff_2d, max_diff_3d) in cases {
        let gguf_path = dir.path().join(format!("model_{label}.gguf"));
        let restored_path = dir.path().join(format!("restored_{label}.safetensors"));
        write_gguf(&gguf_path, &original, quant).unwrap();

        let summary = gguf_to_safetensors(&gguf_path, &restored_path).unwrap();
        let file_len = fs::metadata(&restored_path).unwrap().len();
        assert_eq!(summary.tensor_count, original.len(), "{label}");
        assert_eq!(summary.converted_count, 3, "{label}");
        assert_eq!(summary.bytes_written, file_len, "{label}");

        let json_summary = serde_json::to_value(&summary).unwrap();
        assert_eq!(json_summary["tensor_count"], original.len());
        assert_eq!(json_summary["converted_count"], 3);
        assert_eq!(json_summary["bytes_written"], file_len);

        let gguf_file = read_gguf(&gguf_path).unwrap();
        let restored = read_safetensors(&restored_path).unwrap();
        assert_eq!(restored.len(), original.len(), "{label}");

        for orig in &original {
            let got = restored
                .iter()
                .find(|t| t.name == orig.name)
                .unwrap_or_else(|| panic!("{label}: missing {}", orig.name));
            assert_eq!(got.shape, orig.shape, "{label} shape {}", orig.name);
            assert_eq!(got.numel(), orig.numel(), "{label} numel {}", orig.name);

            if matches!(
                orig.name.as_str(),
                "attn.proj.weight" | "mlp.tensor3d.weight" | "zero.weight"
            ) {
                assert_eq!(got.dtype, DType::F32, "{label} dtype {}", orig.name);
                // Must match existing GGUF decoder output exactly (zero extra conversion error).
                let expected_decoded = gguf_file.tensor(&orig.name).unwrap().to_f32().unwrap();
                let got_vals = got.to_f32().unwrap();
                assert_eq!(got_vals, expected_decoded, "{label} decode {}", orig.name);

                let orig_vals = orig.to_f32().unwrap();
                if orig.name == "zero.weight" {
                    assert!(got_vals.iter().all(|&v| v == 0.0), "{label} zero");
                } else {
                    let cos = cosine_similarity(&orig_vals, &got_vals);
                    let diff = max_abs_diff(&orig_vals, &got_vals);
                    let diff_limit = if orig.name == "attn.proj.weight" {
                        max_diff_2d
                    } else {
                        max_diff_3d
                    };
                    assert!(
                        cos > min_cosine,
                        "{label} {} cosine {cos} <= {min_cosine}",
                        orig.name
                    );
                    assert!(
                        diff <= diff_limit,
                        "{label} {} max_abs_diff {diff} > {diff_limit}",
                        orig.name
                    );
                }
            } else {
                // Plain tensors must keep exact dtype and raw bytes.
                assert_eq!(got.dtype, orig.dtype, "{label} plain dtype {}", orig.name);
                assert_eq!(got.raw, orig.raw, "{label} plain bytes {}", orig.name);
            }
        }
    }
}

#[test]
fn preserves_all_supported_plain_gguf_dtypes_byte_for_byte() {
    let dir = TempDir::new("crushml_gguf_plain_dtypes");
    let gguf_path = dir.path().join("plain.gguf");
    let out_path = dir.path().join("plain.safetensors");

    let f32_raw: Vec<u8> = [1.5_f32, -2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let f16_raw: Vec<u8> = [0.5_f32, -1.25]
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_le_bytes())
        .collect();
    let bf16_raw: Vec<u8> = [3.0_f32, -4.5]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f64_raw: Vec<u8> = [std::f64::consts::PI, -1e-200]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let i8_raw = vec![(-128_i8) as u8, 0, 127];
    let i16_raw: Vec<u8> = [i16::MIN, 0, i16::MAX]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let i32_raw: Vec<u8> = [i32::MIN, 42, i32::MAX]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let i64_raw: Vec<u8> = [i64::MIN + 1, 0, i64::MAX - 1]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();

    let bytes = Builder::new()
        .kv("general.architecture", 8, string("test"))
        .tensor("t_f32", &[2], 0, f32_raw.clone())
        .tensor("t_f16", &[2], 1, f16_raw.clone())
        .tensor("t_i8", &[3], 24, i8_raw.clone())
        .tensor("t_i16", &[3], 25, i16_raw.clone())
        .tensor("t_i32", &[3], 26, i32_raw.clone())
        .tensor("t_i64", &[3], 27, i64_raw.clone())
        .tensor("t_f64", &[2], 28, f64_raw.clone())
        .tensor("t_bf16", &[2], 30, bf16_raw.clone())
        .build();
    fs::write(&gguf_path, bytes).unwrap();

    let summary = gguf_to_safetensors(&gguf_path, &out_path).unwrap();
    assert_eq!(summary.tensor_count, 8);
    assert_eq!(summary.converted_count, 0);
    assert_eq!(
        summary.bytes_written,
        fs::metadata(&out_path).unwrap().len()
    );

    let restored = read_safetensors(&out_path).unwrap();
    let expected = [
        ("t_f32", DType::F32, vec![2], f32_raw),
        ("t_f16", DType::F16, vec![2], f16_raw),
        ("t_i8", DType::I8, vec![3], i8_raw),
        ("t_i16", DType::I16, vec![3], i16_raw),
        ("t_i32", DType::I32, vec![3], i32_raw),
        ("t_i64", DType::I64, vec![3], i64_raw),
        ("t_f64", DType::F64, vec![2], f64_raw),
        ("t_bf16", DType::BF16, vec![2], bf16_raw),
    ];
    for (name, dtype, shape, raw) in expected {
        let got = restored.iter().find(|t| t.name == name).unwrap();
        assert_eq!(got.dtype, dtype, "{name}");
        assert_eq!(got.shape, shape, "{name}");
        assert_eq!(got.raw, raw, "{name}");
    }
}

#[test]
fn invalid_inputs_and_collisions_preserve_existing_destination() {
    let dir = TempDir::new("crushml_gguf_conv_errors");
    let out_path = dir.path().join("existing.safetensors");
    let sentinel = b"keep-existing-destination";
    fs::write(&out_path, sentinel).unwrap();

    let bad_cases = [
        ("truncated_hdr.gguf", b"GGUF\x03\0".to_vec()),
        (
            "truncated_payload.gguf",
            Builder::new().tensor("t", &[64], F32, vec![0; 4]).build(),
        ),
        (
            "unsupported_type.gguf",
            Builder::new()
                .tensor("t", &[1], 12, f32_bytes(&[1.0]))
                .build(),
        ),
        (
            "reserved_metadata.gguf",
            Builder::new()
                .tensor("__metadata__", &[1], F32, f32_bytes(&[1.0]))
                .build(),
        ),
        (
            "duplicate_name.gguf",
            Builder::new()
                .tensor("w", &[1], F32, f32_bytes(&[1.0]))
                .tensor("w", &[1], F32, f32_bytes(&[2.0]))
                .build(),
        ),
    ];

    for (filename, bytes) in bad_cases {
        let bad_path = dir.path().join(filename);
        fs::write(&bad_path, bytes).unwrap();
        assert!(
            gguf_to_safetensors(&bad_path, &out_path).is_err(),
            "expected error for {filename}"
        );
        assert_eq!(
            fs::read(&out_path).unwrap(),
            sentinel,
            "existing destination must be preserved on {filename}"
        );
    }

    // Input/output collision must fail without modifying the input file.
    let valid_path = dir.path().join("valid.gguf");
    let valid_bytes = sample();
    fs::write(&valid_path, &valid_bytes).unwrap();
    let err = gguf_to_safetensors(&valid_path, &valid_path).unwrap_err();
    assert!(err.contains("same file"), "unexpected error: {err}");
    assert_eq!(fs::read(&valid_path).unwrap(), valid_bytes);

    // Output creation failure when destination is a directory.
    let out_dir = dir.path().join("dir_dest");
    fs::create_dir(&out_dir).unwrap();
    assert!(gguf_to_safetensors(&valid_path, &out_dir).is_err());

    // Valid conversion overwrites an existing destination file cleanly.
    let summary = gguf_to_safetensors(&valid_path, &out_path).unwrap();
    assert_eq!(summary.tensor_count, 3);
    assert_eq!(summary.converted_count, 2);
    assert_eq!(
        summary.bytes_written,
        fs::metadata(&out_path).unwrap().len()
    );
}

#[test]
fn cli_inspect_and_diff_accept_converted_safetensors() {
    let dir = TempDir::new("crushml_gguf_cli_rt");
    let original = mixed_round_trip_tensors();
    let orig_st = dir.path().join("orig.safetensors");
    write_safetensors(&orig_st, &original, None).unwrap();

    for (quant, label, min_cosine) in [
        (GgufQuantization::Q4_0, "q4_0", 0.99),
        (GgufQuantization::Q4_1, "q4_1", 0.995),
        (GgufQuantization::Q5_0, "q5_0", 0.995),
        (GgufQuantization::Q8_0, "q8_0", 0.9999),
        (GgufQuantization::Q8_1, "q8_1", 0.9999),
    ] {
        let gguf_path = dir.path().join(format!("m_{label}.gguf"));
        let restored_st = dir.path().join(format!("restored_{label}.safetensors"));
        write_gguf(&gguf_path, &original, quant).unwrap();
        gguf_to_safetensors(&gguf_path, &restored_st).unwrap();

        let inspect = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["inspect", "--json"])
            .arg(&restored_st)
            .output()
            .expect("run crushml inspect");
        assert_eq!(
            inspect.status.code(),
            Some(0),
            "{label} inspect stderr: {}",
            String::from_utf8_lossy(&inspect.stderr)
        );
        let inspect_json: serde_json::Value = serde_json::from_slice(&inspect.stdout).unwrap();
        assert_eq!(
            inspect_json["tensor_count"].as_u64(),
            Some(original.len() as u64)
        );

        let diff = Command::new(env!("CARGO_BIN_EXE_crushml"))
            .args(["diff", "--json"])
            .arg(&orig_st)
            .arg(&restored_st)
            .output()
            .expect("run crushml diff");
        assert_eq!(
            diff.status.code(),
            Some(0),
            "{label} diff stderr: {}",
            String::from_utf8_lossy(&diff.stderr)
        );
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&diff.stdout).unwrap();
        assert_eq!(rows.len(), original.len());

        let w2d_row = rows
            .iter()
            .find(|r| r["name"] == "attn.proj.weight")
            .unwrap();
        assert!(w2d_row["cosine_similarity"].as_f64().unwrap() > min_cosine);
        assert!(w2d_row["sqnr_db"].as_f64().unwrap().is_finite());
        assert!(w2d_row["rmse"].as_f64().unwrap().is_finite());

        for exact_name in ["attn.bias", "norm.scale_f16", "embeddings.position_ids"] {
            let row = rows.iter().find(|r| r["name"] == exact_name).unwrap();
            assert_eq!(row["exact_match"], true, "{label} {exact_name}");
        }
    }
}

#[test]
fn diff_compares_q4_0_against_q8_0_and_q4_1() {
    let dir = TempDir::new("crushml_gguf_diff");
    let original = mixed_round_trip_tensors();
    let q4_0 = dir.path().join("model_q4_0.gguf");
    let q4_1 = dir.path().join("model_q4_1.gguf");
    let q8_0 = dir.path().join("model_q8_0.gguf");
    write_gguf(&q4_0, &original, GgufQuantization::Q4_0).unwrap();
    write_gguf(&q4_1, &original, GgufQuantization::Q4_1).unwrap();
    write_gguf(&q8_0, &original, GgufQuantization::Q8_0).unwrap();

    for (candidate, expected_dtype) in [(&q8_0, "Q8_0"), (&q4_1, "Q4_1")] {
        let rows = crushml::diff::diff_checkpoints(&q4_0, candidate).unwrap();
        assert_eq!(rows.len(), original.len(), "{expected_dtype}");

        for weight_name in ["attn.proj.weight", "mlp.tensor3d.weight"] {
            let row = rows.iter().find(|r| r.name == weight_name).unwrap();
            assert_eq!(row.status, "matched");
            assert_eq!(row.baseline_dtype, Some("Q4_0"));
            assert_eq!(row.candidate_dtype, Some(expected_dtype));
            assert_eq!(row.dtype_changed, Some(true));
            assert!(row.size_delta_bytes > 0, "{expected_dtype} {weight_name}");
            assert!(
                row.cosine_similarity.unwrap() > 0.99,
                "{expected_dtype} {weight_name} cosine {:?}",
                row.cosine_similarity
            );
            assert!(row.max_abs_diff.unwrap().is_finite());
            assert!(row.sqnr_db.unwrap().is_finite());
            assert!(row.rmse.unwrap().is_finite());
            assert_eq!(row.exact_match, Some(false));
        }

        for (plain_name, expected_plain_dtype) in [
            ("attn.bias", "F32"),
            ("norm.scale_f16", "F16"),
            ("embeddings.position_ids", "I64"),
            ("routing.indices", "I32"),
        ] {
            let row = rows.iter().find(|r| r.name == plain_name).unwrap();
            assert_eq!(row.status, "matched");
            assert_eq!(row.baseline_dtype, Some(expected_plain_dtype));
            assert_eq!(row.candidate_dtype, Some(expected_plain_dtype));
            assert_eq!(row.dtype_changed, Some(false));
            assert_eq!(row.size_delta_bytes, 0);
            assert_eq!(row.exact_match, Some(true));
            assert!(row.is_identical());
        }
    }
}

#[test]
fn diff_gguf_handles_missing_and_shape_mismatched_tensors() {
    let dir = TempDir::new("crushml_gguf_diff_mismatch");
    let baseline = dir.path().join("base.gguf");
    let candidate = dir.path().join("cand.gguf");
    let w = weights(64);
    let base_bytes = Builder::new()
        .tensor("only_base", &[32], Q4_0, quantize_q4_0(&w[..32]))
        .tensor("shared_shape_diff", &[32, 2], Q4_0, quantize_q4_0(&w))
        .build();
    let cand_bytes = Builder::new()
        .tensor("only_cand", &[32], Q8_0, quantize_q8_0(&w[..32]))
        .tensor("shared_shape_diff", &[64, 1], Q8_0, quantize_q8_0(&w))
        .build();
    fs::write(&baseline, base_bytes).unwrap();
    fs::write(&candidate, cand_bytes).unwrap();

    let rows = crushml::diff::diff_checkpoints(&baseline, &candidate).unwrap();
    assert_eq!(rows.len(), 3);

    let only_base = rows.iter().find(|r| r.name == "only_base").unwrap();
    assert_eq!(only_base.status, "missing_in_candidate");
    assert_eq!(only_base.baseline_dtype, Some("Q4_0"));
    assert_eq!(only_base.candidate_dtype, None);

    let only_cand = rows.iter().find(|r| r.name == "only_cand").unwrap();
    assert_eq!(only_cand.status, "missing_in_baseline");
    assert_eq!(only_cand.baseline_dtype, None);
    assert_eq!(only_cand.candidate_dtype, Some("Q8_0"));

    let mismatch = rows.iter().find(|r| r.name == "shared_shape_diff").unwrap();
    assert_eq!(mismatch.status, "matched");
    assert_eq!(mismatch.reason, Some("shape mismatch"));
    assert!(mismatch.cosine_similarity.is_none());
}

#[test]
fn diff_rejects_mixed_gguf_and_safetensors_extensions() {
    let dir = TempDir::new("crushml_gguf_diff_mixed");
    let original = mixed_round_trip_tensors();
    let gguf_lower = dir.path().join("model.gguf");
    let gguf_upper = dir.path().join("MODEL.GGUF");
    let st = dir.path().join("model.safetensors");
    write_gguf(&gguf_lower, &original, GgufQuantization::Q4_0).unwrap();
    write_gguf(&gguf_upper, &original, GgufQuantization::Q8_0).unwrap();
    write_safetensors(&st, &original, None).unwrap();

    for (a, b) in [(&gguf_lower, &st), (&st, &gguf_lower), (&gguf_upper, &st)] {
        let err = crushml::diff::diff_checkpoints(a, b).unwrap_err();
        assert!(
            err.contains("mixed checkpoint formats")
                && err.contains(".gguf")
                && err.contains(".safetensors"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn cli_diff_supports_gguf_json_only_changed_and_thresholds() {
    let dir = TempDir::new("crushml_gguf_cli_diff");
    let original = mixed_round_trip_tensors();
    let q4_0 = dir.path().join("q4_0.gguf");
    let q8_0 = dir.path().join("q8_0.gguf");
    let st = dir.path().join("orig.safetensors");
    write_gguf(&q4_0, &original, GgufQuantization::Q4_0).unwrap();
    write_gguf(&q8_0, &original, GgufQuantization::Q8_0).unwrap();
    write_safetensors(&st, &original, None).unwrap();

    let only_changed = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["diff", "--json", "--only-changed"])
        .arg(&q4_0)
        .arg(&q8_0)
        .output()
        .expect("run crushml diff on gguf");
    assert_eq!(
        only_changed.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&only_changed.stderr)
    );
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&only_changed.stdout).unwrap();
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|r| r["baseline_dtype"] == "Q4_0"));
    assert!(rows.iter().all(|r| r["candidate_dtype"] == "Q8_0"));
    assert!(rows.iter().all(|r| r["name"] != "attn.bias"));

    // Threshold checks run on every tensor including non-float/zero-norm rows, so use
    // nonzero float tensors for the passing --min-cosine gate check.
    let float_only: Vec<TensorData> = original
        .iter()
        .filter(|t| matches!(t.name.as_str(), "attn.proj.weight" | "mlp.tensor3d.weight"))
        .cloned()
        .collect();
    let f_q4_0 = dir.path().join("float_q4_0.gguf");
    let f_q8_0 = dir.path().join("float_q8_0.gguf");
    write_gguf(&f_q4_0, &float_only, GgufQuantization::Q4_0).unwrap();
    write_gguf(&f_q8_0, &float_only, GgufQuantization::Q8_0).unwrap();

    let ok_threshold = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["diff", "--json", "--min-cosine", "0.95"])
        .arg(&f_q4_0)
        .arg(&f_q8_0)
        .output()
        .expect("run crushml diff with passing cosine threshold");
    assert_eq!(
        ok_threshold.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&ok_threshold.stderr)
    );

    let failed_threshold = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .args(["diff", "--min-cosine", "0.99999"])
        .arg(&f_q4_0)
        .arg(&f_q8_0)
        .output()
        .expect("run crushml diff with strict cosine threshold");
    assert_ne!(failed_threshold.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&failed_threshold.stderr);
    assert!(
        stderr.contains("diff checks failed"),
        "unexpected stderr: {stderr}"
    );

    let mixed = Command::new(env!("CARGO_BIN_EXE_crushml"))
        .arg("diff")
        .arg(&q4_0)
        .arg(&st)
        .output()
        .expect("run crushml diff with mixed extensions");
    assert_ne!(mixed.status.code(), Some(0));
    let mixed_stderr = String::from_utf8_lossy(&mixed.stderr);
    assert!(
        mixed_stderr.contains("mixed checkpoint formats"),
        "unexpected mixed stderr: {mixed_stderr}"
    );
}
