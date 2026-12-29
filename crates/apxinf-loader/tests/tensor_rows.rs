use apxinf_core::DType;
use apxinf_loader::safetensors::TensorRows;
use std::fs;
use std::path::Path;

fn shard(path: &Path, header: &str, data: &[u8]) {
    let len = (header.len() as u64).to_le_bytes();
    fs::write(path, [len.as_slice(), header.as_bytes(), data].concat()).unwrap();
}

const MATRIX: &str = r#"{
    "prefix":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
    "w":{"dtype":"BF16","shape":[3,2],"data_offsets":[2,14]}}"#;

#[test]
fn selects_one_indexed_shard_and_reuses_the_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    fs::write(
        path.join("model.safetensors.index.json"),
        r#"{"weight_map":{"w":"selected.safetensors","other":"offline.safetensors"}}"#,
    )
    .unwrap();
    shard(
        &path.join("selected.safetensors"),
        MATRIX,
        &[88, 99, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    );
    let mut rows = TensorRows::open(path, "w").unwrap();
    assert_eq!(rows.dtype(), DType::BF16);
    assert_eq!(rows.shape(), [3, 2]);
    assert_eq!(rows.row_bytes(), 4);
    let mut buf = [0; 8];
    rows.read_into(1..3, &mut buf).unwrap();
    assert_eq!(buf, [4, 5, 6, 7, 8, 9, 10, 11]);
    rows.read_into(0..1, &mut buf[..4]).unwrap();
    assert_eq!(buf[..4], [0, 1, 2, 3]);
    assert!(TensorRows::open(path, "prefix").is_err());
    assert!(TensorRows::open(path, "other").is_err());
}

#[test]
fn checks_range_size_and_short_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    shard(&path, MATRIX, &[0; 14]);
    let mut rows = TensorRows::open(dir.path(), "w").unwrap();
    assert!(rows.read_into(1..1, &mut []).is_err());
    assert!(rows.read_into(0..usize::MAX, &mut [0; 4]).is_err());
    assert!(rows.read_into(1..3, &mut [0; 4]).is_err());
    fs::write(&path, []).unwrap();
    assert!(rows.read_into(1..2, &mut [0; 4]).is_err());
}

#[test]
fn rejects_bad_headers_shapes_and_offsets_before_reading() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
    assert!(TensorRows::open(&path, "w").is_err());
    for header in [
        r#"{"w":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#,
        r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
        r#"{"w":{"dtype":"F32","shape":[1,18446744073709551615],"data_offsets":[0,4]}}"#,
    ] {
        shard(&path, header, &[0; 4]);
        assert!(TensorRows::open(&path, "w").is_err(), "{header}");
    }
}

#[test]
fn accepts_an_explicit_file_and_preserves_trailing_dimensions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed.safetensors");
    shard(
        &path,
        r#"{"e":{"dtype":"U8","shape":[2,2,2],"data_offsets":[0,8]}}"#,
        &[0, 1, 2, 3, 4, 5, 6, 7],
    );
    let mut rows = TensorRows::open(&path, "e").unwrap();
    assert_eq!(rows.dtype(), DType::E2M1Pair);
    assert_eq!(rows.shape(), [2, 2, 2]);
    let mut data = [0; 4];
    rows.read_into(1..2, &mut data).unwrap();
    assert_eq!(data, [4, 5, 6, 7]);
}
