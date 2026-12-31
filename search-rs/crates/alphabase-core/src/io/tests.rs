use super::hdf::HdfFile;
use std::path::PathBuf;

/// Path in the temporary directory that is unique for this test process and `name`.
fn temp_hdf_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("alphabase_core_{}_{name}.hdf", std::process::id()))
}

/// Writes the group `data/frame` with the columns written like alphabase does: chunked, with
/// shuffle and LZF compression.
fn write_frame(path: &PathBuf) {
    let mut file = hdf5_pure::FileBuilder::new();
    let mut data = file.create_group("data");
    let mut frame = data.create_group("frame");
    for (name, values) in [
        ("idx", vec![0i64, 2, 1]),
        ("negative_idx", vec![0i64, -1, 1]),
        ("i_0", vec![1, 2, 3]),
        ("i_1", vec![4, 5, 6]),
        ("i_3", vec![7, 8, 9]),
    ] {
        frame
            .create_dataset(name)
            .with_data(&values)
            .with_chunks(&[values.len() as u64])
            .with_shuffle()
            .with_lzf();
    }
    frame
        .create_dataset("mz")
        .with_data(&[100.25f64, 200.5, 300.75])
        .with_chunks(&[3])
        .with_shuffle()
        .with_lzf();
    data.add_group(frame.finish());
    file.add_group(data.finish());
    file.write(path).unwrap();
}

/// Writes the test file, runs `read` on it and deletes the file.
fn with_frame<T>(name: &str, read: impl FnOnce(&HdfFile) -> T) -> T {
    let path = temp_hdf_path(name);
    write_frame(&path);
    let file = HdfFile::open(&path).unwrap();
    let result = read(&file);
    std::fs::remove_file(&path).unwrap();
    result
}

#[test]
fn test_column_converts_to_the_requested_type() {
    // Given: a float64 column
    // When: it is read as float32
    let mz = with_frame("convert", |file| {
        file.dataframe("data/frame")
            .unwrap()
            .column::<f32>("mz")
            .unwrap()
    });

    // Then: the values are converted
    assert_eq!(mz, vec![100.25f32, 200.5, 300.75]);
}

#[test]
fn test_missing_column_and_group_are_errors() {
    // Given: a file without the column `rt` and the group `data/other`
    let (column, group) = with_frame("missing", |file| {
        // When: they are read
        let column = file
            .dataframe("data/frame")
            .unwrap()
            .column::<f32>("rt")
            .unwrap_err();
        let group = file.dataframe("data/other").err().unwrap();
        (column, group)
    });

    // Then: the errors name them
    assert!(
        column.contains("Column 'rt' not found in 'data/frame'"),
        "{column}"
    );
    assert!(group.contains("Group 'data/other' not found"), "{group}");
}

#[test]
fn test_index_column_rejects_negative_values() {
    // Given: an index column and an index column with a negative value
    let (index, negative) = with_frame("index", |file| {
        let frame = file.dataframe("data/frame").unwrap();
        // When: they are read as index columns
        (
            frame.index_column("idx").unwrap(),
            frame.index_column("negative_idx").unwrap_err(),
        )
    });

    // Then: the valid column is read and the negative value is an error
    assert_eq!(index, vec![0, 2, 1]);
    assert!(negative.contains("negative value -1"), "{negative}");
}

#[test]
fn test_numbered_columns_stop_at_the_first_missing_column() {
    // Given: the columns i_0, i_1 and i_3, but no i_2
    // When: the numbered columns with the prefix `i_` are read
    let columns = with_frame("numbered", |file| {
        let frame = file.dataframe("data/frame").unwrap();
        assert!(frame.has_column("i_3").unwrap());
        frame.numbered_columns::<i64>("i_").unwrap()
    });

    // Then: only i_0 and i_1 are read
    assert_eq!(columns, vec![vec![1, 2, 3], vec![4, 5, 6]]);
}
