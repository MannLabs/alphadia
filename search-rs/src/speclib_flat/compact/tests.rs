use super::*;

/// One precursor with the fragments `annotations`, as (cardinality, charge, loss_type, number, position, type).
fn columns_with_fragments(annotations: &[(u8, u8, u8, u8, u8, u8)]) -> LibraryColumns {
    let n = annotations.len();
    LibraryColumns {
        precursor_idx: vec![7],
        precursor_mz_library: vec![500.0],
        precursor_rt_library: vec![0.5],
        precursor_naa: vec![10],
        precursor_charge: vec![2],
        precursor_decoy: vec![0],
        precursor_elution_group_idx: vec![3],
        precursor_channel: vec![0],
        flat_frag_start_idx: vec![0],
        flat_frag_stop_idx: vec![n],
        fragment_mz_library: (0..n).map(|i| 100.0 + i as f32).collect(),
        fragment_intensity: vec![1.0; n],
        fragment_cardinality: annotations.iter().map(|a| a.0).collect(),
        fragment_charge: annotations.iter().map(|a| a.1).collect(),
        fragment_loss_type: annotations.iter().map(|a| a.2).collect(),
        fragment_number: annotations.iter().map(|a| a.3).collect(),
        fragment_position: annotations.iter().map(|a| a.4).collect(),
        fragment_type: annotations.iter().map(|a| a.5).collect(),
        ..Default::default()
    }
}

fn annotation_columns(data: &LibraryData, n: usize) -> Vec<Vec<u8>> {
    vec![
        data.annotation_column(0..n, |a| a.cardinality),
        data.annotation_column(0..n, |a| a.charge),
        data.annotation_column(0..n, |a| a.loss_type),
        data.annotation_column(0..n, |a| a.number),
        data.annotation_column(0..n, |a| a.position),
        data.annotation_column(0..n, |a| a.fragment_type),
    ]
}

#[test]
fn test_coded_annotations_give_back_the_annotation_columns() {
    // Given: fragments with repeated and distinct annotations
    let columns = columns_with_fragments(&[
        (1, 1, 0, 2, 1, b'b'),
        (1, 2, 0, 3, 2, b'y'),
        (1, 1, 0, 2, 1, b'b'),
        (2, 1, 18, 4, 3, b'y'),
    ]);
    let expected = vec![
        columns.fragment_cardinality.clone(),
        columns.fragment_charge.clone(),
        columns.fragment_loss_type.clone(),
        columns.fragment_number.clone(),
        columns.fragment_position.clone(),
        columns.fragment_type.clone(),
    ];

    // When: the columns are made compact
    let data = LibraryData::new(columns).unwrap();

    // Then: each fragment has its own annotation, and the table holds each distinct annotation once
    assert_eq!(annotation_columns(&data, 4), expected);
    assert_eq!(data.fragment_annotations.table.len(), 3);
}

#[test]
fn test_more_distinct_annotations_than_u16_codes_address_are_an_error() {
    // Given: MAX_ANNOTATIONS + 1 fragments with distinct annotations
    let annotations: Vec<_> = (0..=MAX_ANNOTATIONS)
        .map(|i| (1, 1 + (i >> 16) as u8, 0, (i >> 8) as u8, i as u8, b'y'))
        .collect();
    let columns = columns_with_fragments(&annotations);

    // When: the columns are made compact
    let result = LibraryData::new(columns);

    // Then: the library is rejected
    assert!(result.is_err());
}

#[test]
fn test_max_annotations_distinct_annotations_are_accepted() {
    // Given: MAX_ANNOTATIONS fragments with distinct annotations
    let annotations: Vec<_> = (0..MAX_ANNOTATIONS)
        .map(|i| (1, 1, 0, (i >> 8) as u8, i as u8, b'y'))
        .collect();
    let columns = columns_with_fragments(&annotations);
    let expected_positions = columns.fragment_position.clone();

    // When: the columns are made compact
    let data = LibraryData::new(columns).unwrap();

    // Then: each fragment keeps its annotation
    assert_eq!(
        data.annotation_column(0..MAX_ANNOTATIONS, |a| a.position),
        expected_positions
    );
}

#[test]
fn test_index_columns_are_u32_with_the_same_values() {
    // Given: a precursor with two fragments
    let columns = columns_with_fragments(&[(1, 1, 0, 2, 1, b'b'), (1, 1, 0, 3, 2, b'y')]);

    // When: the columns are made compact
    let data = LibraryData::new(columns).unwrap();

    // Then: the index columns keep their values
    assert_eq!(data.precursor_idx, vec![7u32]);
    assert_eq!(data.precursor_elution_group_idx, vec![3u32]);
    assert_eq!(data.fragment_range(0), 0..2);
    assert_eq!(gather_usize(&[0], &data.precursor_idx), [7]);
}

#[test]
fn test_an_index_value_larger_than_u32_max_is_an_error() {
    // Given: a precursor_idx that does not fit in u32
    let mut columns = columns_with_fragments(&[(1, 1, 0, 2, 1, b'b')]);
    let too_large = u32::MAX as usize + 1;
    columns.precursor_idx = vec![too_large];

    // When: the columns are made compact
    let result = LibraryData::new(columns);

    // Then: the error names the column and the value
    let message = result.unwrap_err();
    assert!(message.contains("precursor_idx"), "{message}");
    assert!(message.contains(&too_large.to_string()), "{message}");
}

#[test]
fn test_gather_rows_returns_the_values_of_the_rows() {
    // Given: values and the rows of a view
    let values = [10.0f32, 20.0, 30.0];
    let rows = [2u32, 0];

    // When: the values of the rows are gathered
    let gathered = gather_rows(&rows, &values);

    // Then: they are in the order of the rows
    assert_eq!(gathered, [30.0, 10.0]);
}
