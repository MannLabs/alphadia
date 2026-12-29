//! A feature block is a struct of f32 features that is scored as a whole, each field one output column.

/// A block of f32 features.
pub trait FeatureBlock {
    /// Column names, in the order of `values`
    const NAMES: &'static [&'static str];

    /// Appends the feature values to `values`.
    fn append_to(&self, values: &mut Vec<f32>);

    fn values(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(Self::NAMES.len());
        self.append_to(&mut values);
        values
    }
}

/// Defines a feature block from its field list: the struct, and `FeatureBlock` with each field's name as its column
/// name. The names and values cannot get out of order, because both follow the one field list.
macro_rules! feature_block {
    (
        $(#[$struct_meta:meta])*
        pub struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                pub $field:ident: f32,
            )*
        }
    ) => {
        $(#[$struct_meta])*
        #[derive(Debug, Clone, Copy, Default, PartialEq)]
        pub struct $name {
            $(
                $(#[$field_meta])*
                pub $field: f32,
            )*
        }

        impl $crate::peak_group_scoring::feature_block::FeatureBlock for $name {
            const NAMES: &'static [&'static str] = &[$(stringify!($field)),*];

            fn append_to(&self, values: &mut Vec<f32>) {
                values.extend_from_slice(&[$(self.$field),*]);
            }
        }
    };
}

pub(crate) use feature_block;
